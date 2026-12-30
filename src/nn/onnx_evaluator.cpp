#include "uma/nn/evaluator.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi.h>
#endif

#ifdef UMA_ENABLE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#ifdef UMA_ORT_HAS_DIRECTML
#include <dml_provider_factory.h>
#endif
#endif

namespace uma {

namespace {

void log_onnx_diag(std::atomic<uint64_t>& counter, const char* msg) {
    const uint64_t n = counter.fetch_add(1, std::memory_order_relaxed);
    if (n < 8 || (n & 1023u) == 0) {
        std::cerr << "[uma_onnx] " << msg << " (count=" << (n + 1) << ")\n";
    }
}

}  // namespace

void decode_uaf_eval_outputs(
    const float* p_logits,
    const float* p_val,
    const float* p_after_val,
    const float* p_aux,
    int batch_size,
    UafEvalOutput* out_batch,
    UafAuxMode aux_mode,
    const float* tokens_batch,
    int eval_stride,
    bool supports_afterstate) {
    if (!p_logits || !p_val || !p_aux || !out_batch || batch_size <= 0) {
        return;
    }
    const bool is_residual = (aux_mode == UafAuxMode::Residual);
    const bool has_valid_tokens =
        (tokens_batch != nullptr) && (eval_stride >= kUafV1InputFloats);
    const bool has_after_flag_slot =
        (tokens_batch != nullptr) && (eval_stride >= kUafInputFloats);
    for (int b = 0; b < batch_size; ++b) {
        UafEvalOutput& dst = out_batch[b];
        const bool row_is_after =
            supports_afterstate && has_after_flag_slot &&
            (tokens_batch[static_cast<std::size_t>(b) * static_cast<std::size_t>(eval_stride) +
                          static_cast<std::size_t>(kUafV1NumTokens * kUafTokenDim)] > 0.5f);

        if (row_is_after) {
            // §6.1: policy_logits and value_mu_logstd are unused/untrained on afterstate rows;
            // zero policy_logits and run P0.2 checks ONLY on afterstate_value_mu_logstd & aux_final_panel.
            dst.policy_logits.fill(0.0f);
            if (!p_after_val) {
                static std::atomic<uint64_t> after_missing_counter{0};
                log_onnx_diag(after_missing_counter, "missing afterstate_value_mu_logstd buffer");
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                dst.value_mu = qnan;
                dst.value_sigma = qnan;
            } else {
                const float mu = p_after_val[static_cast<std::size_t>(b) * 2 + 0];
                const float raw_logstd = p_after_val[static_cast<std::size_t>(b) * 2 + 1];
                if (!std::isfinite(mu)) {
                    static std::atomic<uint64_t> after_mu_nf_counter{0};
                    log_onnx_diag(after_mu_nf_counter, "non-finite afterstate_value_mu detected");
                }
                dst.value_mu = mu;

                if (!std::isfinite(raw_logstd)) {
                    static std::atomic<uint64_t> after_logstd_nf_counter{0};
                    log_onnx_diag(after_logstd_nf_counter, "non-finite afterstate logstd detected");
                    dst.value_sigma = std::numeric_limits<float>::quiet_NaN();
                } else {
                    dst.value_sigma = std::exp(std::clamp(raw_logstd, -4.0f, 2.5f));
                }
            }
        } else {
            const float* lp = p_logits + static_cast<std::size_t>(b) * kUafPolicySize;
            bool bad_policy = false;
            for (int k = 0; k < kUafPolicySize; ++k) {
                dst.policy_logits[k] = lp[k];
                if (!std::isfinite(lp[k])) {
                    bad_policy = true;
                }
            }
            if (bad_policy) {
                static std::atomic<uint64_t> policy_nf_counter{0};
                log_onnx_diag(policy_nf_counter, "non-finite policy_logits detected");
            }

            const float mu = p_val[static_cast<std::size_t>(b) * 2 + 0];
            const float raw_logstd = p_val[static_cast<std::size_t>(b) * 2 + 1];
            if (!std::isfinite(mu)) {
                static std::atomic<uint64_t> mu_nf_counter{0};
                log_onnx_diag(mu_nf_counter, "non-finite value_mu detected");
            }
            dst.value_mu = mu;

            if (!std::isfinite(raw_logstd)) {
                static std::atomic<uint64_t> logstd_nf_counter{0};
                log_onnx_diag(logstd_nf_counter, "non-finite logstd detected");
                dst.value_sigma = std::numeric_limits<float>::quiet_NaN();
            } else {
                dst.value_sigma = std::exp(std::clamp(raw_logstd, -4.0f, 2.5f));
            }
        }

        const float* ap = p_aux + static_cast<std::size_t>(b) * 6;
        bool bad_aux = false;
        if (!is_residual) {
            for (int k = 0; k < 5; ++k) {
                const float scaled = ap[k] * 2000.0f;
                if (!std::isfinite(ap[k]) || !std::isfinite(scaled)) {
                    bad_aux = true;
                    dst.aux_final_stats[k] = std::isfinite(ap[k]) ? scaled : ap[k];
                } else {
                    dst.aux_final_stats[k] = std::max(0.0f, scaled);
                }
            }
            const float scaled_pt = ap[5] * 4000.0f;
            if (!std::isfinite(ap[5]) || !std::isfinite(scaled_pt)) {
                bad_aux = true;
                dst.aux_final_pt = std::isfinite(ap[5]) ? scaled_pt : ap[5];
            } else {
                dst.aux_final_pt = std::max(0.0f, scaled_pt);
            }
        } else if (!has_valid_tokens) {
            bad_aux = true;
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            dst.aux_final_stats.fill(qnan);
            dst.aux_final_pt = qnan;
        } else {
            const float* tok = tokens_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(eval_stride);
            for (int k = 0; k < 5; ++k) {
                const float cur_raw = tok[(7 + k) * kUafTokenDim + 28] * 2000.0f;
                const float delta = ap[k] * 1000.0f;
                if (!std::isfinite(ap[k]) || !std::isfinite(delta) || !std::isfinite(cur_raw)) {
                    bad_aux = true;
                    dst.aux_final_stats[k] = !std::isfinite(ap[k])
                        ? ap[k]
                        : std::numeric_limits<float>::quiet_NaN();
                } else {
                    const float pred = cur_raw + std::max(0.0f, delta);
                    if (!std::isfinite(pred)) {
                        bad_aux = true;
                    }
                    dst.aux_final_stats[k] = pred;
                }
            }
            const float cur_pt = tok[6] * 4000.0f;
            const float delta_pt = ap[5] * 2000.0f;
            if (!std::isfinite(ap[5]) || !std::isfinite(delta_pt) || !std::isfinite(cur_pt)) {
                bad_aux = true;
                dst.aux_final_pt = !std::isfinite(ap[5])
                    ? ap[5]
                    : std::numeric_limits<float>::quiet_NaN();
            } else {
                const float pred_pt = cur_pt + std::max(0.0f, delta_pt);
                if (!std::isfinite(pred_pt)) {
                    bad_aux = true;
                }
                dst.aux_final_pt = pred_pt;
            }
        }
        if (bad_aux) {
            static std::atomic<uint64_t> aux_nf_counter{0};
            log_onnx_diag(aux_nf_counter, "non-finite aux_final_panel detected");
        }
    }
}

void decode_uaf_eval_outputs(
    const float* p_logits,
    const float* p_val,
    const float* p_aux,
    int batch_size,
    UafEvalOutput* out_batch,
    UafAuxMode aux_mode,
    const float* tokens_batch,
    int eval_stride) {
    decode_uaf_eval_outputs(
        p_logits, p_val, nullptr, p_aux, batch_size, out_batch, aux_mode, tokens_batch, eval_stride, false);
}

void decode_uaf_eval_outputs(
    const float* p_logits,
    const float* p_val,
    const float* p_aux,
    int batch_size,
    UafEvalOutput* out_batch) {
    decode_uaf_eval_outputs(
        p_logits, p_val, p_aux, batch_size, out_batch, UafAuxMode::Absolute, nullptr, 0);
}

HardwareProbeInfo probe_hardware_info() {
    HardwareProbeInfo info;
    info.logical_cores = std::max(1u, std::thread::hardware_concurrency());
#ifdef _WIN32
    IDXGIFactory1* factory = nullptr;
    if (SUCCEEDED(::CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) && factory) {
        IDXGIAdapter1* adapter = nullptr;
        uint64_t best_vram = 0;
        bool found_hw = false;
        UINT i = 0;
        while (SUCCEEDED(factory->EnumAdapters1(i++, &adapter)) && adapter) {
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(adapter->GetDesc1(&desc))) {
                const bool is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                if (!is_sw) {
                    const uint64_t vram_mb = static_cast<uint64_t>(desc.DedicatedVideoMemory) / (1024ULL * 1024ULL);
                    if (!found_hw || vram_mb > best_vram) {
                        found_hw = true;
                        best_vram = vram_mb;
                        info.dedicated_vram_mb = vram_mb;
                        int needed = ::WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, nullptr, 0, nullptr, nullptr);
                        if (needed > 1) {
                            std::string utf8(static_cast<std::size_t>(needed - 1), '\0');
                            ::WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, utf8.data(), needed, nullptr, nullptr);
                            info.gpu_name = std::move(utf8);
                        } else {
                            info.gpu_name = "Unknown DXGI GPU";
                        }
                    }
                }
            }
            adapter->Release();
            adapter = nullptr;
        }
        factory->Release();
    }
#ifdef UMA_ORT_HAS_DIRECTML
    info.has_dml_gpu = (info.dedicated_vram_mb >= 1024ULL);
#endif
#endif
    return info;
}

#ifdef UMA_ENABLE_ONNXRUNTIME
Ort::Env& shared_ort_env() {
    static Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "uma_uaf_eval"};
    return env;
}
#endif

struct OnnxUafEvaluator::Impl {
#ifdef UMA_ENABLE_ONNXRUNTIME
    std::unique_ptr<Ort::Session> session;
    std::string input_name;
    std::array<std::string, 4> output_names;
    std::size_t output_count = 3;
    bool input_is_3d = true;
    bool use_dml = false;
    bool use_cuda = false;
    mutable std::mutex run_mutex;

    // Reusable CUDA pinned host buffers + IoBinding for fast DMA H2D/D2H transfers.
    mutable bool cuda_pinned_ready = false;
    mutable bool cuda_pinned_failed = false;
    mutable std::unique_ptr<Ort::MemoryInfo> pinned_mem_info;
    mutable std::unique_ptr<Ort::Allocator> pinned_alloc;
    mutable std::unique_ptr<Ort::IoBinding> io_binding;
    mutable int pinned_capacity = 0;
    mutable void* pinned_in_buf = nullptr;
    mutable std::array<void*, 4> pinned_out_bufs{{nullptr, nullptr, nullptr, nullptr}};

    void release_pinned_buffers() noexcept {
        if (pinned_alloc) {
            if (pinned_in_buf) {
                pinned_alloc->Free(pinned_in_buf);
                pinned_in_buf = nullptr;
            }
            for (void*& p : pinned_out_bufs) {
                if (p) {
                    pinned_alloc->Free(p);
                    p = nullptr;
                }
            }
        }
        pinned_capacity = 0;
    }

    ~Impl() {
        io_binding.reset();
        release_pinned_buffers();
        pinned_alloc.reset();
        pinned_mem_info.reset();
        session.reset();
    }

    bool ensure_cuda_pinned_buffers(int batch_size, int eval_stride) const {
        if (!use_cuda || !session || cuda_pinned_failed) return false;
        try {
            if (!cuda_pinned_ready) {
                pinned_mem_info = std::make_unique<Ort::MemoryInfo>(
                    "CudaPinned", OrtArenaAllocator, 0, OrtMemTypeDefault);
                pinned_alloc = std::make_unique<Ort::Allocator>(*session, *pinned_mem_info);
                io_binding = std::make_unique<Ort::IoBinding>(*session);
                cuda_pinned_ready = true;
            }
            if (batch_size > pinned_capacity) {
                const int new_cap = std::max(batch_size, std::max(64, pinned_capacity * 2));
                const_cast<Impl*>(this)->release_pinned_buffers();
                const std::size_t in_bytes =
                    static_cast<std::size_t>(new_cap) * static_cast<std::size_t>(eval_stride) * sizeof(float);
                pinned_in_buf = pinned_alloc->Alloc(in_bytes);
                const std::array<int64_t, 4> dims4 = {kUafPolicySize, 2, 2, 6};
                const std::array<int64_t, 4> dims3 = {kUafPolicySize, 2, 6, 0};
                const auto& dims = (output_count == 4) ? dims4 : dims3;
                for (std::size_t i = 0; i < output_count; ++i) {
                    const std::size_t out_bytes =
                        static_cast<std::size_t>(new_cap) * static_cast<std::size_t>(dims[i]) * sizeof(float);
                    pinned_out_bufs[i] = pinned_alloc->Alloc(out_bytes);
                }
                pinned_capacity = new_cap;
            }
            return pinned_in_buf != nullptr;
        } catch (...) {
            const_cast<Impl*>(this)->release_pinned_buffers();
            io_binding.reset();
            pinned_alloc.reset();
            pinned_mem_info.reset();
            cuda_pinned_ready = false;
            cuda_pinned_failed = true;
            return false;
        }
    }
#endif
};

OnnxUafEvaluator::OnnxUafEvaluator(
    std::string model_path,
    OnnxBackendPref backend_pref,
    int intra_op_threads)
    : impl_(std::make_unique<Impl>()), model_path_(std::move(model_path)) {
#ifdef UMA_ENABLE_ONNXRUNTIME
    if (model_path_.empty() || !std::filesystem::exists(model_path_)) {
        backend_name_ = "none (model_missing)";
        status_message_ = "ONNX model path missing or does not exist";
        ready_ = false;
        return;
    }

    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(std::max(1, intra_op_threads));
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        bool used_cuda = false;
        bool used_dml = false;
#ifdef UMA_ORT_HAS_CUDA
        if (backend_pref == OnnxBackendPref::Auto || backend_pref == OnnxBackendPref::Cuda) {
            OrtCUDAProviderOptionsV2* cuda_opts = nullptr;
            OrtStatus* cuda_status = Ort::GetApi().CreateCUDAProviderOptions(&cuda_opts);
            if (cuda_status == nullptr && cuda_opts != nullptr) {
                const char* keys[] = {"device_id", "cudnn_conv_algo_search", "do_copy_in_default_stream"};
                const char* values[] = {"0", "HEURISTIC", "0"};
                cuda_status = Ort::GetApi().UpdateCUDAProviderOptions(cuda_opts, keys, values, 3);
                if (cuda_status == nullptr) {
                    cuda_status = Ort::GetApi().SessionOptionsAppendExecutionProvider_CUDA_V2(opts, cuda_opts);
                }
                Ort::GetApi().ReleaseCUDAProviderOptions(cuda_opts);
            }
            if (cuda_status == nullptr) {
                used_cuda = true;
            } else {
                Ort::GetApi().ReleaseStatus(cuda_status);
                opts = Ort::SessionOptions{};
                opts.SetIntraOpNumThreads(std::max(1, intra_op_threads));
                opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            }
        }
#endif
#ifdef UMA_ORT_HAS_DIRECTML
        if (!used_cuda && (backend_pref == OnnxBackendPref::Auto || backend_pref == OnnxBackendPref::DirectML)) {
            opts.DisableMemPattern();
            opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            OrtStatus* dml_status = OrtSessionOptionsAppendExecutionProvider_DML(opts, 0);
            if (dml_status == nullptr) {
                used_dml = true;
            } else {
                Ort::GetApi().ReleaseStatus(dml_status);
                // Recreate clean CPU session options on DML fallback
                opts = Ort::SessionOptions{};
                opts.SetIntraOpNumThreads(std::max(1, intra_op_threads));
                opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            }
        }
#endif
#if !defined(UMA_ORT_HAS_CUDA) && !defined(UMA_ORT_HAS_DIRECTML)
        (void)backend_pref;
#endif
        impl_->use_cuda = used_cuda;
        impl_->use_dml = used_dml;

#ifdef _WIN32
        const std::wstring wpath = std::filesystem::path(model_path_).wstring();
        impl_->session = std::make_unique<Ort::Session>(shared_ort_env(), wpath.c_str(), opts);
#else
        impl_->session = std::make_unique<Ort::Session>(shared_ort_env(), model_path_.c_str(), opts);
#endif

        Ort::AllocatorWithDefaultOptions alloc;
        const std::size_t n_in = impl_->session->GetInputCount();
        const std::size_t n_out = impl_->session->GetOutputCount();
        if (n_in < 1 || n_out < 3) {
            status_message_ = "Unexpected ONNX model IO count";
            impl_->session.reset();
            return;
        }

        // Validate input 0 type and shape ([?, 12|13, 48] or [?, 576|624])
        auto in_name = impl_->session->GetInputNameAllocated(0, alloc);
        impl_->input_name = in_name.get();
        auto in_type_info = impl_->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        if (in_type_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            backend_name_ = "none (ort_io_mismatch)";
            status_message_ = "ONNX input tensor must be float32";
            impl_->session.reset();
            return;
        }
        auto in_shape = in_type_info.GetShape();
        int shape_num_tokens = -1;
        if (in_shape.size() == 3 &&
            (in_shape[1] == -1 || in_shape[1] == kUafV1NumTokens || in_shape[1] == kUafNumTokens) &&
            (in_shape[2] == -1 || in_shape[2] == kUafTokenDim)) {
            impl_->input_is_3d = true;
            if (in_shape[1] == kUafV1NumTokens || in_shape[1] == kUafNumTokens) {
                shape_num_tokens = static_cast<int>(in_shape[1]);
            }
        } else if (in_shape.size() == 2 &&
                   (in_shape[1] == -1 || in_shape[1] == kUafV1InputFloats || in_shape[1] == kUafInputFloats)) {
            impl_->input_is_3d = false;
            if (in_shape[1] == kUafV1InputFloats) {
                shape_num_tokens = kUafV1NumTokens;
            } else if (in_shape[1] == kUafInputFloats) {
                shape_num_tokens = kUafNumTokens;
            }
        } else {
            backend_name_ = "none (ort_io_mismatch)";
            status_message_ = "Unexpected ONNX input shape (expected [B,12|13,48] or [B,576|624])";
            impl_->session.reset();
            return;
        }

        // Parse and validate custom ONNX ModelMetadata per §6.4:
        // - 12-token model with all 4 keys absent infers v1 (12, has_afterstate=false, absolute).
        // - 13-token (or dynamic) model missing metadata, partial metadata, invalid values, or shape conflict is rejected.
        auto to_lower_str = [](std::string s) {
            for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            return s;
        };
        auto meta = impl_->session->GetModelMetadata();
        auto read_meta = [&](const char* key, std::string& out) -> bool {
            auto ptr = meta.LookupCustomMetadataMapAllocated(key, alloc);
            if (!ptr || ptr.get()[0] == '\0') return false;
            out = ptr.get();
            return true;
        };
        std::string meta_schema, meta_tokens, meta_after, meta_aux;
        const bool has_schema = read_meta("uma_schema_version", meta_schema);
        const bool has_tokens = read_meta("uma_num_tokens", meta_tokens);
        const bool has_after = read_meta("uma_has_afterstate", meta_after);
        const bool has_aux = read_meta("uma_aux_mode", meta_aux);
        const int present_count =
            (has_schema ? 1 : 0) + (has_tokens ? 1 : 0) + (has_after ? 1 : 0) + (has_aux ? 1 : 0);

        if (present_count == 0) {
            if (shape_num_tokens == kUafV1NumTokens) {
                num_tokens_ = kUafV1NumTokens;
                supports_afterstate_ = false;
                aux_mode_ = UafAuxMode::Absolute;
            } else {
                backend_name_ = "none (ort_metadata_missing)";
                status_message_ =
                    "ONNX 13-token/dynamic model missing required metadata "
                    "(uma_schema_version, uma_num_tokens, uma_has_afterstate, uma_aux_mode)";
                impl_->session.reset();
                return;
            }
        } else if (present_count < 4) {
            backend_name_ = "none (ort_metadata_invalid)";
            status_message_ = "ONNX model has incomplete uma_* metadata (all 4 keys required)";
            impl_->session.reset();
            return;
        } else {
            int parsed_tokens = 0;
            if (meta_tokens == "12") parsed_tokens = kUafV1NumTokens;
            else if (meta_tokens == "13") parsed_tokens = kUafNumTokens;
            else {
                backend_name_ = "none (ort_metadata_invalid)";
                status_message_ = "Invalid uma_num_tokens metadata: " + meta_tokens;
                impl_->session.reset();
                return;
            }
            if (shape_num_tokens > 0 && parsed_tokens != shape_num_tokens) {
                backend_name_ = "none (ort_metadata_conflict)";
                status_message_ =
                    "ONNX uma_num_tokens (" + meta_tokens + ") conflicts with input shape (" +
                    std::to_string(shape_num_tokens) + ")";
                impl_->session.reset();
                return;
            }

            const std::string schema_l = to_lower_str(meta_schema);
            const bool schema_v1 = (schema_l == "1" || schema_l == "1.0" || schema_l == "v1");
            const bool schema_v2 = (schema_l == "2" || schema_l == "2.0" || schema_l == "2.1" ||
                                    schema_l == "2.2" || schema_l == "v2");
            if (!schema_v1 && !schema_v2) {
                backend_name_ = "none (ort_metadata_invalid)";
                status_message_ = "Unsupported uma_schema_version metadata: " + meta_schema;
                impl_->session.reset();
                return;
            }
            if (schema_v1 && parsed_tokens == kUafNumTokens) {
                backend_name_ = "none (ort_metadata_conflict)";
                status_message_ =
                    "ONNX uma_schema_version (" + meta_schema + ") conflicts with 13-token input";
                impl_->session.reset();
                return;
            }

            const std::string after_l = to_lower_str(meta_after);
            bool parsed_after = false;
            if (after_l == "0" || after_l == "false") parsed_after = false;
            else if (after_l == "1" || after_l == "true") parsed_after = true;
            else {
                backend_name_ = "none (ort_metadata_invalid)";
                status_message_ = "Invalid uma_has_afterstate metadata: " + meta_after;
                impl_->session.reset();
                return;
            }
            if (parsed_after && parsed_tokens != kUafNumTokens) {
                backend_name_ = "none (ort_metadata_conflict)";
                status_message_ = "12-token ONNX model cannot declare uma_has_afterstate=true";
                impl_->session.reset();
                return;
            }

            const std::string aux_l = to_lower_str(meta_aux);
            UafAuxMode parsed_aux = UafAuxMode::Absolute;
            if (aux_l == "absolute") parsed_aux = UafAuxMode::Absolute;
            else if (aux_l == "residual") parsed_aux = UafAuxMode::Residual;
            else {
                backend_name_ = "none (ort_metadata_invalid)";
                status_message_ = "Invalid uma_aux_mode metadata: " + meta_aux;
                impl_->session.reset();
                return;
            }

            num_tokens_ = parsed_tokens;
            supports_afterstate_ = parsed_after;
            aux_mode_ = parsed_aux;
        }
        eval_stride_ = num_tokens_ * kUafTokenDim;

        // Resolve and validate required outputs by exact name & shape
        int idx_policy = -1;
        int idx_value = -1;
        int idx_after_value = -1;
        int idx_aux = -1;
        for (std::size_t i = 0; i < n_out; ++i) {
            auto name_alloc = impl_->session->GetOutputNameAllocated(i, alloc);
            const std::string name = name_alloc.get();
            auto out_info = impl_->session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
            if (out_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) continue;
            const auto out_shape = out_info.GetShape();
            if (out_shape.size() != 2) continue;

            if (name == "policy_logits" && (out_shape[1] == -1 || out_shape[1] == kUafPolicySize)) {
                idx_policy = static_cast<int>(i);
            } else if (name == "value_mu_logstd" && (out_shape[1] == -1 || out_shape[1] == 2)) {
                idx_value = static_cast<int>(i);
            } else if (name == "afterstate_value_mu_logstd" && (out_shape[1] == -1 || out_shape[1] == 2)) {
                idx_after_value = static_cast<int>(i);
            } else if (name == "aux_final_panel" && (out_shape[1] == -1 || out_shape[1] == 6)) {
                idx_aux = static_cast<int>(i);
            }
        }
        if (idx_policy < 0 || idx_value < 0 || idx_aux < 0) {
            backend_name_ = "none (ort_io_mismatch)";
            status_message_ = "ONNX model missing required float32 outputs (policy_logits, value_mu_logstd, aux_final_panel)";
            impl_->session.reset();
            return;
        }
        if (supports_afterstate_ && idx_after_value < 0) {
            backend_name_ = "none (ort_io_mismatch)";
            status_message_ = "ONNX model declares uma_has_afterstate=true but lacks afterstate_value_mu_logstd output";
            impl_->session.reset();
            return;
        }
        if (!supports_afterstate_ && idx_after_value >= 0) {
            backend_name_ = "none (ort_metadata_conflict)";
            status_message_ = "ONNX model declares uma_has_afterstate=false but exports afterstate_value_mu_logstd output";
            impl_->session.reset();
            return;
        }
        if (supports_afterstate_) {
            impl_->output_names = {"policy_logits", "value_mu_logstd", "afterstate_value_mu_logstd", "aux_final_panel"};
            impl_->output_count = 4;
        } else {
            impl_->output_names = {"policy_logits", "value_mu_logstd", "aux_final_panel", ""};
            impl_->output_count = 3;
        }

        backend_name_ = used_cuda ? "onnxruntime (CUDA)"
                                  : (used_dml ? "onnxruntime (DirectML)" : "onnxruntime (CPU EP)");
        status_message_ = "Loaded ONNX model successfully";
        ready_ = true;

        // Warm up ORT/DirectML session once at load time so the first live turn avoids cold shader compilation.
        std::vector<float> warmup_in(static_cast<std::size_t>(8) * static_cast<std::size_t>(eval_stride_), 0.0f);
        std::array<UafEvalOutput, 8> warmup_out{};
        (void)evaluate_batch(warmup_in.data(), 1, warmup_out.data());
        (void)evaluate_batch(warmup_in.data(), 8, warmup_out.data());
    } catch (const std::exception& e) {
        backend_name_ = "none (ort_init_error)";
        status_message_ = e.what();
        impl_->session.reset();
        ready_ = false;
    }
#else
    (void)backend_pref;
    (void)intra_op_threads;
    backend_name_ = "none (pure_mcts)";
    status_message_ = "Built without UMA_ENABLE_ONNXRUNTIME; pure MCTS fallback active";
    ready_ = false;
#endif
}

OnnxUafEvaluator::~OnnxUafEvaluator() = default;

bool OnnxUafEvaluator::evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const {
#ifdef UMA_ENABLE_ONNXRUNTIME
    if (!ready_ || !impl_ || !impl_->session || !tokens_batch || !out_batch || batch_size <= 0) {
        return false;
    }
    try {
        const std::array<int64_t, 3> shape3d = {batch_size, num_tokens_, kUafTokenDim};
        const std::array<int64_t, 2> shape2d = {batch_size, eval_stride_};
        const int64_t* shape_ptr = impl_->input_is_3d ? shape3d.data() : shape2d.data();
        const std::size_t shape_len = impl_->input_is_3d ? shape3d.size() : shape2d.size();
        const std::size_t elem_count = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(eval_stride_);

        // Fast path for CUDA EP: Pinned host memory + Ort::IoBinding (DMA H2D/D2H, zero output allocs).
        if (impl_->use_cuda) {
            std::lock_guard<std::mutex> lk(impl_->run_mutex);
            if (impl_->ensure_cuda_pinned_buffers(batch_size, eval_stride_)) {
                float* pinned_in = static_cast<float*>(impl_->pinned_in_buf);
                std::copy_n(tokens_batch, elem_count, pinned_in);

                Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
                    *impl_->pinned_mem_info,
                    pinned_in,
                    elem_count,
                    shape_ptr,
                    shape_len);

                impl_->io_binding->ClearBoundInputs();
                impl_->io_binding->ClearBoundOutputs();
                impl_->io_binding->BindInput(impl_->input_name.c_str(), in_tensor);

                const std::array<int64_t, 4> dims4 = {kUafPolicySize, 2, 2, 6};
                const std::array<int64_t, 4> dims3 = {kUafPolicySize, 2, 6, 0};
                const auto& dims = (impl_->output_count == 4) ? dims4 : dims3;

                std::array<Ort::Value, 4> out_tensors{
                    Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr}};
                for (std::size_t i = 0; i < impl_->output_count; ++i) {
                    const std::array<int64_t, 2> oshape = {batch_size, dims[i]};
                    const std::size_t oelems = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(dims[i]);
                    out_tensors[i] = Ort::Value::CreateTensor<float>(
                        *impl_->pinned_mem_info,
                        static_cast<float*>(impl_->pinned_out_bufs[i]),
                        oelems,
                        oshape.data(),
                        oshape.size());
                    impl_->io_binding->BindOutput(impl_->output_names[i].c_str(), out_tensors[i]);
                }

                impl_->session->Run(Ort::RunOptions{nullptr}, *impl_->io_binding);
                impl_->io_binding->SynchronizeOutputs();

                if (impl_->output_count == 4) {
                    decode_uaf_eval_outputs(
                        static_cast<const float*>(impl_->pinned_out_bufs[0]),
                        static_cast<const float*>(impl_->pinned_out_bufs[1]),
                        static_cast<const float*>(impl_->pinned_out_bufs[2]),
                        static_cast<const float*>(impl_->pinned_out_bufs[3]),
                        batch_size, out_batch, aux_mode_, tokens_batch, eval_stride_, true);
                } else {
                    decode_uaf_eval_outputs(
                        static_cast<const float*>(impl_->pinned_out_bufs[0]),
                        static_cast<const float*>(impl_->pinned_out_bufs[1]),
                        nullptr,
                        static_cast<const float*>(impl_->pinned_out_bufs[2]),
                        batch_size, out_batch, aux_mode_, tokens_batch, eval_stride_, false);
                }
                return true;
            }
        }

        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem,
            const_cast<float*>(tokens_batch),
            elem_count,
            shape_ptr,
            shape_len);

        const char* in_names[1] = {impl_->input_name.c_str()};
        const char* out_names[4] = {
            impl_->output_names[0].c_str(),
            impl_->output_names[1].c_str(),
            impl_->output_names[2].c_str(),
            impl_->output_names[3].c_str()
        };

        std::vector<Ort::Value> outputs;
        {
            std::unique_lock<std::mutex> lk(impl_->run_mutex, std::defer_lock);
            if (impl_->use_dml || impl_->use_cuda) {
                lk.lock();
            }
            outputs = impl_->session->Run(
                Ort::RunOptions{nullptr},
                in_names,
                &in_tensor,
                1,
                out_names,
                impl_->output_count);
        }

        if (outputs.size() != impl_->output_count) return false;
        if (impl_->output_count == 4) {
            const std::array<int64_t, 4> expected_dims = {kUafPolicySize, 2, 2, 6};
            for (std::size_t i = 0; i < 4; ++i) {
                if (!outputs[i].IsTensor()) return false;
                const auto info = outputs[i].GetTensorTypeAndShapeInfo();
                if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return false;
                const auto shape = info.GetShape();
                if (shape.size() != 2 || shape[0] != batch_size || shape[1] != expected_dims[i]) return false;
            }
            const float* p_logits = outputs[0].GetTensorData<float>();
            const float* p_val = outputs[1].GetTensorData<float>();
            const float* p_after_val = outputs[2].GetTensorData<float>();
            const float* p_aux = outputs[3].GetTensorData<float>();
            decode_uaf_eval_outputs(
                p_logits, p_val, p_after_val, p_aux, batch_size, out_batch,
                aux_mode_, tokens_batch, eval_stride_, true);
        } else {
            const std::array<int64_t, 3> expected_dims = {kUafPolicySize, 2, 6};
            for (std::size_t i = 0; i < 3; ++i) {
                if (!outputs[i].IsTensor()) return false;
                const auto info = outputs[i].GetTensorTypeAndShapeInfo();
                if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return false;
                const auto shape = info.GetShape();
                if (shape.size() != 2 || shape[0] != batch_size || shape[1] != expected_dims[i]) return false;
            }
            const float* p_logits = outputs[0].GetTensorData<float>();
            const float* p_val = outputs[1].GetTensorData<float>();
            const float* p_aux = outputs[2].GetTensorData<float>();
            decode_uaf_eval_outputs(
                p_logits, p_val, nullptr, p_aux, batch_size, out_batch,
                aux_mode_, tokens_batch, eval_stride_, false);
        }
        return true;
    } catch (...) {
        return false;
    }
#else
    (void)tokens_batch;
    (void)batch_size;
    (void)out_batch;
    return false;
#endif
}

struct AsyncBatchedUafEvaluator::Impl {
    struct ActiveSlice {
        AsyncEvalTicket* ticket = nullptr;
        int offset = 0;
        int count = 0;
    };

    std::vector<std::shared_ptr<const IUafEvaluator>> inners;
    int eval_stride = kUafInputFloats;
    BatchedEvalConfig cfg;
    mutable std::mutex mu;
    mutable std::condition_variable cv_worker;
    mutable std::condition_variable cv_done;
    std::deque<AsyncEvalTicket*> queue;
    bool stop = false;
    int queued_items = 0;
    std::vector<std::thread> workers;
    uint64_t total_items = 0;
    uint64_t total_batches = 0;

    void worker_loop(std::size_t worker_idx) {
        const IUafEvaluator* eval = inners[worker_idx].get();
        std::vector<ActiveSlice> active;
        std::vector<float> packed_tokens;
        std::vector<UafEvalOutput> packed_out;

        while (true) {
            active.clear();
            int batch_items = 0;

            {
                std::unique_lock<std::mutex> lk(mu);
                cv_worker.wait(lk, [&] { return stop || !queue.empty(); });
                if (stop && queue.empty()) {
                    return;
                }

                if (cfg.max_wait_us > 0 && queued_items < cfg.max_batch_size && !stop) {
                    const auto deadline =
                        std::chrono::steady_clock::now() + std::chrono::microseconds(cfg.max_wait_us);
                    cv_worker.wait_until(lk, deadline, [&] {
                        return stop || queued_items >= cfg.max_batch_size;
                    });
                }

                while (!queue.empty() && batch_items < cfg.max_batch_size) {
                    AsyncEvalTicket* front = queue.front();
                    const int remaining = front->count - front->dispatched;
                    if (remaining <= 0) {
                        queue.pop_front();
                        continue;
                    }
                    const int space = cfg.max_batch_size - batch_items;
                    const int take = std::min(remaining, space);
                    active.push_back(ActiveSlice{front, front->dispatched, take});
                    front->dispatched += take;
                    batch_items += take;
                    if (front->dispatched >= front->count) {
                        queue.pop_front();
                    }
                }
                if (batch_items > 0) {
                    queued_items -= batch_items;
                }
                // Wake another idle worker immediately if substantial work remains in queue.
                if (!queue.empty() && inners.size() > 1) {
                    cv_worker.notify_one();
                }
            }

            if (active.empty() || batch_items <= 0) {
                continue;
            }

            bool ok = false;
            try {
                const std::size_t stride = static_cast<std::size_t>(eval_stride);
                packed_tokens.resize(static_cast<std::size_t>(batch_items) * stride);
                packed_out.resize(static_cast<std::size_t>(batch_items));

                int offset = 0;
                for (const ActiveSlice& sl : active) {
                    const std::size_t elems = static_cast<std::size_t>(sl.count) * stride;
                    std::copy_n(
                        sl.ticket->tokens + static_cast<std::size_t>(sl.offset) * stride,
                        elems,
                        packed_tokens.data() + static_cast<std::size_t>(offset) * stride);
                    offset += sl.count;
                }

                ok = eval->evaluate_batch(packed_tokens.data(), batch_items, packed_out.data());
            } catch (...) {
                ok = false;
            }

            bool any_completed = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                int out_off = 0;
                for (const ActiveSlice& sl : active) {
                    if (ok) {
                        std::copy_n(
                            packed_out.data() + out_off,
                            static_cast<std::size_t>(sl.count),
                            sl.ticket->out + sl.offset);
                    } else {
                        sl.ticket->ok = false;
                    }
                    out_off += sl.count;
                    sl.ticket->completed += sl.count;
                    if (sl.ticket->completed >= sl.ticket->count) {
                        sl.ticket->done = true;
                        any_completed = true;
                    }
                }
                total_items += static_cast<uint64_t>(batch_items);
                total_batches += 1ULL;
            }
            if (any_completed) {
                cv_done.notify_all();
            }
        }
    }
};

AsyncBatchedUafEvaluator::AsyncBatchedUafEvaluator(
    std::shared_ptr<const IUafEvaluator> inner,
    BatchedEvalConfig config)
    : AsyncBatchedUafEvaluator(
          inner ? std::vector<std::shared_ptr<const IUafEvaluator>>{std::move(inner)}
                : std::vector<std::shared_ptr<const IUafEvaluator>>{},
          config) {}

AsyncBatchedUafEvaluator::AsyncBatchedUafEvaluator(
    std::vector<std::shared_ptr<const IUafEvaluator>> inners,
    BatchedEvalConfig config)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg.max_batch_size = std::max(1, config.max_batch_size);
    impl_->cfg.max_wait_us = std::max(0, config.max_wait_us);

    for (auto& ev : inners) {
        if (ev && ev->is_ready()) {
            impl_->inners.push_back(std::move(ev));
        }
    }

    if (!impl_->inners.empty()) {
        impl_->eval_stride = std::max(kUafTokenDim, impl_->inners.front()->eval_stride());
        ready_ = true;
        backend_name_ = std::string(impl_->inners.front()->backend_name()) +
                        (impl_->inners.size() > 1
                             ? (" [batched x" + std::to_string(impl_->inners.size()) + "]")
                             : " [batched]");
        impl_->workers.reserve(impl_->inners.size());
        for (std::size_t i = 0; i < impl_->inners.size(); ++i) {
            impl_->workers.emplace_back(&Impl::worker_loop, impl_.get(), i);
        }
    } else {
        impl_->eval_stride = kUafInputFloats;
        ready_ = false;
        backend_name_ = (!inners.empty() && inners.front())
            ? std::string(inners.front()->backend_name())
            : "none (pure_mcts)";
    }
}

AsyncBatchedUafEvaluator::~AsyncBatchedUafEvaluator() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop = true;
    }
    impl_->cv_worker.notify_all();
    for (auto& w : impl_->workers) {
        if (w.joinable()) {
            w.join();
        }
    }
}

bool AsyncBatchedUafEvaluator::submit_batch(AsyncEvalTicket& ticket) const {
    if (!ready_ || !impl_ || !ticket.tokens || !ticket.out || ticket.count <= 0) {
        ticket.ok = false;
        ticket.done = true;
        return false;
    }
    ticket.dispatched = 0;
    ticket.completed = 0;
    ticket.ok = true;
    ticket.done = false;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->stop) {
            ticket.ok = false;
            ticket.done = true;
            return false;
        }
        const bool was_empty = impl_->queue.empty();
        impl_->queue.push_back(&ticket);
        impl_->queued_items += ticket.count;
        if (was_empty || impl_->queued_items >= impl_->cfg.max_batch_size) {
            impl_->cv_worker.notify_one();
        }
    }
    return true;
}

bool AsyncBatchedUafEvaluator::wait_batch(AsyncEvalTicket& ticket) const {
    if (!impl_) return false;
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv_done.wait(lk, [&] { return ticket.done || impl_->stop; });
    return ticket.done && ticket.ok;
}

bool AsyncBatchedUafEvaluator::evaluate_batch(
    const float* tokens_batch,
    int batch_size,
    UafEvalOutput* out_batch) const {
    AsyncEvalTicket ticket;
    ticket.tokens = tokens_batch;
    ticket.count = batch_size;
    ticket.out = out_batch;
    if (!submit_batch(ticket)) {
        return false;
    }
    return wait_batch(ticket);
}

int AsyncBatchedUafEvaluator::num_tokens() const noexcept {
    return (impl_ && !impl_->inners.empty()) ? impl_->inners.front()->num_tokens() : kUafNumTokens;
}

bool AsyncBatchedUafEvaluator::supports_afterstate() const noexcept {
    return (impl_ && !impl_->inners.empty()) ? impl_->inners.front()->supports_afterstate() : false;
}

UafAuxMode AsyncBatchedUafEvaluator::aux_mode() const noexcept {
    return (impl_ && !impl_->inners.empty()) ? impl_->inners.front()->aux_mode() : UafAuxMode::Absolute;
}

BatchedEvalStats AsyncBatchedUafEvaluator::stats() const {
    BatchedEvalStats st;
    if (!impl_) return st;
    std::lock_guard<std::mutex> lk(impl_->mu);
    st.total_items = impl_->total_items;
    st.total_batches = impl_->total_batches;
    st.avg_batch_size = (st.total_batches > 0)
        ? (static_cast<double>(st.total_items) / static_cast<double>(st.total_batches))
        : 0.0;
    return st;
}

}  // namespace uma
