#include "uma/nn/evaluator.hpp"

#include <algorithm>
#include <atomic>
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
    const float* p_aux,
    int batch_size,
    UafEvalOutput* out_batch) {
    if (!p_logits || !p_val || !p_aux || !out_batch || batch_size <= 0) {
        return;
    }
    for (int b = 0; b < batch_size; ++b) {
        UafEvalOutput& dst = out_batch[b];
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

        const float* ap = p_aux + static_cast<std::size_t>(b) * 6;
        bool bad_aux = false;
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
        if (bad_aux) {
            static std::atomic<uint64_t> aux_nf_counter{0};
            log_onnx_diag(aux_nf_counter, "non-finite aux_final_panel detected");
        }
    }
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

struct OnnxUafEvaluator::Impl {
#ifdef UMA_ENABLE_ONNXRUNTIME
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "uma_uaf_eval"};
    std::unique_ptr<Ort::Session> session;
    std::string input_name;
    std::array<std::string, 3> output_names;
    bool input_is_3d = true;
    bool use_dml = false;
    bool use_cuda = false;
    mutable std::mutex run_mutex;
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
                const char* values[] = {"0", "HEURISTIC", "1"};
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
        impl_->session = std::make_unique<Ort::Session>(impl_->env, wpath.c_str(), opts);
#else
        impl_->session = std::make_unique<Ort::Session>(impl_->env, model_path_.c_str(), opts);
#endif

        Ort::AllocatorWithDefaultOptions alloc;
        const std::size_t n_in = impl_->session->GetInputCount();
        const std::size_t n_out = impl_->session->GetOutputCount();
        if (n_in < 1 || n_out < 3) {
            status_message_ = "Unexpected ONNX model IO count";
            impl_->session.reset();
            return;
        }

        // Validate input 0 type and shape ([?, 12, 48] or [?, 576])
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
        if (in_shape.size() == 3 &&
            (in_shape[1] == -1 || in_shape[1] == kUafNumTokens) &&
            (in_shape[2] == -1 || in_shape[2] == kUafTokenDim)) {
            impl_->input_is_3d = true;
        } else if (in_shape.size() == 2 &&
                   (in_shape[1] == -1 || in_shape[1] == kUafInputFloats)) {
            impl_->input_is_3d = false;
        } else {
            backend_name_ = "none (ort_io_mismatch)";
            status_message_ = "Unexpected ONNX input shape";
            impl_->session.reset();
            return;
        }

        // Resolve and validate required outputs by exact name & shape
        int idx_policy = -1;
        int idx_value = -1;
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
        impl_->output_names = {"policy_logits", "value_mu_logstd", "aux_final_panel"};

        backend_name_ = used_cuda ? "onnxruntime (CUDA)"
                                  : (used_dml ? "onnxruntime (DirectML)" : "onnxruntime (CPU EP)");
        status_message_ = "Loaded ONNX model successfully";
        ready_ = true;

        // Warm up ORT/DirectML session once at load time so the first live turn avoids cold shader compilation.
        std::vector<float> warmup_in(static_cast<std::size_t>(8) * static_cast<std::size_t>(kUafInputFloats), 0.0f);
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
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const std::array<int64_t, 3> shape3d = {batch_size, kUafNumTokens, kUafTokenDim};
        const std::array<int64_t, 2> shape2d = {batch_size, kUafInputFloats};
        const int64_t* shape_ptr = impl_->input_is_3d ? shape3d.data() : shape2d.data();
        const std::size_t shape_len = impl_->input_is_3d ? shape3d.size() : shape2d.size();

        const std::size_t elem_count = static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(kUafInputFloats);
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem,
            const_cast<float*>(tokens_batch),
            elem_count,
            shape_ptr,
            shape_len);

        const char* in_names[1] = {impl_->input_name.c_str()};
        const char* out_names[3] = {
            impl_->output_names[0].c_str(),
            impl_->output_names[1].c_str(),
            impl_->output_names[2].c_str()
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
                3);
        }

        if (outputs.size() != 3) return false;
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

        decode_uaf_eval_outputs(p_logits, p_val, p_aux, batch_size, out_batch);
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
    struct BatchItem {
        const float* tokens = nullptr;
        int count = 0;
        UafEvalOutput* out = nullptr;
        bool done = false;
        bool ok = false;
    };

    std::shared_ptr<const IUafEvaluator> inner;
    BatchedEvalConfig cfg;
    mutable std::mutex mu;
    mutable std::condition_variable cv_worker;
    mutable std::condition_variable cv_done;
    std::deque<BatchItem*> queue;
    bool stop = false;
    std::atomic<bool> stop_flag{false};
    std::atomic<int> queued_items{0};
    std::thread worker;
    uint64_t total_items = 0;
    uint64_t total_batches = 0;

    void worker_loop() {
        std::vector<BatchItem*> active;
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

                if (cfg.max_wait_us > 0 && queued_items.load(std::memory_order_acquire) < cfg.max_batch_size) {
                    const auto deadline =
                        std::chrono::steady_clock::now() + std::chrono::microseconds(cfg.max_wait_us);
                    lk.unlock();
                    while (!stop_flag.load(std::memory_order_acquire) &&
                           queued_items.load(std::memory_order_acquire) < cfg.max_batch_size &&
                           std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::yield();
                    }
                    lk.lock();
                }

                while (!queue.empty()) {
                    BatchItem* front = queue.front();
                    if (!active.empty() && batch_items + front->count > cfg.max_batch_size) {
                        break;
                    }
                    queue.pop_front();
                    active.push_back(front);
                    batch_items += front->count;
                    if (batch_items >= cfg.max_batch_size) {
                        break;
                    }
                }
                if (batch_items > 0) {
                    queued_items.fetch_sub(batch_items, std::memory_order_release);
                }
            }

            if (active.empty() || batch_items <= 0) {
                continue;
            }

            bool ok = false;
            try {
                packed_tokens.resize(static_cast<std::size_t>(batch_items) * static_cast<std::size_t>(kUafInputFloats));
                packed_out.resize(static_cast<std::size_t>(batch_items));

                int offset = 0;
                for (const BatchItem* item : active) {
                    const std::size_t elems =
                        static_cast<std::size_t>(item->count) * static_cast<std::size_t>(kUafInputFloats);
                    std::copy_n(
                        item->tokens,
                        elems,
                        packed_tokens.data() + static_cast<std::size_t>(offset) * static_cast<std::size_t>(kUafInputFloats));
                    offset += item->count;
                }

                ok = inner->evaluate_batch(packed_tokens.data(), batch_items, packed_out.data());
            } catch (...) {
                ok = false;
            }

            {
                std::lock_guard<std::mutex> lk(mu);
                int out_off = 0;
                for (BatchItem* item : active) {
                    if (ok) {
                        std::copy_n(packed_out.data() + out_off, static_cast<std::size_t>(item->count), item->out);
                    }
                    out_off += item->count;
                    item->ok = ok;
                    item->done = true;
                }
                total_items += static_cast<uint64_t>(batch_items);
                total_batches += 1ULL;
            }
            cv_done.notify_all();
        }
    }
};

AsyncBatchedUafEvaluator::AsyncBatchedUafEvaluator(
    std::shared_ptr<const IUafEvaluator> inner,
    BatchedEvalConfig config)
    : impl_(std::make_unique<Impl>()) {
    impl_->inner = std::move(inner);
    impl_->cfg.max_batch_size = std::max(1, config.max_batch_size);
    impl_->cfg.max_wait_us = std::max(0, config.max_wait_us);

    if (impl_->inner && impl_->inner->is_ready()) {
        ready_ = true;
        backend_name_ = std::string(impl_->inner->backend_name()) + " [batched]";
        impl_->worker = std::thread(&Impl::worker_loop, impl_.get());
    } else {
        ready_ = false;
        backend_name_ = impl_->inner ? std::string(impl_->inner->backend_name()) : "none (pure_mcts)";
    }
}

AsyncBatchedUafEvaluator::~AsyncBatchedUafEvaluator() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop = true;
        impl_->stop_flag.store(true, std::memory_order_release);
    }
    impl_->cv_worker.notify_all();
    if (impl_->worker.joinable()) {
        impl_->worker.join();
    }
}

bool AsyncBatchedUafEvaluator::evaluate_batch(
    const float* tokens_batch,
    int batch_size,
    UafEvalOutput* out_batch) const {
    if (!ready_ || !impl_ || !tokens_batch || !out_batch || batch_size <= 0) {
        return false;
    }

    int offset = 0;
    while (offset < batch_size) {
        const int chunk = std::min(impl_->cfg.max_batch_size, batch_size - offset);
        Impl::BatchItem item;
        item.tokens = tokens_batch + static_cast<std::size_t>(offset) * static_cast<std::size_t>(kUafInputFloats);
        item.count = chunk;
        item.out = out_batch + offset;

        {
            std::unique_lock<std::mutex> lk(impl_->mu);
            if (impl_->stop) return false;
            impl_->queue.push_back(&item);
            impl_->queued_items.fetch_add(chunk, std::memory_order_release);
            impl_->cv_worker.notify_one();
            impl_->cv_done.wait(lk, [&] { return item.done; });
            if (!item.ok) return false;
        }
        offset += chunk;
    }
    return true;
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
