#pragma once

#include "uma/nn/uaf_features.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace uma {

enum class UafAuxMode : uint8_t {
    Absolute = 0,
    Residual = 1
};

struct HardwareProbeInfo {
    unsigned int logical_cores = 1;
    bool has_dml_gpu = false;
    std::string gpu_name;
    uint64_t dedicated_vram_mb = 0;
};

HardwareProbeInfo probe_hardware_info();

// Single staging/pack helper: packs encoded 624-float (13x48) rows down to an evaluator's native stride
// (12x48=576 for v1 teacher/control models, 13x48=624 for v2 models).
inline void pack_uaf_tokens_for_eval(
    const float* src_624_batch,
    int batch_size,
    int eval_num_tokens,
    float* dst_batch) noexcept {
    if (!src_624_batch || !dst_batch || batch_size <= 0 || eval_num_tokens <= 0) {
        return;
    }
    const int n_tok = std::clamp(eval_num_tokens, 1, kUafNumTokens);
    const std::size_t dst_stride = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(kUafTokenDim);
    if (n_tok == kUafNumTokens) {
        std::copy_n(
            src_624_batch,
            static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(kUafInputFloats),
            dst_batch);
        return;
    }
    for (int b = 0; b < batch_size; ++b) {
        std::copy_n(
            src_624_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(kUafInputFloats),
            dst_stride,
            dst_batch + static_cast<std::size_t>(b) * dst_stride);
    }
}

struct UafEvalOutput {
    std::array<float, kUafPolicySize> policy_logits{};
    float value_mu = 0.0f;     // Normalized score mean (denormalize via uaf_denormalize_score)
    float value_sigma = 0.0f;  // Normalized score std (denormalize via * uaf_score_scale)
    // Decoded raw predicted final stats/Pt (Absolute or Residual resolved inside evaluator decoder).
    std::array<float, 5> aux_final_stats{};
    float aux_final_pt = 0.0f;
};

class IUafEvaluator {
public:
    virtual ~IUafEvaluator() = default;
    // Expects tokens_batch packed with stride == eval_stride() floats per item.
    virtual bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const = 0;
    virtual std::string_view backend_name() const noexcept = 0;
    virtual bool is_ready() const noexcept = 0;
    virtual int num_tokens() const noexcept { return kUafNumTokens; }
    virtual bool supports_afterstate() const noexcept { return false; }
    virtual UafAuxMode aux_mode() const noexcept { return UafAuxMode::Absolute; }
    int eval_stride() const noexcept { return num_tokens() * kUafTokenDim; }
};

void decode_uaf_eval_outputs(
    const float* p_logits,
    const float* p_val,
    const float* p_aux,
    int batch_size,
    UafEvalOutput* out_batch);

void decode_uaf_eval_outputs(
    const float* p_logits,
    const float* p_val,
    const float* p_aux,
    int batch_size,
    UafEvalOutput* out_batch,
    UafAuxMode aux_mode,
    const float* tokens_batch,
    int eval_stride);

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
    bool supports_afterstate);

enum class OnnxBackendPref : uint8_t {
    Auto = 0,
    DirectML = 1,
    Cpu = 2,
    Cuda = 3
};

// ONNX Runtime C++ UAF Evaluator (DirectML for High, CPU EP for Balanced when built with UMA_ENABLE_ONNXRUNTIME;
// gracefully reports is_ready() == false when built without ORT SDK headers).
class OnnxUafEvaluator final : public IUafEvaluator {
public:
    explicit OnnxUafEvaluator(
        std::string model_path = "",
        OnnxBackendPref backend_pref = OnnxBackendPref::Auto,
        int intra_op_threads = 2);
    ~OnnxUafEvaluator() override;

    OnnxUafEvaluator(const OnnxUafEvaluator&) = delete;
    OnnxUafEvaluator& operator=(const OnnxUafEvaluator&) = delete;

    bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const override;
    std::string_view backend_name() const noexcept override { return backend_name_; }
    bool is_ready() const noexcept override { return ready_; }
    int num_tokens() const noexcept override { return num_tokens_; }
    bool supports_afterstate() const noexcept override { return supports_afterstate_; }
    UafAuxMode aux_mode() const noexcept override { return aux_mode_; }
    const std::string& status_message() const noexcept { return status_message_; }
    const std::string& model_path() const noexcept { return model_path_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string model_path_;
    std::string backend_name_ = "none (pure_mcts)";
    std::string status_message_;
    int num_tokens_ = kUafV1NumTokens;
    int eval_stride_ = kUafV1InputFloats;
    bool supports_afterstate_ = false;
    UafAuxMode aux_mode_ = UafAuxMode::Absolute;
    bool ready_ = false;
};

struct BatchedEvalConfig {
    int max_batch_size = 64;
    int max_wait_us = 300;
};

struct BatchedEvalStats {
    uint64_t total_items = 0;
    uint64_t total_batches = 0;
    double avg_batch_size = 0.0;
};

struct AsyncEvalTicket {
    const float* tokens = nullptr;
    int count = 0;
    UafEvalOutput* out = nullptr;
    int dispatched = 0;
    int completed = 0;
    bool ok = true;
    bool done = false;
};

// Thread-safe micro-batching wrapper around one or more IUafEvaluator instances
// (merges concurrent MCTS leaf evaluations and supports non-blocking Ping-Pong submit/wait).
class AsyncBatchedUafEvaluator final : public IUafEvaluator {
public:
    explicit AsyncBatchedUafEvaluator(
        std::shared_ptr<const IUafEvaluator> inner,
        BatchedEvalConfig config = {});
    explicit AsyncBatchedUafEvaluator(
        std::vector<std::shared_ptr<const IUafEvaluator>> inners,
        BatchedEvalConfig config = {});
    ~AsyncBatchedUafEvaluator() override;

    AsyncBatchedUafEvaluator(const AsyncBatchedUafEvaluator&) = delete;
    AsyncBatchedUafEvaluator& operator=(const AsyncBatchedUafEvaluator&) = delete;

    bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const override;
    bool submit_batch(AsyncEvalTicket& ticket) const;
    bool wait_batch(AsyncEvalTicket& ticket) const;

    std::string_view backend_name() const noexcept override { return backend_name_; }
    bool is_ready() const noexcept override { return ready_; }
    int num_tokens() const noexcept override;
    bool supports_afterstate() const noexcept override;
    UafAuxMode aux_mode() const noexcept override;
    BatchedEvalStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string backend_name_ = "none (pure_mcts)";
    bool ready_ = false;
};

}  // namespace uma
