#pragma once

#include "uma/nn/uaf_features.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace uma {

struct HardwareProbeInfo {
    unsigned int logical_cores = 1;
    bool has_dml_gpu = false;
    std::string gpu_name;
    uint64_t dedicated_vram_mb = 0;
};

HardwareProbeInfo probe_hardware_info();

struct UafEvalOutput {
    std::array<float, kUafPolicySize> policy_logits{};
    float value_mu = 0.0f;     // Normalized score mean (denormalize via uaf_denormalize_score)
    float value_sigma = 0.0f;  // Normalized score std (denormalize via * uaf_score_scale)
    std::array<float, 5> aux_final_stats{};  // Raw predicted final stats
    float aux_final_pt = 0.0f;               // Raw predicted final skill Pt
};

class IUafEvaluator {
public:
    virtual ~IUafEvaluator() = default;
    virtual bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const = 0;
    virtual std::string_view backend_name() const noexcept = 0;
    virtual bool is_ready() const noexcept = 0;
};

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
    const std::string& status_message() const noexcept { return status_message_; }
    const std::string& model_path() const noexcept { return model_path_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string model_path_;
    std::string backend_name_ = "none (pure_mcts)";
    std::string status_message_;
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

// Thread-safe micro-batching wrapper around any IUafEvaluator (merges concurrent MCTS leaf evaluations).
class AsyncBatchedUafEvaluator final : public IUafEvaluator {
public:
    explicit AsyncBatchedUafEvaluator(
        std::shared_ptr<const IUafEvaluator> inner,
        BatchedEvalConfig config = {});
    ~AsyncBatchedUafEvaluator() override;

    AsyncBatchedUafEvaluator(const AsyncBatchedUafEvaluator&) = delete;
    AsyncBatchedUafEvaluator& operator=(const AsyncBatchedUafEvaluator&) = delete;

    bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const override;
    std::string_view backend_name() const noexcept override { return backend_name_; }
    bool is_ready() const noexcept override { return ready_; }
    BatchedEvalStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string backend_name_ = "none (pure_mcts)";
    bool ready_ = false;
};

}  // namespace uma
