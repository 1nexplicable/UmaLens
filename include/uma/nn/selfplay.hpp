#pragma once

#include "uma/core/database.hpp"
#include "uma/nn/evaluator.hpp"
#include "uma/nn/uaf_features.hpp"

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace uma {

#pragma pack(push, 1)
inline constexpr uint8_t kSelfplayFlagHasRootQ = 1u << 0;

struct SelfplayShardHeader {
    char magic[8] = {'U', 'A', 'F', 'S', 'P', '0', '1', '\0'};
    uint32_t version = 2;
    uint32_t num_tokens = static_cast<uint32_t>(kUafNumTokens);
    uint32_t token_dim = static_cast<uint32_t>(kUafTokenDim);
    uint32_t policy_size = static_cast<uint32_t>(kUafPolicySize);
    uint32_t num_records = 0;
    uint32_t record_bytes = 0;
};

struct SelfplayRecord {
    float tokens[kUafInputFloats]{};
    uint8_t legal_mask[kUafPolicySize]{};
    uint8_t goal_mode = 0;
    uint8_t flags = 0;
    float policy_target[kUafPolicySize]{};
    float value_target = 0.0f;
    float final_raw_score = 0.0f;
    float final_stats[5]{};
    float final_pt = 0.0f;
    float root_q_target = 0.0f;
};
#pragma pack(pop)

static_assert(sizeof(SelfplayShardHeader) == 32);
static_assert(sizeof(SelfplayRecord) == 2612);
static_assert(std::is_trivially_copyable_v<SelfplayShardHeader>);
static_assert(std::is_trivially_copyable_v<SelfplayRecord>);

struct SelfplayConfig {
    int games = 100;
    int sims_per_turn = 128;
    int threads = 4;
    int max_depth = 6;
    int records_per_shard = 8192;
    int concurrent_games_per_thread = 1;
    int leaf_batch_size = 8;
    uint64_t seed = 20260401ULL;
    std::string out_dir = ".gemini/selfplay_data";
};

struct SelfplayStats {
    int games_completed = 0;
    std::size_t total_records = 0;
    int shards_written = 0;
    double elapsed_ms = 0.0;
    double avg_rating_score = 0.0;
    double avg_custom_score = 0.0;
    std::vector<std::string> shard_paths;
};

bool write_selfplay_shard(
    const std::string& file_path,
    const std::vector<SelfplayRecord>& records,
    std::string* error_msg = nullptr);

bool generate_uaf_selfplay_shards(
    const GameDatabase& db,
    const SelfplayConfig& cfg,
    const IUafEvaluator* eval = nullptr,
    SelfplayStats* out_stats = nullptr,
    std::string* error_msg = nullptr);

bool generate_larc_selfplay_shards(
    const GameDatabase& db,
    const SelfplayConfig& cfg,
    const IUafEvaluator* eval = nullptr,
    SelfplayStats* out_stats = nullptr,
    std::string* error_msg = nullptr);

}  // namespace uma
