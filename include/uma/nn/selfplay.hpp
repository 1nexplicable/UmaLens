#pragma once

#include "uma/core/database.hpp"
#include "uma/nn/evaluator.hpp"
#include "uma/nn/uaf_features.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace uma {

#pragma pack(push, 1)
inline constexpr uint8_t kSelfplayFlagHasRootQ = 1u << 0;

struct SelfplayShardHeader {
    char magic[8] = {'U', 'A', 'F', 'S', 'P', '0', '1', '\0'};
    uint32_t version = 3;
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
static_assert(sizeof(SelfplayRecord) == 2804);
static_assert(std::is_trivially_copyable_v<SelfplayShardHeader>);
static_assert(std::is_trivially_copyable_v<SelfplayRecord>);

struct SelfplayBlueSample {
    std::array<int, 5> blue{};
    uint8_t bucket = 0;  // 0=meta_power_18, 1=meta_other, 2=random
    bool is_weak_sum = false;
};

// Validates §8.1 blue-factor legality: each stat in [0, 18] and sum <= 18.
constexpr bool is_valid_inheritance_blue(const std::array<int, 5>& blue) noexcept {
    int sum = 0;
    for (int i = 0; i < 5; ++i) {
        if (blue[i] < 0 || blue[i] > 18) return false;
        sum += blue[i];
    }
    return sum <= 18;
}

// Samples inheritance blue factors using the explicit §8.1 split:
// 55% UAF high-power mainstream templates + 45% full-range legal random (0..18, sum <= 18).
SelfplayBlueSample sample_uaf_blue_factors(Rng& rng) noexcept;

// Commits a turn record, or if a deliberate suboptimal move was injected on this turn,
// discards ALL uncommitted records at and prior to the injection point (including rec)
// so terminal z never contaminates pre-injection states.
inline void commit_or_discard_selfplay_record(
    std::vector<SelfplayRecord>& game_records,
    const SelfplayRecord& rec,
    bool injected,
    std::size_t& dropped_records,
    int& inject_count) {
    game_records.push_back(rec);
    if (injected) {
        dropped_records += game_records.size();
        game_records.clear();
        inject_count++;
    }
}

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
    // §8.1 / §8.2 explicit stratified sampling & adverse controls
    double adverse_game_prob = 0.12;    // Independent stratified adverse-init probability (decoupled from 55/45 blue split)
    double low_star_uma_prob = 0.05;    // Explicit share of 1-2★ umas matching data/umas.json default_rarity <= 2
    double midgame_inject_prob = 0.08;  // Bounded per-game probability of a single legal suboptimal choice in [min, max]
    int midgame_inject_min_turn = 1;    // Early-mid injection window start (inclusive)
    int midgame_inject_max_turn = 20;   // Early-mid injection window end (inclusive)
    int early_explore_turns = 14;       // Standard AlphaZero opening visit-proportional exploration [0, early_explore_turns)
    uint8_t use_afterstate = 0;         // M2 research switch (default off): afterstate leaf evaluation when model supports_afterstate()
};

struct SelfplayStats {
    int games_completed = 0;
    std::size_t total_records = 0;
    int shards_written = 0;
    double elapsed_ms = 0.0;
    double avg_rating_score = 0.0;
    double avg_custom_score = 0.0;
    std::vector<std::string> shard_paths;
    std::vector<std::string> shard_sha256s;

    // §8.1 / §8.2 audit telemetry
    std::size_t adverse_games = 0;             // is_adverse_init || injections > 0
    std::size_t adverse_init_games = 0;
    std::size_t adverse_low_lb_games = 0;      // all 6 cards lb <= 2
    std::size_t adverse_non_ryoka_games = 0;   // Ryoka card absent
    std::size_t adverse_weak_blue_games = 0;   // is_adverse_init && sum(blue) <= 12
    std::size_t adverse_injected_games = 0;
    std::size_t total_injections = 0;
    std::size_t adverse_records = 0;           // records from games counted in adverse_games
    std::size_t dropped_records = 0;           // records discarded at and prior to injection points
    std::array<std::size_t, 7> turn_buckets{}; // [0..11],[12..23],[24..35],[36..47],[48..59],[60..71],[72..78+]

    std::size_t blue_power_18_games = 0;       // exact {0,0,18,0,0}
    std::size_t blue_high_power_meta_games = 0;
    std::size_t blue_random_games = 0;
    std::size_t blue_weak_sum_games = 0;       // sum(blue) <= 12
    double blue_sum_mean = 0.0;
    std::array<double, 5> blue_stat_means{};

    std::array<std::size_t, 5> uma_star_counts{};  // index 0..4 => 1★..5★

    std::size_t nn_batch_failures = 0;
    std::size_t nn_root_fallbacks = 0;
};

// Computes lowercase hex FIPS 180-4 SHA-256 digest of a file.
std::string compute_file_sha256_hex(const std::string& file_path, std::string* error_msg = nullptr);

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

}  // namespace uma
