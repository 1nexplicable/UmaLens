#pragma once

#include "uma/core/database.hpp"
#include "uma/core/types.hpp"

#include <array>
#include <cstdint>
#include <type_traits>

namespace uma {

struct CardRuntimeParams {
    int card_id = 0;
    int chara_id = 0;
    int card_type = 0;  // 0..4 stat, 5 friend, 6 group
    int lb = 4;         // 0..4
    int card_level = 50;
    int unique_unlock_level = 30;
    int unique_effect_type = 0;
    std::array<int, 6> unique_effect_params = {0, 0, 0, 0, 0, 0};
    uint8_t unique_param_count = 0;
    std::array<int, 6> unique_effect_extra_params = {0, 0, 0, 0, 0, 0};
    uint8_t unique_extra_param_count = 0;
    CardLbValues vals{};
};

struct PersonState {
    PersonKind kind = PERSON_NONE;
    int8_t bond = 0;
    bool is_hint = false;
    int8_t friend_stage = 0;  // 0=unmet, 1=met, 2=outing_unlocked, 3=group_shining
    int8_t chain_step = 0;
    int16_t card_record = 0;
    std::array<uint16_t, 6> dist_cum = {100, 200, 300, 400, 500, 600};
    CardRuntimeParams card{};
};

enum ObsMaskBit : uint8_t {
    OBS_NONE          = 0,
    OBS_DIRECTOR_BOND = 1u << 0,
    OBS_REPORTER_BOND = 1u << 1,
    OBS_UNIQUE_SKILL  = 1u << 2,
    OBS_SKILL_SCORE   = 1u << 3,
    OBS_ALL           = 0x0Fu
};

struct BaseState {
    int uma_id = 0;
    int8_t uma_stars = 3;
    bool is_dirt_uma = false;
    uint8_t distance_apt_mask = 0x0Fu;  // bit 0..3: short, mile, medium, long (B+ aptitude)
    uint8_t obs_mask = OBS_ALL;         // ObsMaskBit flags (selfplay defaults to all observed)

    int8_t turn = 0;
    int8_t total_turns = 78;

    // Internal doubled convention above 1200 (matching stat_rating_table & UmaAi).
    std::array<int16_t, 5> stats = {100, 100, 100, 100, 100};
    std::array<int16_t, 5> stat_caps = {1600, 1600, 1600, 1600, 1600};
    std::array<int8_t, 5> growth_rates = {0, 0, 0, 0, 0};

    int16_t skill_pt = 120;
    int16_t skill_score = 170;
    int8_t unique_skill_level = 1;

    int8_t energy = 100;
    int8_t max_energy = 100;
    int8_t mood = 3;  // 1..5
    int32_t fans = 1;
    uint16_t statuses = STATUS_NONE;

    std::array<int8_t, 5> facility_levels = {0, 0, 0, 0, 0};       // 0..4 => Lv1..Lv5
    std::array<int8_t, 5> facility_train_counts = {0, 0, 0, 0, 0};

    // 0..5 = support cards, 6 = director, 7 = reporter, 8 = optional non-card friend
    std::array<PersonState, 9> persons{};
    // [train 0..4][slot 0..4] -> person index (0..8) or -1
    std::array<std::array<int8_t, 5>, 5> distribution{};

    // Cached training projections for current turn
    std::array<std::array<int16_t, 6>, 5> train_value{};
    std::array<int8_t, 5> train_energy{};
    std::array<int8_t, 5> train_fail_rate{};
    std::array<int8_t, 5> train_shining_num{};

    std::array<uint64_t, 2> mandatory_race_mask = {0, 0};
    bool is_mandatory_race_turn = false;

    std::array<int8_t, 5> inheritance_blue = {0, 0, 0, 0, 0};
    std::array<int16_t, 6> inheritance_extra = {0, 0, 0, 0, 0, 0};

    double race_bonus_sum = 0.0;
    double fan_bonus_sum = 0.0;

    int8_t friend_card_idx = -1;
    int8_t friend_outing_used = 0;
    double friend_recovery_mult = 1.0;
    double friend_effect_mult = 1.0;

    int16_t event_strength = 20;
    int8_t consecutive_races = 0;

    constexpr bool is_mandatory_race_at(int t) const noexcept {
        if (t < 0 || t >= 128) return false;
        const int word = t >> 6;
        const int bit = t & 63;
        return ((mandatory_race_mask[word] >> bit) & 1ULL) != 0;
    }

    constexpr void set_mandatory_race_at(int t) noexcept {
        if (t < 0 || t >= 128) return;
        const int word = t >> 6;
        const int bit = t & 63;
        mandatory_race_mask[word] |= (1ULL << bit);
    }
};

static_assert(std::is_trivially_copyable_v<CardRuntimeParams>);
static_assert(std::is_trivially_copyable_v<PersonState>);
static_assert(std::is_trivially_copyable_v<BaseState>);

}  // namespace uma
