#pragma once

#include "uma/core/database.hpp"
#include "uma/core/rng.hpp"
#include "uma/core/state.hpp"

#include <array>

namespace uma {

// Stat softcap / internal doubled helpers
constexpr int raw_to_internal_stat(int raw) noexcept {
    return raw <= 1200 ? raw : 1200 + 2 * (raw - 1200);
}

constexpr int internal_to_raw_stat(int internal) noexcept {
    return internal <= 1200 ? internal : 1200 + (internal - 1200) / 2;
}

int calculate_real_status_gain(const BaseState& s, int stat_idx, int gain) noexcept;

void add_stat(BaseState& s, int idx, int delta) noexcept;
void add_all_stats(BaseState& s, int delta) noexcept;
void add_energy(BaseState& s, int delta) noexcept;
void add_mood(BaseState& s, int delta) noexcept;
void add_bond(BaseState& s, int person_idx, int delta, const CoreConstants& c) noexcept;
void add_fans(BaseState& s, int base_fans) noexcept;

bool is_summer_camp(int turn, const CoreConstants& c) noexcept;
bool is_card_shining(const BaseState& s, int person_idx, int train_idx, const CoreConstants& c) noexcept;

void rebuild_distribution_weights(PersonState& p, const CoreConstants& c) noexcept;

bool init_base_state(
    BaseState& s,
    const GameDatabase& db,
    int uma_id,
    int uma_stars,
    const std::array<int, 6>& card_ids,
    const std::array<int, 6>& card_lbs,
    const std::array<int, 5>& inheritance_blue,
    const std::array<int16_t, 6>& inheritance_extra,
    const std::array<int, 5>& initial_stat_caps_internal);

void distribute_cards(BaseState& s, const GameDatabase& db, Rng& rng, bool enable_hints = true) noexcept;

int calculate_failure_rate(
    const BaseState& s,
    int fail_rate_basic_x10,
    double fail_rate_mult,
    const CoreConstants& c) noexcept;

void calculate_standard_training(
    BaseState& s,
    const std::array<std::array<std::array<int, 7>, 5>, 5>& basic_values,
    const std::array<std::array<int, 5>, 5>& fail_rate_basic,
    const std::array<int, 5>& effective_levels,
    bool allow_wit_recovery,
    const GameDatabase& db) noexcept;

void apply_race_reward(BaseState& s, int base_all_stats, int base_skill_pt, int base_fans) noexcept;

void apply_rest(BaseState& s, const CoreConstants& c, Rng& rng) noexcept;
void apply_normal_outing(BaseState& s, const CoreConstants& c, Rng& rng) noexcept;
void apply_infirmary(BaseState& s, const CoreConstants& c) noexcept;

void apply_training_failure(BaseState& s, int train_idx, const CoreConstants& c, Rng& rng) noexcept;
void apply_training_success_common(BaseState& s, int train_idx, const CoreConstants& c, Rng& rng) noexcept;

void apply_inheritance_turn(BaseState& s, const CoreConstants& c, Rng& rng) noexcept;
void apply_new_year_lottery(BaseState& s, Rng& rng) noexcept;
void apply_unique_skill_upgrade_check(BaseState& s, int turn, const CoreConstants& c) noexcept;

struct UniqueSkillEstimate {
    int8_t unique_skill_level = 1;
    int16_t skill_score = 0;
};

// Shared §5.3 deterministic estimator for unique skill level and skill score when unobserved.
UniqueSkillEstimate estimate_unique_skill_and_score(const BaseState& s, const CoreConstants& c) noexcept;
void apply_negative_status_ticks(BaseState& s, const CoreConstants& c, Rng& rng) noexcept;
void apply_generic_random_events(BaseState& s, const CoreConstants& c, Rng& rng) noexcept;

void apply_event_outcome(BaseState& s, const EventOutcome& outcome, const CoreConstants& c, int owner_id = 0) noexcept;

double evaluate_final_score(const BaseState& s, const GoalConfig& goal, const GameDatabase& db) noexcept;

}  // namespace uma
