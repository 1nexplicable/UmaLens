#pragma once

#include "uma/core/state.hpp"

#include <array>

namespace uma {

struct CardTrainingEffect {
    double friendship_bonus = 0.0;
    double mood_bonus = 0.0;
    double training_bonus = 0.0;
    std::array<double, 6> stat_bonus = {0, 0, 0, 0, 0, 0};
    int wit_energy_bonus = 0;
    double fail_rate_down = 0.0;
    double energy_cost_down = 0.0;

    static CardTrainingEffect from_card(const CardRuntimeParams& card) noexcept;
    void apply_effect_key(int key, double value) noexcept;
};

CardTrainingEffect compute_card_effect(
    const PersonState& person,
    const BaseState& state,
    int train_idx,
    bool is_shining,
    int training_card_num,
    int training_shining_num,
    int effective_facility_lv,
    int total_facility_lv) noexcept;

}  // namespace uma
