#pragma once

#include "uma/core/database.hpp"
#include "uma/core/state.hpp"
#include "uma/core/types.hpp"
#include "uma/nn/uaf_features.hpp"
#include "uma/scenarios/larc/larc_scenario.hpp"

#include <cstdint>
#include <span>

namespace uma {

inline constexpr int kLarcNumTokens = kUafNumTokens;        // 12
inline constexpr int kLarcTokenDim = kUafTokenDim;          // 48
inline constexpr int kLarcInputFloats = kUafInputFloats;    // 576
inline constexpr int kLarcPolicySize = kUafPolicySize;      // 54

// Maps a L'Arc Action to [0, 53] policy index (or -1 if invalid):
//   0..39: buy_mask * 5 + train_idx  (buy_mask in 0..7, train_idx in 0..4)
//   40:    ACT_SS_MATCH
//   41:    ACT_OUTING (param == 1, explicit normal outing)
//   50:    ACT_REST (or overseas baguette rest)
//   51:    ACT_OUTING (param == 0, friend outing if available else normal outing)
//   52:    ACT_INFIRMARY
//   53:    ACT_RACE
int larc_action_to_policy_index(Action a) noexcept;

// Encodes 12x48 = 576 float entity tokens (Token 0: Global+Goal+L'Arc, Tokens 1..6: Cards, Tokens 7..11: Facilities).
// Zero card IDs; pure numeric features.
bool larc_encode_tokens(
    const BaseState& s,
    const LarcExtraState& extra,
    const GoalConfig& goal,
    const GameDatabase& db,
    std::span<float> out_tokens) noexcept;

bool larc_encode_legal_mask(
    const LarcScenario::ActionList& legal_actions,
    std::span<uint8_t> out_mask) noexcept;

double larc_score_center(const GoalConfig& goal) noexcept;
double larc_score_scale(const GoalConfig& goal) noexcept;
double larc_normalize_score(double score, const GoalConfig& goal) noexcept;
double larc_denormalize_score(double norm, const GoalConfig& goal) noexcept;

}  // namespace uma
