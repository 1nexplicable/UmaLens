#pragma once

#include "uma/core/database.hpp"
#include "uma/core/state.hpp"
#include "uma/core/types.hpp"
#include "uma/scenarios/uaf/uaf_scenario.hpp"

#include <cstdint>
#include <span>

namespace uma {

inline constexpr int kUafV1NumTokens = 12;
inline constexpr int kUafTokenDim = 48;
inline constexpr int kUafV1InputFloats = kUafV1NumTokens * kUafTokenDim;  // 576
inline constexpr int kUafNumTokens = 13;
inline constexpr int kUafInputFloats = kUafNumTokens * kUafTokenDim;      // 624
inline constexpr int kUafPolicySize = 54;  // 0..49 = xt*5 + train, 50=rest, 51=outing, 52=infirmary, 53=race

// Maps an Action to [0, 53] policy index (or -1 if invalid for UAF policy head).
int uaf_action_to_policy_index(Action a) noexcept;

// Encodes 13x48 = 624 float entity tokens (Tokens 0..11: v1-exact layout; Token 12: v2 meta/planning features).
// When is_afterstate is true, directly omits all post-deal slots matching uaf_apply_afterstate_mask (§7.4).
// Writes exactly kUafInputFloats floats; returns true on success.
bool uaf_encode_tokens(
    const BaseState& s,
    const UafExtraState& extra,
    const GoalConfig& goal,
    const GameDatabase& db,
    std::span<float> out_tokens,
    bool is_afterstate = false) noexcept;

// Applies the frozen §7.4 afterstate mask in place on a 13x48 = 624 float token buffer
// (zeroes all deal/color-dependent slots and sets Token 12[0] = 1.0f).
void uaf_apply_afterstate_mask(std::span<float> tokens) noexcept;

// Encodes 54-byte binary legal action mask (1 = legal, 0 = illegal).
bool uaf_encode_legal_mask(
    const UafScenario::ActionList& legal_actions,
    std::span<uint8_t> out_mask) noexcept;

// Normalizes / denormalizes terminal score targets near [-2, +2] for both Mode A (Rating) and Mode B (CustomWeights).
double uaf_score_center(const GoalConfig& goal) noexcept;
double uaf_score_scale(const GoalConfig& goal) noexcept;
double uaf_normalize_score(double score, const GoalConfig& goal) noexcept;
double uaf_denormalize_score(double norm, const GoalConfig& goal) noexcept;

}  // namespace uma
