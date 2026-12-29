#pragma once

// U.A.F. Ready GO! Scenario Static Module (C++20 ScenarioConcept).
// UAF game mechanics, consultation rules, heat buffs, competition checks, and heuristic
// valuation are referenced from hzyhhzy/UmaAi (UAF branch, MIT License);
// see THIRD_PARTY_NOTICES.md for full attribution.

#include "uma/core/scenario_concept.hpp"
#include "uma/search/heuristic.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>

namespace uma {

class IUafEvaluator;

enum UafColor : int8_t {
    UAF_BLUE = 0,
    UAF_RED = 1,
    UAF_YELLOW = 2
};

enum UafConsultType : int16_t {
    UAF_XT_NONE = 0,
    UAF_XT_BR = 1,
    UAF_XT_BY = 2,
    UAF_XT_RB = 3,
    UAF_XT_RY = 4,
    UAF_XT_YB = 5,
    UAF_XT_YR = 6,
    UAF_XT_ALL_B = 7,
    UAF_XT_ALL_R = 8,
    UAF_XT_ALL_Y = 9
};

struct UafExtraState {
    // Persistent UAF scenario state
    std::array<int8_t, 5> turn_colors{0, 0, 0, 0, 0};
    std::array<std::array<int8_t, 5>, 3> sport_levels{{
        {1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1}
    }};
    // win_history_mask[comp 0..4]: bit (color * 5 + train)
    std::array<uint16_t, 5> win_history_mask{0, 0, 0, 0, 0};
    int8_t consultations_left = 3;
    std::array<int8_t, 3> heat_buff_activated{0, 0, 0};
    std::array<int8_t, 3> heat_buff_charges{0, 0, 0};
    bool last_turn_not_train = false;
    bool is_link_uma = false;
    uint8_t link_card_mask = 0;
    int8_t ryoka_card_idx = -1;
    bool ryoka_unique_active = false;
    uint8_t optional_races_won = 0;

    // Derived per-turn cached values (recomputed by calculate_training)
    std::array<int16_t, 3> color_level_total{5, 5, 5};
    std::array<int8_t, 3> color_win_count{0, 0, 0};
    int16_t scenario_training_bonus = 0;
    bool have_lose = false;
    std::array<bool, 3> have_lose_color{false, false, false};
    std::array<int8_t, 5> train_level_gain{0, 0, 0, 0, 0};
    std::array<std::array<int16_t, 6>, 5> train_value_lower{};

    constexpr bool has_won(int comp_idx, int color, int train) const noexcept {
        if (comp_idx < 0 || comp_idx >= 5 || color < 0 || color >= 3 || train < 0 || train >= 5) return false;
        const uint16_t bit = static_cast<uint16_t>(1u << (color * 5 + train));
        return (win_history_mask[comp_idx] & bit) != 0;
    }

    constexpr void set_won(int comp_idx, int color, int train) noexcept {
        if (comp_idx < 0 || comp_idx >= 5 || color < 0 || color >= 3 || train < 0 || train >= 5) return;
        const uint16_t bit = static_cast<uint16_t>(1u << (color * 5 + train));
        win_history_mask[comp_idx] |= bit;
    }
};

static_assert(std::is_trivially_copyable_v<UafExtraState>);

struct UafScenario {
    using ExtraState = UafExtraState;
    using ActionList = StaticVec<Action, 64>;

    static constexpr std::string_view scenario_key() noexcept { return "uaf"; }

    static void init_extra(BaseState& s, ExtraState& extra, const GameDatabase& db, Rng& rng) noexcept;

    static void legal_actions(
        const BaseState& s,
        const ExtraState& extra,
        const GameDatabase& db,
        ActionList& out) noexcept;

    static void calculate_training(BaseState& s, ExtraState& extra, const GameDatabase& db) noexcept;

    static void step_to_afterstate(
        BaseState& s,
        ExtraState& extra,
        Action action,
        const GameDatabase& db,
        Rng& action_rng,
        Rng& event_rng) noexcept;

    static void distribute_from_afterstate(
        BaseState& s,
        ExtraState& extra,
        const GameDatabase& db,
        Rng& dist_rng) noexcept;

    static void step(BaseState& s, ExtraState& extra, Action action, const GameDatabase& db, Rng& rng) noexcept;

    static bool is_terminal(const BaseState& s, const ExtraState& extra) noexcept;

    static std::size_t encode_tensor(
        const BaseState& s,
        const ExtraState& extra,
        const GameDatabase& db,
        std::span<float> out) noexcept;

    static nlohmann::json extra_to_json(const ExtraState& extra);
    static bool extra_from_json(const nlohmann::json& j, ExtraState& extra);
};

static_assert(ScenarioConcept<UafScenario>);

// UAF domain helpers
int uaf_effective_level(const BaseState& s, const UafExtraState& extra, int train_idx, const GameDatabase& db) noexcept;
bool uaf_is_consult_legal(const UafExtraState& extra, int16_t xt) noexcept;
void uaf_apply_consult(BaseState& s, UafExtraState& extra, int16_t xt, const GameDatabase& db) noexcept;
void uaf_check_ryoka_unique(BaseState& s, UafExtraState& extra, const GameDatabase& db) noexcept;
void uaf_refresh_persistent_derived(BaseState& s, UafExtraState& extra, const GameDatabase& db) noexcept;

// Helper to initialize a complete UAF game from Uma ID + 6 SSR cards.
bool init_uaf_game(
    BaseState& s,
    UafExtraState& extra,
    const GameDatabase& db,
    Rng& rng,
    int uma_id,
    int uma_stars,
    const std::array<int, 6>& card_ids,
    const std::array<int, 6>& card_lbs,
    const std::array<int, 5>& inheritance_blue = {9, 0, 9, 0, 0},
    const std::array<int16_t, 6>& inheritance_extra = {30, 20, 30, 10, 10, 100});

bool build_uaf_state_from_json(
    const nlohmann::json& req,
    const GameDatabase& db,
    BaseState& state,
    UafExtraState& extra);

std::unique_ptr<IScenarioEngine> make_uaf_engine();
std::unique_ptr<IScenarioEngine> make_uaf_engine(
    std::shared_ptr<const IUafEvaluator> high_eval,
    std::shared_ptr<const IUafEvaluator> balanced_eval = nullptr);
void register_uaf_engine(EngineRegistry& registry);
void register_uaf_engine(
    EngineRegistry& registry,
    std::shared_ptr<const IUafEvaluator> high_eval,
    std::shared_ptr<const IUafEvaluator> balanced_eval = nullptr);

// Specialized UAF heuristic policy accounting for sport levels, consultations, and tri-color buffs.
template <>
class HeuristicPolicy<UafScenario> {
public:
    using ExtraState = UafExtraState;
    using ActionList = UafScenario::ActionList;

    static double score_action(
        const BaseState& s,
        const ExtraState& extra,
        Action a,
        const GoalConfig& goal,
        const GameDatabase& db) noexcept;

    static void score_actions(
        const BaseState& s,
        const ExtraState& extra,
        const ActionList& actions,
        const GoalConfig& goal,
        const GameDatabase& db,
        std::array<double, ActionList::capacity()>& out_scores) noexcept;

    static Action pick_action(
        const BaseState& s,
        const ExtraState& extra,
        const GoalConfig& goal,
        const GameDatabase& db,
        Rng& rng) noexcept;

    static RolloutResult rollout_to_end(
        BaseState s,
        ExtraState extra,
        const GoalConfig& goal,
        const GameDatabase& db,
        Rng& rng) noexcept;
};

}  // namespace uma
