#pragma once

// Project L'Arc (凯旋门) Scenario Static Module (C++20 ScenarioConcept).
// L'Arc mechanics (67-turn schedule, SS/SSS Match, 15 chargeable heads, Star Gauge,
// 10 overseas aptitudes, Mei Satake friend card, and heuristic valuation) are referenced
// from hzyhhzy/UmaAi (LArc branch, MIT License) and verified against CN master.mdb;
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

// Chargeable head in Project L'Arc (15 total: normal stat support cards + NPC trainees)
struct LarcHeadState {
    uint8_t is_support_card = 0;  // 1 = stat support card (card_slot in 0..5), 0 = NPC trainee
    int8_t card_slot = -1;        // index in BaseState::persons[0..5], or -1 for NPC
    int8_t charge = 0;            // 0..3 bars
    int8_t status_type = 0;       // 0..4 (spd/sta/pow/gut/wit)
    int8_t special_buff = 0;      // 1..12 per UmaAi LArc convention
    int8_t level = 0;             // SS level
    int8_t buff_level = 0;        // buff cycle counter
    std::array<int8_t, 3> next_three_buffs{0, 0, 0};
    uint8_t is_link = 0;
};

static_assert(std::is_trivially_copyable_v<LarcHeadState>);

struct LarcExtraState {
    // 15 chargeable heads: 0..normal_card_count-1 = stat support cards, rest = NPCs
    std::array<LarcHeadState, 15> heads{};
    int8_t normal_card_count = 0;
    bool npcs_initialized = false;

    // Training head distribution: [train 0..4][slot 0..4] ->
    //   0..14 = heads[idx], 15 = director, 16 = reporter, 17 = Mei (card or non-card), -1 = empty
    std::array<std::array<int8_t, 5>, 5> head_distribution{};

    // Persistent L'Arc scenario state
    bool is_abroad = false;
    int32_t support_pt_all = 0;
    int16_t aptitude_pt = 0;
    std::array<int8_t, 10> potential_levels{0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    bool is_sss = false;
    int16_t ss_win_total = 0;
    int8_t ss_win_since_last_sss = 0;
    int8_t ss_persons_count = 0;
    int8_t ss_persons_count_last_turn = 0;
    std::array<int8_t, 5> ss_persons{-1, -1, -1, -1, -1};
    uint16_t allowed_debuffs_first_larc_mask = (1u << 4);  // default matches UmaAi Protocol.cpp

    // Mei Satake friend state
    int8_t mei_card_idx = -1;  // 0..5 if Mei card in deck, -1 otherwise
    int8_t mei_rarity = 0;     // 0=none, 1=SSR(30160), 2=R(10094)
    bool mei_first_click = false;
    bool mei_outing_refused = false;
    int8_t mei_bond_noncard = 0;

    // Derived cached per-turn values (recomputed by calculate_training)
    std::array<int16_t, 6> static_bonus{0, 0, 0, 0, 0, 0};
    std::array<int16_t, 5> abroad_aptitude_pt_gain{0, 0, 0, 0, 0};
    int16_t expectation_train_bonus = 0;  // 0..40
    std::array<int16_t, 5> ss_value{0, 0, 0, 0, 0};
    int8_t ss_fail_rate = 0;
    std::array<int8_t, 5> train_npc_count{0, 0, 0, 0, 0};
    std::array<int8_t, 5> train_charge_gain{0, 0, 0, 0, 0};
    std::array<int8_t, 5> train_full_charge_gain{0, 0, 0, 0, 0};
    std::array<bool, 5> train_has_mei{false, false, false, false, false};

    constexpr bool is_debuff_allowed_first_larc(int idx) const noexcept {
        if (idx < 0 || idx >= 9) return false;
        return (allowed_debuffs_first_larc_mask & static_cast<uint16_t>(1u << idx)) != 0;
    }
};

static_assert(std::is_trivially_copyable_v<LarcExtraState>);

struct LarcScenario {
    using ExtraState = LarcExtraState;
    using ActionList = StaticVec<Action, 64>;

    static constexpr std::string_view scenario_key() noexcept { return "larc"; }

    static void init_extra(BaseState& s, ExtraState& extra, const GameDatabase& db, Rng& rng) noexcept;

    static void legal_actions(
        const BaseState& s,
        const ExtraState& extra,
        const GameDatabase& db,
        ActionList& out) noexcept;

    static void calculate_training(BaseState& s, ExtraState& extra, const GameDatabase& db) noexcept;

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

static_assert(ScenarioConcept<LarcScenario>);

// L'Arc domain helpers
int larc_get_training_level(const BaseState& s, const LarcExtraState& extra, int train_idx) noexcept;
int larc_buy_upgrade_cost(const LarcExtraState& extra, int idx, int target_level, const GameDatabase& db) noexcept;
bool larc_try_buy_upgrade(BaseState& s, LarcExtraState& extra, int idx, int target_level, const GameDatabase& db) noexcept;
int larc_remove_debuffs_cost(const LarcExtraState& extra, int n, const GameDatabase& db) noexcept;
bool larc_try_remove_debuffs(BaseState& s, LarcExtraState& extra, int n, const GameDatabase& db) noexcept;
double larc_sss_prob(int ss_win_since_last_sss) noexcept;

// Helper to initialize a complete L'Arc game from Uma ID + 6 SSR cards.
bool init_larc_game(
    BaseState& s,
    LarcExtraState& extra,
    const GameDatabase& db,
    Rng& rng,
    int uma_id,
    int uma_stars,
    const std::array<int, 6>& card_ids,
    const std::array<int, 6>& card_lbs,
    const std::array<int, 5>& inheritance_blue = {9, 0, 9, 0, 0},
    const std::array<int16_t, 6>& inheritance_extra = {30, 20, 30, 10, 10, 100});

std::unique_ptr<IScenarioEngine> make_larc_engine();
std::unique_ptr<IScenarioEngine> make_larc_engine(
    std::shared_ptr<const IUafEvaluator> high_eval,
    std::shared_ptr<const IUafEvaluator> balanced_eval = nullptr);
void register_larc_engine(EngineRegistry& registry);
void register_larc_engine(
    EngineRegistry& registry,
    std::shared_ptr<const IUafEvaluator> high_eval,
    std::shared_ptr<const IUafEvaluator> balanced_eval = nullptr);

// Specialized L'Arc heuristic policy accounting for charging, SS/SSS Match,
// Mei Satake, overseas aptitude Pt, and Lv3 overseas upgrades.
template <>
class HeuristicPolicy<LarcScenario> {
public:
    using ExtraState = LarcExtraState;
    using ActionList = LarcScenario::ActionList;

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
