#pragma once

#include "uma/core/scenario_concept.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>

namespace uma {

struct UraExtraState {
    int8_t tazuna_card_idx = -1;
    bool ura_completed = false;
    uint8_t optional_races_won = 0;
};

static_assert(std::is_trivially_copyable_v<UraExtraState>);

struct UraScenario {
    using ExtraState = UraExtraState;
    using ActionList = StaticVec<Action, 16>;

    static constexpr std::string_view scenario_key() noexcept { return "ura"; }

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

static_assert(ScenarioConcept<UraScenario>);

// Helper to initialize a complete URA game from Uma ID + 6 SSR cards.
bool init_ura_game(
    BaseState& s,
    UraExtraState& extra,
    const GameDatabase& db,
    Rng& rng,
    int uma_id,
    int uma_stars,
    const std::array<int, 6>& card_ids,
    const std::array<int, 6>& card_lbs,
    const std::array<int, 5>& inheritance_blue = {9, 0, 9, 0, 0},
    const std::array<int16_t, 6>& inheritance_extra = {30, 20, 30, 10, 10, 100});

std::unique_ptr<IScenarioEngine> make_ura_engine();
void register_ura_engine(EngineRegistry& registry);

bool build_ura_state_from_json(
    const nlohmann::json& req,
    const GameDatabase& db,
    BaseState& state,
    UraExtraState& extra);

}  // namespace uma
