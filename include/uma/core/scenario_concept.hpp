#pragma once

#include "uma/core/database.hpp"
#include "uma/core/rng.hpp"
#include "uma/core/state.hpp"
#include "uma/core/types.hpp"

#include <nlohmann/json.hpp>

#include <concepts>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>

namespace uma {

template <typename S>
concept ScenarioConcept = requires(
    BaseState& state,
    const BaseState& cstate,
    typename S::ExtraState& extra,
    const typename S::ExtraState& cextra,
    const GameDatabase& db,
    Rng& rng,
    Action action,
    typename S::ActionList& actions,
    std::span<float> tensor_out,
    const nlohmann::json& j) {
    typename S::ExtraState;
    typename S::ActionList;
    requires std::is_trivially_copyable_v<typename S::ExtraState>;

    { S::scenario_key() } -> std::convertible_to<std::string_view>;
    { S::init_extra(state, extra, db, rng) } -> std::same_as<void>;
    { S::legal_actions(cstate, cextra, db, actions) } -> std::same_as<void>;
    { S::calculate_training(state, extra, db) } -> std::same_as<void>;
    { S::step(state, extra, action, db, rng) } -> std::same_as<void>;
    { S::is_terminal(cstate, cextra) } -> std::convertible_to<bool>;
    { S::encode_tensor(cstate, cextra, db, tensor_out) } -> std::same_as<std::size_t>;
    { S::extra_to_json(cextra) } -> std::same_as<nlohmann::json>;
    { S::extra_from_json(j, extra) } -> std::convertible_to<bool>;
};

class IScenarioEngine {
public:
    virtual ~IScenarioEngine() = default;
    virtual std::string_view scenario_key() const noexcept = 0;
    virtual nlohmann::json infer_turn(const nlohmann::json& request, const GameDatabase& db) const = 0;
    virtual nlohmann::json infer_event(const nlohmann::json& request, const GameDatabase& db) const = 0;
};

class EngineRegistry {
public:
    using FactoryFn = std::function<std::unique_ptr<IScenarioEngine>()>;

    void register_engine(std::string key, FactoryFn factory) {
        factories_.emplace(std::move(key), std::move(factory));
    }

    std::unique_ptr<IScenarioEngine> create(std::string_view key) const {
        auto it = factories_.find(std::string(key));
        if (it == factories_.end()) return nullptr;
        return it->second();
    }

    bool has(std::string_view key) const {
        return factories_.find(std::string(key)) != factories_.end();
    }

private:
    std::unordered_map<std::string, FactoryFn> factories_;
};

}  // namespace uma
