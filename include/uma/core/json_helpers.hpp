#pragma once

#include "uma/core/core_rules.hpp"
#include "uma/core/database.hpp"
#include "uma/core/state.hpp"
#include "uma/core/types.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <string>

namespace uma::json_helpers {

inline int parse_npc_index(const nlohmann::json& v, int friend_card_idx = -1) {
    if (v.is_number_integer()) {
        const int id = v.get<int>();
        if (id == 102 || id == 6) return 6;
        if (id == 103 || id == 7) return 7;
        if (id == 111 || id == 8) return 8;
        return -1;
    }
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "director") return 6;
        if (s == "reporter") return 7;
        if (s == "ryoka" || s == "noncard_friend") return 8;
        if (s == "tazuna" || s == "friend") return (friend_card_idx >= 0 ? friend_card_idx : 8);
    }
    return -1;
}

inline GoalConfig parse_goal_from_json(const nlohmann::json& req) {
    GoalConfig goal;
    if (!req.contains("goal") || !req["goal"].is_object()) return goal;
    const auto& g = req["goal"];
    const std::string mode = g.value("mode", std::string("rating"));
    goal.mode = (mode == "custom_weights") ? GoalMode::CustomWeights : GoalMode::Rating;
    if (g.contains("stat_targets") && g["stat_targets"].size() == 5) {
        for (int i = 0; i < 5; ++i) goal.stat_targets[i] = g["stat_targets"][i].get<int>();
    }
    if (g.contains("weights_below_target") && g["weights_below_target"].size() == 5) {
        for (int i = 0; i < 5; ++i) goal.weights_below_target[i] = g["weights_below_target"][i].get<double>();
    }
    if (g.contains("weights_above_target") && g["weights_above_target"].size() == 5) {
        for (int i = 0; i < 5; ++i) goal.weights_above_target[i] = g["weights_above_target"][i].get<double>();
    }
    goal.skill_pt_weight = g.value("skill_pt_weight", 0.45);
    goal.allow_optional_race = g.value("allow_optional_race", true);
    goal.optional_race_bias = g.value("optional_race_bias", 0.0);
    return goal;
}

inline SearchConfig parse_search_config_from_json(const nlohmann::json& req) {
    SearchConfig cfg;
    if (!req.contains("search_config") || !req["search_config"].is_object()) return cfg;
    const auto& sc = req["search_config"];
    cfg.time_budget_ms = sc.value("time_budget_ms", 250);
    cfg.max_simulations = std::max(0, sc.value("max_simulations", 2048));
    cfg.num_threads = std::max(1, sc.value("num_threads", 4));
    cfg.max_depth = std::max(1, sc.value("max_depth", cfg.max_depth));
    cfg.nn_leaf_batch_size = std::clamp(sc.value("nn_leaf_batch_size", 8), 1, 64);
    cfg.risk_lambda = sc.value("risk_lambda", 0.0);
    cfg.use_afterstate = 0u;
    if (sc.contains("use_afterstate")) {
        if (sc["use_afterstate"].is_boolean()) {
            cfg.use_afterstate = sc["use_afterstate"].get<bool>() ? 1u : 0u;
        } else if (sc["use_afterstate"].is_number_integer()) {
            cfg.use_afterstate = (sc["use_afterstate"].get<int>() != 0) ? 1u : 0u;
        }
    }
    cfg.seed = sc.value("seed", 42ULL);
    return cfg;
}

inline void parse_uma_and_deck_init(
    const nlohmann::json& req,
    int& uma_id,
    int& uma_stars,
    std::array<int, 6>& card_ids,
    std::array<int, 6>& card_lbs,
    std::array<int16_t, 6>& inh_extra,
    std::array<int, 5>* inh_blue = nullptr) {
    if (req.contains("uma") && req["uma"].is_object()) {
        const auto& u = req["uma"];
        uma_id = u.value("uma_id", uma_id);
        uma_stars = u.value("uma_stars", uma_stars);
        if (inh_blue != nullptr && u.contains("inheritance_blue") &&
            u["inheritance_blue"].is_array() && u["inheritance_blue"].size() == 5) {
            for (int i = 0; i < 5; ++i) {
                if (u["inheritance_blue"][i].is_number_integer()) {
                    (*inh_blue)[i] = std::clamp(u["inheritance_blue"][i].get<int>(), 0, 18);
                }
            }
        }
        if (u.contains("inheritance_expectation") && u["inheritance_expectation"].is_object()) {
            const auto& ie = u["inheritance_expectation"];
            if (ie.contains("stats") && ie["stats"].size() == 5) {
                for (int i = 0; i < 5; ++i) {
                    inh_extra[i] = static_cast<int16_t>(ie["stats"][i].get<int>());
                }
            }
            inh_extra[STAT_PT] = static_cast<int16_t>(ie.value("skill_pt", static_cast<int>(inh_extra[STAT_PT])));
        }
    }
    if (req.contains("state") && req["state"].is_object() &&
        req["state"].contains("deck") && req["state"]["deck"].is_array()) {
        const auto& deck = req["state"]["deck"];
        for (std::size_t i = 0; i < std::min<std::size_t>(6, deck.size()); ++i) {
            card_ids[i] = deck[i].value("card_id", card_ids[i]);
            card_lbs[i] = deck[i].value("lb", 4);
        }
    }
}

inline void apply_uma_overrides_from_json(
    const nlohmann::json& req,
    const GameDatabase& db,
    BaseState& state) {
    if (!req.contains("uma") || !req["uma"].is_object()) return;
    const auto& u = req["uma"];
    if (u.contains("growth_rates") && u["growth_rates"].size() == 5) {
        for (int i = 0; i < 5; ++i) {
            state.growth_rates[i] = static_cast<int8_t>(u["growth_rates"][i].get<int>());
        }
    }
    if (u.contains("mandatory_race_turns") && u["mandatory_race_turns"].is_array()) {
        state.mandatory_race_mask = {0, 0};
        for (const auto& tval : u["mandatory_race_turns"]) {
            state.set_mandatory_race_at(tval.get<int>());
        }
        for (int t : db.constants.ura_finale_race_turns) {
            state.set_mandatory_race_at(t);
        }
    }
}

inline void apply_common_state_from_json(
    const nlohmann::json& st,
    BaseState& state,
    int friend_card_idx) {
    state.turn = static_cast<int8_t>(std::clamp(st.value("turn", 0), 0, 78));
    if (st.contains("stat_caps") && st["stat_caps"].size() == 5) {
        for (int i = 0; i < 5; ++i) {
            const int raw_cap = std::clamp(st["stat_caps"][i].get<int>(), 100, 2000);
            state.stat_caps[i] = static_cast<int16_t>(raw_to_internal_stat(raw_cap));
        }
    }
    if (st.contains("stats") && st["stats"].size() == 5) {
        for (int i = 0; i < 5; ++i) {
            state.stats[i] = static_cast<int16_t>(raw_to_internal_stat(st["stats"][i].get<int>()));
        }
    }
    state.skill_pt = static_cast<int16_t>(st.value("skill_pt", static_cast<int>(state.skill_pt)));
    state.energy = static_cast<int8_t>(st.value("energy", static_cast<int>(state.energy)));
    state.max_energy = static_cast<int8_t>(st.value("max_energy", static_cast<int>(state.max_energy)));
    state.mood = static_cast<int8_t>(std::clamp(st.value("mood", static_cast<int>(state.mood)), 1, 5));
    state.fans = st.value("fans", state.fans);
    if (st.contains("statuses") && st["statuses"].is_array()) {
        state.statuses = 0;
        for (const auto& sn : st["statuses"]) {
            state.statuses |= status_from_name(sn.get<std::string>());
        }
    }
    if (st.contains("deck") && st["deck"].is_array()) {
        const auto& deck = st["deck"];
        for (std::size_t i = 0; i < std::min<std::size_t>(6, deck.size()); ++i) {
            state.persons[i].bond = static_cast<int8_t>(deck[i].value("bond", static_cast<int>(state.persons[i].bond)));
            state.persons[i].chain_step = static_cast<int8_t>(deck[i].value("chain_step", 0));
        }
    }
    if (st.contains("consecutive_races") && st["consecutive_races"].is_number_integer()) {
        state.consecutive_races = static_cast<int8_t>(
            std::clamp(st["consecutive_races"].get<int>(), 0, 10));
    }
    if (friend_card_idx >= 0 && friend_card_idx < 6) {
        int friend_stage = static_cast<int>(state.persons[friend_card_idx].friend_stage);
        if (st.contains("friend_stage") && st["friend_stage"].is_number_integer()) {
            friend_stage = std::clamp(st["friend_stage"].get<int>(), 0, 2);
        }
        if (st.contains("friend_outing_unlocked") && st["friend_outing_unlocked"].is_boolean() &&
            st["friend_outing_unlocked"].get<bool>()) {
            friend_stage = std::max(friend_stage, 2);
        }
        const int outing_step = (st.contains("friend_outing_step") && st["friend_outing_step"].is_number_integer())
            ? std::clamp(st["friend_outing_step"].get<int>(), 0, 5)
            : std::clamp(static_cast<int>(state.friend_outing_used), 0, 5);
        if (outing_step > 0) {
            friend_stage = std::max(friend_stage, 2);
        }
        state.persons[friend_card_idx].friend_stage = static_cast<int8_t>(friend_stage);
        state.friend_outing_used = static_cast<int8_t>(outing_step);
    }
    if (st.contains("training_distribution") && st["training_distribution"].is_object()) {
        static constexpr const char* kTrainKeys[5] = {"speed", "stamina", "power", "guts", "wit"};
        const auto& td = st["training_distribution"];
        for (auto& row : state.distribution) row.fill(-1);
        for (int i = 0; i < 6; ++i) state.persons[i].is_hint = false;
        for (int t = 0; t < 5; ++t) {
            if (!td.contains(kTrainKeys[t]) || !td[kTrainKeys[t]].is_object()) continue;
            const auto& slot_j = td[kTrainKeys[t]];
            int pos = 0;
            std::array<bool, 9> seen{};
            if (slot_j.contains("npcs") && slot_j["npcs"].is_array()) {
                for (const auto& nv : slot_j["npcs"]) {
                    if (pos >= 5) break;
                    const int pid = parse_npc_index(nv, friend_card_idx);
                    if (pid >= 0 && pid < 9 && !seen[pid]) {
                        seen[pid] = true;
                        state.distribution[t][pos++] = static_cast<int8_t>(pid);
                    }
                }
            }
            if (slot_j.contains("cards") && slot_j["cards"].is_array()) {
                for (const auto& cv : slot_j["cards"]) {
                    if (pos >= 5) break;
                    const int pid = cv.get<int>();
                    if (pid >= 0 && pid < 6 && !seen[pid]) {
                        seen[pid] = true;
                        state.distribution[t][pos++] = static_cast<int8_t>(pid);
                    }
                }
            }
            if (slot_j.contains("hint_cards") && slot_j["hint_cards"].is_array()) {
                for (const auto& hv : slot_j["hint_cards"]) {
                    const int pid = hv.get<int>();
                    if (pid >= 0 && pid < 6) state.persons[pid].is_hint = true;
                }
            }
        }
    }
}

}  // namespace uma::json_helpers
