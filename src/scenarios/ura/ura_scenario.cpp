#include "uma/scenarios/ura/ura_scenario.hpp"
#include "uma/core/core_rules.hpp"
#include "uma/core/json_helpers.hpp"
#include "uma/search/mcts.hpp"

#include <algorithm>
#include <cmath>

namespace uma {

namespace {

std::array<int, 5> effective_ura_levels(const BaseState& s, const GameDatabase& db) noexcept {
    std::array<int, 5> lv{};
    const bool camp_lv5 = db.ura.summer_camp_forces_lv5 && is_summer_camp(s.turn, db.constants);
    for (int i = 0; i < 5; ++i) {
        lv[i] = camp_lv5 ? 4 : static_cast<int>(s.facility_levels[i]);
    }
    return lv;
}

void update_facility_level(BaseState& s, int train_idx, const UraScenarioData& ura) noexcept {
    const int cnt = s.facility_train_counts[train_idx];
    int lv = 0;
    for (int i = 1; i < 5; ++i) {
        if (cnt >= ura.facility_upgrade_thresholds[i]) lv = i;
    }
    s.facility_levels[train_idx] = static_cast<int8_t>(lv);
}

void handle_tazuna_click(BaseState& s, const UraExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    if (extra.tazuna_card_idx < 0 || extra.tazuna_card_idx >= 6) return;
    PersonState& tz = s.persons[extra.tazuna_card_idx];
    const CoreConstants& c = db.constants;
    const double eff = db.ura.tazuna.uses_card_event_multipliers ? s.friend_effect_mult : 1.0;
    const double rec = db.ura.tazuna.uses_card_event_multipliers ? s.friend_recovery_mult : 1.0;

    if (tz.friend_stage == 0) {
        tz.friend_stage = 1;
        s.max_energy = static_cast<int8_t>(std::min(c.hard_max_energy, static_cast<int>(s.max_energy) + 4));
        add_stat(s, STAT_SPD, static_cast<int>(5 * eff));
        add_stat(s, STAT_WIT, static_cast<int>(5 * eff));
        add_bond(s, extra.tazuna_card_idx, 10, c);
        add_mood(s, 1);
    } else if (rng.bernoulli(db.ura.tazuna.click_event_prob)) {
        add_bond(s, extra.tazuna_card_idx, 5, c);
        add_energy(s, static_cast<int>(7 * rec));
        if (rng.bernoulli(0.10)) add_mood(s, 1);
    }
}

void handle_tazuna_outing(BaseState& s, const UraExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    const CoreConstants& c = db.constants;
    const int stage0 = s.friend_outing_used;  // 0..4
    const int stage1 = stage0 + 1;            // 1..5
    const double rec = db.ura.tazuna.uses_card_event_multipliers ? s.friend_recovery_mult : 1.0;
    const double eff = db.ura.tazuna.uses_card_event_multipliers ? s.friend_effect_mult : 1.0;

    switch (stage0) {
        case 0:
            add_energy(s, static_cast<int>(35 * rec));
            add_mood(s, 1);
            add_stat(s, STAT_SPD, static_cast<int>(15 * eff));
            break;
        case 1:
            add_energy(s, static_cast<int>(30 * rec));
            add_mood(s, 1);
            add_stat(s, STAT_SPD, static_cast<int>(10 * eff));
            add_stat(s, STAT_WIT, static_cast<int>(10 * eff));
            break;
        case 2:
            add_energy(s, static_cast<int>(50 * rec));
            add_mood(s, 1);
            break;
        case 3:
            add_energy(s, static_cast<int>(30 * rec));
            add_mood(s, 1);
            add_stat(s, STAT_SPD, static_cast<int>(25 * eff));
            break;
        case 4:
        default:
            if (rng.bernoulli(0.75)) {
                add_energy(s, static_cast<int>(40 * rec));
                add_mood(s, 1);
                add_stat(s, STAT_SPD, static_cast<int>(30 * eff));
                s.skill_pt = static_cast<int16_t>(s.skill_pt + static_cast<int>(72 * eff));
            } else {
                add_energy(s, static_cast<int>(35 * rec));
                add_stat(s, STAT_SPD, static_cast<int>(15 * eff));
                s.skill_pt = static_cast<int16_t>(s.skill_pt + static_cast<int>(40 * eff));
            }
            break;
    }

    if (stage1 == db.ura.tazuna.cure_stages[0] || stage1 == db.ura.tazuna.cure_stages[1]) {
        s.statuses &= ~STATUS_ALL_NEGATIVE_MASK;
    }
    if (extra.tazuna_card_idx >= 0) {
        add_bond(s, extra.tazuna_card_idx, 5, c);
    }
    s.friend_outing_used++;
}

void resolve_turn_events(BaseState& s, UraExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    const CoreConstants& c = db.constants;
    const UraScenarioData& ura = db.ura;

    if (s.is_mandatory_race_turn) {
        if (s.turn < c.career_turns) {
            apply_race_reward(s, ura.career_race_all_stats, ura.career_race_skill_pt, 5000);
            add_bond(s, 6, ura.career_race_director_bond, c);
        } else {
            for (int i = 0; i < 3; ++i) {
                if (s.turn == ura.ura_finale_races[i].turn) {
                    apply_race_reward(
                        s,
                        ura.ura_finale_races[i].all_stats,
                        ura.ura_finale_races[i].skill_pt,
                        10000);
                    break;
                }
            }
            if (s.turn == ura.ura_finale_races[2].turn) {
                extra.ura_completed = true;
                add_all_stats(s, ura.ura_completion_all_stats);
                s.skill_pt = static_cast<int16_t>(s.skill_pt + ura.ura_completion_skill_pt);

                // Reporter finale bonus
                const int rbond = s.persons[7].bond;
                int tier = 0;
                for (int i = 1; i < 4; ++i) {
                    if (rbond >= c.reporter_thresholds[i]) tier = i;
                }
                add_all_stats(s, c.reporter_finale_all_stats[tier]);
                s.skill_pt = static_cast<int16_t>(s.skill_pt + c.reporter_finale_skill_pt[tier]);

                // Tazuna finale bonus if outing unlocked
                if (extra.tazuna_card_idx >= 0 && s.persons[extra.tazuna_card_idx].friend_stage >= 2) {
                    const double eff = ura.tazuna.uses_card_event_multipliers ? s.friend_effect_mult : 1.0;
                    const int base_stat = (s.friend_outing_used >= 5) ? 30 : 25;
                    const int base_pt = (s.friend_outing_used >= 5) ? 45 : 35;
                    add_stat(s, STAT_SPD, static_cast<int>(base_stat * eff));
                    add_stat(s, STAT_WIT, static_cast<int>(base_stat * eff));
                    s.skill_pt = static_cast<int16_t>(s.skill_pt + static_cast<int>(base_pt * eff));
                }
            }
        }
    }

    if (s.turn == c.inheritance_turns[0] || s.turn == c.inheritance_turns[1]) {
        apply_inheritance_turn(s, c, rng);
    }
    if (s.turn == c.new_year_lottery_turn) {
        apply_new_year_lottery(s, rng);
    }
    if (s.turn == c.unique_skill_upgrade_turns[0] ||
        s.turn == c.unique_skill_upgrade_turns[1] ||
        s.turn == c.unique_skill_upgrade_turns[2]) {
        apply_unique_skill_upgrade_check(s, s.turn, c);
    }

    if (s.turn < c.career_turns) {
        // Tazuna outing unlock roll
        if (extra.tazuna_card_idx >= 0) {
            PersonState& tz = s.persons[extra.tazuna_card_idx];
            if (tz.friend_stage == 1) {
                const double unlock_p = (tz.bond >= ura.tazuna.high_bond_threshold)
                    ? ura.tazuna.unlock_prob_high_bond
                    : ura.tazuna.unlock_prob_low_bond;
                if (rng.bernoulli(unlock_p)) {
                    tz.friend_stage = 2;
                    const double rec = ura.tazuna.uses_card_event_multipliers ? s.friend_recovery_mult : 1.0;
                    s.max_energy = static_cast<int8_t>(std::min(c.hard_max_energy, static_cast<int>(s.max_energy) + 4));
                    add_energy(s, static_cast<int>(20 * rec));
                    add_mood(s, 1);
                    add_bond(s, extra.tazuna_card_idx, 5, c);
                }
            }
        }
        apply_generic_random_events(s, c, rng);
        apply_negative_status_ticks(s, c, rng);
    }
}

void advance_turn(BaseState& s, UraExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    while (s.turn < s.total_turns) {
        resolve_turn_events(s, extra, db, rng);
        s.turn++;
        if (s.turn >= s.total_turns) {
            s.is_mandatory_race_turn = false;
            break;
        }
        s.is_mandatory_race_turn = s.is_mandatory_race_at(s.turn);
        if (!s.is_mandatory_race_turn) {
            break;
        }
    }

    if (!UraScenario::is_terminal(s, extra)) {
        distribute_cards(s, db, rng, true);
        UraScenario::calculate_training(s, extra, db);
    }
}

using uma::json_helpers::parse_goal_from_json;
using uma::json_helpers::parse_search_config_from_json;

class UraScenarioEngine final : public IScenarioEngine {
public:
    std::string_view scenario_key() const noexcept override { return "ura"; }

    nlohmann::json infer_turn(const nlohmann::json& request, const GameDatabase& db) const override {
        BaseState state;
        UraExtraState extra;
        if (!build_ura_state_from_json(request, db, state, extra)) {
            return {{"error", "Failed to initialize URA state from request"}};
        }
        const GoalConfig goal = parse_goal_from_json(request);
        const SearchConfig cfg = parse_search_config_from_json(request);

        const SearchResult res = StochasticMcts<UraScenario>::search(state, extra, goal, cfg, db);
        nlohmann::json candidates_j = nlohmann::json::array();
        for (const auto& c : res.candidates) {
            candidates_j.push_back({
                {"action", action_to_string(c.action)},
                {"policy_prior", c.policy_prior},
                {"visit_ratio", c.visit_ratio},
                {"score_mean", c.score_mean},
                {"score_std", c.score_std},
                {"risk_adjusted_score", c.risk_adjusted_score},
                {"expected_final_stats", c.expected_final_stats},
                {"expected_final_pt", c.expected_final_pt}
            });
        }
        return {
            {"scenario", "ura"},
            {"best_action", action_to_string(res.best_action)},
            {"latency_ms", res.latency_ms},
            {"simulations_run", res.simulations_run},
            {"candidates", std::move(candidates_j)}
        };
    }

    nlohmann::json infer_event(const nlohmann::json& request, const GameDatabase& db) const override {
        BaseState state;
        UraExtraState extra;
        if (!build_ura_state_from_json(request, db, state, extra)) {
            return {{"error", "Failed to initialize URA state from request"}};
        }
        const GoalConfig goal = parse_goal_from_json(request);
        const SearchConfig cfg = parse_search_config_from_json(request);

        EventContext ctx;
        if (request.contains("event_context")) {
            const auto& ec = request["event_context"];
            ctx.event_id = ec.value("event_id", std::string{});
            if (ec.contains("options") && ec["options"].is_array() && !ec["options"].empty()) {
                for (const auto& opt_j : ec["options"]) {
                    EventOption opt;
                    opt.index = opt_j.value("index", static_cast<int>(ctx.options.size()));
                    opt.label = opt_j.value("label", std::string{});
                    if (opt_j.contains("outcomes")) {
                        for (const auto& out_j : opt_j["outcomes"]) {
                            EventOutcome out;
                            out.prob = out_j.value("prob", 1.0);
                            if (out_j.contains("stats") && out_j["stats"].size() == 5) {
                                for (int i = 0; i < 5; ++i) out.stats[i] = out_j["stats"][i].get<int>();
                            }
                            out.energy = out_j.value("energy", 0);
                            out.max_energy = out_j.value("max_energy", 0);
                            out.mood = out_j.value("mood", 0);
                            out.skill_pt = out_j.value("skill_pt", 0);
                            out.bond = out_j.value("bond", 0);
                            out.fans = out_j.value("fans", 0);
                            if (out_j.contains("add_statuses")) {
                                for (const auto& sname : out_j["add_statuses"]) {
                                    out.add_statuses |= status_from_name(sname.get<std::string>());
                                }
                            }
                            if (out_j.contains("remove_statuses")) {
                                for (const auto& sname : out_j["remove_statuses"]) {
                                    const auto sn = sname.get<std::string>();
                                    if (sn == "all_negative") out.remove_all_negative = true;
                                    else out.remove_statuses |= status_from_name(sn);
                                }
                            }
                            if (out_j.contains("skill_hints") && out_j["skill_hints"].is_array()) {
                                for (const auto& sh_j : out_j["skill_hints"]) {
                                    if (!sh_j.is_object()) continue;
                                    EventSkillHint sh;
                                    sh.skill_id = sh_j.value("skill_id", 0);
                                    sh.name = sh_j.value("name", std::string{});
                                    sh.level = sh_j.value("level", 1);
                                    out.skill_hints.push_back(std::move(sh));
                                }
                            }
                            opt.outcomes.push_back(std::move(out));
                        }
                    }
                    ctx.options.push_back(std::move(opt));
                }
            } else if (!ctx.event_id.empty()) {
                if (const EventContext* found = db.find_event(ctx.event_id)) {
                    ctx = *found;
                }
            }
        }

        auto parse_skill_values = [](const nlohmann::json& sv, EventContext& dst) {
            if (!sv.is_object()) return;
            for (auto it = sv.begin(); it != sv.end(); ++it) {
                if (!it.value().is_number()) continue;
                const std::string& key = it.key();
                const double val = it.value().get<double>();
                bool all_digits = !key.empty();
                int sid = 0;
                for (unsigned char ch : key) {
                    if (ch < '0' || ch > '9' || sid > 100000000) {
                        all_digits = false;
                        break;
                    }
                    sid = sid * 10 + (ch - '0');
                }
                if (all_digits && sid > 0) {
                    dst.skill_values_by_id[sid] = val;
                } else {
                    dst.skill_values_by_name[key] = val;
                }
            }
        };
        if (request.contains("goal") && request["goal"].is_object() && request["goal"].contains("skill_values")) {
            parse_skill_values(request["goal"]["skill_values"], ctx);
        }
        if (request.contains("event_context") && request["event_context"].is_object() &&
            request["event_context"].contains("skill_values")) {
            parse_skill_values(request["event_context"]["skill_values"], ctx);
        }

        const EventEvalResult res = StochasticMcts<UraScenario>::evaluate_event(state, extra, ctx, goal, cfg, db);
        nlohmann::json opts_j = nlohmann::json::array();
        for (const auto& o : res.options) {
            opts_j.push_back({
                {"index", o.index},
                {"label", o.label},
                {"score_mean", o.score_mean},
                {"score_std", o.score_std},
                {"risk_adjusted_score", o.risk_adjusted_score},
                {"skill_bonus", o.skill_bonus}
            });
        }
        return {
            {"scenario", "ura"},
            {"best_option_index", res.best_option_index},
            {"latency_ms", res.latency_ms},
            {"options", std::move(opts_j)}
        };
    }
};

}  // namespace

void UraScenario::init_extra(BaseState& s, ExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    extra = ExtraState{};
    for (int i = 0; i < 6; ++i) {
        if (s.persons[i].kind == PERSON_SCENARIO_FRIEND && s.persons[i].card.card_id == db.ura.tazuna.card_id) {
            extra.tazuna_card_idx = static_cast<int8_t>(i);
            break;
        }
    }
    distribute_cards(s, db, rng, true);
    calculate_training(s, extra, db);
}

void UraScenario::legal_actions(
    const BaseState& s,
    const ExtraState& extra,
    const GameDatabase& db,
    ActionList& out) noexcept {
    out.clear();
    if (is_terminal(s, extra) || s.is_mandatory_race_turn) return;

    for (int t = 0; t < 5; ++t) {
        out.push_back(Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), 0});
    }
    out.push_back(Action{ACT_REST, 0});

    if (!is_summer_camp(s.turn, db.constants)) {
        out.push_back(Action{ACT_OUTING, 0});
        if (has_negative_status(s.statuses)) {
            out.push_back(Action{ACT_INFIRMARY, 0});
        }
        if (s.turn >= 13 && s.turn < db.constants.career_turns) {
            const int best_race = db.best_race_index_at_turn(s.turn, s.fans, s.is_dirt_uma);
            if (best_race >= 0) {
                out.push_back(Action{ACT_RACE, static_cast<int16_t>(best_race)});
            }
        }
    }
}

void UraScenario::calculate_training(BaseState& s, ExtraState& extra, const GameDatabase& db) noexcept {
    (void)extra;
    const auto eff_lv = effective_ura_levels(s, db);
    calculate_standard_training(
        s,
        db.ura.training_basic_values,
        db.ura.fail_rate_basic,
        eff_lv,
        true,
        db);
}

void UraScenario::step(BaseState& s, ExtraState& extra, Action action, const GameDatabase& db, Rng& rng) noexcept {
    if (is_terminal(s, extra)) return;
    const CoreConstants& c = db.constants;

    if (action.is_training()) {
        const int t = static_cast<int>(action.kind);
        s.consecutive_races = 0;
        const bool slacked = (s.statuses & STATUS_SLACKER) != 0 && rng.bernoulli(c.slacker_skip_prob);
        if (!slacked) {
            if (rng.next_int(100) < s.train_fail_rate[t]) {
                apply_training_failure(s, t, c, rng);
            } else {
                apply_training_success_common(s, t, c, rng);
                s.facility_train_counts[t]++;
                update_facility_level(s, t, db.ura);

                if (extra.tazuna_card_idx >= 0) {
                    for (int a = 0; a < 5; ++a) {
                        if (s.distribution[t][a] == extra.tazuna_card_idx) {
                            handle_tazuna_click(s, extra, db, rng);
                            break;
                        }
                    }
                }
            }
        }
    } else if (action.kind == ACT_REST) {
        s.consecutive_races = 0;
        apply_rest(s, c, rng);
    } else if (action.kind == ACT_OUTING) {
        s.consecutive_races = 0;
        if (extra.tazuna_card_idx >= 0 &&
            s.persons[extra.tazuna_card_idx].friend_stage >= 2 &&
            s.friend_outing_used < 5) {
            handle_tazuna_outing(s, extra, db, rng);
        } else {
            apply_normal_outing(s, c, rng);
        }
    } else if (action.kind == ACT_INFIRMARY) {
        s.consecutive_races = 0;
        apply_infirmary(s, c);
    } else if (action.kind == ACT_RACE) {
        int race_idx = static_cast<int>(action.param);
        if (race_idx <= 0 || race_idx >= static_cast<int>(db.races.size())) {
            race_idx = db.best_race_index_at_turn(s.turn, s.fans, s.is_dirt_uma);
        }
        if (race_idx >= 0) {
            const RaceData& race = db.races[race_idx];
            const int bucket = GameDatabase::optional_grade_bucket(race.grade_name);
            const OptionalRaceReward& rwd = db.ura.optional_rewards[bucket];
            apply_race_reward(s, rwd.all_stats, rwd.skill_pt, race.fans_1st);
            add_energy(s, rwd.energy);
            if (rng.bernoulli(0.10)) add_mood(s, 1);
            extra.optional_races_won++;
            s.consecutive_races++;
        } else {
            apply_rest(s, c, rng);
        }
    }

    advance_turn(s, extra, db, rng);
}

bool UraScenario::is_terminal(const BaseState& s, const ExtraState& extra) noexcept {
    (void)extra;
    return s.turn >= s.total_turns;
}

std::size_t UraScenario::encode_tensor(
    const BaseState& s,
    const ExtraState& extra,
    const GameDatabase& db,
    std::span<float> out) noexcept {
    (void)db;
    constexpr std::size_t kDim = 24;
    if (out.size() < kDim) return kDim;
    std::size_t idx = 0;
    out[idx++] = static_cast<float>(s.turn) / 78.0f;
    for (int i = 0; i < 5; ++i) out[idx++] = static_cast<float>(s.stats[i]) / 1600.0f;
    out[idx++] = static_cast<float>(s.skill_pt) / 3000.0f;
    out[idx++] = static_cast<float>(s.energy) / 120.0f;
    out[idx++] = static_cast<float>(s.max_energy) / 120.0f;
    out[idx++] = static_cast<float>(s.mood) / 5.0f;
    out[idx++] = static_cast<float>(s.fans) / 300000.0f;
    for (int i = 0; i < 5; ++i) out[idx++] = static_cast<float>(s.facility_levels[i]) / 4.0f;
    for (int i = 0; i < 6; ++i) out[idx++] = static_cast<float>(s.persons[i].bond) / 100.0f;
    out[idx++] = extra.tazuna_card_idx >= 0 ? static_cast<float>(s.friend_outing_used) / 5.0f : 0.0f;
    out[idx++] = has_negative_status(s.statuses) ? 1.0f : 0.0f;
    return idx;
}

nlohmann::json UraScenario::extra_to_json(const ExtraState& extra) {
    return {
        {"tazuna_card_idx", extra.tazuna_card_idx},
        {"ura_completed", extra.ura_completed},
        {"optional_races_won", extra.optional_races_won}
    };
}

bool UraScenario::extra_from_json(const nlohmann::json& j, ExtraState& extra) {
    if (!j.is_object()) return false;
    extra.tazuna_card_idx = static_cast<int8_t>(j.value("tazuna_card_idx", static_cast<int>(extra.tazuna_card_idx)));
    extra.ura_completed = j.value("ura_completed", extra.ura_completed);
    extra.optional_races_won = static_cast<uint8_t>(j.value("optional_races_won", static_cast<int>(extra.optional_races_won)));
    return true;
}

bool build_ura_state_from_json(
    const nlohmann::json& req,
    const GameDatabase& db,
    BaseState& state,
    UraExtraState& extra) {
    int uma_id = 100101;
    int uma_stars = 3;
    std::array<int, 6> card_ids = {30028, 30021, 30016, 30010, 30037, 30011};
    std::array<int, 6> card_lbs = {4, 4, 4, 4, 4, 4};
    std::array<int, 5> inh_blue = {9, 0, 9, 0, 0};
    std::array<int16_t, 6> inh_extra = {30, 20, 30, 10, 10, 100};

    json_helpers::parse_uma_and_deck_init(req, uma_id, uma_stars, card_ids, card_lbs, inh_extra);

    Rng rng(12345);
    if (!init_ura_game(state, extra, db, rng, uma_id, uma_stars, card_ids, card_lbs, inh_blue, inh_extra)) {
        return false;
    }

    json_helpers::apply_uma_overrides_from_json(req, db, state);

    if (req.contains("state") && req["state"].is_object()) {
        const auto& st = req["state"];
        json_helpers::apply_common_state_from_json(st, state, extra.tazuna_card_idx);
        if (st.contains("facility_levels") && st["facility_levels"].size() == 5) {
            for (int i = 0; i < 5; ++i) {
                const int lv = std::clamp(st["facility_levels"][i].get<int>() - 1, 0, 4);
                state.facility_levels[i] = static_cast<int8_t>(lv);
                state.facility_train_counts[i] = static_cast<int8_t>(db.ura.facility_upgrade_thresholds[lv]);
            }
        }
        if (st.contains("scenario_extra")) {
            UraScenario::extra_from_json(st["scenario_extra"], extra);
        }
        state.is_mandatory_race_turn = state.is_mandatory_race_at(state.turn);
        UraScenario::calculate_training(state, extra, db);
    }
    return true;
}

bool init_ura_game(
    BaseState& s,
    UraExtraState& extra,
    const GameDatabase& db,
    Rng& rng,
    int uma_id,
    int uma_stars,
    const std::array<int, 6>& card_ids,
    const std::array<int, 6>& card_lbs,
    const std::array<int, 5>& inheritance_blue,
    const std::array<int16_t, 6>& inheritance_extra) {
    if (!init_base_state(
            s, db, uma_id, uma_stars, card_ids, card_lbs,
            inheritance_blue, inheritance_extra, db.ura.stat_caps_internal)) {
        return false;
    }
    UraScenario::init_extra(s, extra, db, rng);
    return true;
}

std::unique_ptr<IScenarioEngine> make_ura_engine() {
    return std::make_unique<UraScenarioEngine>();
}

void register_ura_engine(EngineRegistry& registry) {
    registry.register_engine("ura", []() { return make_ura_engine(); });
}

}  // namespace uma
