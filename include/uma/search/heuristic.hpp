#pragma once

#include "uma/core/core_rules.hpp"
#include "uma/core/database.hpp"
#include "uma/core/rng.hpp"
#include "uma/core/scenario_concept.hpp"
#include "uma/core/state.hpp"
#include "uma/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace uma {

struct RolloutResult {
    double score = 0.0;
    std::array<int, 5> final_raw_stats = {0, 0, 0, 0, 0};
    int final_skill_pt = 0;
    double residual_var = 0.0;
};

template <ScenarioConcept Scenario>
class HeuristicPolicy {
public:
    using ExtraState = typename Scenario::ExtraState;
    using ActionList = typename Scenario::ActionList;

    static double score_stat_pt_delta(
        const BaseState& s,
        const std::array<int, 5>& delta_stats,
        int delta_pt,
        const GoalConfig& goal,
        const GameDatabase& db) noexcept {
        const CoreConstants& c = db.constants;
        if (goal.mode == GoalMode::Rating) {
            const int table_max = static_cast<int>(c.stat_rating_table.size()) - 1;
            double v = 0.0;
            for (int i = 0; i < 5; ++i) {
                if (delta_stats[i] == 0) continue;
                const int cur = std::clamp(static_cast<int>(s.stats[i]), 0, std::min(table_max, static_cast<int>(s.stat_caps[i])));
                const int nxt = std::clamp(cur + delta_stats[i], 0, std::min(table_max, static_cast<int>(s.stat_caps[i])));
                v += static_cast<double>(c.stat_rating_table[nxt] - c.stat_rating_table[cur]);
            }
            const double pt_rate = (s.statuses & STATUS_FAST_LEARNER) != 0
                ? c.pt_score_rate_fast_learner
                : c.pt_score_rate_default;
            v += pt_rate * static_cast<double>(delta_pt);
            return v;
        }

        double v = 0.0;
        for (int i = 0; i < 5; ++i) {
            if (delta_stats[i] == 0) continue;
            const int cur_cap = std::min(static_cast<int>(s.stats[i]), static_cast<int>(s.stat_caps[i]));
            const int nxt_cap = std::min(static_cast<int>(s.stats[i]) + delta_stats[i], static_cast<int>(s.stat_caps[i]));
            const int raw_cur = internal_to_raw_stat(cur_cap);
            const int raw_nxt = internal_to_raw_stat(nxt_cap);
            const int target = goal.stat_targets[i];
            auto eval_1d = [&](int r) -> double {
                if (r <= target) return static_cast<double>(r) * goal.weights_below_target[i];
                return static_cast<double>(target) * goal.weights_below_target[i] +
                       static_cast<double>(r - target) * goal.weights_above_target[i];
            };
            v += (eval_1d(raw_nxt) - eval_1d(raw_cur)) * 3.0;
        }
        v += static_cast<double>(delta_pt) * goal.skill_pt_weight * 3.0;
        return v;
    }

    static double marginal_energy_value(int energy, int max_energy) noexcept {
        if (energy < 35) return 7.5;
        if (energy < 55) return 5.5;
        if (energy < 75) return 3.5;
        if (energy < max_energy - 5) return 2.0;
        return 0.5;
    }

    static double score_action(
        const BaseState& s,
        const ExtraState& extra,
        Action a,
        const GoalConfig& goal,
        const GameDatabase& db) noexcept {
        (void)extra;
        const CoreConstants& c = db.constants;
        const double remaining_ratio = static_cast<double>(std::max(1, s.total_turns - s.turn)) /
                                       static_cast<double>(s.total_turns);
        const double energy_unit = marginal_energy_value(s.energy, s.max_energy);

        if (a.is_training()) {
            const int t = static_cast<int>(a.kind);
            std::array<int, 5> ds{};
            for (int i = 0; i < 5; ++i) {
                ds[i] = ((i == STAT_SPD) && (s.statuses & STATUS_SLOW_METABOLISM) != 0) ? 0 : s.train_value[t][i];
            }
            const int dpt = s.train_value[t][STAT_PT];
            double gain_val = score_stat_pt_delta(s, ds, dpt, goal, db);

            // Bond & hint & friend unlock incentives
            double bond_val = 0.0;
            bool has_hint = false;
            for (int slot = 0; slot < 5; ++slot) {
                const int pid = s.distribution[t][slot];
                if (pid < 0) break;
                const PersonState& p = s.persons[pid];
                if (p.kind == PERSON_SUPPORT_CARD) {
                    if (p.bond < c.shining_bond_threshold) {
                        bond_val += 40.0 * remaining_ratio;
                    }
                    if (p.is_hint) has_hint = true;
                } else if (p.kind == PERSON_SCENARIO_FRIEND) {
                    if (p.friend_stage == 0) bond_val += 120.0 * remaining_ratio;
                    else if (p.friend_stage == 1) bond_val += 55.0 * remaining_ratio;
                    else if (p.bond < 60) bond_val += 25.0 * remaining_ratio;
                } else if (p.kind == PERSON_DIRECTOR && p.bond < c.fan_fest_director_bond) {
                    bond_val += 14.0 * remaining_ratio;
                }
            }
            if (has_hint) bond_val += 22.0;

            // Energy delta value (positive for Wit, negative cost for others)
            const int de = s.train_energy[t];
            double energy_val = 0.0;
            if (de >= 0) {
                const int eff_gain = std::min(de, static_cast<int>(s.max_energy) - static_cast<int>(s.energy));
                energy_val = static_cast<double>(eff_gain) * energy_unit;
            } else {
                energy_val = static_cast<double>(de) * energy_unit;
            }

            // Early facility leveling bonus
            const double lv_val = (s.facility_levels[t] < 4) ? 14.0 * remaining_ratio : 0.0;

            const double p_fail = static_cast<double>(s.train_fail_rate[t]) * 0.01;
            const double fail_penalty = (s.train_fail_rate[t] >= 20) ? 260.0 : 120.0;
            const double success_val = gain_val + bond_val + energy_val + lv_val;
            return (1.0 - p_fail) * success_val - p_fail * fail_penalty;
        }

        if (a.kind == ACT_REST) {
            if (is_summer_camp(s.turn, c)) {
                const int eff_gain = std::min(c.summer_rest_energy, static_cast<int>(s.max_energy) - static_cast<int>(s.energy));
                const double mood_val = (s.mood < 5) ? 45.0 : 0.0;
                return static_cast<double>(eff_gain) * energy_unit + mood_val - 20.0;
            }
            const int space = static_cast<int>(s.max_energy) - static_cast<int>(s.energy);
            if (space <= 12) return -150.0;
            const double exp_gain =
                c.rest_well_prob * std::min(c.rest_well_energy, space) +
                c.rest_normal_prob * std::min(c.rest_normal_energy, space) +
                (1.0 - c.rest_well_prob - c.rest_normal_prob) * std::min(c.rest_sleep_energy, space);
            return exp_gain * energy_unit - 25.0;
        }

        if (a.kind == ACT_OUTING) {
            if (s.friend_card_idx >= 0 &&
                s.persons[s.friend_card_idx].friend_stage >= 2 &&
                s.friend_outing_used < 5) {
                const int stage1 = s.friend_outing_used + 1;
                const int space = static_cast<int>(s.max_energy) - static_cast<int>(s.energy);
                const double exp_e = std::min(static_cast<int>(35 * s.friend_recovery_mult), space);
                const double mood_val = (s.mood < 5) ? 55.0 : 0.0;
                const double cure_val = (has_negative_status(s.statuses) && (stage1 == 2 || stage1 == 4)) ? 140.0 : 0.0;
                return exp_e * energy_unit + mood_val + cure_val + 40.0;
            }
            const double mood_val = (s.mood <= 2) ? 95.0 : (s.mood == 3) ? 55.0 : (s.mood == 4) ? 20.0 : -40.0;
            const int space = static_cast<int>(s.max_energy) - static_cast<int>(s.energy);
            return mood_val + std::min(5, space) * energy_unit;
        }

        if (a.kind == ACT_INFIRMARY) {
            if (!has_negative_status(s.statuses)) return -500.0;
            const int space = static_cast<int>(s.max_energy) - static_cast<int>(s.energy);
            double urgency = 180.0;
            if ((s.statuses & (STATUS_SLACKER | STATUS_NIGHT_OWL | STATUS_SLOW_METABOLISM)) != 0) {
                urgency += 120.0 * remaining_ratio;
            }
            return urgency + std::min(c.infirmary_energy, space) * energy_unit;
        }

        if (a.kind == ACT_RACE) {
            const int ridx = static_cast<int>(a.param);
            if (ridx < 0 || ridx >= static_cast<int>(db.races.size())) return -200.0;
            const RaceData& r = db.races[ridx];
            const int bucket = GameDatabase::optional_grade_bucket(r.grade_name);
            const OptionalRaceReward& rwd = db.ura.optional_rewards[bucket];
            const double mult = 1.0 + 0.01 * s.race_bonus_sum;
            const int sg = static_cast<int>(std::floor(mult * rwd.all_stats));
            const int pg = static_cast<int>(std::floor(mult * rwd.skill_pt));
            const std::array<int, 5> ds = {sg, sg, sg, sg, sg};
            double val = score_stat_pt_delta(s, ds, pg, goal, db);
            val += static_cast<double>(rwd.energy) * energy_unit;

            // Fan threshold awareness for unique skill upgrades
            const int next_req = (s.turn < 49)
                ? (s.is_dirt_uma ? c.valentine_fans_dirt : c.valentine_fans_turf)
                : (s.turn < 70)
                    ? (s.is_dirt_uma ? c.christmas_fans_dirt : c.christmas_fans_turf)
                    : 0;
            if (next_req > 0 && s.fans < next_req && r.grade <= 300) {
                val += 55.0;
            } else {
                val -= 35.0;
            }
            return val;
        }

        return -1000.0;
    }

    static void score_actions(
        const BaseState& s,
        const ExtraState& extra,
        const ActionList& actions,
        const GoalConfig& goal,
        const GameDatabase& db,
        std::array<double, ActionList::capacity()>& out_scores) noexcept {
        for (std::size_t i = 0; i < actions.size(); ++i) {
            out_scores[i] = score_action(s, extra, actions[i], goal, db);
        }
    }

    static Action pick_action(
        const BaseState& s,
        const ExtraState& extra,
        const GoalConfig& goal,
        const GameDatabase& db,
        Rng& rng) noexcept {
        ActionList actions;
        Scenario::legal_actions(s, extra, db, actions);
        if (actions.empty()) return Action{ACT_REST, 0};

        std::array<double, ActionList::capacity()> scores{};
        score_actions(s, extra, actions, goal, db, scores);

        int best_idx = 0;
        double best_score = -1e18;
        for (std::size_t i = 0; i < actions.size(); ++i) {
            // Tiny tie-breaker jitter so identical scores don't bias rigidly
            const double sc = scores[i] + rng.next_double() * 1e-4;
            if (sc > best_score) {
                best_score = sc;
                best_idx = static_cast<int>(i);
            }
        }
        return actions[best_idx];
    }

    static RolloutResult rollout_to_end(
        BaseState s,
        ExtraState extra,
        const GoalConfig& goal,
        const GameDatabase& db,
        Rng& rng) noexcept {
        while (!Scenario::is_terminal(s, extra)) {
            const Action a = pick_action(s, extra, goal, db, rng);
            Scenario::step(s, extra, a, db, rng);
        }
        RolloutResult res;
        res.score = evaluate_final_score(s, goal, db);
        for (int i = 0; i < 5; ++i) {
            const int capped = std::min(static_cast<int>(s.stats[i]), static_cast<int>(s.stat_caps[i]));
            res.final_raw_stats[i] = internal_to_raw_stat(capped);
        }
        res.final_skill_pt = s.skill_pt;
        return res;
    }
};

}  // namespace uma
