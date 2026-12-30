// U.A.F. Ready GO! Scenario Static Module Implementation.
// UAF game mechanics, consultation rules, heat buffs, competition checks, and heuristic
// valuation are referenced from hzyhhzy/UmaAi (UAF branch, MIT License);
// see THIRD_PARTY_NOTICES.md for full attribution.

#include "uma/scenarios/uaf/uaf_scenario.hpp"
#include "uma/core/core_rules.hpp"
#include "uma/core/json_helpers.hpp"
#include "uma/core/support_card_effect.hpp"
#include "uma/nn/evaluator.hpp"
#include "uma/search/mcts.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace uma {

namespace {

constexpr std::array<int8_t, 10> kConsultFrom = {-1, 0, 0, 1, 1, 2, 2, -1, -1, -1};
constexpr std::array<int8_t, 10> kConsultTo   = {-1, 1, 2, 0, 2, 0, 1,  0,  1,  2};
constexpr std::array<int8_t, 10> kConsultCost = { 0, 1, 1, 1, 1, 1, 1,  2,  2,  2};

int uaf_competition_finished_num(const BaseState& s, const UafScenarioData& uaf) noexcept {
    int count = 0;
    for (int i = 0; i < 5; ++i) {
        if (s.turn > uaf.competitions[i].turn) {
            count++;
        }
    }
    return count;
}

void uaf_check_new_heat_buffs(UafExtraState& extra, const UafScenarioData& uaf) noexcept {
    const int step = std::max(1, uaf.heat_buff_level_step);
    for (int c = 0; c < 3; ++c) {
        int lv_total = 0;
        for (int t = 0; t < 5; ++t) {
            lv_total += extra.sport_levels[c][t];
        }
        extra.color_level_total[c] = static_cast<int16_t>(lv_total);
        const int buff_total = lv_total / step;
        const int buff_used = extra.heat_buff_activated[c];
        if (buff_total > buff_used) {
            extra.heat_buff_charges[c] = static_cast<int8_t>(
                extra.heat_buff_charges[c] + uaf.heat_buff_charges_per_trigger * (buff_total - buff_used));
            extra.heat_buff_activated[c] = static_cast<int8_t>(buff_total);
        } else if (buff_total < buff_used) {
            extra.heat_buff_activated[c] = static_cast<int8_t>(buff_total);
        }
    }
}

void uaf_distribute_turn(BaseState& s, UafExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    Rng card_rng = rng.split();
    Rng color_rng = rng.split();
    uaf_refresh_persistent_derived(s, extra, db);
    const bool yellow_active = extra.heat_buff_charges[UAF_YELLOW] > 0;
    distribute_cards(s, db, card_rng, !yellow_active);

    if (!s.is_mandatory_race_turn && s.turn < s.total_turns) {
        if (yellow_active) {
            for (int t = 0; t < 5; ++t) {
                for (int h = 0; h < 5; ++h) {
                    const int pid = s.distribution[t][h];
                    if (pid < 0) break;
                    if (pid < 6 && s.persons[pid].kind == PERSON_SUPPORT_CARD) {
                        s.persons[pid].is_hint = true;
                    }
                }
            }
        }
        for (int t = 0; t < 5; ++t) {
            extra.turn_colors[t] = static_cast<int8_t>(color_rng.next_int(3));
        }
    }
    UafScenario::calculate_training(s, extra, db);
}

void uaf_run_competition(BaseState& s, UafExtraState& extra, int comp_idx, const GameDatabase& db) noexcept {
    const UafScenarioData& uaf = db.uaf;
    const UafCompetitionConfig& cfg = uaf.competitions[comp_idx];
    extra.consultations_left = static_cast<int8_t>(uaf.consultations_per_period);

    int win_count = 0;
    for (int c = 0; c < 3; ++c) {
        for (int t = 0; t < 5; ++t) {
            if (extra.sport_levels[c][t] >= cfg.required_level) {
                extra.set_won(comp_idx, c, t);
                win_count++;
            }
        }
    }

    int stat_gain = (win_count >= 12) ? cfg.base_stat_12plus : cfg.base_stat_under12;
    const int pt_gain = (win_count >= 12) ? cfg.pt_12plus : cfg.pt_under12;
    if (win_count >= 12) {
        add_bond(s, 6, 5, db.constants);
    }
    if (extra.is_link_uma) {
        stat_gain += uaf.competition_link_uma_stat_bonus;
    }
    add_all_stats(s, stat_gain);
    s.skill_pt = static_cast<int16_t>(s.skill_pt + pt_gain);

    if (win_count == 15) {
        add_mood(s, uaf.competition_perfect_mood);
        add_energy(s, uaf.competition_perfect_energy);
    }
}

void handle_ryoka_click(BaseState& s, const UafExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    if (extra.ryoka_card_idx < 0 || extra.ryoka_card_idx >= 6) return;
    PersonState& ry = s.persons[extra.ryoka_card_idx];
    const CoreConstants& c = db.constants;
    const double eff = s.friend_effect_mult;
    const double rec = s.friend_recovery_mult;

    if (ry.friend_stage == 0) {
        ry.friend_stage = 1;
        s.max_energy = static_cast<int8_t>(std::min(c.hard_max_energy, static_cast<int>(s.max_energy) + 4));
        add_stat(s, STAT_SPD, static_cast<int>(5 * eff));
        add_stat(s, STAT_WIT, static_cast<int>(5 * eff));
        add_bond(s, extra.ryoka_card_idx, 10, c);
        add_mood(s, 1);
    } else if (rng.bernoulli(db.uaf.ryoka.click_event_prob)) {
        add_bond(s, extra.ryoka_card_idx, 5, c);
        add_energy(s, static_cast<int>(7 * rec));
        if (rng.bernoulli(0.10)) add_mood(s, 1);
    }
}

void handle_ryoka_outing(BaseState& s, UafExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    const CoreConstants& c = db.constants;
    const int stage0 = s.friend_outing_used;  // 0..4
    const double rec = s.friend_recovery_mult;
    const double eff = s.friend_effect_mult;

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
                s.skill_pt = static_cast<int16_t>(s.skill_pt + 72);
            } else {
                add_energy(s, static_cast<int>(35 * rec));
                add_stat(s, STAT_SPD, static_cast<int>(15 * eff));
                s.skill_pt = static_cast<int16_t>(s.skill_pt + 40);
            }
            break;
    }

    if (extra.ryoka_card_idx >= 0) {
        add_bond(s, extra.ryoka_card_idx, 5, c);
    }

    const int gain = db.uaf.ryoka.outing_all_sport_level_gain;
    const int max_lv = db.uaf.max_sport_level;
    for (int col = 0; col < 3; ++col) {
        for (int t = 0; t < 5; ++t) {
            extra.sport_levels[col][t] = static_cast<int8_t>(
                std::min(max_lv, static_cast<int>(extra.sport_levels[col][t]) + gain));
        }
    }
    s.friend_outing_used++;
}

void resolve_turn_events(BaseState& s, UafExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    const CoreConstants& c = db.constants;
    const UafScenarioData& uaf = db.uaf;

    uaf_check_new_heat_buffs(extra, uaf);

    if (s.is_mandatory_race_turn) {
        if (s.turn < c.career_turns) {
            apply_race_reward(s, db.ura.career_race_all_stats, db.ura.career_race_skill_pt, 5000);
            add_bond(s, 6, db.ura.career_race_director_bond, c);
        } else {
            for (int i = 0; i < 3; ++i) {
                if (s.turn == db.ura.ura_finale_races[i].turn) {
                    apply_race_reward(
                        s,
                        db.ura.ura_finale_races[i].all_stats,
                        db.ura.ura_finale_races[i].skill_pt,
                        10000);
                    break;
                }
            }
        }
        extra.last_turn_not_train = true;
        s.consecutive_races++;
    }

    if (s.turn == 11) {
        extra.consultations_left = static_cast<int8_t>(uaf.consultations_per_period);
    } else if (s.turn == 23) {
        uaf_run_competition(s, extra, 0, db);
        if (extra.ryoka_card_idx >= 0 && s.persons[extra.ryoka_card_idx].friend_stage >= 2) {
            s.max_energy = static_cast<int8_t>(std::min(c.hard_max_energy, static_cast<int>(s.max_energy) + 4));
            add_energy(s, static_cast<int>(10 * s.friend_recovery_mult));
            add_mood(s, 1);
            add_stat(s, STAT_SPD, static_cast<int>(10 * s.friend_effect_mult));
            add_bond(s, extra.ryoka_card_idx, 5, c);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + 40);
        }
        if (static_cast<int>(s.max_energy) - static_cast<int>(s.energy) >= 20) {
            add_energy(s, 20);
        } else {
            add_all_stats(s, 5);
        }
    } else if (s.turn == 35) {
        uaf_run_competition(s, extra, 1, db);
    } else if (s.turn == 47) {
        uaf_run_competition(s, extra, 2, db);
        if (static_cast<int>(s.max_energy) - static_cast<int>(s.energy) >= 30) {
            add_energy(s, 30);
        } else {
            add_all_stats(s, 8);
        }
    } else if (s.turn == 59) {
        uaf_run_competition(s, extra, 3, db);
    } else if (s.turn == 65) {
        add_mood(s, 1);
        s.skill_pt = static_cast<int16_t>(s.skill_pt + 5);
    } else if (s.turn == 71) {
        uaf_run_competition(s, extra, 4, db);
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

    if (s.turn == db.ura.ura_finale_races[2].turn) {
        // Reporter finale bonus
        const int rbond = s.persons[7].bond;
        int tier = 0;
        for (int i = 1; i < 4; ++i) {
            if (rbond >= c.reporter_thresholds[i]) tier = i;
        }
        add_all_stats(s, c.reporter_finale_all_stats[tier]);
        s.skill_pt = static_cast<int16_t>(s.skill_pt + c.reporter_finale_skill_pt[tier]);

        // UAF 5-competition finale rewards
        bool all_15 = true;
        bool all_12_plus = true;
        for (int comp = 0; comp < 5; ++comp) {
            int wins = 0;
            for (int col = 0; col < 3; ++col) {
                for (int t = 0; t < 5; ++t) {
                    if (extra.has_won(comp, col, t)) wins++;
                }
            }
            if (wins < 15) all_15 = false;
            if (wins < 12) all_12_plus = false;
        }
        if (all_15) {
            add_all_stats(s, uaf.finale_all_15_stats);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + uaf.finale_all_15_pt);
        } else if (all_12_plus) {
            add_all_stats(s, uaf.finale_all_12_stats);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + uaf.finale_all_12_pt);
        } else {
            add_all_stats(s, uaf.finale_default_stats);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + uaf.finale_default_pt);
        }

        // Total sport level >= 1200 skill discount Pt bonus
        int total_sport_lv = 0;
        for (int col = 0; col < 3; ++col) {
            for (int t = 0; t < 5; ++t) {
                total_sport_lv += extra.sport_levels[col][t];
            }
        }
        s.skill_pt = static_cast<int16_t>(
            s.skill_pt + (total_sport_lv >= 1200 ? uaf.finale_total_lv_1200_pt : uaf.finale_total_lv_under_1200_pt));

        // Ryoka finale fixed event
        if (extra.ryoka_card_idx >= 0 && s.persons[extra.ryoka_card_idx].friend_stage >= 2) {
            const int base_stat = (s.friend_outing_used >= 5) ? 30 : 25;
            const int base_pt = (s.friend_outing_used >= 5) ? 45 : 35;
            add_stat(s, STAT_SPD, static_cast<int>(base_stat * s.friend_effect_mult));
            add_stat(s, STAT_WIT, static_cast<int>(base_stat * s.friend_effect_mult));
            s.skill_pt = static_cast<int16_t>(s.skill_pt + static_cast<int>(base_pt * s.friend_effect_mult));
        }

        // Epilogue completion bonus
        add_all_stats(s, 5);
        s.skill_pt = static_cast<int16_t>(s.skill_pt + 30);
    }

    if (s.turn < c.career_turns) {
        if (extra.ryoka_card_idx >= 0) {
            PersonState& ry = s.persons[extra.ryoka_card_idx];
            if (ry.friend_stage == 1) {
                const double unlock_p = (ry.bond >= uaf.ryoka.high_bond_threshold)
                    ? uaf.ryoka.unlock_prob_high_bond
                    : uaf.ryoka.unlock_prob_low_bond;
                if (rng.bernoulli(unlock_p)) {
                    ry.friend_stage = 2;
                    s.max_energy = static_cast<int8_t>(std::min(c.hard_max_energy, static_cast<int>(s.max_energy) + 4));
                    add_energy(s, static_cast<int>(20 * s.friend_recovery_mult));
                    add_mood(s, 1);
                    add_bond(s, extra.ryoka_card_idx, 5, c);
                }
            }
        }
        apply_generic_random_events(s, c, rng);
        apply_negative_status_ticks(s, c, rng);
    }
}

void advance_turn_to_afterstate(BaseState& s, UafExtraState& extra, const GameDatabase& db, Rng& event_rng) noexcept {
    while (s.turn < s.total_turns) {
        resolve_turn_events(s, extra, db, event_rng);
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
    uaf_refresh_persistent_derived(s, extra, db);
}

// Heuristic scoring helpers for UAF
double uaf_score_stat_pt_delta(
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

double uaf_marginal_energy_value(int energy, int max_energy) noexcept {
    if (energy < 35) return 7.5;
    if (energy < 55) return 5.5;
    if (energy < 75) return 3.5;
    if (energy < max_energy - 5) return 2.0;
    return 0.5;
}

double uaf_consult_cost(const BaseState& s, const UafExtraState& extra_after, int num_cost) noexcept {
    if (num_cost <= 0) return 0.0;
    static constexpr double kRemainTable[3][12] = {
        {0, 5, 7, 8, 9, 10, 11, 11, 12, 12, 12, 12},
        {0, 2, 5, 6, 7,  7,  8,  8,  9,  9, 10, 10},
        {0, 0, 2, 5, 5,  6,  6,  7,  7,  7,  8,  8}
    };
    const int next_refresh = std::min<int>(s.total_turns, (s.turn / 12 + 1) * 12);
    int train_turns_left = 0;
    for (int t = s.turn; t < next_refresh; ++t) {
        if (!s.is_mandatory_race_at(t)) train_turns_left++;
    }
    const int t_idx = std::clamp(train_turns_left - 1, 0, 11);
    // extra_after.consultations_left was already decremented by num_cost in uaf_apply_consult().
    // Recover pre-consult count so 1->0, 2->0, and 3->1 pay full marginal opportunity cost.
    const int rem_before = std::clamp<int>(static_cast<int>(extra_after.consultations_left) + num_cost, 0, 3);
    double cost = 0.0;
    for (int i = 1; i <= std::min(num_cost, rem_before); ++i) {
        cost += 40.0 * kRemainTable[rem_before - i][t_idx];
    }
    const bool has_red_or_blue_heat =
        extra_after.heat_buff_charges[UAF_RED] > 0 || extra_after.heat_buff_charges[UAF_BLUE] > 0;
    if (has_red_or_blue_heat) {
        cost *= 0.80;
    } else if (s.turn >= 12 && train_turns_left >= 4) {
        cost *= 1.15;
    }
    return cost;
}

int uaf_unbonded_card_count(const BaseState& s, const CoreConstants& c) noexcept {
    int count = 0;
    for (int i = 0; i < 6; ++i) {
        if (s.persons[i].kind == PERSON_SUPPORT_CARD && s.persons[i].bond < c.shining_bond_threshold) {
            count++;
        }
    }
    return count;
}

bool uaf_is_pre_burst_turn(int turn) noexcept {
    return (turn >= 33 && turn <= 35) || (turn >= 57 && turn <= 59) || (turn >= 69 && turn <= 71);
}

int uaf_remaining_train_turns_late(const BaseState& s) noexcept {
    if (s.turn < 70) return 99;
    int rem = 0;
    for (int tr = s.turn; tr < s.total_turns; ++tr) {
        if (!s.is_mandatory_race_at(tr)) rem++;
    }
    return rem;
}

double uaf_level_gain_value(
    const BaseState& s,
    const UafExtraState& extra,
    int train_idx,
    const GameDatabase& db) noexcept {
    const int color = extra.turn_colors[train_idx];
    const bool has_t1 = s.turn < 72;
    const bool has_t2 = s.turn < 60;
    int rem_turn = (s.turn / 12 + 1) * 12 - s.turn - 1;
    if (s.turn < 12) rem_turn += 12;
    const int rem_turn2 = rem_turn + 12;
    const double f1 = 3.0 / (static_cast<double>(rem_turn) + 3.0);
    const double f2 = 3.0 / (static_cast<double>(rem_turn2) + 3.0);

    const int unbonded = uaf_unbonded_card_count(s, db.constants);
    const double bond_need = std::clamp(static_cast<double>(unbonded) / 5.0, 0.0, 1.0);
    const double progress = std::clamp(
        static_cast<double>(s.turn) / static_cast<double>(std::max<int>(1, s.total_turns)),
        0.0, 1.0);
    const double remaining_ratio = 1.0 - progress;

    int target_lv = std::clamp(10 * (s.turn / 12), 10, 50);
    const int target_lv2 = target_lv + 10;
    double base_lv_w = 6.0;
    if (s.turn < 24) {
        // Year 1: flip Yellow/Red base level weight to prioritize Yellow for early Heat/bond acceleration
        // while keeping competition deficit penalties below intact.
        base_lv_w = (color == UAF_RED) ? 4.0 : 6.0;
    } else {
        base_lv_w = (color == UAF_YELLOW) ? 4.0 : 6.0;
        if (color == UAF_YELLOW && extra.heat_buff_activated[UAF_YELLOW] == 0 && unbonded >= 3) {
            base_lv_w = 6.0;
        }
    }
    constexpr double kTargetFactor = 100.0;

    auto lv_eval = [&](int lv) -> double {
        lv = std::min(lv, db.uaf.max_sport_level);
        double v = base_lv_w * static_cast<double>(lv);
        if (has_t1 && lv < target_lv) {
            v -= kTargetFactor * f1 * (static_cast<double>(target_lv - lv) + 8.0 * f1);
        }
        if (has_t2 && lv < target_lv2) {
            v -= kTargetFactor * f2 * static_cast<double>(target_lv2 - lv);
        }
        return v;
    };

    double gain_val = 0.0;
    int lv_added = 0;
    for (int i = 0; i < 5; ++i) {
        if (extra.turn_colors[i] != color) continue;
        const int lv = extra.sport_levels[color][i];
        const int d = extra.train_level_gain[i];
        gain_val += lv_eval(lv + d) - lv_eval(lv);
        lv_added += std::max(0, std::min(db.uaf.max_sport_level - lv, d));
    }

    // Dynamic Heat buff 50-level threshold trigger bonus:
    // - Early game (unbonded cards): prioritize Yellow Heat for rapid bond acceleration.
    // - Mid/late game & pre-Summer/pre-URA: prioritize Red+Blue Heat alignment.
    const int step = std::max(1, db.uaf.heat_buff_level_step);
    const int before_triggers = extra.color_level_total[color] / step;
    const int after_triggers = (extra.color_level_total[color] + lv_added) / step;
    if (after_triggers > before_triggers) {
        double trig_val = 85.0;
        if (color == UAF_BLUE) {
            trig_val = 85.0 + 40.0 * progress;
        } else if (color == UAF_RED) {
            trig_val = 65.0 + 135.0 * progress;
        } else {
            trig_val = 45.0 + 125.0 * bond_need * remaining_ratio;
            if (s.turn < 24 && unbonded > 0) {
                const double red_trig_val = 65.0 + 135.0 * progress;
                trig_val = std::max(trig_val, red_trig_val);
            }
        }
        if (uaf_is_pre_burst_turn(s.turn) && (color == UAF_RED || color == UAF_BLUE)) {
            trig_val += 55.0;
            const int other_col = (color == UAF_RED) ? UAF_BLUE : UAF_RED;
            if (extra.heat_buff_charges[other_col] > 0) {
                trig_val += 35.0;
            }
        }
        gain_val += static_cast<double>(after_triggers - before_triggers) * trig_val;
    }
    return gain_val;
}

double uaf_ryoka_outing_level_bonus(const BaseState& s, const UafExtraState& extra) noexcept {
    if (s.turn >= 72) return 0.0;
    const bool has_t2 = s.turn < 60;
    int rem_turn = (s.turn / 12 + 1) * 12 - s.turn - 1;
    if (s.turn < 12) rem_turn += 12;
    const int rem_turn2 = rem_turn + 12;
    const double f1 = 300.0 / (static_cast<double>(rem_turn) + 3.0);
    const double f2 = 300.0 / (static_cast<double>(rem_turn2) + 3.0);
    const int target_lv = std::clamp(10 * (s.turn / 12), 10, 50);
    const int target_lv2 = target_lv + 10;

    double bonus = 0.0;
    for (int c = 0; c < 3; ++c) {
        for (int t = 0; t < 5; ++t) {
            const int lv = extra.sport_levels[c][t];
            if (lv == target_lv - 1) bonus += f1 * 0.8;
            if (lv < target_lv) bonus += f1 * 0.6;
            if (has_t2 && lv < target_lv2) bonus += f2 * 0.4;
        }
    }
    return bonus;
}

double score_uaf_action_after_consult(
    const BaseState& s,
    const UafExtraState& extra,
    Action a,
    int16_t xt_cost,
    const GoalConfig& goal,
    const GameDatabase& db) noexcept {
    const CoreConstants& c = db.constants;
    const double remaining_ratio = static_cast<double>(std::max(1, s.total_turns - s.turn)) /
                                   static_cast<double>(s.total_turns);
    const double progress = std::clamp(1.0 - remaining_ratio, 0.0, 1.0);
    const double energy_unit = uaf_marginal_energy_value(s.energy, s.max_energy);
    const bool bonus_eligible_turn = !s.is_mandatory_race_at(s.turn + 1) && s.turn <= 71;
    const double non_train_bonus = (!extra.last_turn_not_train && bonus_eligible_turn)
        ? 90.0 * remaining_ratio
        : 0.0;
    const bool wastes_non_train_bonus = extra.last_turn_not_train && bonus_eligible_turn;
    const double waste_penalty = wastes_non_train_bonus ? (90.0 * remaining_ratio + 30.0) : 0.0;

    if (a.is_training()) {
        const int t = static_cast<int>(a.kind);
        std::array<int, 5> ds{};
        for (int i = 0; i < 5; ++i) {
            ds[i] = ((i == STAT_SPD) && (s.statuses & STATUS_SLOW_METABOLISM) != 0) ? 0 : s.train_value[t][i];
        }
        const int dpt = s.train_value[t][STAT_PT];
        double gain_val = uaf_score_stat_pt_delta(s, ds, dpt, goal, db);

        // Sport level + heat buff trigger value
        gain_val += uaf_level_gain_value(s, extra, t, db);

        // Bond, hint (doubled on yellow heat buff), and Ryoka unlock priority
        double bond_val = 0.0;
        int hint_count = 0;
        for (int slot = 0; slot < 5; ++slot) {
            const int pid = s.distribution[t][slot];
            if (pid < 0) break;
            if (pid < 6 && s.persons[pid].kind == PERSON_SUPPORT_CARD && s.persons[pid].is_hint) {
                hint_count++;
            }
        }
        const double hint_prob = hint_count > 0 ? (1.0 / static_cast<double>(hint_count)) : 0.0;
        const double yellow_mult = (extra.heat_buff_charges[UAF_YELLOW] > 0) ? 2.0 : 1.0;

        for (int slot = 0; slot < 5; ++slot) {
            const int pid = s.distribution[t][slot];
            if (pid < 0) break;
            const PersonState& p = s.persons[pid];
            if (p.kind == PERSON_SUPPORT_CARD) {
                if (p.bond < c.shining_bond_threshold) {
                    bond_val += 40.0 * remaining_ratio;
                }
                if (p.is_hint) {
                    bond_val += 24.0 * hint_prob * yellow_mult;
                    if (p.bond < c.shining_bond_threshold) {
                        bond_val += 20.0 * remaining_ratio * hint_prob;
                    }
                }
            } else if (p.kind == PERSON_SCENARIO_FRIEND) {
                if (p.friend_stage == 0) bond_val += 140.0 * remaining_ratio;
                else if (p.bond < db.uaf.ryoka.high_bond_threshold) bond_val += 75.0 * remaining_ratio;
                else if (p.friend_stage == 1) bond_val += 45.0 * remaining_ratio;
                else bond_val += 20.0 * remaining_ratio;
            } else if ((p.kind == PERSON_DIRECTOR || p.kind == PERSON_NONCARD_FRIEND) &&
                       p.bond < c.fan_fest_director_bond) {
                bond_val += 14.0 * remaining_ratio;
            }
        }

        const int de = s.train_energy[t];
        const double energy_val = static_cast<double>(de) * energy_unit;

        const double p_fail = static_cast<double>(s.train_fail_rate[t]) * 0.01;
        const double fail_penalty = (s.train_fail_rate[t] >= 20) ? 280.0 : 125.0;
        double val = (1.0 - p_fail) * (gain_val + bond_val + energy_val) - p_fail * fail_penalty;

        // Dynamic Heat buff consumption opportunity cost + consultation opportunity cost:
        // - Zero cost if remaining training turns <= active charges (would expire unused at endgame).
        // - Higher protection for Red/Blue right before Summer Camp / URA Finale ("卡红蓝双buff").
        // - Lower cost inside Summer Camp / URA Finale so saved buffs are spent decisively.
        const int rem_train_turns = uaf_remaining_train_turns_late(s);
        const bool pre_burst = uaf_is_pre_burst_turn(s.turn);
        const bool in_burst = is_summer_camp(s.turn, c) || s.turn >= 72;
        const bool has_red_blue_both =
            extra.heat_buff_charges[UAF_RED] > 0 && extra.heat_buff_charges[UAF_BLUE] > 0;
        const double bond_need = std::clamp(
            static_cast<double>(uaf_unbonded_card_count(s, c)) / 5.0, 0.0, 1.0);

        for (int col = 0; col < 3; ++col) {
            if (extra.heat_buff_charges[col] <= 0) continue;
            if (extra.heat_buff_charges[col] >= rem_train_turns) continue;

            double cost = 0.0;
            if (col == UAF_BLUE) {
                cost = 60.0 + 25.0 * progress;
            } else if (col == UAF_RED) {
                cost = 35.0 + 110.0 * progress;
            } else {
                cost = 20.0 + 45.0 * bond_need * remaining_ratio;
            }
            if (col == UAF_RED || col == UAF_BLUE) {
                if (pre_burst) {
                    cost += has_red_blue_both ? 75.0 : 50.0;
                } else if (in_burst) {
                    cost *= 0.55;
                }
            }
            val -= cost;
        }
        val -= uaf_consult_cost(s, extra, xt_cost);
        return val;
    }

    if (a.kind == ACT_REST) {
        const int space = static_cast<int>(s.max_energy) - static_cast<int>(s.energy);
        const double rest_waste_pen = (s.energy >= 35) ? waste_penalty : 0.0;
        if (is_summer_camp(s.turn, c)) {
            if (space <= 12 && s.mood >= 5) return -150.0;
            const int eff_gain = std::min(c.summer_rest_energy, space);
            const double mood_val = (s.mood < 5) ? 45.0 : 0.0;
            return static_cast<double>(eff_gain) * energy_unit + mood_val + non_train_bonus - rest_waste_pen - 20.0;
        }
        if (space <= 12) return -150.0;
        const double exp_gain =
            c.rest_well_prob * std::min(c.rest_well_energy, space) +
            c.rest_normal_prob * std::min(c.rest_normal_energy, space) +
            (1.0 - c.rest_well_prob - c.rest_normal_prob) * std::min(c.rest_sleep_energy, space);
        return exp_gain * energy_unit + non_train_bonus - rest_waste_pen - 25.0;
    }

    if (a.kind == ACT_OUTING) {
        const int space = static_cast<int>(s.max_energy) - static_cast<int>(s.energy);
        if (extra.ryoka_card_idx >= 0 &&
            s.persons[extra.ryoka_card_idx].friend_stage >= 2 &&
            s.friend_outing_used < 5) {
            const double exp_e = std::min(static_cast<int>(35 * s.friend_recovery_mult), space);
            const double mood_val = (s.mood < 5) ? 60.0 : 0.0;
            const double lv_val = uaf_ryoka_outing_level_bonus(s, extra);
            const double full_guard_pen = (space <= 12 && s.mood >= 5) ? 180.0 : 0.0;
            const double out_waste_pen = (s.energy >= 35 && s.mood >= 3) ? waste_penalty : 0.0;
            return exp_e * energy_unit + mood_val + lv_val + non_train_bonus - out_waste_pen - full_guard_pen + 45.0;
        }
        if (space <= 12 && s.mood >= 5) return -150.0;
        const double mood_val = (s.mood <= 2) ? 95.0 : (s.mood == 3) ? 55.0 : (s.mood == 4) ? 20.0 : -40.0;
        const double out_waste_pen = (s.mood <= 2 && s.energy < 40) ? 0.0 : waste_penalty;
        return mood_val + std::min(5, space) * energy_unit + non_train_bonus - out_waste_pen;
    }

    if (a.kind == ACT_INFIRMARY) {
        if (!has_negative_status(s.statuses)) return -500.0;
        const int space = static_cast<int>(s.max_energy) - static_cast<int>(s.energy);
        double urgency = 180.0;
        if ((s.statuses & (STATUS_SLACKER | STATUS_NIGHT_OWL | STATUS_SLOW_METABOLISM)) != 0) {
            urgency += 120.0 * remaining_ratio;
        }
        return urgency + std::min(c.infirmary_energy, space) * energy_unit + non_train_bonus;
    }

    if (a.kind == ACT_RACE) {
        const int ridx = static_cast<int>(a.param);
        if (ridx < 0 || ridx >= static_cast<int>(db.races.size())) return -200.0;
        const RaceData& r = db.races[ridx];
        const int bucket = GameDatabase::optional_grade_bucket(r.grade_name);
        const OptionalRaceReward& rwd = db.ura.optional_rewards[bucket];
        const int min_race_energy = std::max(15, -rwd.energy);
        if (s.energy < min_race_energy) return -300.0;
        const double mult = 1.0 + 0.01 * s.race_bonus_sum;
        const int sg = static_cast<int>(std::floor(mult * rwd.all_stats));
        const int pg = static_cast<int>(std::floor(mult * rwd.skill_pt));
        const std::array<int, 5> ds = {sg, sg, sg, sg, sg};
        double val = uaf_score_stat_pt_delta(s, ds, pg, goal, db);
        val += static_cast<double>(rwd.energy) * energy_unit + non_train_bonus - waste_penalty;

        const int next_req = (s.turn < 49)
            ? (s.is_dirt_uma ? c.valentine_fans_dirt : c.valentine_fans_turf)
            : (s.turn < 70)
                ? (s.is_dirt_uma ? c.christmas_fans_dirt : c.christmas_fans_turf)
                : 0;
        if (next_req > 0 && s.fans < next_req && r.grade <= 300) {
            val += 55.0;
        }
        if (s.consecutive_races >= 2) {
            val -= 200.0;
        } else if (s.consecutive_races == 1) {
            val -= 35.0;
        }
        return val;
    }

    return -1000.0;
}

// JSON helpers
int parse_color_value(const nlohmann::json& v) {
    if (v.is_number_integer()) return std::clamp(v.get<int>(), 0, 2);
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "blue" || s == "0") return UAF_BLUE;
        if (s == "red" || s == "1") return UAF_RED;
        if (s == "yellow" || s == "2") return UAF_YELLOW;
    }
    return UAF_BLUE;
}

using uma::json_helpers::parse_goal_from_json;
using uma::json_helpers::parse_search_config_from_json;

}  // namespace

bool build_uaf_state_from_json(
    const nlohmann::json& req,
    const GameDatabase& db,
    BaseState& state,
    UafExtraState& extra) {
    int uma_id = 100101;
    int uma_stars = 3;
    std::array<int, 6> card_ids = {30161, 30186, 30183, 30187, 30172, 30188};
    std::array<int, 6> card_lbs = {4, 4, 4, 4, 4, 4};
    std::array<int, 5> inh_blue = {9, 0, 9, 0, 0};
    std::array<int16_t, 6> inh_extra = {30, 20, 30, 10, 10, 100};

    json_helpers::parse_uma_and_deck_init(req, uma_id, uma_stars, card_ids, card_lbs, inh_extra, &inh_blue);

    Rng rng(12345);
    if (!init_uaf_game(state, extra, db, rng, uma_id, uma_stars, card_ids, card_lbs, inh_blue, inh_extra)) {
        return false;
    }

    json_helpers::apply_uma_overrides_from_json(req, db, state);

    if (req.contains("state") && req["state"].is_object()) {
        const auto& st = req["state"];
        json_helpers::apply_common_state_from_json(st, state, extra.ryoka_card_idx);

        // Plan A: When client passes default sentinel fans==1 (or omits fans) after Debut,
        // estimate fans from completed mandatory races (including card fan_bonus) plus
        // stage floors grounded in races.json need_fan_count and unique-skill upgrade rules.
        // Explicit fans==0 or fans>1 are preserved untouched.
        const bool fans_is_sentinel =
            !st.contains("fans") || (st["fans"].is_number_integer() && st["fans"].get<int>() == 1);
        if (fans_is_sentinel && state.turn > db.constants.debut_turn) {
            const CoreConstants& c = db.constants;
            state.fans = 1;
            for (int t = 0; t < static_cast<int>(state.turn); ++t) {
                if (!state.is_mandatory_race_at(t)) continue;
                add_fans(state, (t < c.career_turns) ? 5000 : 10000);
            }
            int fan_floor = 5000;
            if (state.turn > c.unique_skill_upgrade_turns[2]) {
                fan_floor = state.is_dirt_uma ? c.christmas_fans_dirt : c.christmas_fans_turf;
            } else if (state.turn > c.unique_skill_upgrade_turns[1]) {
                fan_floor = state.is_dirt_uma ? c.fan_fest_fans_dirt : c.fan_fest_fans_turf;
            } else if (state.turn > c.unique_skill_upgrade_turns[0]) {
                fan_floor = state.is_dirt_uma ? c.valentine_fans_dirt : c.valentine_fans_turf;
            } else if (state.turn >= 36) {
                fan_floor = state.is_dirt_uma ? 12000 : 25000;
            } else if (state.turn >= 34) {
                fan_floor = state.is_dirt_uma ? 5000 : 20000;
            } else if (state.turn >= 24) {
                fan_floor = state.is_dirt_uma ? 5000 : 10000;
            }
            if (state.fans < fan_floor) {
                state.fans = fan_floor;
            }
        }

        // Protocol v2.2 obs_mask, NPC MCTS physical prior separation, and §5.3 unique skill/score estimator.
        state.obs_mask = OBS_NONE;
        const bool dir_known =
            st.contains("director_bond_known") && st["director_bond_known"].is_boolean() &&
            st["director_bond_known"].get<bool>() &&
            st.contains("director_bond") && st["director_bond"].is_number_integer();
        if (dir_known) {
            state.obs_mask |= OBS_DIRECTOR_BOND;
            state.persons[6].bond = static_cast<int8_t>(std::clamp(st["director_bond"].get<int>(), 0, 100));
        } else {
            // Keep OBS_DIRECTOR_BOND=0 for Token12[-1.0] sentinel while avoiding a false 0 bond in MCTS physics.
            state.persons[6].bond = static_cast<int8_t>(
                std::clamp(static_cast<int>(static_cast<double>(state.turn) * 1.2), 0, 80));
        }

        const bool rep_known =
            st.contains("reporter_bond_known") && st["reporter_bond_known"].is_boolean() &&
            st["reporter_bond_known"].get<bool>() &&
            st.contains("reporter_bond") && st["reporter_bond"].is_number_integer();
        if (rep_known) {
            state.obs_mask |= OBS_REPORTER_BOND;
            state.persons[7].bond = static_cast<int8_t>(std::clamp(st["reporter_bond"].get<int>(), 0, 100));
        } else {
            state.persons[7].bond = static_cast<int8_t>(
                std::clamp(static_cast<int>(static_cast<double>(state.turn) * 1.2), 0, 80));
        }

        const bool uniq_obs =
            st.contains("unique_skill_observed") && st["unique_skill_observed"].is_boolean() &&
            st["unique_skill_observed"].get<bool>() &&
            st.contains("unique_skill_level") && st["unique_skill_level"].is_number_integer();
        const bool score_obs =
            st.contains("skill_score_observed") && st["skill_score_observed"].is_boolean() &&
            st["skill_score_observed"].get<bool>() &&
            st.contains("skill_score") && st["skill_score"].is_number_integer();
        if (uniq_obs) {
            state.obs_mask |= OBS_UNIQUE_SKILL;
            state.unique_skill_level = static_cast<int8_t>(
                std::clamp(st["unique_skill_level"].get<int>(), 1, 4));
        }
        if (score_obs) {
            state.obs_mask |= OBS_SKILL_SCORE;
            state.skill_score = static_cast<int16_t>(
                std::clamp(st["skill_score"].get<int>(), 0, 10000));
        }
        if (!uniq_obs || !score_obs) {
            const UniqueSkillEstimate est = estimate_unique_skill_and_score(state, db.constants);
            if (!uniq_obs) state.unique_skill_level = est.unique_skill_level;
            if (!score_obs) state.skill_score = est.skill_score;
        }

        bool has_win_history_mask = false;
        if (st.contains("scenario_extra")) {
            const auto& se = st["scenario_extra"];
            if (se.is_object() && se.contains("win_history_mask") && se["win_history_mask"].is_array() &&
                !se["win_history_mask"].empty()) {
                has_win_history_mask = true;
            }
            UafScenario::extra_from_json(se, extra);
        }
        if (!has_win_history_mask && state.turn > db.uaf.competitions[0].turn) {
            for (int comp = 0; comp < 5; ++comp) {
                const auto& cfg = db.uaf.competitions[comp];
                if (cfg.turn < state.turn) {
                    for (int col = 0; col < 3; ++col) {
                        for (int t = 0; t < 5; ++t) {
                            if (extra.sport_levels[col][t] >= cfg.required_level) {
                                extra.set_won(comp, col, t);
                            }
                        }
                    }
                }
            }
        }
        state.is_mandatory_race_turn = state.is_mandatory_race_at(state.turn);
        uaf_check_ryoka_unique(state, extra, db);
        UafScenario::calculate_training(state, extra, db);

        // Anchor root training values & rainbows to live OCR observations when provided by client
        if (st.contains("observed_train_deltas") && st["observed_train_deltas"].is_object()) {
            static constexpr const char* kTrainKeys[5] = {"speed", "stamina", "power", "guts", "wit"};
            const auto& otd = st["observed_train_deltas"];
            for (int t = 0; t < 5; ++t) {
                if (!otd.contains(kTrainKeys[t]) || !otd[kTrainKeys[t]].is_array()) continue;
                const auto& arr = otd[kTrainKeys[t]];
                if (arr.size() < 6) continue;
                bool all_ints = true;
                int sum_pos = 0;
                for (int k = 0; k < 6; ++k) {
                    if (!arr[k].is_number_integer()) {
                        all_ints = false;
                        break;
                    }
                    sum_pos += std::max(0, arr[k].get<int>());
                }
                if (all_ints && sum_pos > 0) {
                    for (int k = 0; k < 6; ++k) {
                        const int raw_delta = std::max(0, arr[k].get<int>());
                        int obs_val = raw_delta;
                        if (k < 5) {
                            const int cur_internal = static_cast<int>(state.stats[k]);
                            const int cur_raw = internal_to_raw_stat(cur_internal);
                            const int headroom = std::max(0, static_cast<int>(state.stat_caps[k]) - cur_internal);
                            obs_val = std::min(raw_to_internal_stat(cur_raw + raw_delta) - cur_internal, headroom);
                        }
                        const int16_t obs_v = static_cast<int16_t>(std::clamp(obs_val, 0, 200));
                        state.train_value[t][k] = obs_v;
                        if (extra.train_value_lower[t][k] > obs_v) {
                            extra.train_value_lower[t][k] = obs_v;
                        }
                    }
                }
            }
        }
        if (st.contains("observed_train_rainbows") && st["observed_train_rainbows"].is_object()) {
            static constexpr const char* kTrainKeys[5] = {"speed", "stamina", "power", "guts", "wit"};
            const auto& otr = st["observed_train_rainbows"];
            for (int t = 0; t < 5; ++t) {
                if (otr.contains(kTrainKeys[t]) && otr[kTrainKeys[t]].is_number_integer()) {
                    const int obs_sh = std::clamp(otr[kTrainKeys[t]].get<int>(), 0, 5);
                    if (obs_sh > static_cast<int>(state.train_shining_num[t])) {
                        state.train_shining_num[t] = static_cast<int8_t>(obs_sh);
                        int card_num = 0;
                        int link_num = 0;
                        for (int h = 0; h < 5; ++h) {
                            const int pid = state.distribution[t][h];
                            if (pid < 0) break;
                            if (pid >= 6) continue;
                            card_num++;
                            if ((extra.link_card_mask & (1u << pid)) != 0) {
                                link_num++;
                            }
                        }
                        const int eff_card_num = std::min(5, std::max(card_num, obs_sh));
                        int lv_gain = db.uaf.base_level_gain + db.uaf.card_num_level_bonus[eff_card_num];
                        if (obs_sh > 0) lv_gain *= db.uaf.shining_level_gain_mult;
                        lv_gain += link_num;
                        if (extra.last_turn_not_train) lv_gain += db.uaf.non_train_prev_turn_level_bonus;
                        extra.train_level_gain[t] = static_cast<int8_t>(lv_gain);
                    }
                }
            }
        }
    }
    return true;
}

namespace {

class UafScenarioEngine final : public IScenarioEngine {
public:
    UafScenarioEngine() = default;
    UafScenarioEngine(
        std::shared_ptr<const IUafEvaluator> high_eval,
        std::shared_ptr<const IUafEvaluator> balanced_eval)
        : high_eval_(std::move(high_eval)), balanced_eval_(std::move(balanced_eval)) {}

    std::string_view scenario_key() const noexcept override { return "uaf"; }

    const IUafEvaluator* select_evaluator(const nlohmann::json& request) const noexcept {
        std::string prof = "high";
        if (request.contains("search_config") && request["search_config"].is_object()) {
            const auto& sc = request["search_config"];
            if (sc.contains("performance_profile") && sc["performance_profile"].is_string()) {
                prof = sc["performance_profile"].get<std::string>();
            }
        }
        if (prof == "balanced") {
            if (balanced_eval_ && balanced_eval_->is_ready()) return balanced_eval_.get();
            if (high_eval_ && high_eval_->is_ready()) return high_eval_.get();
        } else {
            if (high_eval_ && high_eval_->is_ready()) return high_eval_.get();
            if (balanced_eval_ && balanced_eval_->is_ready()) return balanced_eval_.get();
        }
        return nullptr;
    }

    nlohmann::json infer_turn(const nlohmann::json& request, const GameDatabase& db) const override {
        BaseState state;
        UafExtraState extra;
        if (!build_uaf_state_from_json(request, db, state, extra)) {
            return {{"error", "Failed to initialize UAF state from request"}};
        }
        const GoalConfig goal = parse_goal_from_json(request);
        const SearchConfig cfg = parse_search_config_from_json(request);
        const IUafEvaluator* eval = select_evaluator(request);

        const SearchResult res = (eval != nullptr)
            ? StochasticMcts<UafScenario>::search_with_nn(state, extra, goal, cfg, db, eval)
            : StochasticMcts<UafScenario>::search(state, extra, goal, cfg, db);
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
            {"scenario", "uaf"},
            {"onnx_backend", eval ? std::string(eval->backend_name()) : std::string("none (pure_mcts)")},
            {"best_action", action_to_string(res.best_action)},
            {"latency_ms", res.latency_ms},
            {"simulations_run", res.simulations_run},
            {"candidates", std::move(candidates_j)}
        };
    }

    nlohmann::json infer_event(const nlohmann::json& request, const GameDatabase& db) const override {
        BaseState state;
        UafExtraState extra;
        if (!build_uaf_state_from_json(request, db, state, extra)) {
            return {{"error", "Failed to initialize UAF state from request"}};
        }
        const GoalConfig goal = parse_goal_from_json(request);
        const SearchConfig cfg = parse_search_config_from_json(request);
        const IUafEvaluator* eval = select_evaluator(request);

        EventContext ctx;
        if (request.contains("event_context")) {
            const auto& ec = request["event_context"];
            ctx.event_id = ec.value("event_id", std::string{});
            ctx.owner_id = ec.value("owner_id", 0);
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
            ctx.event_phase = (ec.contains("event_phase") && ec["event_phase"].is_string())
                ? ec["event_phase"].get<std::string>()
                : std::string("post_deal");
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

        const bool is_pre_deal = (ctx.event_phase == "pre_deal");
        const bool use_nn_event =
            (eval != nullptr && eval->is_ready()) && (is_pre_deal || cfg.max_simulations == 0);
        const EventEvalResult res = use_nn_event
            ? StochasticMcts<UafScenario>::evaluate_event_with_nn(state, extra, ctx, goal, cfg, db, eval)
            : StochasticMcts<UafScenario>::evaluate_event(state, extra, ctx, goal, cfg, db);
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
            {"scenario", "uaf"},
            {"onnx_backend", eval ? std::string(eval->backend_name()) : std::string("none (pure_mcts)")},
            {"best_option_index", res.best_option_index},
            {"latency_ms", res.latency_ms},
            {"options", std::move(opts_j)}
        };
    }

private:
    std::shared_ptr<const IUafEvaluator> high_eval_;
    std::shared_ptr<const IUafEvaluator> balanced_eval_;
};

}  // namespace

int uaf_effective_level(
    const BaseState& s,
    const UafExtraState& extra,
    int train_idx,
    const GameDatabase& db) noexcept {
    if (is_summer_camp(s.turn, db.constants)) {
        return 4;
    }
    const int color = std::clamp<int>(extra.turn_colors[train_idx], 0, 2);
    const int splevel = extra.sport_levels[color][train_idx];
    int lv = 0;
    for (int i = 1; i < 5; ++i) {
        if (splevel >= db.uaf.sport_level_thresholds[i]) {
            lv = i;
        }
    }
    return lv;
}

bool uaf_is_consult_legal(const UafExtraState& extra, int16_t xt) noexcept {
    if (xt == UAF_XT_NONE) return true;
    if (xt < 1 || xt > 9) return false;
    if (kConsultCost[xt] > extra.consultations_left) return false;

    bool have_color[3] = {false, false, false};
    for (int t = 0; t < 5; ++t) {
        have_color[std::clamp<int>(extra.turn_colors[t], 0, 2)] = true;
    }
    if (xt <= 6) {
        return have_color[kConsultFrom[xt]];
    }
    if (xt == UAF_XT_ALL_B) return have_color[UAF_RED] && have_color[UAF_YELLOW];
    if (xt == UAF_XT_ALL_R) return have_color[UAF_BLUE] && have_color[UAF_YELLOW];
    if (xt == UAF_XT_ALL_Y) return have_color[UAF_BLUE] && have_color[UAF_RED];
    return false;
}

void uaf_apply_consult(
    BaseState& s,
    UafExtraState& extra,
    int16_t xt,
    const GameDatabase& db) noexcept {
    if (xt <= 0 || xt > 9) return;
    const int8_t src = kConsultFrom[xt];
    const int8_t dst = kConsultTo[xt];
    for (int t = 0; t < 5; ++t) {
        if (src == -1 || extra.turn_colors[t] == src) {
            extra.turn_colors[t] = dst;
        }
    }
    extra.consultations_left = static_cast<int8_t>(std::max(0, static_cast<int>(extra.consultations_left) - kConsultCost[xt]));
    UafScenario::calculate_training(s, extra, db);
}

void uaf_check_ryoka_unique(BaseState& s, UafExtraState& extra, const GameDatabase& db) noexcept {
    if (extra.ryoka_card_idx < 0 || extra.ryoka_card_idx >= 6) return;
    if (extra.ryoka_unique_active) return;
    if (s.persons[extra.ryoka_card_idx].bond >= db.uaf.ryoka.high_bond_threshold) {
        extra.ryoka_unique_active = true;
        for (int i = 0; i < 6; ++i) {
            PersonState& p = s.persons[i];
            const uint16_t absent = static_cast<uint16_t>(p.dist_cum[5] - p.dist_cum[4]);
            p.dist_cum[5] = static_cast<uint16_t>(p.dist_cum[4] + absent / 2);
        }
    }
}

void uaf_refresh_persistent_derived(BaseState& s, UafExtraState& extra, const GameDatabase& db) noexcept {
    uaf_check_ryoka_unique(s, extra, db);

    const UafScenarioData& uaf = db.uaf;
    const int comp_done = uaf_competition_finished_num(s, uaf);
    extra.scenario_training_bonus = 0;
    extra.have_lose = false;
    for (int col = 0; col < 3; ++col) {
        extra.have_lose_color[col] = false;
        int lv_total = 0;
        for (int t = 0; t < 5; ++t) lv_total += extra.sport_levels[col][t];

        int wins = 0;
        for (int comp = 0; comp < comp_done; ++comp) {
            for (int t = 0; t < 5; ++t) {
                if (extra.has_won(comp, col, t)) {
                    wins++;
                } else {
                    extra.have_lose = true;
                    extra.have_lose_color[col] = true;
                }
            }
        }
        extra.color_level_total[col] = static_cast<int16_t>(lv_total);
        extra.color_win_count[col] = static_cast<int8_t>(wins);
        extra.scenario_training_bonus = static_cast<int16_t>(
            extra.scenario_training_bonus + uaf.win_num_training_bonus[std::clamp(wins, 0, 25)]);
    }
}

void UafScenario::init_extra(BaseState& s, ExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    extra = ExtraState{};
    for (auto& row : extra.sport_levels) row.fill(1);
    extra.consultations_left = static_cast<int8_t>(db.uaf.consultations_per_period);
    extra.is_link_uma = db.uaf.is_link_chara(s.uma_id);

    s.friend_card_idx = -1;
    s.friend_recovery_mult = 1.0;
    s.friend_effect_mult = 1.0;
    extra.link_card_mask = 0;

    for (int i = 0; i < 6; ++i) {
        PersonState& p = s.persons[i];
        if (db.uaf.is_link_chara(p.card.chara_id)) {
            extra.link_card_mask |= static_cast<uint8_t>(1u << i);
        }
        if (p.card.card_type == CARD_FRIEND) {
            if (p.card.card_id == db.uaf.ryoka.card_id && extra.ryoka_card_idx < 0) {
                extra.ryoka_card_idx = static_cast<int8_t>(i);
                s.friend_card_idx = static_cast<int8_t>(i);
                p.kind = PERSON_SCENARIO_FRIEND;
                const int lb = std::clamp(p.card.lb, 0, 4);
                s.friend_recovery_mult = db.uaf.ryoka.vital_bonus_by_lb[lb] + 1e-10;
                s.friend_effect_mult = db.uaf.ryoka.status_bonus_by_lb[lb] + 1e-10;
            } else {
                p.kind = PERSON_OTHER_FRIEND;
            }
        }
    }

    if (extra.ryoka_card_idx < 0) {
        s.persons[8] = PersonState{};
        s.persons[8].kind = PERSON_NONCARD_FRIEND;
        rebuild_distribution_weights(s.persons[8], db.constants);
    } else {
        s.persons[8] = PersonState{};
        s.persons[8].kind = PERSON_NONE;
    }

    uaf_distribute_turn(s, extra, db, rng);
}

void UafScenario::legal_actions(
    const BaseState& s,
    const ExtraState& extra,
    const GameDatabase& db,
    ActionList& out) noexcept {
    out.clear();
    if (is_terminal(s, extra) || s.is_mandatory_race_turn) return;

    // Training actions: no consultation (0) + meaningful legal consultations (1..9)
    for (int16_t xt = 0; xt <= 9; ++xt) {
        if (!uaf_is_consult_legal(extra, xt)) continue;
        for (int t = 0; t < 5; ++t) {
            if (xt >= 1 && xt <= 6) {
                const int c = extra.turn_colors[t];
                if (c != kConsultFrom[xt] && c != kConsultTo[xt]) continue;
            }
            out.push_back(Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), xt});
        }
    }

    out.push_back(Action{ACT_REST, 0});

    if (!is_summer_camp(s.turn, db.constants)) {
        out.push_back(Action{ACT_OUTING, 0});
        if (has_negative_status(s.statuses)) {
            out.push_back(Action{ACT_INFIRMARY, 0});
        }
        if (s.turn >= 13 && s.turn < db.constants.career_turns && s.energy >= 15) {
            const int best_race = db.best_race_index_at_turn(
                s.turn, s.fans, s.is_dirt_uma, s.distance_apt_mask);
            if (best_race >= 0) {
                const int bucket = GameDatabase::optional_grade_bucket(db.races[best_race].grade_name);
                const int min_race_energy = std::max(15, -db.ura.optional_rewards[bucket].energy);
                if (s.energy >= min_race_energy) {
                    out.push_back(Action{ACT_RACE, static_cast<int16_t>(best_race)});
                }
            }
        }
    }
}

void UafScenario::calculate_training(BaseState& s, ExtraState& extra, const GameDatabase& db) noexcept {
    const CoreConstants& c = db.constants;
    const UafScenarioData& uaf = db.uaf;

    uaf_refresh_persistent_derived(s, extra, db);

    std::array<int, 5> card_num_by_t = {0, 0, 0, 0, 0};
    std::array<bool, 6> shining_by_pid = {false, false, false, false, false, false};

    for (int t = 0; t < 5; ++t) {
        int card_num = 0;
        int shining_num = 0;
        int link_num = 0;
        for (int h = 0; h < 5; ++h) {
            const int pid = s.distribution[t][h];
            if (pid < 0) break;
            if (pid >= 6) continue;
            card_num++;
            if (is_card_shining(s, pid, t, c)) {
                shining_num++;
                shining_by_pid[pid] = true;
            }
            if ((extra.link_card_mask & (1u << pid)) != 0) {
                link_num++;
            }
        }
        card_num_by_t[t] = card_num;
        s.train_shining_num[t] = static_cast<int8_t>(shining_num);

        int lv_gain = uaf.base_level_gain + uaf.card_num_level_bonus[std::min(5, card_num)];
        if (shining_num > 0) lv_gain *= uaf.shining_level_gain_mult;
        lv_gain += link_num;
        if (extra.last_turn_not_train) lv_gain += uaf.non_train_prev_turn_level_bonus;
        extra.train_level_gain[t] = static_cast<int8_t>(lv_gain);
    }

    std::array<int, 3> color_count = {0, 0, 0};
    std::array<std::array<int, 6>, 3> link_basic_bonus{};
    for (int col = 0; col < 3; ++col) {
        link_basic_bonus[col].fill(0);
        for (int t = 0; t < 5; ++t) {
            if (extra.turn_colors[t] != col) continue;
            color_count[col]++;
            const int splv = extra.sport_levels[col][t];
            const int g = (splv < 30) ? 1 : (splv < 50) ? 2 : 3;
            link_basic_bonus[col][t] += g;
        }
        if (color_count[col] <= 1) {
            link_basic_bonus[col].fill(0);
        } else {
            link_basic_bonus[col][STAT_PT] = color_count[col] - 1;
        }
    }

    std::array<int, 5> eff_levels{};
    int total_facility_lv = 0;
    for (int t = 0; t < 5; ++t) {
        eff_levels[t] = uaf_effective_level(s, extra, t, db);
        s.facility_levels[t] = static_cast<int8_t>(eff_levels[t]);
        total_facility_lv += (eff_levels[t] + 1);
    }

    const bool summer = is_summer_camp(s.turn, c);

    for (int t = 0; t < 5; ++t) {
        const int color = std::clamp<int>(extra.turn_colors[t], 0, 2);
        const int color_num = std::clamp(color_count[color], 1, 5);
        const int lv = eff_levels[t];
        const int card_num = card_num_by_t[t];
        const int shining_num = s.train_shining_num[t];

        double basic_lower[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 6; ++i) {
            basic_lower[i] = static_cast<double>(uaf.training_basic_values[color][t][lv][i]);
        }
        int vital_cost_basic = -uaf.training_basic_values[color][t][lv][6] + (color_num - 1);

        double total_training = 0.0;
        double total_mood = 0.0;
        double total_friendship_mult = 1.0;
        double energy_cost_mult = 1.0;
        double fail_rate_mult = 1.0;

        for (int a = 0; a < 5; ++a) {
            const int pid = s.distribution[t][a];
            if (pid < 0) break;
            if (pid >= 6) continue;

            const bool shining = shining_by_pid[pid];
            const CardTrainingEffect eff = compute_card_effect(
                s.persons[pid], s, t, shining, card_num, shining_num, lv, total_facility_lv);

            for (int i = 0; i < 6; ++i) {
                if (basic_lower[i] > 0.0) {
                    basic_lower[i] += eff.stat_bonus[i];
                }
            }
            if (shining) {
                total_friendship_mult *= (1.0 + 0.01 * eff.friendship_bonus);
                if (t == STAT_WIT) {
                    vital_cost_basic -= eff.wit_energy_bonus;
                }
            }
            total_training += eff.training_bonus;
            total_mood += eff.mood_bonus;
            energy_cost_mult *= (1.0 - 0.01 * eff.energy_cost_down);
            fail_rate_mult *= (1.0 - 0.01 * eff.fail_rate_down);
        }

        if (vital_cost_basic < 0) vital_cost_basic = 0;
        int energy_delta = -static_cast<int>(static_cast<double>(vital_cost_basic) * energy_cost_mult);
        energy_delta = std::clamp(energy_delta, -static_cast<int>(s.energy), static_cast<int>(s.max_energy) - static_cast<int>(s.energy));
        s.train_energy[t] = static_cast<int8_t>(energy_delta);
        s.train_fail_rate[t] = static_cast<int8_t>(
            calculate_failure_rate(s, uaf.fail_rate_basic, fail_rate_mult, c));

        const double mood_delta = static_cast<double>(s.mood - 3) * 0.1;
        const double mood_mult = 1.0 + mood_delta * (1.0 + 0.01 * total_mood);
        const double card_mult =
            (1.0 + c.training_partner_bonus_per_card * static_cast<double>(card_num)) *
            (1.0 + 0.01 * total_training) *
            mood_mult *
            total_friendship_mult;

        double val_total[6] = {0, 0, 0, 0, 0, 0};
        int lower_int[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 6; ++i) {
            const bool is_related = (basic_lower[i] > 0.0);
            const double uma_growth = (i < 5) ? (1.0 + 0.01 * static_cast<double>(s.growth_rates[i])) : 1.0;
            const double val_lower = basic_lower[i] * card_mult * uma_growth;
            val_total[i] = val_lower;
            if (i != t) {
                val_total[i] += static_cast<double>(link_basic_bonus[color][i]) * card_mult * (is_related ? uma_growth : 1.0);
            }
            lower_int[i] = std::min(static_cast<int>(val_lower), c.training_single_gain_cap);
        }

        const int link_rate = summer ? uaf.link_num_bonus_summer[color_num] : uaf.link_num_bonus[color_num];
        val_total[t] *= (1.0 + 0.01 * static_cast<double>(link_rate));

        const double scen_mult = 1.0 + 0.01 * static_cast<double>(extra.scenario_training_bonus);
        for (int i = 0; i < 6; ++i) {
            val_total[i] *= scen_mult;
        }

        if (extra.heat_buff_charges[UAF_RED] > 0) {
            val_total[t] *= (1.0 + 0.01 * static_cast<double>(uaf.red_buff_bonus[color_num]));
        }

        if (extra.heat_buff_charges[UAF_BLUE] > 0) {
            for (int i = 0; i < 5; ++i) {
                val_total[i] += static_cast<double>(extra.train_level_gain[i] / 2 + 1);
            }
            val_total[STAT_PT] += static_cast<double>(uaf.blue_buff_pt_bonus);
        }

        for (int i = 0; i < 6; ++i) {
            const int lower_real = calculate_real_status_gain(s, i, lower_int[i]);
            extra.train_value_lower[t][i] = static_cast<int16_t>(lower_real);
            int upper = static_cast<int>(val_total[i]) - lower_real;
            upper = std::clamp(upper, 0, c.training_single_gain_cap);
            s.train_value[t][i] = static_cast<int16_t>(calculate_real_status_gain(s, i, lower_real + upper));
        }
    }
}

void UafScenario::step_to_afterstate(
    BaseState& s,
    ExtraState& extra,
    Action action,
    const GameDatabase& db,
    Rng& action_rng,
    Rng& event_rng) noexcept {
    if (is_terminal(s, extra)) return;
    const CoreConstants& c = db.constants;
    const UafScenarioData& uaf = db.uaf;

    if (action.is_training()) {
        const int t = static_cast<int>(action.kind);
        s.consecutive_races = 0;
        if (action.param != 0 && uaf_is_consult_legal(extra, action.param)) {
            uaf_apply_consult(s, extra, action.param, db);
        }

        const bool slacked = (s.statuses & STATUS_SLACKER) != 0 && action_rng.bernoulli(c.slacker_skip_prob);
        if (!slacked) {
            if (action_rng.next_int(100) < s.train_fail_rate[t]) {
                apply_training_failure(s, t, c, action_rng);
            } else {
                const bool yellow_active = extra.heat_buff_charges[UAF_YELLOW] > 0;
                for (int i = 0; i < 5; ++i) {
                    add_stat(s, i, s.train_value[t][i]);
                }
                s.skill_pt = static_cast<int16_t>(s.skill_pt + s.train_value[t][STAT_PT]);
                add_energy(s, s.train_energy[t]);

                StaticVec<int8_t, 5> hint_cards{};
                bool click_ryoka = false;
                for (int a = 0; a < 5; ++a) {
                    const int pid = s.distribution[t][a];
                    if (pid < 0) break;
                    PersonState& p = s.persons[pid];
                    if (p.kind == PERSON_SUPPORT_CARD) {
                        add_bond(s, pid, c.bond_support_training, c);
                        if (is_card_shining(s, pid, t, c)) {
                            p.card_record++;
                        }
                        if (p.is_hint) {
                            hint_cards.push_back(static_cast<int8_t>(pid));
                        }
                    } else if (p.kind == PERSON_SCENARIO_FRIEND) {
                        add_bond(s, pid, c.bond_friend_training, c);
                        if (pid == extra.ryoka_card_idx) {
                            click_ryoka = true;
                        }
                    } else if (p.kind == PERSON_OTHER_FRIEND || p.kind == PERSON_GROUP_CARD) {
                        add_bond(s, pid, c.bond_friend_training, c);
                    } else if (p.kind == PERSON_DIRECTOR || p.kind == PERSON_NONCARD_FRIEND) {
                        int pt = c.director_skill_pt_gain[0];
                        for (int k = 1; k < 4; ++k) {
                            if (p.bond >= c.director_thresholds[k]) pt = c.director_skill_pt_gain[k];
                        }
                        s.skill_pt = static_cast<int16_t>(s.skill_pt + pt);
                        add_bond(s, pid, c.bond_director_training, c);
                    } else if (p.kind == PERSON_REPORTER) {
                        int st = c.reporter_stat_gain[0];
                        for (int k = 1; k < 4; ++k) {
                            if (p.bond >= c.reporter_thresholds[k]) st = c.reporter_stat_gain[k];
                        }
                        add_stat(s, t, st);
                        add_bond(s, pid, c.bond_reporter_training, c);
                    }
                }

                if (!hint_cards.empty()) {
                    const int hint_pid = hint_cards[action_rng.next_int(static_cast<int>(hint_cards.size()))];
                    add_bond(s, hint_pid, c.bond_support_hint, c);
                    const auto& hb = s.persons[hint_pid].card.vals.hint_bonus;
                    const int mult = yellow_active ? 2 : 1;
                    for (int i = 0; i < 5; ++i) {
                        add_stat(s, i, hb[i] * mult);
                    }
                    s.skill_pt = static_cast<int16_t>(s.skill_pt + hb[STAT_PT] * mult);
                }

                if (click_ryoka) {
                    handle_ryoka_click(s, extra, db, action_rng);
                }

                const int this_color = extra.turn_colors[t];
                for (int i = 0; i < 5; ++i) {
                    if (extra.turn_colors[i] == this_color) {
                        extra.sport_levels[this_color][i] = static_cast<int8_t>(std::min(
                            uaf.max_sport_level,
                            static_cast<int>(extra.sport_levels[this_color][i]) + extra.train_level_gain[i]));
                    }
                }
            }
        }

        for (int col = 0; col < 3; ++col) {
            if (extra.heat_buff_charges[col] > 0) {
                extra.heat_buff_charges[col]--;
            }
        }
        extra.last_turn_not_train = false;
    } else if (action.kind == ACT_REST) {
        s.consecutive_races = 0;
        apply_rest(s, c, action_rng);
        extra.last_turn_not_train = true;
    } else if (action.kind == ACT_OUTING) {
        s.consecutive_races = 0;
        if (extra.ryoka_card_idx >= 0 &&
            s.persons[extra.ryoka_card_idx].friend_stage >= 2 &&
            s.friend_outing_used < 5) {
            handle_ryoka_outing(s, extra, db, action_rng);
        } else {
            apply_normal_outing(s, c, action_rng);
        }
        extra.last_turn_not_train = true;
    } else if (action.kind == ACT_INFIRMARY) {
        s.consecutive_races = 0;
        apply_infirmary(s, c);
        extra.last_turn_not_train = true;
    } else if (action.kind == ACT_RACE) {
        int race_idx = static_cast<int>(action.param);
        if (race_idx < 0 || race_idx >= static_cast<int>(db.races.size())) {
            race_idx = db.best_race_index_at_turn(
                s.turn, s.fans, s.is_dirt_uma, s.distance_apt_mask);
        }
        if (race_idx >= 0) {
            const RaceData& race = db.races[race_idx];
            const int bucket = GameDatabase::optional_grade_bucket(race.grade_name);
            const OptionalRaceReward& rwd = db.ura.optional_rewards[bucket];
            const int energy_before = static_cast<int>(s.energy);
            apply_race_reward(s, rwd.all_stats, rwd.skill_pt, race.fans_1st);
            add_energy(s, rwd.energy);
            if (energy_before < -rwd.energy) {
                add_mood(s, -1);
            }
            if (action_rng.bernoulli(0.10)) add_mood(s, 1);
            extra.optional_races_won++;
            s.consecutive_races++;
            if (s.consecutive_races >= 3) {
                // 3rd+ consecutive optional race triggers fatigue/skin-outbreak penalty
                add_mood(s, -1);
                if (action_rng.bernoulli(0.35)) {
                    s.statuses |= STATUS_SKIN_OUTBREAK;
                }
            }
        } else {
            apply_rest(s, c, action_rng);
        }
        extra.last_turn_not_train = true;
    }

    advance_turn_to_afterstate(s, extra, db, event_rng);
}

void UafScenario::distribute_from_afterstate(
    BaseState& s,
    ExtraState& extra,
    const GameDatabase& db,
    Rng& dist_rng) noexcept {
    if (!is_terminal(s, extra)) {
        uaf_distribute_turn(s, extra, db, dist_rng);
    }
}

void UafScenario::step(BaseState& s, ExtraState& extra, Action action, const GameDatabase& db, Rng& rng) noexcept {
    if (is_terminal(s, extra)) return;
    // Decouple RNG streams for Common Random Numbers (CRN): action randomness,
    // turn events, and next-turn distribution draw from independent sub-streams.
    Rng action_rng = rng.split();
    Rng event_rng = rng.split();
    Rng dist_rng = rng.split();
    step_to_afterstate(s, extra, action, db, action_rng, event_rng);
    distribute_from_afterstate(s, extra, db, dist_rng);
}

bool UafScenario::is_terminal(const BaseState& s, const ExtraState& extra) noexcept {
    (void)extra;
    return s.turn >= s.total_turns;
}

std::size_t UafScenario::encode_tensor(
    const BaseState& s,
    const ExtraState& extra,
    const GameDatabase& db,
    std::span<float> out) noexcept {
    (void)db;
    constexpr std::size_t kDim = 56;
    if (out.size() < kDim) return kDim;
    std::size_t idx = 0;
    out[idx++] = static_cast<float>(s.turn) / 78.0f;
    for (int i = 0; i < 5; ++i) out[idx++] = static_cast<float>(s.stats[i]) / 2200.0f;
    out[idx++] = static_cast<float>(s.skill_pt) / 4000.0f;
    out[idx++] = static_cast<float>(s.energy) / 120.0f;
    out[idx++] = static_cast<float>(s.max_energy) / 120.0f;
    out[idx++] = static_cast<float>(s.mood) / 5.0f;
    out[idx++] = static_cast<float>(s.fans) / 300000.0f;
    for (int i = 0; i < 6; ++i) out[idx++] = static_cast<float>(s.persons[i].bond) / 100.0f;
    out[idx++] = extra.ryoka_card_idx >= 0 ? static_cast<float>(s.friend_outing_used) / 5.0f : 0.0f;
    out[idx++] = has_negative_status(s.statuses) ? 1.0f : 0.0f;

    // UAF-specific state features
    for (int t = 0; t < 5; ++t) out[idx++] = static_cast<float>(extra.turn_colors[t]) / 2.0f;
    for (int c = 0; c < 3; ++c) {
        for (int t = 0; t < 5; ++t) {
            out[idx++] = static_cast<float>(extra.sport_levels[c][t]) / 100.0f;
        }
    }
    out[idx++] = static_cast<float>(extra.consultations_left) / 3.0f;
    for (int c = 0; c < 3; ++c) out[idx++] = static_cast<float>(extra.heat_buff_charges[c]) / 4.0f;
    for (int c = 0; c < 3; ++c) out[idx++] = static_cast<float>(extra.color_level_total[c]) / 500.0f;
    for (int c = 0; c < 3; ++c) out[idx++] = static_cast<float>(extra.color_win_count[c]) / 25.0f;
    out[idx++] = extra.last_turn_not_train ? 1.0f : 0.0f;
    out[idx++] = extra.is_link_uma ? 1.0f : 0.0f;
    out[idx++] = extra.ryoka_unique_active ? 1.0f : 0.0f;
    out[idx++] = static_cast<float>(extra.scenario_training_bonus) / 51.0f;
    for (int t = 0; t < 5; ++t) out[idx++] = static_cast<float>(extra.train_level_gain[t]) / 16.0f;
    return idx;
}

nlohmann::json UafScenario::extra_to_json(const ExtraState& extra) {
    static constexpr const char* kColorNames[3] = {"blue", "red", "yellow"};
    nlohmann::json colors_j = nlohmann::json::array();
    for (int t = 0; t < 5; ++t) {
        colors_j.push_back(kColorNames[std::clamp<int>(extra.turn_colors[t], 0, 2)]);
    }

    auto lv_row = [&](int c) {
        return nlohmann::json::array({
            extra.sport_levels[c][0], extra.sport_levels[c][1], extra.sport_levels[c][2],
            extra.sport_levels[c][3], extra.sport_levels[c][4]
        });
    };

    nlohmann::json win_hist = nlohmann::json::array();
    for (int comp = 0; comp < 5; ++comp) {
        win_hist.push_back(extra.win_history_mask[comp]);
    }

    return {
        {"turn_facility_colors", std::move(colors_j)},
        {"uaf_levels", {
            {"blue", lv_row(UAF_BLUE)},
            {"red", lv_row(UAF_RED)},
            {"yellow", lv_row(UAF_YELLOW)}
        }},
        {"consultations_left", extra.consultations_left},
        {"heat_counters", {
            {"blue", extra.heat_buff_charges[UAF_BLUE]},
            {"red", extra.heat_buff_charges[UAF_RED]},
            {"yellow", extra.heat_buff_charges[UAF_YELLOW]}
        }},
        {"heat_buff_activated", {
            extra.heat_buff_activated[0], extra.heat_buff_activated[1], extra.heat_buff_activated[2]
        }},
        {"last_turn_not_train", extra.last_turn_not_train},
        {"is_link_uma", extra.is_link_uma},
        {"ryoka_card_idx", extra.ryoka_card_idx},
        {"ryoka_unique_active", extra.ryoka_unique_active},
        {"win_history_mask", std::move(win_hist)},
        {"optional_races_won", extra.optional_races_won}
    };
}

bool UafScenario::extra_from_json(const nlohmann::json& j, ExtraState& extra) {
    if (!j.is_object()) return false;

    if (j.contains("turn_facility_colors") && j["turn_facility_colors"].size() == 5) {
        for (int t = 0; t < 5; ++t) {
            extra.turn_colors[t] = static_cast<int8_t>(parse_color_value(j["turn_facility_colors"][t]));
        }
    }

    if (j.contains("uaf_levels")) {
        const auto& ul = j["uaf_levels"];
        if (ul.is_object()) {
            const char* cnames[3] = {"blue", "red", "yellow"};
            for (int c = 0; c < 3; ++c) {
                if (ul.contains(cnames[c]) && ul[cnames[c]].size() == 5) {
                    for (int t = 0; t < 5; ++t) {
                        extra.sport_levels[c][t] = static_cast<int8_t>(std::clamp(ul[cnames[c]][t].get<int>(), 1, 100));
                    }
                }
            }
        } else if (ul.is_array() && ul.size() == 3) {
            for (int c = 0; c < 3; ++c) {
                if (ul[c].size() == 5) {
                    for (int t = 0; t < 5; ++t) {
                        extra.sport_levels[c][t] = static_cast<int8_t>(std::clamp(ul[c][t].get<int>(), 1, 100));
                    }
                }
            }
        }
    }

    extra.consultations_left = static_cast<int8_t>(
        std::clamp(j.value("consultations_left", static_cast<int>(extra.consultations_left)), 0, 3));

    if (j.contains("heat_counters") && j["heat_counters"].is_object()) {
        const auto& hc = j["heat_counters"];
        extra.heat_buff_charges[UAF_BLUE] = static_cast<int8_t>(hc.value("blue", static_cast<int>(extra.heat_buff_charges[UAF_BLUE])));
        extra.heat_buff_charges[UAF_RED] = static_cast<int8_t>(hc.value("red", static_cast<int>(extra.heat_buff_charges[UAF_RED])));
        extra.heat_buff_charges[UAF_YELLOW] = static_cast<int8_t>(hc.value("yellow", static_cast<int>(extra.heat_buff_charges[UAF_YELLOW])));
    } else if (j.contains("heat_buff_charges") && j["heat_buff_charges"].size() == 3) {
        for (int c = 0; c < 3; ++c) {
            extra.heat_buff_charges[c] = static_cast<int8_t>(j["heat_buff_charges"][c].get<int>());
        }
    }

    if (j.contains("heat_buff_activated") && j["heat_buff_activated"].size() == 3) {
        for (int c = 0; c < 3; ++c) {
            extra.heat_buff_activated[c] = static_cast<int8_t>(j["heat_buff_activated"][c].get<int>());
        }
    } else {
        for (int c = 0; c < 3; ++c) {
            int lv_total = 0;
            for (int t = 0; t < 5; ++t) lv_total += extra.sport_levels[c][t];
            extra.heat_buff_activated[c] = static_cast<int8_t>(lv_total / 50);
        }
    }

    extra.last_turn_not_train = j.value("last_turn_not_train", extra.last_turn_not_train);
    extra.is_link_uma = j.value("is_link_uma", extra.is_link_uma);
    extra.ryoka_card_idx = static_cast<int8_t>(j.value("ryoka_card_idx", static_cast<int>(extra.ryoka_card_idx)));
    extra.ryoka_unique_active = j.value("ryoka_unique_active", extra.ryoka_unique_active);
    extra.optional_races_won = static_cast<uint8_t>(j.value("optional_races_won", static_cast<int>(extra.optional_races_won)));

    if (j.contains("win_history_mask") && j["win_history_mask"].is_array()) {
        for (std::size_t comp = 0; comp < std::min<std::size_t>(5, j["win_history_mask"].size()); ++comp) {
            extra.win_history_mask[comp] = static_cast<uint16_t>(j["win_history_mask"][comp].get<int>());
        }
    }
    return true;
}

bool init_uaf_game(
    BaseState& s,
    UafExtraState& extra,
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
            inheritance_blue, inheritance_extra, db.uaf.stat_caps_internal)) {
        return false;
    }
    UafScenario::init_extra(s, extra, db, rng);
    return true;
}

std::unique_ptr<IScenarioEngine> make_uaf_engine() {
    return std::make_unique<UafScenarioEngine>();
}

std::unique_ptr<IScenarioEngine> make_uaf_engine(
    std::shared_ptr<const IUafEvaluator> high_eval,
    std::shared_ptr<const IUafEvaluator> balanced_eval) {
    return std::make_unique<UafScenarioEngine>(std::move(high_eval), std::move(balanced_eval));
}

void register_uaf_engine(EngineRegistry& registry) {
    registry.register_engine("uaf", []() { return make_uaf_engine(); });
}

void register_uaf_engine(
    EngineRegistry& registry,
    std::shared_ptr<const IUafEvaluator> high_eval,
    std::shared_ptr<const IUafEvaluator> balanced_eval) {
    registry.register_engine("uaf", [high_eval, balanced_eval]() {
        return make_uaf_engine(high_eval, balanced_eval);
    });
}

double HeuristicPolicy<UafScenario>::score_action(
    const BaseState& s,
    const ExtraState& extra,
    Action a,
    const GoalConfig& goal,
    const GameDatabase& db) noexcept {
    if (a.is_training() && a.param != 0) {
        if (!uaf_is_consult_legal(extra, a.param)) return -1e9;
        BaseState s_tmp = s;
        UafExtraState e_tmp = extra;
        uaf_apply_consult(s_tmp, e_tmp, a.param, db);
        return score_uaf_action_after_consult(s_tmp, e_tmp, a, kConsultCost[a.param], goal, db);
    }
    return score_uaf_action_after_consult(s, extra, a, 0, goal, db);
}

void HeuristicPolicy<UafScenario>::score_actions(
    const BaseState& s,
    const ExtraState& extra,
    const ActionList& actions,
    const GoalConfig& goal,
    const GameDatabase& db,
    std::array<double, ActionList::capacity()>& out_scores) noexcept {
    std::array<double, 5> base_train_scores{};
    bool has_base = false;

    std::array<bool, 10> xt_computed{};
    xt_computed.fill(false);
    std::array<std::array<double, 5>, 10> xt_scores{};

    for (std::size_t i = 0; i < actions.size(); ++i) {
        const Action a = actions[i];
        if (!a.is_training()) {
            out_scores[i] = score_uaf_action_after_consult(s, extra, a, 0, goal, db);
            continue;
        }
        const int xt = std::clamp<int>(a.param, 0, 9);
        if (xt == 0) {
            if (!has_base) {
                for (int t = 0; t < 5; ++t) {
                    base_train_scores[t] = score_uaf_action_after_consult(
                        s, extra, Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), 0}, 0, goal, db);
                }
                has_base = true;
            }
            out_scores[i] = base_train_scores[static_cast<int>(a.kind)];
        } else {
            if (!xt_computed[xt]) {
                BaseState s_tmp = s;
                UafExtraState e_tmp = extra;
                uaf_apply_consult(s_tmp, e_tmp, static_cast<int16_t>(xt), db);
                for (int t = 0; t < 5; ++t) {
                    xt_scores[xt][t] = score_uaf_action_after_consult(
                        s_tmp,
                        e_tmp,
                        Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), static_cast<int16_t>(xt)},
                        kConsultCost[xt],
                        goal,
                        db);
                }
                xt_computed[xt] = true;
            }
            out_scores[i] = xt_scores[xt][static_cast<int>(a.kind)];
        }
    }
}

Action HeuristicPolicy<UafScenario>::pick_action(
    const BaseState& s,
    const ExtraState& extra,
    const GoalConfig& goal,
    const GameDatabase& db,
    Rng& rng) noexcept {
    ActionList actions;
    UafScenario::legal_actions(s, extra, db, actions);
    if (actions.empty()) return Action{ACT_REST, 0};

    std::array<double, ActionList::capacity()> scores{};
    score_actions(s, extra, actions, goal, db, scores);

    int best_idx = 0;
    double best_score = -1e18;
    for (std::size_t i = 0; i < actions.size(); ++i) {
        const double sc = scores[i] + rng.next_double() * 1e-4;
        if (sc > best_score) {
            best_score = sc;
            best_idx = static_cast<int>(i);
        }
    }
    return actions[best_idx];
}

RolloutResult HeuristicPolicy<UafScenario>::rollout_to_end(
    BaseState s,
    ExtraState extra,
    const GoalConfig& goal,
    const GameDatabase& db,
    Rng& rng) noexcept {
    while (!UafScenario::is_terminal(s, extra)) {
        const Action a = pick_action(s, extra, goal, db, rng);
        UafScenario::step(s, extra, a, db, rng);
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

}  // namespace uma
