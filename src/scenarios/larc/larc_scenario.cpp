// Project L'Arc (凯旋门) Scenario Static Module Implementation.
// L'Arc mechanics, 67-turn schedule, SS/SSS Match, Star Gauge, 10 overseas aptitudes,
// Mei Satake friend card, and heuristic valuation are referenced from
// hzyhhzy/UmaAi (LArc branch, MIT License) and cross-verified against CN master.mdb;
// see THIRD_PARTY_NOTICES.md for full attribution.

#include "uma/scenarios/larc/larc_scenario.hpp"
#include "uma/core/core_rules.hpp"
#include "uma/core/json_helpers.hpp"
#include "uma/core/support_card_effect.hpp"
#include "uma/nn/evaluator.hpp"
#include "uma/nn/larc_features.hpp"
#include "uma/search/mcts.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace uma {

namespace {

constexpr int8_t kHeadDirector = 15;
constexpr int8_t kHeadReporter = 16;
constexpr int8_t kHeadMei = 17;

inline bool is_larc_abroad_turn(int turn) noexcept {
    return (turn >= 36 && turn <= 42) || (turn >= 60 && turn <= 66);
}

inline int sample_cum_slot(const std::array<uint16_t, 6>& cum, Rng& rng) noexcept {
    const int total = static_cast<int>(cum[5]);
    if (total <= 0) return 5;
    const int r = rng.next_int(total);
    for (int i = 0; i < 6; ++i) {
        if (r < static_cast<int>(cum[i])) return i;
    }
    return 5;
}

void larc_head_init_turn3(LarcHeadState& hd, Rng& rng, int special_buff, int status_type) noexcept {
    hd.special_buff = static_cast<int8_t>(special_buff);
    hd.status_type = static_cast<int8_t>(status_type);
    hd.level = 1;
    hd.buff_level = 1;

    if (special_buff == 8) {  // Gold Ship: Lv1 guaranteed Charming
        hd.next_three_buffs[0] = 8;
        if (rng.next_int(2) != 0) {
            hd.next_three_buffs[1] = 11;
            hd.next_three_buffs[2] = 1;
        } else {
            hd.next_three_buffs[1] = 1;
            hd.next_three_buffs[2] = 11;
        }
    } else {
        static constexpr int kShuffle3[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2},
            {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };
        int8_t three[3] = {1, 11, static_cast<int8_t>(special_buff)};
        if (special_buff == 9) {  // El Condor Pasa: Practice Perfect + Aptitude Pt
            three[1] = 7;
        }
        const int order = rng.next_int(6);
        for (int i = 0; i < 3; ++i) {
            hd.next_three_buffs[i] = three[kShuffle3[order][i]];
        }
    }
}

void larc_head_advance_buff(LarcHeadState& hd, Rng& rng) noexcept {
    const int new_buff_level = static_cast<int>(hd.buff_level) + 3;
    const int loop = new_buff_level % 3;
    int8_t next_b = 1;
    if (loop == 1) {
        next_b = 1;
    } else if (loop == 2) {
        next_b = (rng.next_int(2) != 0) ? hd.special_buff : int8_t{11};
        if (next_b == 8) next_b = 11;
        if (next_b == 9) next_b = 7;
    } else {
        const int8_t last_b = hd.next_three_buffs[2];
        next_b = (last_b == 11) ? hd.special_buff : int8_t{11};
        if (next_b == 8) next_b = 11;
        if (next_b == 9) next_b = 7;
    }
    hd.buff_level = static_cast<int8_t>(hd.buff_level + 1);
    hd.next_three_buffs[0] = hd.next_three_buffs[1];
    hd.next_three_buffs[1] = hd.next_three_buffs[2];
    hd.next_three_buffs[2] = next_b;
}

void larc_init_npcs_turn3(BaseState& s, LarcExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    if (extra.npcs_initialized) return;
    extra.npcs_initialized = true;

    std::array<int, 13> pool_counts = db.larc.special_buff_pool_counts;
    std::array<int, 15> assigned_buff{};
    assigned_buff.fill(0);

    for (int i = 0; i < extra.normal_card_count && i < 15; ++i) {
        const int slot = extra.heads[i].card_slot;
        if (slot >= 0 && slot < 6) {
            const int eff = db.larc.link_special_effect(s.persons[slot].card.chara_id);
            if (eff > 0 && eff < 13 && pool_counts[eff] > 0) {
                assigned_buff[i] = eff;
                pool_counts[eff]--;
            }
        }
    }

    std::array<int, 15> unassigned{};
    int un_count = 0;
    for (int b = 1; b < 13; ++b) {
        for (int k = 0; k < pool_counts[b] && un_count < 15; ++k) {
            unassigned[un_count++] = b;
        }
    }
    for (int i = un_count - 1; i > 0; --i) {
        const int j = rng.next_int(i + 1);
        std::swap(unassigned[i], unassigned[j]);
    }
    int c = 0;
    for (int i = 0; i < 15; ++i) {
        if (assigned_buff[i] == 0) {
            assigned_buff[i] = (c < un_count) ? unassigned[c++] : 11;
        }
    }

    std::array<int, 15> stat_types = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4};
    for (int i = 14; i > 0; --i) {
        const int j = rng.next_int(i + 1);
        std::swap(stat_types[i], stat_types[j]);
    }

    for (int i = 0; i < 15; ++i) {
        larc_head_init_turn3(extra.heads[i], rng, assigned_buff[i], stat_types[i]);
    }
}

void larc_sync_base_distribution(BaseState& s, const LarcExtraState& extra) noexcept {
    for (int t = 0; t < 5; ++t) {
        s.distribution[t].fill(-1);
        int out_h = 0;
        for (int h = 0; h < 5; ++h) {
            const int hid = extra.head_distribution[t][h];
            if (hid < 0) break;
            int8_t base_pid = -1;
            if (hid < 15) {
                if (extra.heads[hid].is_support_card && extra.heads[hid].card_slot >= 0 && extra.heads[hid].card_slot < 6) {
                    base_pid = extra.heads[hid].card_slot;
                }
            } else if (hid == kHeadDirector) {
                base_pid = 6;
            } else if (hid == kHeadReporter) {
                base_pid = 7;
            } else if (hid == kHeadMei) {
                base_pid = (extra.mei_card_idx >= 0 && extra.mei_card_idx < 6) ? extra.mei_card_idx : int8_t{8};
            }
            if (base_pid >= 0 && out_h < 5) {
                s.distribution[t][out_h++] = base_pid;
            }
        }
    }
}

int larc_mei_bond(const BaseState& s, const LarcExtraState& extra) noexcept {
    if (extra.mei_card_idx >= 0 && extra.mei_card_idx < 6) {
        return s.persons[extra.mei_card_idx].bond;
    }
    return extra.mei_bond_noncard;
}

void larc_add_mei_bond(BaseState& s, LarcExtraState& extra, int delta, const CoreConstants& c) noexcept {
    if (extra.mei_card_idx >= 0 && extra.mei_card_idx < 6) {
        add_bond(s, extra.mei_card_idx, delta, c);
    } else {
        extra.mei_bond_noncard = static_cast<int8_t>(std::clamp(static_cast<int>(extra.mei_bond_noncard) + delta, 0, c.max_bond));
    }
}

void larc_add_mei_stat(BaseState& s, int idx, int value) noexcept {
    const int scaled = static_cast<int>(static_cast<double>(value) * s.friend_effect_mult);
    if (idx == STAT_PT) {
        s.skill_pt = static_cast<int16_t>(std::max(0, static_cast<int>(s.skill_pt) + scaled));
    } else {
        add_stat(s, idx, scaled);
    }
}

void larc_add_mei_energy(BaseState& s, int value) noexcept {
    const int scaled = static_cast<int>(static_cast<double>(value) * s.friend_recovery_mult);
    add_energy(s, scaled);
}

void larc_charge_head(LarcExtraState& extra, int head_idx, int delta) noexcept {
    if (head_idx < 0 || head_idx >= 15 || delta <= 0) return;
    extra.heads[head_idx].charge = static_cast<int8_t>(
        std::min(3, static_cast<int>(extra.heads[head_idx].charge) + delta));
}

void larc_unlock_potential(LarcExtraState& extra, int idx) noexcept {
    if (idx < 0 || idx >= 10) return;
    if (extra.potential_levels[idx] == 0) {
        extra.potential_levels[idx] = 1;
    }
}

void larc_add_train_level_count(BaseState& s, int train_idx, int delta) noexcept {
    if (train_idx < 0 || train_idx >= 5) return;
    const int next = std::clamp(static_cast<int>(s.facility_train_counts[train_idx]) + delta, 0, 16);
    s.facility_train_counts[train_idx] = static_cast<int8_t>(next);
    s.facility_levels[train_idx] = static_cast<int8_t>(std::min(4, next / 4));
}

void larc_check_support_pt_events(BaseState& s, int old_pt, int new_pt, const LarcScenarioData& larc) noexcept {
    const int unit = larc.support_pt_per_percent;
    struct Milestone {
        int pct;
        int all_stats;
        bool upgrade_facilities;
    };
    static constexpr std::array<Milestone, 5> kMilestones = {{
        {20, 2, true},
        {40, 3, false},
        {60, 4, true},
        {80, 5, false},
        {100, 5, true}
    }};
    for (const auto& m : kMilestones) {
        const int bound = m.pct * unit - 85;
        if (old_pt < bound && new_pt >= bound) {
            add_all_stats(s, m.all_stats);
            if (m.upgrade_facilities) {
                for (int t = 0; t < 5; ++t) {
                    larc_add_train_level_count(s, t, 4);
                }
            }
        }
    }
}

void larc_run_race_reward(BaseState& s, int base_all_stats, int base_pt) noexcept {
    const double mult = 1.0 + 0.01 * s.race_bonus_sum;
    const int stat_gain = static_cast<int>(std::floor(mult * static_cast<double>(base_all_stats)));
    const int pt_gain = static_cast<int>(std::floor(mult * static_cast<double>(base_pt)));
    add_all_stats(s, stat_gain);
    s.skill_pt = static_cast<int16_t>(s.skill_pt + pt_gain);
}

int larc_calculate_failure_rate(
    const BaseState& s,
    const LarcExtraState& extra,
    int train_idx,
    double fail_rate_mult,
    const CoreConstants& c) noexcept {
    // Matches UmaAi LArc quadratic failure curve closely
    static constexpr double kA = 0.0245;
    static constexpr std::array<double, 5> kB = {-3.77, -3.74, -3.76, -3.81333, -3.286};
    static constexpr std::array<double, 5> kC = {130.0, 127.0, 129.0, 133.5, 80.2};

    const double v = static_cast<double>(s.energy);
    double f = kA * v * v + kB[train_idx] * v + kC[train_idx] +
               0.5 * static_cast<double>(larc_get_training_level(s, extra, train_idx));
    if (s.energy > 60) f = 0.0;
    if (f < 0.0) f = 0.0;
    if (f > static_cast<double>(c.max_base_fail_rate)) f = static_cast<double>(c.max_base_fail_rate);
    f *= fail_rate_mult;
    int fr = static_cast<int>(std::lround(f));
    if ((s.statuses & STATUS_PRACTICE_PERFECT) != 0) fr += c.practice_perfect_bias;
    if ((s.statuses & STATUS_PRACTICE_POOR) != 0) fr += c.practice_poor_bias;
    return std::clamp(fr, 0, 100);
}

void larc_distribute_turn(BaseState& s, LarcExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    for (int t = 0; t < 5; ++t) {
        extra.head_distribution[t].fill(-1);
        s.distribution[t].fill(-1);
    }
    for (int i = 0; i < 6; ++i) {
        s.persons[i].is_hint = false;
    }

    if (s.turn >= db.larc.total_turns || s.is_mandatory_race_turn) {
        return;
    }

    std::array<int, 5> head_counts = {0, 0, 0, 0, 0};
    auto set_head = [&](int8_t hid, int train_idx) noexcept {
        if (train_idx < 0 || train_idx >= 5) return;
        const int p = head_counts[train_idx];
        if (p < 5) {
            extra.head_distribution[train_idx][p] = hid;
        } else {
            const int r = rng.next_int(p + 1);
            if (r < 5) {
                extra.head_distribution[train_idx][r] = hid;
            }
        }
        head_counts[train_idx]++;
    };

    for (int hid = 0; hid < 18; ++hid) {
        const bool is_normal_card = (hid < extra.normal_card_count);
        if (s.turn < 2 && !is_normal_card) continue;
        if (extra.is_abroad && (hid == kHeadDirector || hid == kHeadReporter || (hid == kHeadMei && extra.mei_card_idx < 0))) {
            continue;
        }
        if (s.turn < 10 && hid == kHeadReporter) continue;

        if (hid == kHeadMei && extra.mei_rarity == 1 && larc_mei_bond(s, extra) >= db.larc.mei.high_bond_threshold) {
            // SSR Mei dual presence at bond >= 60
            const int w1 = rng.next_int(6);
            set_head(kHeadMei, w1);
            if (w1 == 5) {
                const int w2 = rng.next_int(6);
                set_head(kHeadMei, w2);
            } else {
                int w2 = rng.next_int(5);
                if (w2 >= w1) w2++;
                set_head(kHeadMei, w2);
            }
        } else if (is_normal_card) {
            const int slot = extra.heads[hid].card_slot;
            if (slot >= 0 && slot < 6) {
                const int w = sample_cum_slot(s.persons[slot].dist_cum, rng);
                set_head(static_cast<int8_t>(hid), w);
                const double hint_prob =
                    db.constants.hint_base_prob * (1.0 + 0.01 * s.persons[slot].card.vals.hint_rate);
                s.persons[slot].is_hint = rng.bernoulli(std::clamp(hint_prob, 0.0, 1.0));
            }
        } else {
            // NPC trainee / Director / Reporter / R or non-card Mei: uniform 1/6 across 5 trainings + absent
            const int w = rng.next_int(6);
            set_head(static_cast<int8_t>(hid), w);
        }
    }

    larc_sync_base_distribution(s, extra);

    // Populate SS Match pool when domestic
    if (!extra.is_abroad) {
        extra.ss_persons.fill(-1);
        int full_num = 0;
        for (int hid = 0; hid < 15; ++hid) {
            if (extra.heads[hid].charge >= 3) {
                if (full_num < 5) {
                    extra.ss_persons[full_num] = static_cast<int8_t>(hid);
                } else {
                    const int r = rng.next_int(full_num + 1);
                    if (r < 5) {
                        extra.ss_persons[r] = static_cast<int8_t>(hid);
                    }
                }
                full_num++;
            }
        }
        extra.ss_persons_count = static_cast<int8_t>(std::min(5, full_num));
        const bool is_new_full_ss = (extra.ss_persons_count >= 5 && extra.ss_persons_count_last_turn < 5);
        extra.ss_persons_count_last_turn = extra.ss_persons_count;
        if (is_new_full_ss) {
            extra.is_sss = rng.bernoulli(larc_sss_prob(extra.ss_win_since_last_sss));
        }
    }

    LarcScenario::calculate_training(s, extra, db);
}

void larc_handle_mei_unlock(BaseState& s, LarcExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    if (extra.mei_card_idx < 0 || extra.mei_card_idx >= 6) return;
    s.persons[extra.mei_card_idx].friend_stage = 2;
    extra.mei_outing_refused = false;
    if (rng.next_int(3) > 0) {
        larc_add_mei_energy(s, 35);
        add_mood(s, 1);
        larc_add_mei_bond(s, extra, 10, db.constants);
    } else {
        larc_add_mei_energy(s, 15);
        add_mood(s, 1);
        larc_add_mei_stat(s, STAT_GUT, 5);
        larc_add_mei_bond(s, extra, 5, db.constants);
    }
}

void larc_handle_mei_outing(BaseState& s, LarcExtraState& extra, const GameDatabase& db) noexcept {
    const int stage0 = s.friend_outing_used;
    switch (stage0) {
        case 0:
            larc_add_mei_energy(s, 30);
            add_mood(s, 1);
            larc_add_mei_stat(s, STAT_GUT, 5);
            larc_add_mei_bond(s, extra, 5, db.constants);
            break;
        case 1:
            larc_add_mei_energy(s, 25);
            add_mood(s, 1);
            larc_add_mei_stat(s, STAT_POW, 5);
            larc_add_mei_stat(s, STAT_GUT, 5);
            larc_add_mei_bond(s, extra, 5, db.constants);
            break;
        case 2:
            larc_add_mei_energy(s, 35);
            add_mood(s, 1);
            larc_add_mei_stat(s, STAT_GUT, 15);
            s.statuses |= STATUS_POSITIVE_THINKING;
            larc_add_mei_bond(s, extra, 5, db.constants);
            break;
        case 3:
            larc_add_mei_energy(s, 25);
            larc_add_mei_stat(s, STAT_GUT, 20);
            larc_add_mei_bond(s, extra, 5, db.constants);
            break;
        case 4:
        default:
            larc_add_mei_energy(s, 37);
            larc_add_mei_stat(s, STAT_GUT, 7);
            add_mood(s, 1);
            larc_add_mei_bond(s, extra, 5, db.constants);
            break;
    }
    s.friend_outing_used = static_cast<int8_t>(std::min(5, static_cast<int>(s.friend_outing_used) + 1));
}

void larc_handle_mei_click_event(
    BaseState& s,
    LarcExtraState& extra,
    int train_idx,
    const GameDatabase& db,
    Rng& rng) noexcept {
    if (extra.mei_card_idx < 0 || extra.mei_card_idx >= 6) return;
    if (!extra.mei_first_click) {
        extra.mei_first_click = true;
        if (s.persons[extra.mei_card_idx].friend_stage < 1) {
            s.persons[extra.mei_card_idx].friend_stage = 1;
        }
        larc_add_mei_bond(s, extra, 10, db.constants);
        larc_add_mei_stat(s, STAT_GUT, 15);
        larc_add_mei_stat(s, STAT_PT, 5);
        add_mood(s, 1);
        return;
    }
    if (!rng.bernoulli(db.larc.mei.click_event_prob)) return;

    larc_add_mei_bond(s, extra, 7, db.constants);
    add_stat(s, STAT_GUT, 3);
    s.skill_pt = static_cast<int16_t>(s.skill_pt + 3);
    if (rng.bernoulli(0.10)) {
        add_mood(s, 1);
    }

    if (!extra.is_abroad) {
        // Charge up to 5 non-full heads: prioritize heads in current training, then random others
        std::array<bool, 15> not_full{};
        for (int i = 0; i < 15; ++i) {
            not_full[i] = (extra.heads[i].charge < 3);
        }
        std::array<int, 5> to_charge{-1, -1, -1, -1, -1};
        int count = 0;
        for (int h = 0; h < 5 && count < 5; ++h) {
            const int hid = extra.head_distribution[train_idx][h];
            if (hid < 0) break;
            if (hid < 15 && not_full[hid]) {
                to_charge[count++] = hid;
                not_full[hid] = false;
            }
        }
        std::array<int, 15> pool{};
        int pool_n = 0;
        for (int i = 0; i < 15; ++i) {
            if (not_full[i]) pool[pool_n++] = i;
        }
        const int need = std::min(5 - count, pool_n);
        for (int k = 0; k < need; ++k) {
            const int pick = k + rng.next_int(pool_n - k);
            std::swap(pool[k], pool[pick]);
            to_charge[count++] = pool[k];
        }
        for (int k = 0; k < count; ++k) {
            larc_charge_head(extra, to_charge[k], 1);
        }
    } else {
        extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 50);
    }
}

void larc_run_ss(BaseState& s, LarcExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    int ss_win_num = 0;
    int vital_gain = 0;
    bool new_charming = false;

    for (int i = 0; i < extra.ss_persons_count && i < 5; ++i) {
        const int hid = extra.ss_persons[i];
        if (hid < 0 || hid >= 15) continue;
        LarcHeadState& hd = extra.heads[hid];
        hd.charge = 0;
        hd.level = static_cast<int8_t>(std::min(99, static_cast<int>(hd.level) + 1));

        const bool suc = (extra.ss_fail_rate <= 0) ||
                         rng.bernoulli(0.01 * static_cast<double>(100 - extra.ss_fail_rate));
        if (suc) {
            ss_win_num++;
            int buff = hd.next_three_buffs[0];
            if ((s.statuses & STATUS_CHARMING) != 0 && buff == 8) {
                buff = 11;
            }
            switch (buff) {
                case 1: {  // Skill hint equivalent Pt
                    int eq_pt = 6;
                    if (hd.is_support_card && hd.card_slot >= 0 && hd.card_slot < 6) {
                        const int hb = s.persons[hd.card_slot].card.vals.hint_bonus[STAT_PT];
                        eq_pt = (hb > 0) ? hb : 6;
                    }
                    s.skill_pt = static_cast<int16_t>(s.skill_pt + eq_pt);
                    break;
                }
                case 3:  // Vital +20
                    vital_gain += 20;
                    break;
                case 4:  // Max vital +4, Vital +20
                    s.max_energy = static_cast<int8_t>(std::min(db.constants.hard_max_energy, static_cast<int>(s.max_energy) + 4));
                    vital_gain += 20;
                    break;
                case 5:  // Mood +1, Vital +20
                    add_mood(s, 1);
                    vital_gain += 20;
                    break;
                case 6:  // Instant recharge to 3
                    hd.charge = 3;
                    break;
                case 7:  // Aptitude Pt +50
                    extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 50);
                    break;
                case 8:  // Charming
                    new_charming = true;
                    break;
                case 9:  // Practice Perfect
                    s.statuses |= STATUS_PRACTICE_PERFECT;
                    s.statuses &= static_cast<uint16_t>(~STATUS_PRACTICE_POOR);
                    break;
                case 11:  // Stat bonus (+15 link / +10 normal spread evenly)
                    add_all_stats(s, hd.is_link ? 3 : 2);
                    break;
                case 12:  // Skill Pt +20
                    s.skill_pt = static_cast<int16_t>(s.skill_pt + 20);
                    break;
                default:
                    break;
            }
            larc_head_advance_buff(hd, rng);
        }

        if (hd.is_support_card && hd.card_slot >= 0 && hd.card_slot < 6) {
            add_bond(s, hd.card_slot, 7, db.constants);
        }
    }

    if (new_charming) s.statuses |= STATUS_CHARMING;
    add_energy(s, vital_gain);

    for (int i = 0; i < 5; ++i) {
        add_stat(s, i, extra.ss_value[i]);
    }
    s.skill_pt = static_cast<int16_t>(s.skill_pt + 5 * extra.ss_persons_count + (extra.is_sss ? 25 : 0));
    extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 10 * extra.ss_persons_count);

    const int factor = extra.ss_persons_count + ss_win_num;
    const int per_half = extra.is_sss ? (1000 + rng.next_int(64)) : (580 + rng.next_int(64));
    const int old_pt = extra.support_pt_all;
    extra.support_pt_all += factor * per_half;
    larc_check_support_pt_events(s, old_pt, extra.support_pt_all, db.larc);

    extra.ss_win_total = static_cast<int16_t>(extra.ss_win_total + ss_win_num);
    if (extra.is_sss) {
        extra.ss_win_since_last_sss = 0;
    } else {
        extra.ss_win_since_last_sss = static_cast<int8_t>(std::min(120, static_cast<int>(extra.ss_win_since_last_sss) + ss_win_num));
    }

    extra.ss_persons_count = 0;
    extra.ss_persons_count_last_turn = 0;
    extra.ss_persons.fill(-1);
    extra.is_sss = false;

    if (extra.ss_win_total >= 5) {
        larc_unlock_potential(extra, 0);
        larc_unlock_potential(extra, 1);
    }
    if (extra.ss_win_total >= 10) {
        larc_unlock_potential(extra, 2);
        larc_unlock_potential(extra, 3);
    }
}

void larc_check_fixed_events(BaseState& s, LarcExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    const int t = s.turn;
    if (t >= 0 && t < 67) {
        const int old_pt = extra.support_pt_all;
        extra.support_pt_all += db.larc.support_pt_gain_by_turn[t];
        larc_check_support_pt_events(s, old_pt, extra.support_pt_all, db.larc);
    }

    const int unique_step = (s.uma_stars >= 3)
        ? db.constants.unique_skill_level_score_3star_plus
        : db.constants.unique_skill_level_score_1_2star;

    switch (t) {
        case 1:
            larc_init_npcs_turn3(s, extra, db, rng);
            break;
        case 11:  // Debut
            larc_run_race_reward(s, 3, 30);
            s.fans += 700;
            break;
        case 18:
            extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 100);
            break;
        case 23:  // End of Junior Year + L'Arc Representative Race 1
            (void)larc_try_remove_debuffs(s, extra, 2, db);
            add_all_stats(s, 3);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + 20);
            larc_run_race_reward(s, 3, 10);
            extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 50);
            if (extra.mei_card_idx >= 0 && s.persons[extra.mei_card_idx].friend_stage >= 2) {
                add_mood(s, 1);
                larc_add_mei_stat(s, STAT_GUT, 15);
                s.skill_pt = static_cast<int16_t>(s.skill_pt + 10);
            }
            break;
        case 28:
            add_mood(s, 1);
            add_all_stats(s, 2);
            break;
        case 29:  // Classic Inheritance
            apply_inheritance_turn(s, db.constants, rng);
            break;
        case 33:  // Japanese Derby
            larc_run_race_reward(s, 5, 45);
            s.fans += 20000;
            for (int i = 0; i < 3; ++i) {
                larc_charge_head(extra, rng.next_int(15), 1);
            }
            break;
        case 35:  // L'Arc Representative Race 2 -> Depart for Classic Overseas
            larc_run_race_reward(s, 5, 20);
            extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 50);
            larc_unlock_potential(extra, 4);
            larc_unlock_potential(extra, 5);
            s.skill_score = static_cast<int16_t>(s.skill_score + unique_step);
            s.unique_skill_level = static_cast<int8_t>(s.unique_skill_level + 1);
            break;
        case 40:  // Prix Niel
            larc_run_race_reward(s, 5, 40);
            s.fans += 10000;
            extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 50);
            larc_unlock_potential(extra, 6);
            larc_unlock_potential(extra, 7);
            break;
        case 42: {  // Classic Prix de l'Arc de Triomphe
            const bool will_win = larc_try_remove_debuffs(s, extra, 8, db);
            if (will_win) {
                larc_run_race_reward(s, 7, 50);
                s.fans += 30000;
                extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 80);
                s.skill_pt = static_cast<int16_t>(s.skill_pt + 15);
                larc_unlock_potential(extra, 9);
            } else {
                larc_run_race_reward(s, 5, 50);
                s.fans += 15000;
                extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 50);
            }
            break;
        }
        case 43:  // Post-L'Arc fixed mood drop
            add_mood(s, -2);
            break;
        case 44:  // Recovery event
            add_mood(s, 3);
            extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 30);
            break;
        case 47:  // Classic New Year
            add_energy(s, 30);
            break;
        case 53:  // Senior Inheritance & L'Arc Representative Race 3
            add_all_stats(s, 7);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + 50);
            larc_run_race_reward(s, 7, 30);
            extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 80);
            s.skill_score = static_cast<int16_t>(s.skill_score + unique_step);
            s.unique_skill_level = static_cast<int8_t>(s.unique_skill_level + 1);
            apply_inheritance_turn(s, db.constants, rng);
            break;
        case 59:  // Takarazuka Kinen & L'Arc Representative Race 4
            larc_run_race_reward(s, 5, 45);
            larc_run_race_reward(s, 10, 40);
            s.fans += 20000;
            extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 100);
            add_all_stats(s, 10);
            add_mood(s, 1);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + 20);
            s.skill_score = static_cast<int16_t>(s.skill_score + unique_step);
            s.unique_skill_level = static_cast<int8_t>(s.unique_skill_level + 1);
            if (extra.ss_win_total >= 40) {
                larc_unlock_potential(extra, 8);
            }
            break;
        case 64:  // Prix Foy
            larc_run_race_reward(s, 7, 40);
            s.fans += 10000;
            extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 100);
            break;
        case 66: {  // Senior Prix de l'Arc de Triomphe & Finale Settlement
            (void)larc_try_buy_upgrade(s, extra, 9, 2, db);
            const bool will_win = larc_try_remove_debuffs(s, extra, 9, db);
            if (extra.potential_levels[9] >= 2) {
                if (will_win) larc_run_race_reward(s, 30, 140);
                else larc_run_race_reward(s, 25, 120);
            } else {
                if (will_win) larc_run_race_reward(s, 10, 60);
                else larc_run_race_reward(s, 5, 40);
            }

            if (extra.mei_card_idx >= 0) {
                if (s.friend_outing_used >= 5) {
                    larc_add_mei_stat(s, STAT_POW, 15);
                    larc_add_mei_stat(s, STAT_GUT, 25);
                    larc_add_mei_stat(s, STAT_PT, 30);
                } else if (s.persons[extra.mei_card_idx].friend_stage >= 2) {
                    larc_add_mei_stat(s, STAT_POW, 15);
                    larc_add_mei_stat(s, STAT_GUT, 18);
                    larc_add_mei_stat(s, STAT_PT, 20);
                }
            }

            const int rep_bond = s.persons[7].bond;
            if (rep_bond >= 100) {
                add_all_stats(s, 5);
                s.skill_pt = static_cast<int16_t>(s.skill_pt + 20);
            } else if (rep_bond >= 80) {
                add_all_stats(s, 3);
                s.skill_pt = static_cast<int16_t>(s.skill_pt + 10);
            } else {
                s.skill_pt = static_cast<int16_t>(s.skill_pt + 5);
            }

            add_all_stats(s, 20);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + 70);
            if (extra.potential_levels[9] >= 1) {
                add_all_stats(s, 5);
                s.skill_pt = static_cast<int16_t>(s.skill_pt + 12);
            }
            if (will_win) {
                add_all_stats(s, 5);
                s.skill_pt = static_cast<int16_t>(s.skill_pt + 18);
            }
            break;
        }
        default:
            break;
    }
}

void larc_check_random_events(BaseState& s, LarcExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    if (extra.is_abroad) return;

    // Mei outing unlock check
    if (extra.mei_card_idx >= 0 && extra.mei_first_click && !extra.mei_outing_refused &&
        s.persons[extra.mei_card_idx].friend_stage < 2) {
        const double p_unlock = (larc_mei_bond(s, extra) >= db.larc.mei.high_bond_threshold)
            ? db.larc.mei.unlock_prob_high_bond
            : db.larc.mei.unlock_prob_low_bond;
        if (rng.bernoulli(p_unlock)) {
            larc_handle_mei_unlock(s, extra, db, rng);
        }
    }

    // Generic support card event (matches UmaAi LArc 0.40 prob)
    if (extra.normal_card_count > 0 && rng.bernoulli(0.40)) {
        const int h = rng.next_int(extra.normal_card_count);
        const int slot = extra.heads[h].card_slot;
        if (slot >= 0 && slot < 6) {
            add_bond(s, slot, 5, db.constants);
        }
        add_stat(s, rng.next_int(5), s.event_strength);
        s.skill_pt = static_cast<int16_t>(s.skill_pt + s.event_strength);

        const double mood_p = 0.20 * (1.0 - static_cast<double>(s.turn) / static_cast<double>(db.larc.total_turns));
        if (rng.bernoulli(std::max(0.0, mood_p))) add_mood(s, 1);
        if (rng.bernoulli(0.30)) add_energy(s, 10);
        else if (rng.bernoulli(0.07)) add_energy(s, -10);
    }

    if (rng.bernoulli(0.10)) add_all_stats(s, 3);
    if (rng.bernoulli(0.10)) add_energy(s, 5);
    if (rng.bernoulli(0.02)) add_energy(s, 30);
    if (rng.bernoulli(0.02)) add_mood(s, 1);
    if (rng.bernoulli(0.04)) add_mood(s, -1);

    // Negative status turn effects
    if ((s.statuses & STATUS_NIGHT_OWL) != 0 && rng.bernoulli(db.constants.night_owl_trigger_prob)) {
        add_energy(s, db.constants.night_owl_energy);
        if (rng.bernoulli(db.constants.night_owl_mood_drop_prob)) add_mood(s, -1);
    }
    if ((s.statuses & STATUS_SKIN_OUTBREAK) != 0 && rng.bernoulli(db.constants.skin_outbreak_trigger_prob)) {
        add_mood(s, -1);
    }
}

void larc_advance_to_next_decision(BaseState& s, LarcExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    while (s.turn < db.larc.total_turns) {
        larc_check_fixed_events(s, extra, db, rng);
        larc_check_random_events(s, extra, db, rng);
        s.turn++;
        if (s.turn >= db.larc.total_turns) {
            extra.is_abroad = false;
            s.is_mandatory_race_turn = false;
            return;
        }
        extra.is_abroad = is_larc_abroad_turn(s.turn);
        s.is_mandatory_race_turn = (s.turn >= 0 && s.turn < 67) ? db.larc.is_fixed_race_turn[s.turn] : false;
        if (!s.is_mandatory_race_turn) {
            larc_distribute_turn(s, extra, db, rng);
            return;
        }
    }
}

// Heuristic helper
double larc_vital_eval(int vital, int max_vital) noexcept {
    if (vital <= 50) return 2.0 * static_cast<double>(vital);
    if (vital <= 70) return 1.5 * static_cast<double>(vital - 50) + 100.0;
    const int hi = std::max(70, max_vital - 10);
    if (vital <= hi) return 1.0 * static_cast<double>(vital - 70) + 130.0;
    return 0.5 * static_cast<double>(vital - hi) + 130.0 + static_cast<double>(hi - 70);
}

int larc_clamp_late_vital(int turn, int v) noexcept {
    if (turn == 65) return 0;  // last trainable turn -> post-vital worthless
    if (turn == 63) return std::min(50, v);
    if (turn == 62) return std::min(65, v);
    if (turn == 61) return std::min(80, v);
    if (turn == 60) return std::min(95, v);
    return v;
}

double larc_score_action_after_upgrades(
    const BaseState& s,
    const LarcExtraState& extra,
    Action a,
    int upgrade_pt_spent,
    const GoalConfig& goal,
    const GameDatabase& db) noexcept {
    const int turn = s.turn;
    const double pt_weight = (goal.mode == GoalMode::CustomWeights)
        ? goal.skill_pt_weight
        : (((s.statuses & STATUS_FAST_LEARNER) != 0) ? 0.55 : 0.50);

    std::array<double, 5> stat_w = {1.0, 1.0, 1.0, 1.0, 1.0};
    if (goal.mode == GoalMode::CustomWeights) {
        for (int i = 0; i < 5; ++i) {
            const int raw = internal_to_raw_stat(static_cast<int>(s.stats[i]));
            stat_w[i] = (raw < goal.stat_targets[i]) ? goal.weights_below_target[i] : goal.weights_above_target[i];
        }
    }

    auto vital_delta_val = [&](int after_v) -> double {
        const int cur_eff = (turn == 65) ? 0 : s.energy;
        const int nxt_eff = (turn == 65) ? 0 : larc_clamp_late_vital(turn, std::clamp(after_v, 0, static_cast<int>(s.max_energy)));
        return larc_vital_eval(nxt_eff, s.max_energy) - larc_vital_eval(cur_eff, s.max_energy);
    };

    if (a.kind == ACT_REST) {
        if (turn == 65) return 0.0;
        const int space = static_cast<int>(s.max_energy) - static_cast<int>(s.energy);
        if (!extra.is_abroad && space <= 12) return -150.0;
        const int rec = extra.is_abroad ? 50 : 50;
        double v = 1.5 * vital_delta_val(s.energy + rec);
        if (extra.is_abroad) {
            if (s.mood < 5) v += 30.0;
            if (turn < 50) v += 0.30 * 100.0;
        }
        return v;
    }

    if (a.kind == ACT_OUTING) {
        if (extra.is_abroad) return -1e6;
        const bool friend_avail = (extra.mei_card_idx >= 0 &&
            s.persons[extra.mei_card_idx].friend_stage >= 2 && s.friend_outing_used < 5);
        if (a.param == 0 && friend_avail) {
            double v = 1.5 * vital_delta_val(s.energy + 45);
            if (s.mood < 5 && s.friend_outing_used != 3) v += 32.0;
            v += 12.0;  // Mei stats & finale completion bonus
            return v;
        }
        // Normal outing
        double v = (s.mood < 5) ? (38.0 + 18.0 * static_cast<double>(5 - s.mood)) : -45.0;
        v += 0.4 * vital_delta_val(s.energy + 5);
        return v;
    }

    if (a.kind == ACT_INFIRMARY) {
        if (!has_negative_status(s.statuses) || extra.is_abroad) return -1e6;
        return 65.0 + vital_delta_val(s.energy + 20);
    }

    if (a.kind == ACT_RACE) {
        if (extra.is_abroad || turn <= 12) return -1e6;
        double v = 40.0 * pt_weight + 15.0 + vital_delta_val(s.energy - 15);
        if (turn < 58) v += 14.0;
        return v;
    }

    if (a.kind == ACT_SS_MATCH) {
        if (extra.is_abroad || extra.ss_persons_count <= 0) return -1e6;
        if (turn == 58) {
            return extra.is_sss ? 210.0 : (26.0 * static_cast<double>(extra.ss_persons_count));
        }
        if (extra.ss_fail_rate >= 30) {
            return -20.0;  // Recover energy before SS
        }
        double v = 0.0;
        for (int i = 0; i < 5; ++i) v += static_cast<double>(extra.ss_value[i]) * stat_w[i];
        v += (5.0 * extra.ss_persons_count + (extra.is_sss ? 25.0 : 0.0)) * pt_weight;
        if (extra.ss_persons_count >= 5) {
            v = std::max(v, extra.is_sss ? 220.0 : 135.0);
        } else {
            v *= 0.35;  // Strongly prefer saving SS until 5 full heads unless turn 58
        }
        return v;
    }

    if (a.is_training()) {
        const int t = static_cast<int>(a.kind);
        double value = 0.0;

        // Charging value when domestic
        if (turn >= 2 && !extra.is_abroad) {
            const double ch_w = (turn < 20) ? 12.0 : (turn < 40) ? 10.0 : (turn < 58) ? 5.0 : 0.0;
            double exp_ch = static_cast<double>(extra.train_charge_gain[t]);
            if (extra.train_has_mei[t]) {
                value += 10.0;
                exp_ch += 2.0;
                if (extra.mei_rarity == 1 && larc_mei_bond(s, extra) < db.larc.mei.high_bond_threshold) {
                    exp_ch += 2.0;
                }
            }
            value += ch_w * exp_ch;
        } else if (extra.is_abroad && turn < 50) {
            value += 0.30 * static_cast<double>(extra.abroad_aptitude_pt_gain[t]);
            if (extra.train_has_mei[t]) {
                value += 0.30 * 20.0 + 10.0;
            }
        }

        // Bond & Hint value
        int hint_n = 0;
        for (int h = 0; h < 5; ++h) {
            const int pid = s.distribution[t][h];
            if (pid < 0) break;
            if (pid < 6 && s.persons[pid].is_hint) hint_n++;
        }
        for (int h = 0; h < 5; ++h) {
            const int pid = s.distribution[t][h];
            if (pid < 0) break;
            if (pid >= 6 || s.persons[pid].kind != PERSON_SUPPORT_CARD) continue;
            const PersonState& p = s.persons[pid];
            if (p.bond < 80) {
                double jb = 7.0 + ((s.statuses & STATUS_CHARMING) != 0 ? 2.0 : 0.0);
                if (p.is_hint && hint_n > 0) {
                    jb += (5.0 + ((s.statuses & STATUS_CHARMING) != 0 ? 2.0 : 0.0)) / static_cast<double>(hint_n);
                }
                jb = std::min(static_cast<double>(80 - p.bond), jb);
                value += jb * 2.5;
            }
            if (p.is_hint && hint_n > 0) {
                for (int i = 0; i < 5; ++i) {
                    value += static_cast<double>(p.card.vals.hint_bonus[i]) * stat_w[i] / static_cast<double>(hint_n);
                }
                value += static_cast<double>(p.card.vals.hint_bonus[STAT_PT]) * pt_weight / static_cast<double>(hint_n);
            }
        }

        // Stat gains with cap/overflow damping
        const float turn_reserve = (turn >= 60)
            ? 40.0f * static_cast<float>(std::max(0, 65 - turn))
            : 20.0f * static_cast<float>(std::max(0, 65 - turn));
        for (int i = 0; i < 5; ++i) {
            float gain = static_cast<float>(s.train_value[t][i]);
            float remain = std::max(0.0f, static_cast<float>(s.stat_caps[i] - s.stats[i] - 70));
            if (gain > remain) gain = remain;
            const float rem_after = remain - gain;
            if (turn_reserve > 1.0f && rem_after < turn_reserve) {
                if (remain < turn_reserve) {
                    gain = 0.5f * (remain * remain - rem_after * rem_after) / turn_reserve;
                } else {
                    gain = (remain - turn_reserve) + 0.5f * turn_reserve - 0.5f * rem_after * rem_after / turn_reserve;
                }
            }
            value += static_cast<double>(gain) * stat_w[i];
        }
        value += static_cast<double>(s.train_value[t][STAT_PT]) * pt_weight;
        value += vital_delta_val(s.energy + s.train_energy[t]);

        // Failure expectation
        const double fr = static_cast<double>(s.train_fail_rate[t]);
        if (fr > 0.0) {
            double fail_v = 5.0;
            if (t != STAT_WIT) {
                const double big_p = (fr >= 20.0) ? (0.01 * fr) : 0.0;
                fail_v = big_p * (-90.0) + (1.0 - big_p) * (-30.0);
            }
            value = 0.01 * fr * fail_v + (1.0 - 0.01 * fr) * value;
        }

        // Penalty for spending aptitude Pt on Lv3 upgrades during Classic overseas
        if (upgrade_pt_spent > 0) {
            const double pt_cost_w = (turn < 50) ? 0.35 : 0.08;
            value -= pt_cost_w * static_cast<double>(upgrade_pt_spent);
        }
        return value;
    }

    return -1000.0;
}

using uma::json_helpers::parse_goal_from_json;
using uma::json_helpers::parse_search_config_from_json;

bool build_larc_state_from_json(
    const nlohmann::json& req,
    const GameDatabase& db,
    BaseState& state,
    LarcExtraState& extra) {
    int uma_id = 100101;
    int uma_stars = 3;
    std::array<int, 6> card_ids = {30161, 30134, 30152, 30147, 30160, 30107};
    std::array<int, 6> card_lbs = {4, 4, 4, 4, 4, 4};
    std::array<int, 5> inh_blue = {9, 0, 9, 0, 0};
    std::array<int16_t, 6> inh_extra = {30, 20, 30, 10, 10, 100};

    json_helpers::parse_uma_and_deck_init(req, uma_id, uma_stars, card_ids, card_lbs, inh_extra);

    Rng rng(12345);
    if (!init_larc_game(state, extra, db, rng, uma_id, uma_stars, card_ids, card_lbs, inh_blue, inh_extra)) {
        return false;
    }

    json_helpers::apply_uma_overrides_from_json(req, db, state);

    if (req.contains("state") && req["state"].is_object()) {
        const auto& st = req["state"];
        json_helpers::apply_common_state_from_json(st, state, extra.mei_card_idx);
        state.total_turns = static_cast<int8_t>(db.larc.total_turns);
        if (state.turn >= 2 && !extra.npcs_initialized) {
            larc_init_npcs_turn3(state, extra, db, rng);
        }
        if (st.contains("scenario_extra") && st["scenario_extra"].is_object()) {
            LarcScenario::extra_from_json(st["scenario_extra"], extra);
        }

        // Rebuild head_distribution from BaseState::distribution if scenario_extra didn't explicitly supply head_distribution
        const bool has_explicit_head_dist =
            st.contains("scenario_extra") && st["scenario_extra"].is_object() &&
            st["scenario_extra"].contains("head_distribution");
        if (!has_explicit_head_dist && st.contains("training_distribution")) {
            static constexpr const char* kTrainKeys[5] = {"speed", "stamina", "power", "guts", "wit"};
            const auto& td = st["training_distribution"];
            std::array<int, 6> slot_to_head{-1, -1, -1, -1, -1, -1};
            for (int hid = 0; hid < extra.normal_card_count && hid < 15; ++hid) {
                const int slot = extra.heads[hid].card_slot;
                if (slot >= 0 && slot < 6) slot_to_head[slot] = hid;
            }
            int next_npc_head = std::clamp<int>(extra.normal_card_count, 0, 15);
            for (int t = 0; t < 5; ++t) {
                extra.head_distribution[t].fill(-1);
                int out_h = 0;
                for (int h = 0; h < 5 && out_h < 5; ++h) {
                    const int pid = state.distribution[t][h];
                    if (pid < 0) break;
                    if (pid < 6) {
                        if (pid == extra.mei_card_idx) {
                            extra.head_distribution[t][out_h++] = kHeadMei;
                        } else if (slot_to_head[pid] >= 0) {
                            extra.head_distribution[t][out_h++] = static_cast<int8_t>(slot_to_head[pid]);
                        }
                    } else if (pid == 6) {
                        extra.head_distribution[t][out_h++] = kHeadDirector;
                    } else if (pid == 7) {
                        extra.head_distribution[t][out_h++] = kHeadReporter;
                    } else if (pid == 8) {
                        extra.head_distribution[t][out_h++] = kHeadMei;
                    }
                }
                // Map live-observed white-ring L'Arc rivals ("larc_rival") into NPC head slots
                if (td.is_object() && td.contains(kTrainKeys[t]) && td[kTrainKeys[t]].is_object() &&
                    td[kTrainKeys[t]].contains("npcs") && td[kTrainKeys[t]]["npcs"].is_array()) {
                    for (const auto& nv : td[kTrainKeys[t]]["npcs"]) {
                        if (out_h >= 5 || next_npc_head >= 15) break;
                        if (nv.is_string() && nv.get<std::string>() == "larc_rival") {
                            extra.head_distribution[t][out_h++] = static_cast<int8_t>(next_npc_head++);
                        }
                    }
                }
                // Apply per-tab observed 3-segment star charges when provided by client vision
                if (st.contains("scenario_extra") && st["scenario_extra"].is_object() &&
                    st["scenario_extra"].contains("observed_tab_charges") &&
                    st["scenario_extra"]["observed_tab_charges"].is_object() &&
                    st["scenario_extra"]["observed_tab_charges"].contains(kTrainKeys[t])) {
                    const auto& ch_arr = st["scenario_extra"]["observed_tab_charges"][kTrainKeys[t]];
                    if (ch_arr.is_array()) {
                        for (std::size_t idx = 0; idx < std::min<std::size_t>(ch_arr.size(), static_cast<std::size_t>(out_h)); ++idx) {
                            if (ch_arr[idx].is_number_integer()) {
                                const int hid = extra.head_distribution[t][idx];
                                if (hid >= 0 && hid < 15) {
                                    extra.heads[hid].charge = static_cast<int8_t>(std::clamp(ch_arr[idx].get<int>(), 0, 3));
                                }
                            }
                        }
                    }
                }
            }
        }

        if (state.turn < 2) {
            extra.ss_persons_count = 0;
            extra.ss_persons_count_last_turn = 0;
            extra.is_sss = false;
            extra.ss_persons.fill(-1);
        }

        extra.is_abroad = is_larc_abroad_turn(state.turn);
        state.is_mandatory_race_turn = (state.turn >= 0 && state.turn < 67)
            ? db.larc.is_fixed_race_turn[state.turn]
            : false;
        LarcScenario::calculate_training(state, extra, db);

        // Anchor root training values & rainbows to live OCR observations when provided by client
        if (st.contains("observed_train_deltas") && st["observed_train_deltas"].is_object()) {
            static constexpr const char* kTrainKeys[5] = {"speed", "stamina", "power", "guts", "wit"};
            const auto& otd = st["observed_train_deltas"];
            for (int t = 0; t < 5; ++t) {
                if (!otd.contains(kTrainKeys[t]) || !otd[kTrainKeys[t]].is_array()) continue;
                const auto& arr = otd[kTrainKeys[t]];
                if (arr.size() < 6) continue;
                int sum_pos = 0;
                for (int k = 0; k < 6; ++k) sum_pos += std::max(0, arr[k].get<int>());
                if (sum_pos > 0) {
                    for (int k = 0; k < 6; ++k) {
                        state.train_value[t][k] = static_cast<int16_t>(std::clamp(arr[k].get<int>(), 0, 200));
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
                    }
                }
            }
        }
    }
    return true;
}

class LarcScenarioEngine final : public IScenarioEngine {
public:
    LarcScenarioEngine() = default;
    LarcScenarioEngine(
        std::shared_ptr<const IUafEvaluator> high_eval,
        std::shared_ptr<const IUafEvaluator> balanced_eval)
        : high_eval_(std::move(high_eval)), balanced_eval_(std::move(balanced_eval)) {}

    std::string_view scenario_key() const noexcept override { return "larc"; }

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
        LarcExtraState extra;
        if (!build_larc_state_from_json(request, db, state, extra)) {
            return {{"error", "Failed to initialize L'Arc state from request"}};
        }
        const GoalConfig goal = parse_goal_from_json(request);
        const SearchConfig cfg = parse_search_config_from_json(request);
        const IUafEvaluator* eval = select_evaluator(request);

        const SearchResult res = (eval != nullptr)
            ? StochasticMcts<LarcScenario>::search_with_nn(state, extra, goal, cfg, db, eval)
            : StochasticMcts<LarcScenario>::search(state, extra, goal, cfg, db);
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
            {"scenario", "larc"},
            {"onnx_backend", eval ? std::string(eval->backend_name()) : std::string("none (pure_mcts)")},
            {"best_action", action_to_string(res.best_action)},
            {"latency_ms", res.latency_ms},
            {"simulations_run", res.simulations_run},
            {"candidates", std::move(candidates_j)}
        };
    }

    nlohmann::json infer_event(const nlohmann::json& request, const GameDatabase& db) const override {
        BaseState state;
        LarcExtraState extra;
        if (!build_larc_state_from_json(request, db, state, extra)) {
            return {{"error", "Failed to initialize L'Arc state from request"}};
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
                if (all_digits && sid > 0) dst.skill_values_by_id[sid] = val;
                else dst.skill_values_by_name[key] = val;
            }
        };
        if (request.contains("goal") && request["goal"].is_object() && request["goal"].contains("skill_values")) {
            parse_skill_values(request["goal"]["skill_values"], ctx);
        }
        if (request.contains("event_context") && request["event_context"].is_object() &&
            request["event_context"].contains("skill_values")) {
            parse_skill_values(request["event_context"]["skill_values"], ctx);
        }

        const bool use_direct_nn_event = (eval != nullptr && cfg.max_simulations == 0);
        const EventEvalResult res = use_direct_nn_event
            ? StochasticMcts<LarcScenario>::evaluate_event_with_nn(state, extra, ctx, goal, cfg, db, eval)
            : StochasticMcts<LarcScenario>::evaluate_event(state, extra, ctx, goal, cfg, db);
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
            {"scenario", "larc"},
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

int larc_get_training_level(const BaseState& s, const LarcExtraState& extra, int train_idx) noexcept {
    if (extra.is_abroad) return 5;
    if (train_idx < 0 || train_idx >= 5) return 0;
    return std::clamp(static_cast<int>(s.facility_train_counts[train_idx]) / 4, 0, 4);
}

int larc_buy_upgrade_cost(const LarcExtraState& extra, int idx, int target_level, const GameDatabase& db) noexcept {
    if (idx < 0 || idx >= 10) return -1;
    const int cur = extra.potential_levels[idx];
    if (cur == 0) return -1;
    if (cur == 1) {
        if (target_level == 2) return db.larc.potential_lv2_costs[idx];
        if (target_level == 3 && idx < 8) {
            return db.larc.potential_lv2_costs[idx] + db.larc.potential_lv3_costs[idx];
        }
        return -1;
    }
    if (cur == 2) {
        if (target_level == 2) return 0;
        if (target_level == 3 && idx < 8) return db.larc.potential_lv3_costs[idx];
        return -1;
    }
    return -1;
}

bool larc_try_buy_upgrade(BaseState& s, LarcExtraState& extra, int idx, int target_level, const GameDatabase& db) noexcept {
    const int cost = larc_buy_upgrade_cost(extra, idx, target_level, db);
    if (cost < 0 || cost > extra.aptitude_pt) return false;
    if (cost == 0) return true;
    extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt - cost);
    extra.potential_levels[idx] = static_cast<int8_t>(target_level);
    if (target_level == 3) {
        LarcScenario::calculate_training(s, extra, db);
    }
    return true;
}

int larc_remove_debuffs_cost(const LarcExtraState& extra, int n, const GameDatabase& db) noexcept {
    int total = 0;
    const int lim = std::min(n, 9);
    for (int i = 0; i < lim; ++i) {
        if (extra.is_debuff_allowed_first_larc(i)) continue;
        if (extra.potential_levels[i] == 0) return 10000;
        if (extra.potential_levels[i] == 1) total += db.larc.potential_lv2_costs[i];
    }
    return total;
}

bool larc_try_remove_debuffs(BaseState& s, LarcExtraState& extra, int n, const GameDatabase& db) noexcept {
    const int cost = larc_remove_debuffs_cost(extra, n, db);
    if (extra.aptitude_pt < cost) return false;
    const int lim = std::min(n, 9);
    for (int i = 0; i < lim; ++i) {
        if (extra.is_debuff_allowed_first_larc(i)) continue;
        if (extra.potential_levels[i] == 1) {
            (void)larc_try_buy_upgrade(s, extra, i, 2, db);
        }
    }
    return true;
}

double larc_sss_prob(int ss_win_since_last_sss) noexcept {
    return (ss_win_since_last_sss >= 8) ? 1.0 : (0.12 + 0.056 * static_cast<double>(std::max(0, ss_win_since_last_sss)));
}

void LarcScenario::init_extra(BaseState& s, ExtraState& extra, const GameDatabase& db, Rng& rng) noexcept {
    extra = ExtraState{};
    s.total_turns = static_cast<int8_t>(db.larc.total_turns);
    s.mandatory_race_mask = {0, 0};
    for (int t = 0; t < 67; ++t) {
        if (db.larc.is_fixed_race_turn[t]) {
            s.set_mandatory_race_at(t);
        }
    }
    s.is_mandatory_race_turn = s.is_mandatory_race_at(s.turn);
    extra.is_abroad = is_larc_abroad_turn(s.turn);

    s.friend_card_idx = -1;
    s.friend_recovery_mult = 1.0;
    s.friend_effect_mult = 1.0;

    int normal_n = 0;
    for (int i = 0; i < 6; ++i) {
        PersonState& p = s.persons[i];
        if (p.card.card_type == CARD_FRIEND || p.card.card_type == CARD_GROUP) {
            if ((p.card.card_id == db.larc.mei.ssr_card_id || p.card.card_id == db.larc.mei.r_card_id) &&
                extra.mei_card_idx < 0) {
                extra.mei_card_idx = static_cast<int8_t>(i);
                s.friend_card_idx = static_cast<int8_t>(i);
                p.kind = PERSON_SCENARIO_FRIEND;
                const int lb = std::clamp(p.card.lb, 0, 4);
                if (p.card.card_id == db.larc.mei.ssr_card_id) {
                    extra.mei_rarity = 1;
                    s.friend_recovery_mult = db.larc.mei.vital_bonus_ssr_by_lb[lb] + 1e-10;
                    s.friend_effect_mult = db.larc.mei.status_bonus_ssr_by_lb[lb] + 1e-10;
                } else {
                    extra.mei_rarity = 2;
                    s.friend_recovery_mult = db.larc.mei.vital_bonus_r_by_lb[lb] + 1e-10;
                    s.friend_effect_mult = db.larc.mei.status_bonus_r_by_lb[lb] + 1e-10;
                }
            } else {
                p.kind = PERSON_OTHER_FRIEND;
            }
        } else {
            LarcHeadState& hd = extra.heads[normal_n++];
            hd.is_support_card = 1;
            hd.card_slot = static_cast<int8_t>(i);
            hd.is_link = db.larc.is_link_chara(p.card.chara_id) ? 1 : 0;
        }
    }
    extra.normal_card_count = static_cast<int8_t>(normal_n);
    for (int i = normal_n; i < 15; ++i) {
        extra.heads[i] = LarcHeadState{};
        extra.heads[i].is_support_card = 0;
        extra.heads[i].card_slot = -1;
    }

    if (extra.mei_card_idx < 0) {
        s.persons[8] = PersonState{};
        s.persons[8].kind = PERSON_NONCARD_FRIEND;
    } else {
        s.persons[8] = PersonState{};
        s.persons[8].kind = PERSON_NONE;
    }

    larc_distribute_turn(s, extra, db, rng);
}

void LarcScenario::legal_actions(
    const BaseState& s,
    const ExtraState& extra,
    const GameDatabase& db,
    ActionList& out) noexcept {
    out.clear();
    if (is_terminal(s, extra) || s.is_mandatory_race_turn) return;

    if (!extra.is_abroad) {
        for (int t = 0; t < 5; ++t) {
            out.push_back(Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), 0});
        }
        if (s.turn >= 2 && extra.ss_persons_count > 0) {
            out.push_back(Action{ACT_SS_MATCH, 0});
        }
        out.push_back(Action{ACT_REST, 0});
        out.push_back(Action{ACT_OUTING, 0});
        const bool friend_avail = (extra.mei_card_idx >= 0 &&
            s.persons[extra.mei_card_idx].friend_stage >= 2 && s.friend_outing_used < 5);
        if (friend_avail) {
            out.push_back(Action{ACT_OUTING, 1});  // explicit normal outing option
        }
        if (has_negative_status(s.statuses)) {
            out.push_back(Action{ACT_INFIRMARY, 0});
        }
        if (s.turn > 12) {
            out.push_back(Action{ACT_RACE, 0});
        }
        return;
    }

    // Overseas expedition turns (36..39, 41, 60..63, 65):
    // 5 trainings x legal Lv3 upgrade masks + overseas baguette rest
    const int t_turn = s.turn;
    const bool allow_pt10 = (t_turn >= 36 && t_turn <= 39);
    const bool allow_vital20 = (t_turn >= 60 && t_turn <= 65);

    for (int t = 0; t < 5; ++t) {
        // Plain training (no upgrade)
        out.push_back(Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), 0});

        const int up50 = db.larc.upgrade_id_50p_each_train[t];
        const int cost50 = larc_buy_upgrade_cost(extra, up50, 3, db);
        const bool can50 = (cost50 > 0 && cost50 <= extra.aptitude_pt);
        if (can50) {
            out.push_back(Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), larc_param_from_buy_mask(LARC_BUY_50P)});
        }

        if (allow_pt10) {
            const int cost_pt = larc_buy_upgrade_cost(extra, 5, 3, db);
            if (cost_pt > 0 && cost_pt <= extra.aptitude_pt) {
                out.push_back(Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), larc_param_from_buy_mask(LARC_BUY_PT10)});
                if (can50 && cost50 + cost_pt <= extra.aptitude_pt) {
                    out.push_back(Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), larc_param_from_buy_mask(LARC_BUY_50P | LARC_BUY_PT10)});
                }
            }
        } else if (allow_vital20 && t != STAT_WIT) {
            const int cost_vit = larc_buy_upgrade_cost(extra, 6, 3, db);
            if (cost_vit > 0 && cost_vit <= extra.aptitude_pt) {
                out.push_back(Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), larc_param_from_buy_mask(LARC_BUY_VITAL20)});
                if (can50 && cost50 + cost_vit <= extra.aptitude_pt) {
                    out.push_back(Action{static_cast<ActionKind>(ACT_TRAIN_SPD + t), larc_param_from_buy_mask(LARC_BUY_50P | LARC_BUY_VITAL20)});
                }
            }
        }
    }

    out.push_back(Action{ACT_REST, 0});  // Overseas baguette rest
}

void LarcScenario::calculate_training(BaseState& s, ExtraState& extra, const GameDatabase& db) noexcept {
    const CoreConstants& c = db.constants;
    const LarcScenarioData& larc = db.larc;

    // 1. Static bonuses from unlocked overseas aptitudes
    extra.static_bonus.fill(0);
    for (int i = 0; i < 5; ++i) {
        if (extra.potential_levels[larc.upgrade_id_50p_each_train[i]] >= 1) {
            extra.static_bonus[i] += 3;
        }
    }
    if (extra.potential_levels[5] >= 1) extra.static_bonus[STAT_PT] += 10;
    if (extra.potential_levels[5] >= 3) extra.static_bonus[STAT_PT] += 10;
    if (extra.potential_levels[6] >= 1) extra.static_bonus[STAT_STA] += 3;
    if (extra.potential_levels[7] >= 1) extra.static_bonus[STAT_GUT] += 3;

    // 2. Expectation (Star Gauge) training bonus
    const int bonus_idx = std::clamp((extra.support_pt_all + 85) / (larc.support_pt_per_percent * 5), 0, 40);
    extra.expectation_train_bonus = static_cast<int16_t>(larc.train_bonus_every_5pct[bonus_idx]);

    int total_facility_lv = 0;
    for (int t = 0; t < 5; ++t) {
        total_facility_lv += (larc_get_training_level(s, extra, t) + 1);
    }

    // 3. Per-training calculations
    for (int t = 0; t < 5; ++t) {
        int person_count = 0;  // Support cards + NPCs (excluding director/reporter/noncard Mei)
        int npc_count = 0;
        int shining_num = 0;
        bool has_mei_card = false;

        std::array<int, 5> card_slots{};
        std::array<bool, 5> card_shining{};
        int card_n = 0;

        for (int h = 0; h < 5; ++h) {
            const int hid = extra.head_distribution[t][h];
            if (hid < 0) break;
            if (hid < 15) {
                person_count++;
                const LarcHeadState& hd = extra.heads[hid];
                if (hd.is_support_card && hd.card_slot >= 0 && hd.card_slot < 6) {
                    const int slot = hd.card_slot;
                    const bool sh = is_card_shining(s, slot, t, c);
                    card_slots[card_n] = slot;
                    card_shining[card_n] = sh;
                    card_n++;
                    if (sh) shining_num++;
                } else {
                    npc_count++;
                }
            } else if (hid == kHeadMei && extra.mei_card_idx >= 0 && extra.mei_card_idx < 6) {
                person_count++;
                has_mei_card = true;
                card_slots[card_n] = extra.mei_card_idx;
                card_shining[card_n] = false;
                card_n++;
            }
        }

        s.train_shining_num[t] = static_cast<int8_t>(shining_num);
        extra.train_npc_count[t] = static_cast<int8_t>(npc_count);
        extra.train_has_mei[t] = has_mei_card;

        // Expected charge gain if domestic & turn >= 2
        int ch_gain = 0;
        int full_gain = 0;
        if (!extra.is_abroad && s.turn >= 2) {
            const int per_head = shining_num + 1;
            for (int h = 0; h < 5; ++h) {
                const int hid = extra.head_distribution[t][h];
                if (hid < 0) break;
                if (hid < 15) {
                    const int cur = extra.heads[hid].charge;
                    if (cur < 3) {
                        ch_gain += std::min(per_head, 3 - cur);
                        if (cur + per_head >= 3) full_gain++;
                    }
                }
            }
        }
        extra.train_charge_gain[t] = static_cast<int8_t>(ch_gain);
        extra.train_full_charge_gain[t] = static_cast<int8_t>(full_gain);

        const int lv = larc_get_training_level(s, extra, t);
        double total_training = 0.0;
        double total_mood = 0.0;
        double total_friendship_mult = 1.0;
        double energy_cost_mult = 1.0;
        double fail_rate_mult = 1.0;
        double basic_bonus[6] = {0, 0, 0, 0, 0, 0};
        double vital_delta = static_cast<double>(larc.training_basic_values[t][lv][6]);

        for (int ci = 0; ci < card_n; ++ci) {
            const int slot = card_slots[ci];
            const bool sh = card_shining[ci];
            const CardTrainingEffect eff = compute_card_effect(
                s.persons[slot], s, t, sh, person_count, shining_num, std::min(lv, 4), total_facility_lv);
            for (int k = 0; k < 6; ++k) basic_bonus[k] += eff.stat_bonus[k];
            if (sh) {
                total_friendship_mult *= (1.0 + 0.01 * eff.friendship_bonus);
                if (t == STAT_WIT) vital_delta += static_cast<double>(eff.wit_energy_bonus);
            }
            total_training += eff.training_bonus;
            total_mood += eff.mood_bonus;
            energy_cost_mult *= (1.0 - 0.01 * eff.energy_cost_down);
            fail_rate_mult *= (1.0 - 0.01 * eff.fail_rate_down);
        }

        s.train_fail_rate[t] = static_cast<int8_t>(
            larc_calculate_failure_rate(s, extra, t, fail_rate_mult, c));

        if (extra.is_abroad) {
            extra.abroad_aptitude_pt_gain[t] = static_cast<int16_t>(
                person_count * 20 + shining_num * 20 + (t == STAT_WIT ? 30 : 50));
        } else {
            extra.abroad_aptitude_pt_gain[t] = 0;
        }

        const double partner_mult = 1.0 + c.training_partner_bonus_per_card * static_cast<double>(person_count);
        const double train_mult = 1.0 + 0.01 * total_training;
        const double mood_basic = 0.1 * static_cast<double>(s.mood - 3);
        const double mood_mult = 1.0 + mood_basic * (1.0 + 0.01 * total_mood);
        const double total_mult = partner_mult * total_friendship_mult * train_mult * mood_mult;

        double upper_rate = 1.0 + 0.01 * static_cast<double>(extra.expectation_train_bonus);
        if (extra.is_abroad && extra.potential_levels[larc.upgrade_id_50p_each_train[t]] >= 3) {
            upper_rate += 0.50;
        }
        if (extra.potential_levels[8] >= 1) {
            upper_rate += 0.05;
        }
        if (extra.potential_levels[7] >= 3 && shining_num > 0) {
            upper_rate *= 1.20;
        }

        for (int k = 0; k < 6; ++k) {
            const int base_v = larc.training_basic_values[t][lv][k];
            if (base_v <= 0) {
                s.train_value[t][k] = 0;
                continue;
            }
            const double growth = (k < 5) ? (1.0 + 0.01 * static_cast<double>(s.growth_rates[k])) : 1.0;
            const int lower = std::min(c.training_single_gain_cap,
                static_cast<int>(total_mult * (static_cast<double>(base_v) + basic_bonus[k]) * growth));
            if (lower <= 0) {
                s.train_value[t][k] = 0;
                continue;
            }
            const int total = static_cast<int>(static_cast<double>(lower + extra.static_bonus[k]) * upper_rate);
            const int upper = std::clamp(total - lower, 0, c.training_single_gain_cap);
            s.train_value[t][k] = static_cast<int16_t>(lower + upper);
        }

        if (vital_delta < 0.0) {
            vital_delta *= energy_cost_mult;
            if (extra.is_abroad && extra.potential_levels[6] >= 3) {
                vital_delta *= 0.80;
            }
        }
        int e_int = static_cast<int>(std::lround(vital_delta));
        e_int = std::clamp(e_int, -static_cast<int>(s.energy), static_cast<int>(s.max_energy) - static_cast<int>(s.energy));
        s.train_energy[t] = static_cast<int8_t>(e_int);
    }

    // 4. SS Match projected gains & fail rate
    extra.ss_value.fill(0);
    if (!extra.is_abroad && extra.ss_persons_count > 0) {
        int link_n = 0;
        for (int i = 0; i < extra.ss_persons_count && i < 5; ++i) {
            const int hid = extra.ss_persons[i];
            if (hid >= 0 && hid < 15 && extra.heads[hid].is_link) link_n++;
        }
        const int p = extra.ss_persons_count;
        int total_val = (s.turn < 40)
            ? static_cast<int>(5 * p + (4 * p + 2 * link_n) * (0.8 + static_cast<double>(extra.support_pt_all) * 6e-6))
            : static_cast<int>(5 * p + (5 * p + 2 * link_n) * (1.0 + static_cast<double>(extra.support_pt_all) * 6e-6));
        if (extra.is_sss) total_val += 75;
        total_val = std::max(0, total_val - (4 * p + 2 * link_n));
        const int div5 = total_val / 5;
        for (int i = 0; i < 5; ++i) extra.ss_value[i] = static_cast<int16_t>(div5);
        for (int i = 0; i < total_val - div5 * 5 && i < 5; ++i) extra.ss_value[i]++;
        for (int i = 0; i < p && i < 5; ++i) {
            const int hid = extra.ss_persons[i];
            if (hid >= 0 && hid < 15) {
                const int st = std::clamp<int>(extra.heads[hid].status_type, 0, 4);
                extra.ss_value[st] = static_cast<int16_t>(extra.ss_value[st] + (extra.heads[hid].is_link ? 6 : 4));
            }
        }

        if (extra.is_sss) extra.ss_fail_rate = 0;
        else if (s.energy < 1) extra.ss_fail_rate = 80;
        else if (s.energy < 10) extra.ss_fail_rate = 50;
        else if (s.energy < 20) extra.ss_fail_rate = 30;
        else extra.ss_fail_rate = 0;
    } else {
        extra.ss_fail_rate = 0;
    }
}

void LarcScenario::step(BaseState& s, ExtraState& extra, Action action, const GameDatabase& db, Rng& rng) noexcept {
    if (is_terminal(s, extra)) return;
    if (s.is_mandatory_race_turn) {
        larc_advance_to_next_decision(s, extra, db, rng);
        return;
    }

    const CoreConstants& c = db.constants;

    if (action.kind == ACT_REST) {
        if (extra.is_abroad) {
            add_energy(s, 50);
            add_mood(s, 1);
            extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + 100);
        } else {
            const double u = rng.next_double();
            if (u < c.rest_well_prob) {
                add_energy(s, c.rest_well_energy);
            } else if (u < c.rest_well_prob + c.rest_normal_prob) {
                add_energy(s, c.rest_normal_energy);
            } else {
                add_energy(s, c.rest_sleep_energy);
                if (rng.bernoulli(c.rest_night_owl_prob)) {
                    s.statuses |= STATUS_NIGHT_OWL;
                }
            }
        }
    } else if (action.kind == ACT_OUTING) {
        if (!extra.is_abroad) {
            const bool friend_avail = (extra.mei_card_idx >= 0 &&
                s.persons[extra.mei_card_idx].friend_stage >= 2 && s.friend_outing_used < 5);
            if (action.param == 0 && friend_avail) {
                larc_handle_mei_outing(s, extra, db);
            } else {
                if (rng.next_int(2) != 0) {
                    add_mood(s, 2);
                } else {
                    add_mood(s, 1);
                    add_energy(s, 10);
                }
            }
        }
    } else if (action.kind == ACT_INFIRMARY) {
        if (!extra.is_abroad) {
            s.statuses &= static_cast<uint16_t>(~STATUS_ALL_NEGATIVE_MASK);
            add_energy(s, c.infirmary_energy);
        }
    } else if (action.kind == ACT_RACE) {
        if (!extra.is_abroad && s.turn > 12) {
            add_all_stats(s, 1);
            larc_run_race_reward(s, 2, 40);
            add_energy(s, -15);
            s.fans += 5000;
            if (rng.bernoulli(0.10)) add_mood(s, 1);
            for (int i = 0; i < 2; ++i) {
                larc_charge_head(extra, rng.next_int(15), 1);
            }
        }
    } else if (action.kind == ACT_SS_MATCH) {
        if (!extra.is_abroad && extra.ss_persons_count > 0) {
            larc_run_ss(s, extra, db, rng);
        }
    } else if (action.is_training()) {
        const int t = static_cast<int>(action.kind);

        // Apply chosen overseas Lv3 upgrades
        if (extra.is_abroad) {
            const int mask = larc_buy_mask_from_param(action.param);
            bool bought = false;
            if ((mask & LARC_BUY_50P) != 0) {
                if (larc_try_buy_upgrade(s, extra, db.larc.upgrade_id_50p_each_train[t], 3, db)) bought = true;
            }
            if ((mask & LARC_BUY_PT10) != 0 && s.turn < 41) {
                if (larc_try_buy_upgrade(s, extra, 5, 3, db)) bought = true;
            }
            if ((mask & LARC_BUY_VITAL20) != 0 && s.turn >= 60) {
                if (larc_try_buy_upgrade(s, extra, 6, 3, db)) bought = true;
            }
            if (bought) calculate_training(s, extra, db);
        }

        // UmaAi auto-buy Friend+20% (idx 7) & Pt+10 (idx 5) at turn 41 and turns >= 43
        if (s.turn == 41) {
            const int pt_if_ok = extra.aptitude_pt + extra.abroad_aptitude_pt_gain[t];
            const int debuff_cost = larc_remove_debuffs_cost(extra, 8, db);
            int rem_ok = pt_if_ok - debuff_cost;
            int rem_fail = extra.aptitude_pt - debuff_cost;
            bool buy20 = false;
            if (extra.potential_levels[7] < 3) {
                if (rem_fail >= 300 || (rem_ok >= 300 && s.train_fail_rate[t] < 90)) {
                    buy20 = true;
                }
            }
            if (buy20) {
                rem_ok -= 300;
                rem_fail -= 300;
            }
            const bool buy10 = (rem_ok >= 200 && s.train_fail_rate[t] < 5 && extra.potential_levels[5] < 3);
            bool any_up = false;
            if (buy20 && larc_try_buy_upgrade(s, extra, 7, 3, db)) any_up = true;
            if (buy10 && extra.potential_levels[7] == 3 && larc_try_buy_upgrade(s, extra, 5, 3, db)) any_up = true;
            if (any_up) calculate_training(s, extra, db);
        } else if (s.turn >= 43) {
            bool any_up = false;
            if (extra.potential_levels[7] < 3 && larc_try_buy_upgrade(s, extra, 7, 3, db)) any_up = true;
            if (extra.potential_levels[5] < 3 && extra.potential_levels[7] == 3 && larc_try_buy_upgrade(s, extra, 5, 3, db)) {
                any_up = true;
            }
            if (any_up) calculate_training(s, extra, db);
        }

        const int fr = s.train_fail_rate[t];
        if (fr > 0 && rng.next_int(100) < fr) {
            if (t == STAT_WIT) {
                add_energy(s, 5);
            } else if (fr >= 20 && rng.next_int(100) < fr) {
                // Major fail
                add_stat(s, t, s.stats[t] > 1200 ? -20 : -10);
                for (int i = 0; i < 5; ++i) {
                    add_stat(s, i, s.stats[i] > 1200 ? -8 : -4);
                }
                add_mood(s, -3);
                add_energy(s, 10);
                if (rng.bernoulli(c.major_fail_poor_prob)) {
                    s.statuses |= STATUS_PRACTICE_POOR;
                    s.statuses &= static_cast<uint16_t>(~STATUS_PRACTICE_PERFECT);
                }
            } else {
                // Minor fail
                add_stat(s, t, s.stats[t] > 1200 ? -10 : -5);
                add_mood(s, -1);
                if (rng.bernoulli(c.minor_fail_poor_prob)) {
                    s.statuses |= STATUS_PRACTICE_POOR;
                    s.statuses &= static_cast<uint16_t>(~STATUS_PRACTICE_PERFECT);
                }
            }
        } else {
            for (int i = 0; i < 5; ++i) add_stat(s, i, s.train_value[t][i]);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + s.train_value[t][STAT_PT]);
            add_energy(s, s.train_energy[t]);

            const int charge_num = (!extra.is_abroad && s.turn >= 2) ? (s.train_shining_num[t] + 1) : 0;
            StaticVec<int, 5> hint_slots;
            bool clicked_mei_card = false;

            for (int h = 0; h < 5; ++h) {
                const int hid = extra.head_distribution[t][h];
                if (hid < 0) break;
                if (hid < 15) {
                    const LarcHeadState& hd = extra.heads[hid];
                    if (hd.is_support_card && hd.card_slot >= 0 && hd.card_slot < 6) {
                        add_bond(s, hd.card_slot, 7, c);
                        if (s.persons[hd.card_slot].is_hint) {
                            hint_slots.push_back(hd.card_slot);
                        }
                    }
                    if (charge_num > 0) {
                        larc_charge_head(extra, hid, charge_num);
                    }
                } else if (hid == kHeadDirector) {
                    s.skill_pt = static_cast<int16_t>(s.skill_pt + 2);
                    add_bond(s, 6, 7, c);
                } else if (hid == kHeadReporter) {
                    add_stat(s, t, 2);
                    add_bond(s, 7, 7, c);
                } else if (hid == kHeadMei) {
                    if (extra.mei_card_idx >= 0) {
                        larc_add_mei_bond(s, extra, 4, c);
                        clicked_mei_card = true;
                    } else {
                        s.skill_pt = static_cast<int16_t>(s.skill_pt + 2);
                        larc_add_mei_bond(s, extra, 7, c);
                    }
                }
            }

            if (!hint_slots.empty()) {
                const int slot = hint_slots[rng.next_int(static_cast<int>(hint_slots.size()))];
                add_bond(s, slot, 5, c);
                const auto& hb = s.persons[slot].card.vals.hint_bonus;
                for (int i = 0; i < 5; ++i) add_stat(s, i, hb[i]);
                s.skill_pt = static_cast<int16_t>(s.skill_pt + hb[STAT_PT]);
            }

            if (clicked_mei_card) {
                larc_handle_mei_click_event(s, extra, t, db, rng);
            }

            if (extra.is_abroad) {
                extra.aptitude_pt = static_cast<int16_t>(extra.aptitude_pt + extra.abroad_aptitude_pt_gain[t]);
            } else {
                larc_add_train_level_count(s, t, 1);
            }
        }
    }

    larc_advance_to_next_decision(s, extra, db, rng);
}

bool LarcScenario::is_terminal(const BaseState& s, const ExtraState& /*extra*/) noexcept {
    return s.turn >= s.total_turns;
}

std::size_t LarcScenario::encode_tensor(
    const BaseState& s,
    const ExtraState& extra,
    const GameDatabase& db,
    std::span<float> out) noexcept {
    GoalConfig default_goal;
    if (!larc_encode_tokens(s, extra, default_goal, db, out)) {
        return 0;
    }
    return static_cast<std::size_t>(kLarcInputFloats);
}

nlohmann::json LarcScenario::extra_to_json(const ExtraState& extra) {
    nlohmann::json heads_j = nlohmann::json::array();
    for (int i = 0; i < 15; ++i) {
        const auto& hd = extra.heads[i];
        heads_j.push_back({
            {"is_support_card", hd.is_support_card != 0},
            {"card_slot", hd.card_slot},
            {"charge", hd.charge},
            {"status_type", hd.status_type},
            {"special_buff", hd.special_buff},
            {"level", hd.level},
            {"buff_level", hd.buff_level},
            {"next_three_buffs", hd.next_three_buffs},
            {"is_link", hd.is_link != 0}
        });
    }
    return {
        {"is_abroad", extra.is_abroad},
        {"support_pt_all", extra.support_pt_all},
        {"expectation_pct", static_cast<double>(extra.support_pt_all) / 1700.0},
        {"expectation_train_bonus", extra.expectation_train_bonus},
        {"aptitude_pt", extra.aptitude_pt},
        {"potential_levels", extra.potential_levels},
        {"is_sss", extra.is_sss},
        {"ss_win_total", extra.ss_win_total},
        {"ss_win_since_last_sss", extra.ss_win_since_last_sss},
        {"ss_persons_count", extra.ss_persons_count},
        {"ss_persons", extra.ss_persons},
        {"mei_card_idx", extra.mei_card_idx},
        {"mei_first_click", extra.mei_first_click},
        {"heads", std::move(heads_j)}
    };
}

bool LarcScenario::extra_from_json(const nlohmann::json& j, ExtraState& extra) {
    if (!j.is_object()) return false;
    if (j.contains("is_abroad")) extra.is_abroad = j["is_abroad"].get<bool>();
    if (j.contains("support_pt_all")) {
        extra.support_pt_all = std::max(0, j["support_pt_all"].get<int>());
    } else if (j.contains("expectation_pct")) {
        extra.support_pt_all = std::max(0, static_cast<int>(std::lround(j["expectation_pct"].get<double>() * 1700.0)));
    }
    if (j.contains("aptitude_pt")) {
        extra.aptitude_pt = static_cast<int16_t>(std::max(0, j["aptitude_pt"].get<int>()));
    } else if (j.contains("larc_shixingPt")) {
        extra.aptitude_pt = static_cast<int16_t>(std::max(0, j["larc_shixingPt"].get<int>()));
    }
    if (j.contains("potential_levels") && j["potential_levels"].is_array()) {
        for (std::size_t i = 0; i < std::min<std::size_t>(10, j["potential_levels"].size()); ++i) {
            extra.potential_levels[i] = static_cast<int8_t>(std::clamp(j["potential_levels"][i].get<int>(), 0, 3));
        }
    }
    extra.is_sss = j.value("is_sss", extra.is_sss);
    extra.ss_win_total = static_cast<int16_t>(j.value("ss_win_total", static_cast<int>(extra.ss_win_total)));
    extra.ss_win_since_last_sss = static_cast<int8_t>(j.value("ss_win_since_last_sss", static_cast<int>(extra.ss_win_since_last_sss)));
    extra.ss_persons_count = static_cast<int8_t>(std::clamp(j.value("ss_persons_count", static_cast<int>(extra.ss_persons_count)), 0, 5));
    extra.ss_persons_count_last_turn = extra.ss_persons_count;

    if (j.contains("ss_persons") && j["ss_persons"].is_array()) {
        extra.ss_persons.fill(-1);
        for (std::size_t i = 0; i < std::min<std::size_t>(5, j["ss_persons"].size()); ++i) {
            extra.ss_persons[i] = static_cast<int8_t>(j["ss_persons"][i].get<int>());
        }
    } else if (extra.ss_persons_count > 0 && extra.ss_persons[0] < 0) {
        // Synthesize valid SS head indices if client only reported ss_persons_count
        for (int i = 0; i < extra.ss_persons_count; ++i) {
            extra.ss_persons[i] = static_cast<int8_t>(i);
            extra.heads[i].charge = 3;
        }
    }

    if (j.contains("mei_first_click")) extra.mei_first_click = j["mei_first_click"].get<bool>();
    if (j.contains("mei_outing_refused")) extra.mei_outing_refused = j["mei_outing_refused"].get<bool>();
    if (j.contains("allowed_debuffs_first_larc") && j["allowed_debuffs_first_larc"].is_array()) {
        uint16_t mask = 0;
        for (std::size_t i = 0; i < std::min<std::size_t>(9, j["allowed_debuffs_first_larc"].size()); ++i) {
            if (j["allowed_debuffs_first_larc"][i].get<bool>()) {
                mask |= static_cast<uint16_t>(1u << i);
            }
        }
        extra.allowed_debuffs_first_larc_mask = mask;
    }

    if (j.contains("heads") && j["heads"].is_array()) {
        for (std::size_t i = 0; i < std::min<std::size_t>(15, j["heads"].size()); ++i) {
            const auto& hj = j["heads"][i];
            if (!hj.is_object()) continue;
            auto& hd = extra.heads[i];
            if (hj.contains("charge")) hd.charge = static_cast<int8_t>(std::clamp(hj["charge"].get<int>(), 0, 3));
            if (hj.contains("status_type")) hd.status_type = static_cast<int8_t>(std::clamp(hj["status_type"].get<int>(), 0, 4));
            if (hj.contains("special_buff")) hd.special_buff = static_cast<int8_t>(hj["special_buff"].get<int>());
            if (hj.contains("level")) hd.level = static_cast<int8_t>(hj["level"].get<int>());
            if (hj.contains("buff_level")) hd.buff_level = static_cast<int8_t>(hj["buff_level"].get<int>());
            if (hj.contains("next_three_buffs") && hj["next_three_buffs"].is_array()) {
                for (std::size_t k = 0; k < std::min<std::size_t>(3, hj["next_three_buffs"].size()); ++k) {
                    hd.next_three_buffs[k] = static_cast<int8_t>(hj["next_three_buffs"][k].get<int>());
                }
            }
        }
    }

    if (j.contains("head_distribution") && j["head_distribution"].is_array() && j["head_distribution"].size() == 5) {
        for (int t = 0; t < 5; ++t) {
            extra.head_distribution[t].fill(-1);
            if (j["head_distribution"][t].is_array()) {
                for (std::size_t h = 0; h < std::min<std::size_t>(5, j["head_distribution"][t].size()); ++h) {
                    extra.head_distribution[t][h] = static_cast<int8_t>(j["head_distribution"][t][h].get<int>());
                }
            }
        }
    }

    return true;
}

bool init_larc_game(
    BaseState& s,
    LarcExtraState& extra,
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
            inheritance_blue, inheritance_extra, db.larc.stat_caps_internal)) {
        return false;
    }
    LarcScenario::init_extra(s, extra, db, rng);
    return true;
}

std::unique_ptr<IScenarioEngine> make_larc_engine() {
    return std::make_unique<LarcScenarioEngine>();
}

std::unique_ptr<IScenarioEngine> make_larc_engine(
    std::shared_ptr<const IUafEvaluator> high_eval,
    std::shared_ptr<const IUafEvaluator> balanced_eval) {
    return std::make_unique<LarcScenarioEngine>(std::move(high_eval), std::move(balanced_eval));
}

void register_larc_engine(EngineRegistry& registry) {
    registry.register_engine("larc", []() { return make_larc_engine(); });
}

void register_larc_engine(
    EngineRegistry& registry,
    std::shared_ptr<const IUafEvaluator> high_eval,
    std::shared_ptr<const IUafEvaluator> balanced_eval) {
    registry.register_engine("larc", [high_eval, balanced_eval]() {
        return make_larc_engine(high_eval, balanced_eval);
    });
}

double HeuristicPolicy<LarcScenario>::score_action(
    const BaseState& s,
    const ExtraState& extra,
    Action a,
    const GoalConfig& goal,
    const GameDatabase& db) noexcept {
    if (a.is_training() && is_larc_buy_param(a.param) && extra.is_abroad) {
        const int t = static_cast<int>(a.kind);
        const int mask = larc_buy_mask_from_param(a.param);
        BaseState st = s;
        LarcExtraState ex = extra;
        int spent = 0;
        if ((mask & LARC_BUY_50P) != 0) {
            const int c = larc_buy_upgrade_cost(ex, db.larc.upgrade_id_50p_each_train[t], 3, db);
            if (c <= 0 || !larc_try_buy_upgrade(st, ex, db.larc.upgrade_id_50p_each_train[t], 3, db)) return -1e9;
            spent += c;
        }
        if ((mask & LARC_BUY_PT10) != 0) {
            const int c = larc_buy_upgrade_cost(ex, 5, 3, db);
            if (c <= 0 || !larc_try_buy_upgrade(st, ex, 5, 3, db)) return -1e9;
            spent += c;
        }
        if ((mask & LARC_BUY_VITAL20) != 0) {
            const int c = larc_buy_upgrade_cost(ex, 6, 3, db);
            if (c <= 0 || !larc_try_buy_upgrade(st, ex, 6, 3, db)) return -1e9;
            spent += c;
        }
        LarcScenario::calculate_training(st, ex, db);
        return larc_score_action_after_upgrades(st, ex, a, spent, goal, db);
    }
    return larc_score_action_after_upgrades(s, extra, a, 0, goal, db);
}

void HeuristicPolicy<LarcScenario>::score_actions(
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

Action HeuristicPolicy<LarcScenario>::pick_action(
    const BaseState& s,
    const ExtraState& extra,
    const GoalConfig& goal,
    const GameDatabase& db,
    Rng& rng) noexcept {
    ActionList actions;
    LarcScenario::legal_actions(s, extra, db, actions);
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

RolloutResult HeuristicPolicy<LarcScenario>::rollout_to_end(
    BaseState s,
    ExtraState extra,
    const GoalConfig& goal,
    const GameDatabase& db,
    Rng& rng) noexcept {
    while (!LarcScenario::is_terminal(s, extra)) {
        const Action a = pick_action(s, extra, goal, db, rng);
        LarcScenario::step(s, extra, a, db, rng);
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
