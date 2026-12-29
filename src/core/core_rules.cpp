#include "uma/core/core_rules.hpp"
#include "uma/core/support_card_effect.hpp"

#include <algorithm>
#include <cmath>

namespace uma {

namespace {

int sample_weighted_slot(const std::array<uint16_t, 6>& cum, Rng& rng) noexcept {
    const int total = static_cast<int>(cum[5]);
    if (total <= 0) return 5;
    const int r = rng.next_int(total);
    for (int i = 0; i < 6; ++i) {
        if (r < static_cast<int>(cum[i])) return i;
    }
    return 5;
}

int npc_bonus_tier(int bond, const std::array<int, 4>& thresholds, const std::array<int, 4>& gains) noexcept {
    int out = gains[0];
    for (int i = 1; i < 4; ++i) {
        if (bond >= thresholds[i]) out = gains[i];
    }
    return out;
}

}  // namespace

int calculate_real_status_gain(const BaseState& s, int stat_idx, int gain) noexcept {
    if (stat_idx == STAT_PT || gain <= 0) return gain;
    const int cur = static_cast<int>(s.stats[stat_idx]);
    const int headroom = std::max(0, static_cast<int>(s.stat_caps[stat_idx]) - cur);
    if (headroom <= 0) return 0;
    const int next = cur + gain;
    int real_gain = gain;
    if (next > 1200) {
        real_gain = (gain == 1) ? 2 : ((next / 2) * 2 - cur);
    }
    return std::min(real_gain, headroom);
}

void add_stat(BaseState& s, int idx, int delta) noexcept {
    if (idx < 0 || idx >= 5 || delta == 0) return;
    if (idx == STAT_SPD && delta > 0 && (s.statuses & STATUS_SLOW_METABOLISM) != 0) {
        return;
    }
    int v = static_cast<int>(s.stats[idx]) + delta;
    if (v > static_cast<int>(s.stat_caps[idx])) v = static_cast<int>(s.stat_caps[idx]);
    if (v < 1) v = 1;
    if (v > 1200) v = (v / 2) * 2;
    s.stats[idx] = static_cast<int16_t>(v);
}

void add_all_stats(BaseState& s, int delta) noexcept {
    for (int i = 0; i < 5; ++i) {
        add_stat(s, i, delta);
    }
}

void add_energy(BaseState& s, int delta) noexcept {
    int v = static_cast<int>(s.energy) + delta;
    v = std::clamp(v, 0, static_cast<int>(s.max_energy));
    s.energy = static_cast<int8_t>(v);
}

void add_mood(BaseState& s, int delta) noexcept {
    if (delta < 0) {
        if ((s.statuses & STATUS_POSITIVE_THINKING) != 0) {
            s.statuses &= ~static_cast<uint16_t>(STATUS_POSITIVE_THINKING);
            return;
        }
        int m = static_cast<int>(s.mood) + delta;
        if (m < 1) m = 1;
        s.mood = static_cast<int8_t>(m);
    } else if (delta > 0) {
        if ((s.statuses & STATUS_MIGRAINE) != 0) {
            return;
        }
        int m = static_cast<int>(s.mood) + delta;
        if (m > 5) m = 5;
        s.mood = static_cast<int8_t>(m);
    }
}

void add_bond(BaseState& s, int person_idx, int delta, const CoreConstants& c) noexcept {
    if (person_idx < 0 || person_idx >= 9 || delta == 0) return;
    PersonState& p = s.persons[person_idx];
    if (p.kind == PERSON_NONE) return;

    int adj = delta;
    if (adj > 0) {
        if (p.kind == PERSON_SCENARIO_FRIEND || p.kind == PERSON_SUPPORT_CARD ||
            p.kind == PERSON_OTHER_FRIEND || p.kind == PERSON_GROUP_CARD) {
            if ((s.statuses & STATUS_CHARMING) != 0) {
                adj += c.bond_charming_bonus;
            }
        } else if (p.kind == PERSON_DIRECTOR || p.kind == PERSON_REPORTER) {
            if ((s.statuses & STATUS_HOT_TOPIC) != 0) {
                adj += c.bond_charming_bonus;
            }
        }
    }
    const int nb = std::clamp(static_cast<int>(p.bond) + adj, 0, c.max_bond);
    p.bond = static_cast<int8_t>(nb);
}

void add_fans(BaseState& s, int base_fans) noexcept {
    if (base_fans <= 0) return;
    const double mult = 1.0 + 0.01 * s.fan_bonus_sum;
    const int gained = static_cast<int>(std::floor(mult * static_cast<double>(base_fans)));
    s.fans += gained;
}

bool is_summer_camp(int turn, const CoreConstants& c) noexcept {
    if (turn < 0 || turn >= 128) return false;
    const int word = turn >> 6;
    const int bit = turn & 63;
    return ((c.summer_camp_mask[word] >> bit) & 1ULL) != 0;
}

bool is_card_shining(const BaseState& s, int person_idx, int train_idx, const CoreConstants& c) noexcept {
    if (person_idx < 0 || person_idx >= 6) return false;
    const PersonState& p = s.persons[person_idx];
    if (p.kind == PERSON_SUPPORT_CARD) {
        return p.bond >= c.shining_bond_threshold && train_idx == p.card.card_type;
    }
    if (p.kind == PERSON_GROUP_CARD) {
        return p.friend_stage == 3;
    }
    return false;
}

void rebuild_distribution_weights(PersonState& p, const CoreConstants& c) noexcept {
    std::array<uint16_t, 6> w{};
    if (p.kind == PERSON_SUPPORT_CARD) {
        w = c.weight_stat_card;
        const int ct = p.card.card_type;
        if (ct >= 0 && ct < 5) {
            const int sp = static_cast<int>(std::lround(p.card.vals.specialty_priority));
            w[ct] = static_cast<uint16_t>(std::max(1, static_cast<int>(w[ct]) + sp));
        }
    } else if (p.kind == PERSON_SCENARIO_FRIEND || p.kind == PERSON_OTHER_FRIEND || p.kind == PERSON_GROUP_CARD) {
        w = c.weight_friend_group;
    } else {
        w = c.weight_npc;
    }

    uint16_t acc = 0;
    for (int i = 0; i < 6; ++i) {
        acc = static_cast<uint16_t>(acc + w[i]);
        p.dist_cum[i] = acc;
    }
}

bool init_base_state(
    BaseState& s,
    const GameDatabase& db,
    int uma_id,
    int uma_stars,
    const std::array<int, 6>& card_ids,
    const std::array<int, 6>& card_lbs,
    const std::array<int, 5>& inheritance_blue,
    const std::array<int16_t, 6>& inheritance_extra,
    const std::array<int, 5>& initial_stat_caps_internal) {
    const UmaData* uma = db.find_uma(uma_id);
    if (!uma) return false;

    const CoreConstants& c = db.constants;
    s = BaseState{};
    s.uma_id = uma_id;
    s.uma_stars = static_cast<int8_t>(std::clamp(uma_stars, 1, 5));
    s.is_dirt_uma = uma->is_dirt_primary;
    uint8_t dist_mask = 0u;
    for (int d = 0; d < 4; ++d) {
        if (uma->distance_apt_scores[d] >= 6) {  // B / A / S aptitude
            dist_mask |= static_cast<uint8_t>(1u << d);
        }
    }
    s.distance_apt_mask = dist_mask;
    s.obs_mask = OBS_ALL;
    s.turn = 0;
    s.total_turns = static_cast<int8_t>(c.total_turns);
    s.energy = static_cast<int8_t>(c.initial_energy);
    s.max_energy = static_cast<int8_t>(c.initial_max_energy);
    s.mood = static_cast<int8_t>(c.initial_mood);
    s.skill_pt = static_cast<int16_t>(c.initial_skill_pt);
    s.skill_score = static_cast<int16_t>(
        s.uma_stars >= 3
            ? c.unique_skill_level_score_3star_plus * (s.uma_stars - 2)
            : c.unique_skill_level_score_1_2star * s.uma_stars);
    s.unique_skill_level = 1;
    s.fans = 1;
    s.event_strength = static_cast<int16_t>(c.generic_support_strength_default);

    for (int i = 0; i < 5; ++i) {
        s.stats[i] = static_cast<int16_t>(uma->initial_stats_by_star[s.uma_stars][i]);
        s.growth_rates[i] = static_cast<int8_t>(uma->growth_rates[i]);
        s.stat_caps[i] = static_cast<int16_t>(initial_stat_caps_internal[i]);
        s.inheritance_blue[i] = static_cast<int8_t>(inheritance_blue[i]);
    }
    s.inheritance_extra = inheritance_extra;

    for (int8_t t : uma->mandatory_race_turns) {
        s.set_mandatory_race_at(t);
    }
    for (int t : c.ura_finale_race_turns) {
        s.set_mandatory_race_at(t);
    }
    s.is_mandatory_race_turn = s.is_mandatory_race_at(0);

    for (int i = 0; i < 5; ++i) {
        s.stat_caps[i] = static_cast<int16_t>(
            s.stat_caps[i] + static_cast<int>(s.inheritance_blue[i] * c.inheritance_init_cap_per_blue_internal));
        add_stat(s, i, s.inheritance_blue[i] * c.inheritance_init_stat_per_blue);
    }

    s.race_bonus_sum = 0.0;
    s.fan_bonus_sum = 0.0;
    s.friend_card_idx = -1;
    s.friend_outing_used = 0;
    s.friend_recovery_mult = 1.0;
    s.friend_effect_mult = 1.0;

    for (int i = 0; i < 6; ++i) {
        const SupportCardData* card_data = db.find_card(card_ids[i]);
        if (!card_data) return false;
        const int lb = std::clamp(card_lbs[i], 0, 4);

        PersonState& p = s.persons[i];
        p = PersonState{};
        p.card.card_id = card_data->card_id;
        p.card.chara_id = card_data->chara_id;
        p.card.card_type = card_data->card_type;
        p.card.lb = lb;
        p.card.card_level = 30 + lb * 5;
        p.card.unique_unlock_level = card_data->unique_unlock_level;
        p.card.unique_effect_type = card_data->unique_effect_type;
        p.card.unique_effect_params = card_data->unique_effect_params;
        p.card.unique_param_count = card_data->unique_param_count;
        p.card.unique_effect_extra_params = card_data->unique_effect_extra_params;
        p.card.unique_extra_param_count = card_data->unique_extra_param_count;
        p.card.vals = card_data->lb_values[lb];
        p.bond = static_cast<int8_t>(p.card.vals.initial_bond);

        if (p.card.card_type == CARD_FRIEND) {
            p.kind = PERSON_SCENARIO_FRIEND;
            if (s.friend_card_idx < 0) {
                s.friend_card_idx = static_cast<int8_t>(i);
                s.friend_recovery_mult = 1.0 + 0.01 * p.card.vals.event_recovery_up;
                s.friend_effect_mult = 1.0 + 0.01 * p.card.vals.event_effect_up;
            }
        } else if (p.card.card_type == CARD_GROUP) {
            p.kind = PERSON_GROUP_CARD;
            if (s.friend_card_idx < 0) {
                s.friend_card_idx = static_cast<int8_t>(i);
                s.friend_recovery_mult = 1.0 + 0.01 * p.card.vals.event_recovery_up;
                s.friend_effect_mult = 1.0 + 0.01 * p.card.vals.event_effect_up;
            }
        } else {
            p.kind = PERSON_SUPPORT_CARD;
        }

        s.race_bonus_sum += p.card.vals.race_bonus;
        s.fan_bonus_sum += p.card.vals.fan_bonus;
        rebuild_distribution_weights(p, c);
    }

    // Apply initial stat bonuses from support cards (base + unique_effect_type == 5)
    for (int i = 0; i < 6; ++i) {
        const CardRuntimeParams& cr = s.persons[i].card;
        for (int j = 0; j < 5; ++j) {
            add_stat(s, j, cr.vals.initial_stat[j]);
        }
        s.skill_pt = static_cast<int16_t>(s.skill_pt + cr.vals.initial_stat[STAT_PT]);

        if (cr.unique_effect_type == 5 && cr.card_level >= cr.unique_unlock_level) {
            const int p1 = cr.unique_param_count >= 2 ? cr.unique_effect_params[1] : 10;
            const int p2 = cr.unique_param_count >= 3 ? cr.unique_effect_params[2] : 2;
            for (int k = 0; k < 6; ++k) {
                const int ct = s.persons[k].card.card_type;
                if (ct >= 0 && ct < 5) {
                    add_stat(s, ct, p1);
                } else {
                    add_all_stats(s, p2);
                }
            }
        }
    }

    // Initialize Director (slot 6) & Reporter (slot 7)
    s.persons[6] = PersonState{};
    s.persons[6].kind = PERSON_DIRECTOR;
    rebuild_distribution_weights(s.persons[6], c);

    s.persons[7] = PersonState{};
    s.persons[7].kind = PERSON_REPORTER;
    rebuild_distribution_weights(s.persons[7], c);

    s.persons[8] = PersonState{};
    s.persons[8].kind = PERSON_NONE;

    for (auto& row : s.distribution) row.fill(-1);
    return true;
}

void distribute_cards(BaseState& s, const GameDatabase& db, Rng& rng, bool enable_hints) noexcept {
    const CoreConstants& c = db.constants;
    for (auto& row : s.distribution) row.fill(-1);
    for (int i = 0; i < 6; ++i) s.persons[i].is_hint = false;

    if (s.is_mandatory_race_turn || s.turn >= s.total_turns) return;

    std::array<int, 5> head_n = {0, 0, 0, 0, 0};
    std::array<StaticVec<int8_t, 9>, 5> buckets{};

    // Pass 1: Friends, group cards, director, reporter (max 1 per facility)
    for (int i = 0; i < 9; ++i) {
        const PersonState& p = s.persons[i];
        if (p.kind == PERSON_NONE || p.kind == PERSON_SUPPORT_CARD) continue;
        if (p.kind == PERSON_REPORTER && s.turn < c.reporter_unlock_turn) continue;
        const int slot = sample_weighted_slot(p.dist_cum, rng);
        if (slot < 5) {
            buckets[slot].push_back(static_cast<int8_t>(i));
        }
    }

    for (int t = 0; t < 5; ++t) {
        if (buckets[t].size() == 1) {
            s.distribution[t][0] = buckets[t][0];
            head_n[t] = 1;
        } else if (buckets[t].size() > 1) {
            const int pick = rng.next_int(static_cast<int>(buckets[t].size()));
            s.distribution[t][0] = buckets[t][pick];
            head_n[t] = 1;
        }
        buckets[t].clear();
    }

    // Pass 2: Support cards (up to max_heads_per_facility)
    for (int i = 0; i < 6; ++i) {
        const PersonState& p = s.persons[i];
        if (p.kind != PERSON_SUPPORT_CARD) continue;
        const int slot = sample_weighted_slot(p.dist_cum, rng);
        if (slot < 5) {
            buckets[slot].push_back(static_cast<int8_t>(i));
        }
    }

    for (int t = 0; t < 5; ++t) {
        const int max_slots = c.max_heads_per_facility - head_n[t];
        const int n = static_cast<int>(buckets[t].size());
        if (n <= max_slots) {
            for (int j = 0; j < n; ++j) {
                s.distribution[t][head_n[t]++] = buckets[t][j];
            }
        } else {
            // Partial Fisher-Yates without extra allocation
            for (int j = 0; j < max_slots; ++j) {
                const int pick = j + rng.next_int(n - j);
                std::swap(buckets[t][j], buckets[t][pick]);
                s.distribution[t][head_n[t]++] = buckets[t][j];
            }
        }
    }

    // Roll hint exclamation marks for placed support cards
    if (enable_hints) {
        for (int t = 0; t < 5; ++t) {
            for (int h = 0; h < 5; ++h) {
                const int pid = s.distribution[t][h];
                if (pid < 0) break;
                if (pid < 6 && s.persons[pid].kind == PERSON_SUPPORT_CARD) {
                    const double prob = c.hint_base_prob * (1.0 + 0.01 * s.persons[pid].card.vals.hint_rate);
                    s.persons[pid].is_hint = rng.bernoulli(prob);
                }
            }
        }
    }
}

int calculate_failure_rate(
    const BaseState& s,
    int fail_rate_basic_x10,
    double fail_rate_mult,
    const CoreConstants& c) noexcept {
    const double x0 = 0.1 * static_cast<double>(fail_rate_basic_x10);
    const double dif = x0 - static_cast<double>(s.energy);
    double f = 0.0;
    if (dif > 0.0) {
        f = c.fail_A * dif * dif + c.fail_B * dif;
    }
    f = std::clamp(f, 0.0, static_cast<double>(c.max_base_fail_rate));
    f *= fail_rate_mult;
    int fr = static_cast<int>(std::lround(f));
    if ((s.statuses & STATUS_PRACTICE_PERFECT) != 0) fr += c.practice_perfect_bias;
    if ((s.statuses & STATUS_PRACTICE_POOR) != 0) fr += c.practice_poor_bias;
    return std::clamp(fr, 0, 100);
}

void calculate_standard_training(
    BaseState& s,
    const std::array<std::array<std::array<int, 7>, 5>, 5>& basic_values,
    const std::array<std::array<int, 5>, 5>& fail_rate_basic,
    const std::array<int, 5>& effective_levels,
    bool allow_wit_recovery,
    const GameDatabase& db) noexcept {
    const CoreConstants& c = db.constants;

    int total_facility_lv = 0;
    for (int t = 0; t < 5; ++t) {
        total_facility_lv += (effective_levels[t] + 1);
    }

    for (int t = 0; t < 5; ++t) {
        const int lv = std::clamp(effective_levels[t], 0, 4);

        int card_num = 0;
        int shining_num = 0;
        for (int a = 0; a < 5; ++a) {
            const int pid = s.distribution[t][a];
            if (pid < 0) break;
            if (pid >= 6) continue;
            card_num++;
            if (is_card_shining(s, pid, t, c)) shining_num++;
        }
        s.train_shining_num[t] = static_cast<int8_t>(shining_num);

        double base_plus_bonus[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 6; ++i) {
            base_plus_bonus[i] = static_cast<double>(basic_values[t][lv][i]);
        }
        const int base_energy = basic_values[t][lv][6];

        double total_training = 0.0;
        double total_mood = 0.0;
        double total_friendship_mult = 1.0;
        double energy_cost_mult = 1.0;
        double fail_rate_mult = 1.0;
        int sum_wit_energy_bonus = 0;

        for (int a = 0; a < 5; ++a) {
            const int pid = s.distribution[t][a];
            if (pid < 0) break;
            if (pid >= 6) continue;

            const bool shining = is_card_shining(s, pid, t, c);
            const CardTrainingEffect eff = compute_card_effect(
                s.persons[pid], s, t, shining, card_num, shining_num, lv, total_facility_lv);

            for (int i = 0; i < 6; ++i) {
                if (basic_values[t][lv][i] > 0) {
                    base_plus_bonus[i] += eff.stat_bonus[i];
                }
            }
            if (shining) {
                total_friendship_mult *= (1.0 + 0.01 * eff.friendship_bonus);
                if (t == STAT_WIT) {
                    sum_wit_energy_bonus += eff.wit_energy_bonus;
                }
            }
            total_training += eff.training_bonus;
            total_mood += eff.mood_bonus;
            energy_cost_mult *= (1.0 - 0.01 * eff.energy_cost_down);
            fail_rate_mult *= (1.0 - 0.01 * eff.fail_rate_down);
        }

        // Energy change & fail rate
        int energy_delta = 0;
        if (allow_wit_recovery && base_energy > 0) {
            energy_delta = base_energy + sum_wit_energy_bonus;
        } else {
            const int cost = -base_energy;
            energy_delta = cost > 0 ? -static_cast<int>(static_cast<double>(cost) * energy_cost_mult) : 0;
        }
        energy_delta = std::clamp(energy_delta, -static_cast<int>(s.energy), static_cast<int>(s.max_energy) - static_cast<int>(s.energy));
        s.train_energy[t] = static_cast<int8_t>(energy_delta);
        s.train_fail_rate[t] = static_cast<int8_t>(
            calculate_failure_rate(s, fail_rate_basic[t][lv], fail_rate_mult, c));

        // Card multiplier: partner * training * mood_effect * friendship
        const double mood_delta = static_cast<double>(s.mood - 3) * 0.1;  // -0.2 .. +0.2
        const double mood_mult = 1.0 + mood_delta * (1.0 + 0.01 * total_mood);
        const double card_mult =
            (1.0 + c.training_partner_bonus_per_card * static_cast<double>(card_num)) *
            (1.0 + 0.01 * total_training) *
            mood_mult *
            total_friendship_mult;

        for (int i = 0; i < 6; ++i) {
            if (base_plus_bonus[i] <= 0.0) {
                s.train_value[t][i] = 0;
                continue;
            }
            const double uma_growth = (i < 5) ? (1.0 + 0.01 * static_cast<double>(s.growth_rates[i])) : 1.0;
            const int raw_gain = std::min(
                static_cast<int>(base_plus_bonus[i] * card_mult * uma_growth),
                c.training_single_gain_cap);
            s.train_value[t][i] = static_cast<int16_t>(calculate_real_status_gain(s, i, raw_gain));
        }
    }
}

void apply_race_reward(BaseState& s, int base_all_stats, int base_skill_pt, int base_fans) noexcept {
    const double mult = 1.0 + 0.01 * s.race_bonus_sum;
    const int stat_gain = static_cast<int>(std::floor(mult * static_cast<double>(base_all_stats)));
    const int pt_gain = static_cast<int>(std::floor(mult * static_cast<double>(base_skill_pt)));
    add_all_stats(s, stat_gain);
    s.skill_pt = static_cast<int16_t>(std::max(0, static_cast<int>(s.skill_pt) + pt_gain));
    add_fans(s, base_fans);
}

void apply_rest(BaseState& s, const CoreConstants& c, Rng& rng) noexcept {
    if (is_summer_camp(s.turn, c)) {
        add_energy(s, c.summer_rest_energy);
        add_mood(s, c.summer_rest_mood);
        return;
    }
    const double r = rng.next_double();
    if (r < c.rest_well_prob) {
        add_energy(s, c.rest_well_energy);
    } else if (r < c.rest_well_prob + c.rest_normal_prob) {
        add_energy(s, c.rest_normal_energy);
    } else {
        add_energy(s, c.rest_sleep_energy);
        if (rng.bernoulli(c.rest_night_owl_prob)) {
            s.statuses |= STATUS_NIGHT_OWL;
        }
    }
}

void apply_normal_outing(BaseState& s, const CoreConstants& c, Rng& rng) noexcept {
    (void)c;
    if (rng.next_int(2) == 0) {
        add_mood(s, 2);
    } else {
        add_mood(s, 1);
        add_energy(s, 10);
    }
}

void apply_infirmary(BaseState& s, const CoreConstants& c) noexcept {
    s.statuses &= ~STATUS_ALL_NEGATIVE_MASK;
    add_energy(s, c.infirmary_energy);
}

void apply_training_failure(BaseState& s, int train_idx, const CoreConstants& c, Rng& rng) noexcept {
    const int fr = s.train_fail_rate[train_idx];
    const bool is_major = (fr >= 20) && rng.bernoulli(static_cast<double>(fr) * 0.01);
    if (is_major) {
        add_stat(s, train_idx, s.stats[train_idx] > 1200 ? c.major_fail_primary * 2 : c.major_fail_primary);
        for (int i = 0; i < 5; ++i) {
            add_stat(s, i, s.stats[i] > 1200 ? c.major_fail_all * 2 : c.major_fail_all);
        }
        add_mood(s, c.major_fail_mood);
        add_energy(s, c.major_fail_energy);
        if (rng.bernoulli(c.major_fail_poor_prob)) {
            s.statuses |= STATUS_PRACTICE_POOR;
        }
    } else {
        add_stat(s, train_idx, s.stats[train_idx] > 1200 ? c.minor_fail_primary * 2 : c.minor_fail_primary);
        add_mood(s, c.minor_fail_mood);
        if (rng.bernoulli(c.minor_fail_poor_prob)) {
            s.statuses |= STATUS_PRACTICE_POOR;
        }
    }
}

void apply_training_success_common(BaseState& s, int train_idx, const CoreConstants& c, Rng& rng) noexcept {
    for (int i = 0; i < 5; ++i) {
        add_stat(s, i, s.train_value[train_idx][i]);
    }
    s.skill_pt = static_cast<int16_t>(s.skill_pt + s.train_value[train_idx][STAT_PT]);
    add_energy(s, s.train_energy[train_idx]);

    StaticVec<int8_t, 5> hint_cards{};
    for (int a = 0; a < 5; ++a) {
        const int pid = s.distribution[train_idx][a];
        if (pid < 0) break;
        PersonState& p = s.persons[pid];
        if (p.kind == PERSON_SUPPORT_CARD) {
            add_bond(s, pid, c.bond_support_training, c);
            if (is_card_shining(s, pid, train_idx, c)) {
                p.card_record++;
            }
            if (p.is_hint) {
                hint_cards.push_back(static_cast<int8_t>(pid));
            }
        } else if (p.kind == PERSON_SCENARIO_FRIEND || p.kind == PERSON_OTHER_FRIEND || p.kind == PERSON_GROUP_CARD) {
            add_bond(s, pid, c.bond_friend_training, c);
        } else if (p.kind == PERSON_DIRECTOR || p.kind == PERSON_NONCARD_FRIEND) {
            const int pt = npc_bonus_tier(p.bond, c.director_thresholds, c.director_skill_pt_gain);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + pt);
            add_bond(s, pid, c.bond_director_training, c);
        } else if (p.kind == PERSON_REPORTER) {
            const int st = npc_bonus_tier(p.bond, c.reporter_thresholds, c.reporter_stat_gain);
            add_stat(s, train_idx, st);
            add_bond(s, pid, c.bond_reporter_training, c);
        }
    }

    if (!hint_cards.empty()) {
        const int hint_pid = hint_cards[rng.next_int(static_cast<int>(hint_cards.size()))];
        add_bond(s, hint_pid, c.bond_support_hint, c);
        const auto& hb = s.persons[hint_pid].card.vals.hint_bonus;
        for (int i = 0; i < 5; ++i) {
            add_stat(s, i, hb[i]);
        }
        s.skill_pt = static_cast<int16_t>(s.skill_pt + hb[STAT_PT]);
    }
}

void apply_inheritance_turn(BaseState& s, const CoreConstants& c, Rng& rng) noexcept {
    for (int i = 0; i < 5; ++i) {
        add_stat(s, i, s.inheritance_blue[i] * c.inheritance_turn_stat_per_blue);
    }
    const double factor = rng.next_double() * 2.0;
    for (int i = 0; i < 5; ++i) {
        add_stat(s, i, static_cast<int>(factor * static_cast<double>(s.inheritance_extra[i])));
    }
    s.skill_pt = static_cast<int16_t>(
        s.skill_pt + static_cast<int>((0.5 + 0.5 * factor) * static_cast<double>(s.inheritance_extra[STAT_PT])));

    for (int i = 0; i < 5; ++i) {
        const int cap_add =
            s.inheritance_blue[i] * c.inheritance_turn_cap_per_blue_internal +
            rng.next_int(c.inheritance_turn_random_cap_max_internal + 1);
        s.stat_caps[i] = static_cast<int16_t>(std::min(2800, static_cast<int>(s.stat_caps[i]) + cap_add));
    }
}

void apply_new_year_lottery(BaseState& s, Rng& rng) noexcept {
    const int rd = rng.next_int(100);
    if (rd < 16) {
        add_energy(s, 30);
        add_all_stats(s, 10);
        add_mood(s, 2);
    } else if (rd < 43) {
        add_energy(s, 20);
        add_all_stats(s, 5);
        add_mood(s, 1);
    } else if (rd < 89) {
        add_energy(s, 20);
    } else {
        add_mood(s, -1);
    }
}

void apply_unique_skill_upgrade_check(BaseState& s, int turn, const CoreConstants& c) noexcept {
    const int lv_score = s.uma_stars >= 3 ? c.unique_skill_level_score_3star_plus : c.unique_skill_level_score_1_2star;
    if (turn == c.unique_skill_upgrade_turns[0]) {
        const int req = s.is_dirt_uma ? c.valentine_fans_dirt : c.valentine_fans_turf;
        if (s.fans >= req) {
            s.unique_skill_level++;
            s.skill_score = static_cast<int16_t>(s.skill_score + lv_score);
        }
    } else if (turn == c.unique_skill_upgrade_turns[1]) {
        const int req = s.is_dirt_uma ? c.fan_fest_fans_dirt : c.fan_fest_fans_turf;
        if (s.fans >= req && s.persons[6].bond >= c.fan_fest_director_bond) {
            s.unique_skill_level++;
            s.skill_score = static_cast<int16_t>(s.skill_score + lv_score);
            add_mood(s, 1);
        } else {
            add_energy(s, -5);
            s.skill_pt = static_cast<int16_t>(s.skill_pt + 25);
        }
    } else if (turn == c.unique_skill_upgrade_turns[2]) {
        const int req = s.is_dirt_uma ? c.christmas_fans_dirt : c.christmas_fans_turf;
        if (s.fans >= req) {
            s.unique_skill_level++;
            s.skill_score = static_cast<int16_t>(s.skill_score + lv_score);
        }
    }
}

UniqueSkillEstimate estimate_unique_skill_and_score(const BaseState& s, const CoreConstants& c) noexcept {
    const int stars = std::clamp<int>(s.uma_stars, 1, 5);
    const int lv_score = (stars >= 3) ? c.unique_skill_level_score_3star_plus : c.unique_skill_level_score_1_2star;
    const int base_score = (stars >= 3) ? (lv_score * (stars - 2)) : (lv_score * stars);

    int est_lv = 1;
    if (s.turn > c.unique_skill_upgrade_turns[0]) {
        const int req = s.is_dirt_uma ? c.valentine_fans_dirt : c.valentine_fans_turf;
        if (s.fans >= req) {
            est_lv++;
        }
    }
    if (s.turn > c.unique_skill_upgrade_turns[1]) {
        const int req = s.is_dirt_uma ? c.fan_fest_fans_dirt : c.fan_fest_fans_turf;
        const bool dir_ok = ((s.obs_mask & OBS_DIRECTOR_BOND) != 0)
            ? (s.persons[6].bond >= c.fan_fest_director_bond)
            : true;
        if (s.fans >= req && dir_ok) {
            est_lv++;
        }
    }
    if (s.turn > c.unique_skill_upgrade_turns[2]) {
        const int req = s.is_dirt_uma ? c.christmas_fans_dirt : c.christmas_fans_turf;
        if (s.fans >= req) {
            est_lv++;
        }
    }

    const int est_skill_score = base_score + (est_lv - 1) * lv_score;
    return UniqueSkillEstimate{
        static_cast<int8_t>(est_lv),
        static_cast<int16_t>(est_skill_score)
    };
}

void apply_negative_status_ticks(BaseState& s, const CoreConstants& c, Rng& rng) noexcept {
    if ((s.statuses & STATUS_NIGHT_OWL) != 0 && rng.bernoulli(c.night_owl_trigger_prob)) {
        add_energy(s, c.night_owl_energy);
        if (rng.bernoulli(c.night_owl_mood_drop_prob)) {
            add_mood(s, -1);
        }
    }
    if ((s.statuses & STATUS_SKIN_OUTBREAK) != 0 && rng.bernoulli(c.skin_outbreak_trigger_prob)) {
        add_mood(s, -1);
    }
}

void apply_generic_random_events(BaseState& s, const CoreConstants& c, Rng& rng) noexcept {
    if (s.turn >= c.career_turns) return;

    if (rng.bernoulli(c.generic_support_event_prob)) {
        const int card = rng.next_int(6);
        add_bond(s, card, c.generic_support_bond_gain, c);
        add_stat(s, rng.next_int(5), s.event_strength);
        s.skill_pt = static_cast<int16_t>(s.skill_pt + s.event_strength);

        const double early_mood_p = 0.4 * (1.0 - static_cast<double>(s.turn) / static_cast<double>(c.total_turns));
        if (rng.bernoulli(early_mood_p)) add_mood(s, 1);
        if (rng.bernoulli(0.5)) add_energy(s, 10);
        else if (rng.bernoulli(0.03)) add_energy(s, -10);
        if (rng.bernoulli(0.03)) s.statuses |= STATUS_POSITIVE_THINKING;
    }

    if (rng.bernoulli(c.generic_uma_all_stat_3_prob)) add_all_stats(s, 3);
    if (rng.bernoulli(c.generic_energy_plus_5_prob)) add_energy(s, 5);
    if (rng.bernoulli(c.generic_energy_plus_10_prob)) add_energy(s, 10);
    if (rng.bernoulli(c.generic_mood_up_prob)) add_mood(s, 1);
    if (rng.bernoulli(c.generic_mood_down_prob)) add_mood(s, -1);
}

void apply_event_outcome(BaseState& s, const EventOutcome& outcome, const CoreConstants& c, int owner_id) noexcept {
    if (outcome.max_energy != 0) {
        const int nm = std::clamp(static_cast<int>(s.max_energy) + outcome.max_energy, 80, c.hard_max_energy);
        s.max_energy = static_cast<int8_t>(nm);
        if (s.energy > s.max_energy) s.energy = s.max_energy;
    }
    for (int i = 0; i < 5; ++i) {
        add_stat(s, i, outcome.stats[i]);
    }
    add_energy(s, outcome.energy);
    add_mood(s, outcome.mood);
    s.skill_pt = static_cast<int16_t>(std::max(0, static_cast<int>(s.skill_pt) + outcome.skill_pt));
    if (outcome.fans > 0) add_fans(s, outcome.fans);

    if (outcome.bond != 0) {
        int target_slot = -1;
        if (owner_id > 0) {
            for (int i = 0; i < 6; ++i) {
                if (s.persons[i].kind != PERSON_NONE &&
                    (s.persons[i].card.card_id == owner_id || s.persons[i].card.chara_id == owner_id)) {
                    target_slot = i;
                    break;
                }
            }
        }
        if (target_slot >= 0) {
            add_bond(s, target_slot, outcome.bond, c);
        } else {
            // Fall back to distributing evenly across active deck cards if owner isn't matched in deck
            for (int i = 0; i < 6; ++i) {
                if (s.persons[i].kind != PERSON_NONE) {
                    add_bond(s, i, outcome.bond / 6 + (i == 0 ? outcome.bond % 6 : 0), c);
                }
            }
        }
    }

    if (outcome.remove_all_negative) {
        s.statuses &= ~STATUS_ALL_NEGATIVE_MASK;
    }
    s.statuses &= ~outcome.remove_statuses;
    s.statuses |= outcome.add_statuses;
}

double evaluate_final_score(const BaseState& s, const GoalConfig& goal, const GameDatabase& db) noexcept {
    const CoreConstants& c = db.constants;
    if (goal.mode == GoalMode::Rating) {
        double total = 0.0;
        const int table_max = static_cast<int>(c.stat_rating_table.size()) - 1;
        for (int i = 0; i < 5; ++i) {
            const int capped = std::min(static_cast<int>(s.stats[i]), static_cast<int>(s.stat_caps[i]));
            const int idx = std::clamp(capped, 0, table_max);
            total += static_cast<double>(c.stat_rating_table[idx]);
        }
        const double pt_rate = (s.statuses & STATUS_FAST_LEARNER) != 0
            ? c.pt_score_rate_fast_learner
            : c.pt_score_rate_default;
        total += pt_rate * static_cast<double>(s.skill_pt) + static_cast<double>(s.skill_score);
        return total;
    }

    // Mode B: CustomWeights with piecewise linear diminishing returns above stat_targets
    double total = 0.0;
    for (int i = 0; i < 5; ++i) {
        const int capped_internal = std::min(static_cast<int>(s.stats[i]), static_cast<int>(s.stat_caps[i]));
        const int raw = internal_to_raw_stat(capped_internal);
        const int target = goal.stat_targets[i];
        if (raw <= target) {
            total += static_cast<double>(raw) * goal.weights_below_target[i];
        } else {
            total += static_cast<double>(target) * goal.weights_below_target[i] +
                     static_cast<double>(raw - target) * goal.weights_above_target[i];
        }
    }
    total += static_cast<double>(s.skill_pt) * goal.skill_pt_weight;
    return total;
}

}  // namespace uma
