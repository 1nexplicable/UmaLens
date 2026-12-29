#include "uma/nn/uaf_features.hpp"
#include "uma/core/core_rules.hpp"

#include <algorithm>
#include <array>
#include <bit>

namespace uma {

int uaf_action_to_policy_index(Action a) noexcept {
    if (a.is_training()) {
        const int t = static_cast<int>(a.kind);
        const int xt = static_cast<int>(a.param);
        if (t >= 0 && t < 5 && xt >= 0 && xt < 10) {
            return xt * 5 + t;
        }
        return -1;
    }
    switch (a.kind) {
        case ACT_REST:      return 50;
        case ACT_OUTING:    return 51;
        case ACT_INFIRMARY: return 52;
        case ACT_RACE:      return 53;
        default:            return -1;
    }
}

void uaf_apply_afterstate_mask(std::span<float> tokens) noexcept {
    if (tokens.size() < static_cast<std::size_t>(kUafInputFloats)) {
        return;
    }
    // Token 0: keep all 48 slots.
    // Tokens 1..6 (cards): zero tok[24] (is_hint), tok[25..29] (card_pos), tok[47] (is_card_shining).
    for (int i = 0; i < 6; ++i) {
        float* tok = tokens.data() + (1 + i) * kUafTokenDim;
        tok[24] = 0.0f;
        for (int k = 25; k <= 29; ++k) {
            tok[k] = 0.0f;
        }
        tok[47] = 0.0f;
    }
    // Tokens 7..11 (facilities): zero tok[0..2] (turn_colors), tok[6] (uaf_effective_level),
    // tok[7] (train_level_gain), tok[8..13] (train_value), tok[14] (train_energy),
    // tok[15] (train_fail_rate), tok[16] (train_shining_num), tok[17] (color_counts),
    // tok[25..27] (has_director/reporter/noncard_ryoka), tok[38..47] (post-consult summary & heat trig).
    for (int t = 0; t < 5; ++t) {
        float* tok = tokens.data() + (7 + t) * kUafTokenDim;
        for (int k = 0; k <= 2; ++k) {
            tok[k] = 0.0f;
        }
        for (int k = 6; k <= 17; ++k) {
            tok[k] = 0.0f;
        }
        for (int k = 25; k <= 27; ++k) {
            tok[k] = 0.0f;
        }
        for (int k = 38; k <= 47; ++k) {
            tok[k] = 0.0f;
        }
    }
    // Token 12: keep tok[1..47], set tok[0] = 1.0f.
    tokens[kUafV1NumTokens * kUafTokenDim] = 1.0f;
}

bool uaf_encode_tokens(
    const BaseState& s,
    const UafExtraState& extra,
    const GoalConfig& goal,
    const GameDatabase& db,
    std::span<float> out_tokens,
    bool is_afterstate) noexcept {
    if (out_tokens.size() < static_cast<std::size_t>(kUafInputFloats)) {
        return false;
    }
    std::fill(out_tokens.begin(), out_tokens.begin() + kUafInputFloats, 0.0f);

    // Precompute card facility positions (0..4, or -1 if absent); skipped when is_afterstate.
    std::array<int, 6> card_pos{-1, -1, -1, -1, -1, -1};
    std::array<bool, 5> has_director{false, false, false, false, false};
    std::array<bool, 5> has_reporter{false, false, false, false, false};
    std::array<bool, 5> has_noncard_ryoka{false, false, false, false, false};

    if (!is_afterstate) {
        for (int t = 0; t < 5; ++t) {
            for (int h = 0; h < 5; ++h) {
                const int pid = s.distribution[t][h];
                if (pid < 0) break;
                if (pid < 6) {
                    card_pos[pid] = t;
                } else if (pid == 6) {
                    has_director[t] = true;
                } else if (pid == 7) {
                    has_reporter[t] = true;
                } else if (pid == 8) {
                    has_noncard_ryoka[t] = true;
                }
            }
        }
    }

    static constexpr GoalConfig kCanonicalRatingGoal{};
    const GoalConfig& feat_goal = (goal.mode == GoalMode::Rating) ? kCanonicalRatingGoal : goal;

    // Token 0: Global + Goal-Conditioned (48 floats)
    {
        float* tok = out_tokens.data();
        tok[0] = static_cast<float>(s.turn) / 78.0f;
        for (int i = 0; i < 5; ++i) {
            const float cap = static_cast<float>(std::max<int>(1, s.stat_caps[i]));
            tok[1 + i] = std::clamp(static_cast<float>(s.stats[i]) / cap, 0.0f, 1.5f);
        }
        tok[6] = static_cast<float>(s.skill_pt) / 4000.0f;
        tok[7] = static_cast<float>(s.energy) / 120.0f;
        tok[8] = static_cast<float>(s.max_energy) / 120.0f;
        tok[9] = static_cast<float>(s.mood) / 5.0f;
        tok[10] = std::min(1.0f, static_cast<float>(s.fans) / 300000.0f);
        tok[11] = has_negative_status(s.statuses) ? 1.0f : 0.0f;
        tok[12] = (s.statuses & STATUS_CHARMING) != 0 ? 1.0f : 0.0f;
        tok[13] = (s.statuses & STATUS_PRACTICE_PERFECT) != 0 ? 1.0f : 0.0f;
        tok[14] = (s.statuses & STATUS_FAST_LEARNER) != 0 ? 1.0f : 0.0f;

        tok[15] = (feat_goal.mode == GoalMode::CustomWeights) ? 1.0f : 0.0f;
        for (int i = 0; i < 5; ++i) {
            tok[16 + i] = static_cast<float>(feat_goal.stat_targets[i]) / 2000.0f;
            tok[21 + i] = std::clamp(static_cast<float>(feat_goal.weights_below_target[i]), 0.0f, 5.0f);
            tok[26 + i] = std::clamp(static_cast<float>(feat_goal.weights_above_target[i]), 0.0f, 5.0f);
        }
        tok[31] = std::clamp(static_cast<float>(feat_goal.skill_pt_weight), 0.0f, 5.0f);

        tok[32] = static_cast<float>(extra.consultations_left) / 3.0f;
        for (int c = 0; c < 3; ++c) {
            tok[33 + c] = static_cast<float>(extra.heat_buff_charges[c]) / 4.0f;
            tok[36 + c] = static_cast<float>(extra.color_level_total[c]) / 500.0f;
            tok[39 + c] = static_cast<float>(extra.color_win_count[c]) / 25.0f;
        }
        tok[42] = static_cast<float>(extra.scenario_training_bonus) / 60.0f;
        tok[43] = extra.last_turn_not_train ? 1.0f : 0.0f;
        tok[44] = extra.is_link_uma ? 1.0f : 0.0f;
        const int ryoka_stage = (extra.ryoka_card_idx >= 0 && extra.ryoka_card_idx < 6)
            ? static_cast<int>(s.persons[extra.ryoka_card_idx].friend_stage)
            : 0;
        tok[45] = static_cast<float>(ryoka_stage) / 3.0f;
        tok[46] = static_cast<float>(s.friend_outing_used) / 5.0f;
        tok[47] = extra.ryoka_unique_active ? 1.0f : 0.0f;
    }

    // Precompute global UAF rhythm, heat countdown, competition & burst-window features
    const int heat_step = std::max(1, db.uaf.heat_buff_level_step);
    const int max_sport_lv = db.uaf.max_sport_level;
    const int max_color_lv = 5 * max_sport_lv;
    std::array<int, 3> live_color_lv{0, 0, 0};
    std::array<float, 3> heat_rem_norm{1.0f, 1.0f, 1.0f};
    for (int c = 0; c < 3; ++c) {
        int lv_sum = 0;
        for (int t = 0; t < 5; ++t) {
            lv_sum += static_cast<int>(extra.sport_levels[c][t]);
        }
        live_color_lv[c] = lv_sum;
        const int rem = (lv_sum >= max_color_lv) ? heat_step : (heat_step - (lv_sum % heat_step));
        heat_rem_norm[c] = static_cast<float>(rem) / static_cast<float>(heat_step);
    }

    const int next_refresh = std::min<int>(s.total_turns, (s.turn / 12 + 1) * 12);
    int train_turns_to_reset = 0;
    for (int tr = s.turn; tr < next_refresh; ++tr) {
        if (!s.is_mandatory_race_at(tr)) {
            train_turns_to_reset++;
        }
    }
    const float consult_reset_norm = std::clamp(static_cast<float>(train_turns_to_reset) / 12.0f, 0.0f, 1.0f);

    int next_comp_req_lv = 0;
    int next_comp_turn = 0;
    bool has_next_comp = false;
    for (int comp = 0; comp < 5; ++comp) {
        if (s.turn <= db.uaf.competitions[comp].turn) {
            next_comp_req_lv = db.uaf.competitions[comp].required_level;
            next_comp_turn = db.uaf.competitions[comp].turn;
            has_next_comp = true;
            break;
        }
    }
    const float turns_to_next_comp_norm = has_next_comp
        ? std::clamp(static_cast<float>(next_comp_turn - s.turn + 1) / 24.0f, 0.0f, 1.0f)
        : 0.0f;
    int deficit_count = 0;
    if (has_next_comp) {
        for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < 5; ++t) {
                if (extra.sport_levels[c][t] < next_comp_req_lv) {
                    deficit_count++;
                }
            }
        }
    }
    const float comp_deficit_count_norm = static_cast<float>(deficit_count) / 15.0f;

    const bool summer = is_summer_camp(s.turn, db.constants);
    const float in_burst_window = (summer || s.turn >= 72) ? 1.0f : 0.0f;
    float pre_burst_proximity = 0.0f;
    static constexpr std::array<int, 3> kBurstStarts = {36, 60, 72};
    for (int bs : kBurstStarts) {
        if (s.turn < bs && (bs - s.turn) <= 4) {
            pre_burst_proximity = static_cast<float>(5 - (bs - s.turn)) / 4.0f;
            break;
        }
    }

    // Tokens 1..6: 6 Support Cards (pure numeric features, ZERO card IDs)
    for (int i = 0; i < 6; ++i) {
        float* tok = out_tokens.data() + (1 + i) * kUafTokenDim;
        const PersonState& p = s.persons[i];
        const CardRuntimeParams& cr = p.card;
        const CardLbValues& v = cr.vals;

        tok[0] = static_cast<float>(v.friendship_bonus) / 50.0f;
        tok[1] = static_cast<float>(v.mood_bonus) / 100.0f;
        tok[2] = static_cast<float>(v.training_bonus) / 30.0f;
        tok[3] = static_cast<float>(v.specialty_priority) / 100.0f;
        for (int k = 0; k < 6; ++k) {
            tok[4 + k] = static_cast<float>(v.stat_bonus[k]) / 5.0f;
        }
        tok[10] = static_cast<float>(v.race_bonus) / 20.0f;
        tok[11] = static_cast<float>(v.hint_rate) / 100.0f;
        tok[12] = static_cast<float>(v.energy_cost_down) / 30.0f;
        tok[13] = static_cast<float>(v.fail_rate_down) / 30.0f;

        if (cr.card_type >= 0 && cr.card_type < 7) {
            tok[14 + cr.card_type] = 1.0f;
        }
        tok[21] = ((extra.link_card_mask & (1u << i)) != 0) ? 1.0f : 0.0f;
        tok[22] = static_cast<float>(p.bond) / 100.0f;
        const bool shining_ready =
            (p.kind == PERSON_SUPPORT_CARD && p.bond >= db.constants.shining_bond_threshold) ||
            (p.kind == PERSON_GROUP_CARD && p.friend_stage == 3);
        tok[23] = shining_ready ? 1.0f : 0.0f;
        if (!is_afterstate) {
            tok[24] = p.is_hint ? 1.0f : 0.0f;
            if (card_pos[i] >= 0 && card_pos[i] < 5) {
                tok[25 + card_pos[i]] = 1.0f;
            }
        }
        tok[30] = static_cast<float>(p.friend_stage) / 3.0f;
        tok[31] = static_cast<float>(cr.card_level) / 50.0f;
        tok[32] = (p.kind != PERSON_NONE) ? 1.0f : 0.0f;
        tok[33] = static_cast<float>(v.initial_bond) / 100.0f;
        tok[34] = static_cast<float>(v.wit_energy_bonus) / 10.0f;
        tok[35] = static_cast<float>(v.event_effect_up) / 50.0f;
        tok[36] = static_cast<float>(v.event_recovery_up) / 50.0f;
        tok[37] = static_cast<float>(p.chain_step) / 3.0f;

        // UAF global rhythm & Heat/Consult/Burst context + card-level UAF synergy (slots 38..47)
        tok[38] = heat_rem_norm[UAF_BLUE];
        tok[39] = heat_rem_norm[UAF_RED];
        tok[40] = heat_rem_norm[UAF_YELLOW];
        tok[41] = consult_reset_norm;
        tok[42] = turns_to_next_comp_norm;
        tok[43] = comp_deficit_count_norm;
        tok[44] = in_burst_window;
        tok[45] = pre_burst_proximity;
        if (p.kind == PERSON_SUPPORT_CARD) {
            tok[46] = std::clamp(
                static_cast<float>(db.constants.shining_bond_threshold - static_cast<int>(p.bond)) / 80.0f,
                0.0f, 1.0f);
        } else if (p.kind == PERSON_SCENARIO_FRIEND) {
            tok[46] = std::clamp(
                static_cast<float>(db.uaf.ryoka.high_bond_threshold - static_cast<int>(p.bond)) / 60.0f,
                0.0f, 1.0f);
        }
        if (!is_afterstate) {
            tok[47] = (card_pos[i] >= 0 && card_pos[i] < 5 &&
                       is_card_shining(s, i, card_pos[i], db.constants)) ? 1.0f : 0.0f;
        }
    }

    // Precompute color counts & post-consultation per-facility reachable summaries (skipped when is_afterstate).
    std::array<int, 3> color_counts{0, 0, 0};
    std::array<std::array<int, 3>, 5> best_primary{};
    std::array<std::array<int, 3>, 5> best_pt{};
    std::array<std::array<int, 3>, 5> best_lv_sum{};
    std::array<int, 5> best_heat_trig{};
    for (int t = 0; t < 5; ++t) {
        best_primary[t].fill(0);
        best_pt[t].fill(0);
        best_lv_sum[t].fill(0);
        best_heat_trig[t] = 0;
    }

    if (!is_afterstate) {
        for (int t = 0; t < 5; ++t) {
            const int col = std::clamp<int>(extra.turn_colors[t], 0, 2);
            color_counts[col]++;
        }

        auto record_board = [&](const BaseState& sb, const UafExtraState& eb, int filter_dst_color) noexcept {
            std::array<int, 3> lv_gain_sum{0, 0, 0};
            for (int i = 0; i < 5; ++i) {
                const int c = std::clamp<int>(eb.turn_colors[i], 0, 2);
                const int cur_lv = static_cast<int>(eb.sport_levels[c][i]);
                const int d = std::max(0, std::min(max_sport_lv - cur_lv, static_cast<int>(eb.train_level_gain[i])));
                lv_gain_sum[c] += d;
            }
            std::array<int, 3> trig_by_color{0, 0, 0};
            for (int c = 0; c < 3; ++c) {
                trig_by_color[c] = (live_color_lv[c] + lv_gain_sum[c]) / heat_step - live_color_lv[c] / heat_step;
            }
            for (int t = 0; t < 5; ++t) {
                const int c = std::clamp<int>(eb.turn_colors[t], 0, 2);
                if (filter_dst_color >= 0 && c != filter_dst_color) continue;
                best_primary[t][c] = std::max(best_primary[t][c], static_cast<int>(sb.train_value[t][t]));
                best_pt[t][c] = std::max(best_pt[t][c], static_cast<int>(sb.train_value[t][STAT_PT]));
                best_lv_sum[t][c] = std::max(best_lv_sum[t][c], lv_gain_sum[c]);
                best_heat_trig[t] = std::max(best_heat_trig[t], trig_by_color[c]);
            }
        };

        record_board(s, extra, -1);
        if (!s.is_mandatory_race_turn && s.turn < s.total_turns && extra.consultations_left > 0) {
            static constexpr std::array<int8_t, 10> kConsultTo = {-1, 1, 2, 0, 2, 0, 1, 0, 1, 2};
            for (int16_t xt = 1; xt <= 9; ++xt) {
                if (!uaf_is_consult_legal(extra, xt)) continue;
                BaseState s_tmp = s;
                UafExtraState e_tmp = extra;
                uaf_apply_consult(s_tmp, e_tmp, xt, db);
                record_board(s_tmp, e_tmp, kConsultTo[xt]);
            }
        }
    }

    auto eff_lv_for_color = [&](int col, int t) noexcept -> int {
        if (summer) return 4;
        const int splv = static_cast<int>(extra.sport_levels[col][t]);
        int lv = 0;
        for (int k = 1; k < 5; ++k) {
            if (splv >= db.uaf.sport_level_thresholds[k]) {
                lv = k;
            }
        }
        return lv;
    };

    // Tokens 7..11: 5 Training Facilities
    const float consecutive_races_norm = std::clamp(static_cast<float>(s.consecutive_races) / 4.0f, 0.0f, 1.0f);
    for (int t = 0; t < 5; ++t) {
        float* tok = out_tokens.data() + (7 + t) * kUafTokenDim;
        for (int c = 0; c < 3; ++c) {
            tok[3 + c] = static_cast<float>(extra.sport_levels[c][t]) / 100.0f;
        }
        if (!is_afterstate) {
            const int col = std::clamp<int>(extra.turn_colors[t], 0, 2);
            tok[col] = 1.0f;
            const int eff_lv = uaf_effective_level(s, extra, t, db);
            tok[6] = static_cast<float>(eff_lv) / 4.0f;
            tok[7] = static_cast<float>(extra.train_level_gain[t]) / 16.0f;
            for (int i = 0; i < 6; ++i) {
                tok[8 + i] = static_cast<float>(s.train_value[t][i]) / 100.0f;
            }
            tok[14] = static_cast<float>(s.train_energy[t]) / 50.0f;
            tok[15] = static_cast<float>(s.train_fail_rate[t]) / 100.0f;
            tok[16] = static_cast<float>(s.train_shining_num[t]) / 5.0f;
            tok[17] = static_cast<float>(color_counts[col]) / 5.0f;
        }
        // Reuse slot 18 (previously exact duplicate of tok[32 + col]) for consecutive_races_norm,
        // keeping 12x48 tensor shape & 2608B shard format invariant with zero unique info loss.
        tok[18] = consecutive_races_norm;
        tok[19 + t] = 1.0f;  // Facility identity one-hot
        tok[24] = 1.0f;      // Facility token marker
        if (!is_afterstate) {
            tok[25] = has_director[t] ? 1.0f : 0.0f;
            tok[26] = has_reporter[t] ? 1.0f : 0.0f;
            tok[27] = has_noncard_ryoka[t] ? 1.0f : 0.0f;
        }
        const int raw_stat = internal_to_raw_stat(static_cast<int>(s.stats[t]));
        const int raw_cap = internal_to_raw_stat(static_cast<int>(s.stat_caps[t]));
        tok[28] = static_cast<float>(raw_stat) / 2000.0f;
        tok[29] = static_cast<float>(raw_cap) / 2000.0f;
        tok[30] = static_cast<float>(s.growth_rates[t]) / 30.0f;
        tok[31] = std::clamp(static_cast<float>(feat_goal.stat_targets[t] - raw_stat) / 2000.0f, -1.0f, 1.0f);

        // Per-color competition deficit, effective Lv, and post-consultation summary (slots 32..47)
        for (int c = 0; c < 3; ++c) {
            if (has_next_comp) {
                const int c_gap = next_comp_req_lv - static_cast<int>(extra.sport_levels[c][t]);
                tok[32 + c] = std::clamp(static_cast<float>(c_gap) / 50.0f, -1.0f, 1.0f);
            }
            tok[35 + c] = static_cast<float>(eff_lv_for_color(c, t)) / 4.0f;
            if (!is_afterstate) {
                tok[38 + c] = std::clamp(static_cast<float>(best_primary[t][c]) / 100.0f, 0.0f, 3.0f);
                tok[41 + c] = std::clamp(static_cast<float>(best_pt[t][c]) / 100.0f, 0.0f, 3.0f);
                tok[44 + c] = std::clamp(static_cast<float>(best_lv_sum[t][c]) / 40.0f, 0.0f, 2.0f);
            }
        }
        if (!is_afterstate) {
            tok[47] = std::clamp(static_cast<float>(best_heat_trig[t]) * 0.5f, 0.0f, 1.0f);
        }
    }

    // Token 12: v2 Meta & Planning Features (48 floats, frozen contract §5.2)
    {
        float* tok = out_tokens.data() + kUafV1NumTokens * kUafTokenDim;
        const CoreConstants& c = db.constants;
        const int cur_turn = static_cast<int>(s.turn);
        const int total_turns = static_cast<int>(s.total_turns);

        tok[0] = is_afterstate ? 1.0f : 0.0f;
        tok[1] = std::clamp(static_cast<float>(s.uma_stars) / 5.0f, 0.0f, 1.0f);

        const bool need_est = (s.obs_mask & (OBS_UNIQUE_SKILL | OBS_SKILL_SCORE)) != (OBS_UNIQUE_SKILL | OBS_SKILL_SCORE);
        const UniqueSkillEstimate uniq_est = need_est
            ? estimate_unique_skill_and_score(s, c)
            : UniqueSkillEstimate{s.unique_skill_level, s.skill_score};
        const int eff_skill_score = ((s.obs_mask & OBS_SKILL_SCORE) != 0)
            ? static_cast<int>(s.skill_score)
            : static_cast<int>(uniq_est.skill_score);
        const int eff_unique_lv = ((s.obs_mask & OBS_UNIQUE_SKILL) != 0)
            ? static_cast<int>(s.unique_skill_level)
            : static_cast<int>(uniq_est.unique_skill_level);
        tok[2] = std::clamp(static_cast<float>(eff_skill_score) / 1200.0f, 0.0f, 1.5f);
        tok[3] = std::clamp(static_cast<float>(eff_unique_lv) / 4.0f, 0.0f, 1.0f);

        tok[4] = s.is_dirt_uma ? 1.0f : 0.0f;
        for (int d = 0; d < 4; ++d) {
            tok[5 + d] = (((s.distance_apt_mask >> d) & 1u) != 0u) ? 1.0f : 0.0f;
        }

        tok[9] = s.is_mandatory_race_at(cur_turn + 1) ? 1.0f : 0.0f;
        int rem_mandatory = 0;
        int rem_actionable = 0;
        int next_mandatory_delta = -1;
        for (int tr = cur_turn; tr < total_turns; ++tr) {
            if (s.is_mandatory_race_at(tr)) {
                rem_mandatory++;
                if (tr > cur_turn && next_mandatory_delta < 0) {
                    next_mandatory_delta = tr - cur_turn;
                }
            } else {
                rem_actionable++;
            }
        }
        tok[10] = std::clamp(static_cast<float>(rem_mandatory) / 18.0f, 0.0f, 1.0f);
        tok[11] = std::clamp(static_cast<float>(rem_actionable) / 78.0f, 0.0f, 1.0f);
        tok[12] = (next_mandatory_delta > 0)
            ? std::clamp(static_cast<float>(next_mandatory_delta) / 12.0f, 0.0f, 1.0f)
            : 1.0f;

        const bool inh0 = (cur_turn <= c.inheritance_turns[0]);
        const bool inh1 = (cur_turn <= c.inheritance_turns[1]);
        tok[13] = inh0 ? 1.0f : 0.0f;
        tok[14] = inh1 ? 1.0f : 0.0f;
        const int rem_inh_count = (inh0 ? 1 : 0) + (inh1 ? 1 : 0);

        for (int k = 0; k < 5; ++k) {
            const int blue = static_cast<int>(s.inheritance_blue[k]);
            tok[15 + k] = static_cast<float>(blue) / 18.0f;
            tok[20 + k] = static_cast<float>(rem_inh_count * blue * c.inheritance_turn_stat_per_blue) / 250.0f;
            const int cur_cap = static_cast<int>(s.stat_caps[k]);
            const int det_cap = std::min(
                2800,
                cur_cap + rem_inh_count * blue * c.inheritance_turn_cap_per_blue_internal);
            tok[25 + k] = static_cast<float>(std::max(0, det_cap - cur_cap)) / 80.0f;
            tok[30 + k] = static_cast<float>(rem_inh_count * static_cast<int>(s.inheritance_extra[k])) / 200.0f;
        }
        tok[35] = static_cast<float>(rem_inh_count * static_cast<int>(s.inheritance_extra[STAT_PT])) / 400.0f;

        const bool dir_known = (s.obs_mask & OBS_DIRECTOR_BOND) != 0;
        const int dir_bond = static_cast<int>(s.persons[6].bond);
        const bool fanfest_active = (cur_turn <= c.unique_skill_upgrade_turns[1]);
        tok[36] = dir_known ? std::clamp(static_cast<float>(dir_bond) / 100.0f, 0.0f, 1.0f) : -1.0f;
        if (!fanfest_active) {
            tok[37] = 0.0f;
        } else if (!dir_known) {
            tok[37] = -1.0f;
        } else {
            tok[37] = std::clamp(static_cast<float>(c.fan_fest_director_bond - dir_bond) / 60.0f, 0.0f, 1.0f);
        }

        const bool rep_known = (s.obs_mask & OBS_REPORTER_BOND) != 0;
        const int rep_bond = static_cast<int>(s.persons[7].bond);
        tok[38] = rep_known ? std::clamp(static_cast<float>(rep_bond) / 100.0f, 0.0f, 1.0f) : -1.0f;
        if (!rep_known) {
            tok[39] = -1.0f;
        } else {
            int tier = 0;
            for (int i = 1; i < 4; ++i) {
                if (rep_bond >= c.reporter_thresholds[i]) tier = i;
            }
            tok[39] = static_cast<float>(tier) / 3.0f;
        }

        int next_fan_req = -1;
        if (cur_turn <= c.unique_skill_upgrade_turns[0]) {
            next_fan_req = s.is_dirt_uma ? c.valentine_fans_dirt : c.valentine_fans_turf;
        } else if (cur_turn <= c.unique_skill_upgrade_turns[1]) {
            next_fan_req = s.is_dirt_uma ? c.fan_fest_fans_dirt : c.fan_fest_fans_turf;
        } else if (cur_turn <= c.unique_skill_upgrade_turns[2]) {
            next_fan_req = s.is_dirt_uma ? c.christmas_fans_dirt : c.christmas_fans_turf;
        }
        tok[40] = (next_fan_req >= 0)
            ? std::clamp(static_cast<float>(next_fan_req - s.fans) / 100000.0f, 0.0f, 1.0f)
            : 0.0f;
        tok[41] = fanfest_active ? 1.0f : 0.0f;
        tok[42] = std::clamp(static_cast<float>(s.race_bonus_sum) / 100.0f, 0.0f, 2.0f);
        tok[43] = std::clamp(static_cast<float>(s.fan_bonus_sum) / 100.0f, 0.0f, 2.0f);
        tok[44] = extra.have_lose ? 0.0f : 1.0f;

        bool all_12_alive = true;
        for (int comp = 0; comp < 5; ++comp) {
            if (cur_turn > db.uaf.competitions[comp].turn) {
                const int wins = std::popcount(static_cast<unsigned>(extra.win_history_mask[comp] & 0x7FFFu));
                if (wins < 12) {
                    all_12_alive = false;
                    break;
                }
            }
        }
        tok[45] = all_12_alive ? 1.0f : 0.0f;

        const int total_color_lv =
            static_cast<int>(extra.color_level_total[0]) +
            static_cast<int>(extra.color_level_total[1]) +
            static_cast<int>(extra.color_level_total[2]);
        tok[46] = std::clamp(static_cast<float>(1200 - total_color_lv) / 1200.0f, 0.0f, 1.0f);

        float best_opt_race_tier = 0.0f;
        if (!s.is_mandatory_race_turn && !summer && cur_turn >= 13 && cur_turn < c.career_turns) {
            const int best_race = db.best_race_index_at_turn(
                cur_turn, s.fans, s.is_dirt_uma, s.distance_apt_mask);
            if (best_race >= 0 && best_race < static_cast<int>(db.races.size())) {
                const std::string& g = db.races[best_race].grade_name;
                if (g == "G1") best_opt_race_tier = 1.0f;
                else if (g == "G2") best_opt_race_tier = 0.75f;
                else if (g == "G3") best_opt_race_tier = 0.60f;
                else if (g == "OP") best_opt_race_tier = 0.40f;
                else if (g == "Pre-OP") best_opt_race_tier = 0.25f;
            }
        }
        tok[47] = best_opt_race_tier;
    }

    return true;
}

bool uaf_encode_legal_mask(
    const UafScenario::ActionList& legal_actions,
    std::span<uint8_t> out_mask) noexcept {
    if (out_mask.size() < static_cast<std::size_t>(kUafPolicySize)) {
        return false;
    }
    std::fill(out_mask.begin(), out_mask.begin() + kUafPolicySize, uint8_t{0});
    for (std::size_t i = 0; i < legal_actions.size(); ++i) {
        const int idx = uaf_action_to_policy_index(legal_actions[i]);
        if (idx >= 0 && idx < kUafPolicySize) {
            out_mask[idx] = 1;
        }
    }
    return true;
}

double uaf_score_center(const GoalConfig& goal) noexcept {
    if (goal.mode == GoalMode::Rating) {
        return 25000.0;
    }
    double target_sum = 0.0;
    for (int i = 0; i < 5; ++i) {
        target_sum += static_cast<double>(goal.stat_targets[i]) * goal.weights_below_target[i];
    }
    target_sum += 2500.0 * goal.skill_pt_weight;
    return 0.85 * target_sum;
}

double uaf_score_scale(const GoalConfig& goal) noexcept {
    if (goal.mode == GoalMode::Rating) {
        return 10000.0;
    }
    double target_sum = 0.0;
    for (int i = 0; i < 5; ++i) {
        target_sum += static_cast<double>(goal.stat_targets[i]) * goal.weights_below_target[i];
    }
    target_sum += 2500.0 * goal.skill_pt_weight;
    return std::max(500.0, 0.25 * target_sum);
}

double uaf_normalize_score(double score, const GoalConfig& goal) noexcept {
    return (score - uaf_score_center(goal)) / uaf_score_scale(goal);
}

double uaf_denormalize_score(double norm, const GoalConfig& goal) noexcept {
    return uaf_score_center(goal) + norm * uaf_score_scale(goal);
}

}  // namespace uma
