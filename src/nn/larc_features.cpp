#include "uma/nn/larc_features.hpp"
#include "uma/core/core_rules.hpp"

#include <algorithm>
#include <array>

namespace uma {

int larc_action_to_policy_index(Action a) noexcept {
    if (a.is_training()) {
        const int t = static_cast<int>(a.kind);
        const int mask = larc_buy_mask_from_param(a.param);
        if (t >= 0 && t < 5 && mask >= 0 && mask < 8) {
            return mask * 5 + t;
        }
        return -1;
    }
    switch (a.kind) {
        case ACT_SS_MATCH:  return 40;
        case ACT_OUTING:    return (a.param == 1) ? 41 : 51;
        case ACT_REST:      return 50;
        case ACT_INFIRMARY: return 52;
        case ACT_RACE:      return 53;
        default:            return -1;
    }
}

bool larc_encode_tokens(
    const BaseState& s,
    const LarcExtraState& extra,
    const GoalConfig& goal,
    const GameDatabase& db,
    std::span<float> out_tokens) noexcept {
    if (out_tokens.size() < static_cast<std::size_t>(kLarcInputFloats)) {
        return false;
    }
    std::fill(out_tokens.begin(), out_tokens.begin() + kLarcInputFloats, 0.0f);

    // Track support card positions (bitmask of facilities 0..4, supports dual-presence SSR Mei)
    std::array<uint8_t, 6> card_pos_mask{0, 0, 0, 0, 0, 0};
    std::array<bool, 5> has_director{false, false, false, false, false};
    std::array<bool, 5> has_reporter{false, false, false, false, false};
    std::array<bool, 5> has_noncard_mei{false, false, false, false, false};
    std::array<std::array<int, 4>, 5> charge_hist{};
    std::array<int, 5> total_heads{0, 0, 0, 0, 0};

    for (int t = 0; t < 5; ++t) {
        for (int h = 0; h < 5; ++h) {
            const int hid = extra.head_distribution[t][h];
            if (hid < 0) break;
            total_heads[t]++;
            if (hid < 15) {
                const LarcHeadState& hd = extra.heads[hid];
                const int ch = std::clamp<int>(hd.charge, 0, 3);
                charge_hist[t][ch]++;
                if (hd.is_support_card && hd.card_slot >= 0 && hd.card_slot < 6) {
                    card_pos_mask[hd.card_slot] |= static_cast<uint8_t>(1u << t);
                }
            } else if (hid == 15) {
                has_director[t] = true;
            } else if (hid == 16) {
                has_reporter[t] = true;
            } else if (hid == 17) {
                if (extra.mei_card_idx >= 0 && extra.mei_card_idx < 6) {
                    card_pos_mask[extra.mei_card_idx] |= static_cast<uint8_t>(1u << t);
                } else {
                    has_noncard_mei[t] = true;
                }
            }
        }
    }

    // Map card_slot -> head_idx (0..14) and whether currently in SS match
    std::array<int, 6> card_to_head{-1, -1, -1, -1, -1, -1};
    std::array<bool, 15> in_ss{};
    in_ss.fill(false);
    for (int i = 0; i < extra.ss_persons_count && i < 5; ++i) {
        const int hid = extra.ss_persons[i];
        if (hid >= 0 && hid < 15) in_ss[hid] = true;
    }
    for (int hid = 0; hid < extra.normal_card_count && hid < 15; ++hid) {
        const int slot = extra.heads[hid].card_slot;
        if (slot >= 0 && slot < 6) card_to_head[slot] = hid;
    }

    static constexpr GoalConfig kCanonicalRatingGoal{};
    const GoalConfig& feat_goal = (goal.mode == GoalMode::Rating) ? kCanonicalRatingGoal : goal;

    // Token 0: Global + Goal-Conditioned + L'Arc Global (48 floats)
    {
        float* tok = out_tokens.data();
        tok[0] = static_cast<float>(s.turn) / 67.0f;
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

        tok[32] = extra.is_abroad ? 1.0f : 0.0f;
        tok[33] = std::min(1.5f, static_cast<float>(extra.support_pt_all) / 340000.0f);
        tok[34] = static_cast<float>(extra.expectation_train_bonus) / 40.0f;
        tok[35] = std::min(2.0f, static_cast<float>(extra.aptitude_pt) / 1000.0f);
        tok[36] = static_cast<float>(extra.ss_persons_count) / 5.0f;
        tok[37] = extra.is_sss ? 1.0f : 0.0f;
        tok[38] = static_cast<float>(extra.ss_fail_rate) / 100.0f;
        tok[39] = std::min(1.5f, static_cast<float>(extra.ss_win_total) / 50.0f);
        tok[40] = std::min(1.0f, static_cast<float>(extra.ss_win_since_last_sss) / 8.0f);
        int cleared_debuffs = 0;
        for (int i = 0; i < 8; ++i) {
            if (extra.potential_levels[i] >= 2) cleared_debuffs++;
        }
        tok[41] = static_cast<float>(cleared_debuffs) / 8.0f;
        tok[42] = (extra.potential_levels[5] >= 3) ? 1.0f : 0.0f;  // Pt +10
        tok[43] = (extra.potential_levels[6] >= 3) ? 1.0f : 0.0f;  // Vital -20%
        tok[44] = (extra.potential_levels[7] >= 3) ? 1.0f : 0.0f;  // Friend +20%
        tok[45] = (extra.potential_levels[8] >= 1) ? 1.0f : 0.0f;  // Train +5%
        const int mei_stage = (extra.mei_card_idx >= 0 && extra.mei_card_idx < 6)
            ? static_cast<int>(s.persons[extra.mei_card_idx].friend_stage)
            : 0;
        tok[46] = static_cast<float>(mei_stage) / 3.0f;
        tok[47] = static_cast<float>(s.friend_outing_used) / 5.0f;
    }

    // Tokens 1..6: 6 Support Cards (pure numeric features, ZERO card IDs)
    for (int i = 0; i < 6; ++i) {
        float* tok = out_tokens.data() + (1 + i) * kLarcTokenDim;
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
        tok[21] = db.larc.is_link_chara(cr.chara_id) ? 1.0f : 0.0f;
        tok[22] = static_cast<float>(p.bond) / 100.0f;
        const bool shining_ready =
            (p.kind == PERSON_SUPPORT_CARD && p.bond >= db.constants.shining_bond_threshold);
        tok[23] = shining_ready ? 1.0f : 0.0f;
        tok[24] = p.is_hint ? 1.0f : 0.0f;

        for (int t = 0; t < 5; ++t) {
            if ((card_pos_mask[i] & static_cast<uint8_t>(1u << t)) != 0) {
                tok[25 + t] = 1.0f;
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

        const int hid = card_to_head[i];
        if (hid >= 0 && hid < 15) {
            const LarcHeadState& hd = extra.heads[hid];
            tok[38] = static_cast<float>(hd.charge) / 3.0f;
            tok[39] = in_ss[hid] ? 1.0f : 0.0f;
            tok[40] = std::min(1.5f, static_cast<float>(hd.level) / 6.0f);
            const int nb = hd.next_three_buffs[0];
            tok[41] = (nb == 3 || nb == 4 || nb == 5 || nb == 6 || nb == 8 || nb == 9) ? 1.0f : 0.0f;
            tok[42] = (nb == 7) ? 1.0f : 0.0f;
        }
        if (i == extra.mei_card_idx) {
            tok[43] = extra.mei_first_click ? 1.0f : 0.0f;
        }
    }

    // Tokens 7..11: 5 Training Facilities
    for (int t = 0; t < 5; ++t) {
        float* tok = out_tokens.data() + (7 + t) * kLarcTokenDim;
        const int lv = larc_get_training_level(s, extra, t);
        const int up_idx = db.larc.upgrade_id_50p_each_train[t];
        const int cost50p = larc_buy_upgrade_cost(extra, up_idx, 3, db);

        tok[0] = static_cast<float>(lv) / 5.0f;
        tok[1] = static_cast<float>(extra.potential_levels[up_idx]) / 3.0f;
        tok[2] = static_cast<float>(extra.abroad_aptitude_pt_gain[t]) / 200.0f;
        tok[3] = static_cast<float>(extra.train_npc_count[t]) / 5.0f;
        tok[4] = static_cast<float>(extra.train_charge_gain[t]) / 12.0f;
        tok[5] = static_cast<float>(extra.ss_value[t]) / 50.0f;
        tok[6] = extra.train_has_mei[t] ? 1.0f : 0.0f;
        tok[7] = static_cast<float>(extra.train_full_charge_gain[t]) / 5.0f;

        for (int i = 0; i < 6; ++i) {
            tok[8 + i] = static_cast<float>(s.train_value[t][i]) / 100.0f;
        }
        tok[14] = static_cast<float>(s.train_energy[t]) / 50.0f;
        tok[15] = static_cast<float>(s.train_fail_rate[t]) / 100.0f;
        tok[16] = static_cast<float>(s.train_shining_num[t]) / 5.0f;
        tok[17] = (extra.is_abroad && cost50p > 0 && cost50p <= extra.aptitude_pt) ? 1.0f : 0.0f;
        tok[18] = extra.is_abroad ? 1.0f : 0.0f;

        tok[19 + t] = 1.0f;  // Facility identity one-hot
        tok[24] = 1.0f;      // Facility token marker
        tok[25] = has_director[t] ? 1.0f : 0.0f;
        tok[26] = has_reporter[t] ? 1.0f : 0.0f;
        tok[27] = has_noncard_mei[t] ? 1.0f : 0.0f;

        const int raw_stat = internal_to_raw_stat(static_cast<int>(s.stats[t]));
        const int raw_cap = internal_to_raw_stat(static_cast<int>(s.stat_caps[t]));
        tok[28] = static_cast<float>(raw_stat) / 2000.0f;
        tok[29] = static_cast<float>(raw_cap) / 2000.0f;
        tok[30] = static_cast<float>(s.growth_rates[t]) / 30.0f;
        tok[31] = std::clamp(static_cast<float>(feat_goal.stat_targets[t] - raw_stat) / 2000.0f, -1.0f, 1.0f);

        for (int c = 0; c < 4; ++c) {
            tok[32 + c] = static_cast<float>(charge_hist[t][c]) / 5.0f;
        }
        tok[36] = static_cast<float>(total_heads[t]) / 5.0f;
    }

    return true;
}

bool larc_encode_legal_mask(
    const LarcScenario::ActionList& legal_actions,
    std::span<uint8_t> out_mask) noexcept {
    if (out_mask.size() < static_cast<std::size_t>(kLarcPolicySize)) {
        return false;
    }
    std::fill(out_mask.begin(), out_mask.begin() + kLarcPolicySize, uint8_t{0});
    for (std::size_t i = 0; i < legal_actions.size(); ++i) {
        const int idx = larc_action_to_policy_index(legal_actions[i]);
        if (idx >= 0 && idx < kLarcPolicySize) {
            out_mask[idx] = 1;
        }
    }
    return true;
}

double larc_score_center(const GoalConfig& goal) noexcept {
    if (goal.mode == GoalMode::Rating) {
        return 26000.0;
    }
    double target_sum = 0.0;
    for (int i = 0; i < 5; ++i) {
        target_sum += static_cast<double>(goal.stat_targets[i]) * goal.weights_below_target[i];
    }
    target_sum += 2200.0 * goal.skill_pt_weight;
    return 0.85 * target_sum;
}

double larc_score_scale(const GoalConfig& goal) noexcept {
    if (goal.mode == GoalMode::Rating) {
        return 10000.0;
    }
    double target_sum = 0.0;
    for (int i = 0; i < 5; ++i) {
        target_sum += static_cast<double>(goal.stat_targets[i]) * goal.weights_below_target[i];
    }
    target_sum += 2200.0 * goal.skill_pt_weight;
    return std::max(500.0, 0.25 * target_sum);
}

double larc_normalize_score(double score, const GoalConfig& goal) noexcept {
    return (score - larc_score_center(goal)) / larc_score_scale(goal);
}

double larc_denormalize_score(double norm, const GoalConfig& goal) noexcept {
    return larc_score_center(goal) + norm * larc_score_scale(goal);
}

}  // namespace uma
