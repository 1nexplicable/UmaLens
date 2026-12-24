#include "uma/core/support_card_effect.hpp"

#include <algorithm>
#include <cmath>

namespace uma {

CardTrainingEffect CardTrainingEffect::from_card(const CardRuntimeParams& card) noexcept {
    CardTrainingEffect eff;
    eff.friendship_bonus = card.vals.friendship_bonus;
    eff.mood_bonus = card.vals.mood_bonus;
    eff.training_bonus = card.vals.training_bonus;
    eff.stat_bonus = card.vals.stat_bonus;
    eff.wit_energy_bonus = card.vals.wit_energy_bonus;
    eff.fail_rate_down = card.vals.fail_rate_down;
    eff.energy_cost_down = card.vals.energy_cost_down;
    return eff;
}

void CardTrainingEffect::apply_effect_key(int key, double value) noexcept {
    switch (key) {
        case 1:  // Friendship bonus (multiplicative)
            friendship_bonus = (100.0 + friendship_bonus) * (100.0 + value) / 100.0 - 100.0;
            break;
        case 2:  // Mood bonus (additive)
            mood_bonus += value;
            break;
        case 3:
        case 4:
        case 5:
        case 6:
        case 7:  // Stat bonus 0..4
            stat_bonus[key - 3] += value;
            break;
        case 8:  // Training bonus (additive)
            training_bonus += value;
            break;
        case 15:  // Race bonus
        case 17:  // Hint level
        case 18:  // Hint rate
        case 19:  // Specialty priority
            break;
        case 27:  // Fail rate down (multiplicative complement)
            fail_rate_down = 100.0 - (100.0 - fail_rate_down) * (100.0 - value) / 100.0;
            break;
        case 28:  // Energy cost down (multiplicative complement)
            energy_cost_down = 100.0 - (100.0 - energy_cost_down) * (100.0 - value) / 100.0;
            break;
        case 30:  // Skill Pt bonus
            stat_bonus[STAT_PT] += value;
            break;
        case 31:  // Wit energy recovery bonus
            wit_energy_bonus += static_cast<int>(value);
            break;
        case 41:  // All 5 stats +1
            for (int i = 0; i < 5; ++i) {
                stat_bonus[i] += 1.0;
            }
            break;
        default:
            break;
    }
}

CardTrainingEffect compute_card_effect(
    const PersonState& person,
    const BaseState& state,
    int train_idx,
    bool is_shining,
    int training_card_num,
    int training_shining_num,
    int effective_facility_lv,
    int total_facility_lv) noexcept {
    (void)is_shining;
    const CardRuntimeParams& card = person.card;
    CardTrainingEffect eff = CardTrainingEffect::from_card(card);

    if (card.card_level < card.unique_unlock_level) {
        return eff;
    }

    const int type = card.unique_effect_type;
    const auto& p = card.unique_effect_params;
    const auto& ep = card.unique_effect_extra_params;
    const int bond = person.bond;

    switch (type) {
        case 0:
            break;
        case 1:
        case 2: {
            if (card.unique_param_count >= 4 && bond >= p[1]) {
                if (p[2] > 0) eff.apply_effect_key(p[2], static_cast<double>(p[3]));
                if (card.unique_param_count >= 6 && p[4] > 0) {
                    eff.apply_effect_key(p[4], static_cast<double>(p[5]));
                }
            }
            if (card.unique_extra_param_count >= 4 && bond >= ep[1]) {
                if (ep[2] > 0) eff.apply_effect_key(ep[2], static_cast<double>(ep[3]));
                if (card.unique_extra_param_count >= 6 && ep[4] > 0) {
                    eff.apply_effect_key(ep[4], static_cast<double>(ep[5]));
                }
            }
            break;
        }
        case 3: {  // Off-specialty training bonus when bond >= threshold
            if (card.unique_param_count >= 3 && bond >= p[1] && card.card_type != train_idx) {
                eff.training_bonus += static_cast<double>(p[2]);
            }
            break;
        }
        case 4: {  // Fan-scaled training bonus
            if (card.unique_param_count >= 3 && p[1] > 0) {
                const double max_bonus = static_cast<double>(p[2]);
                const double scaled = static_cast<double>(state.fans) / static_cast<double>(p[1]);
                eff.training_bonus += std::min(max_bonus, scaled);
            }
            break;
        }
        case 5:  // Initial deck-type stat bonus (handled in init_base_state)
            break;
        case 6: {  // Friendship training count scale
            if (card.unique_param_count >= 4) {
                const int remaining = std::clamp(p[1] - static_cast<int>(person.card_record), 0, p[1]);
                eff.apply_effect_key(1, static_cast<double>(remaining * p[3]));
            }
            break;
        }
        case 7: {  // Lower energy -> higher friendship bonus
            if (card.unique_param_count >= 6) {
                const double est_vital = static_cast<double>(state.energy - (train_idx == STAT_WIT ? 0 : 20));
                const double denom = std::max(1.0, static_cast<double>(state.max_energy));
                const double rate = std::clamp(est_vital / denom, 0.3, 1.0);
                eff.apply_effect_key(1, static_cast<double>(p[5]) + static_cast<double>(p[2]) * (1.0 - rate) / 0.7);
            }
            break;
        }
        case 8: {  // Higher max_energy -> higher training bonus
            const int steps = std::clamp((static_cast<int>(state.max_energy) - 100) / 4, 0, 5);
            eff.training_bonus += 5.0 + 3.0 * static_cast<double>(steps);
            break;
        }
        case 9: {  // Total deck bond scale
            int total_bond = 0;
            for (int i = 0; i < 6; ++i) {
                total_bond += state.persons[i].bond;
            }
            const double max_b = (card.unique_param_count >= 3 && p[2] > 0) ? static_cast<double>(p[2]) : 20.0;
            eff.training_bonus += (static_cast<double>(total_bond) / 600.0) * max_b;
            break;
        }
        case 10: {  // Training card count scale
            if (card.unique_param_count >= 3) {
                eff.training_bonus += static_cast<double>(p[2] * std::min(5, training_card_num));
            }
            break;
        }
        case 11: {  // Facility level scale (effective_facility_lv is 0..4 -> Lv1..Lv5)
            if (card.unique_param_count >= 3) {
                eff.training_bonus += static_cast<double>(p[2] * std::min(5, effective_facility_lv + 1));
            }
            break;
        }
        case 12:  // Random zero fail rate
            break;
        case 13: {  // On shining training present
            if (card.unique_param_count >= 3 && training_shining_num >= 1) {
                eff.apply_effect_key(p[1], static_cast<double>(p[2]));
            }
            break;
        }
        case 14: {  // Remaining energy scale
            const double rate = std::clamp(static_cast<double>(state.energy) / 100.0, 0.0, 1.0);
            eff.training_bonus += 5.0 + 15.0 * rate;
            break;
        }
        case 15:  // Deck card effect up
            break;
        case 16: {  // Bought skill type count approximation by turn
            if (card.unique_param_count >= 5) {
                double count = 0.0;
                if (p[1] == 1) {
                    count = 1.0 + static_cast<double>(state.turn) / 6.0;
                } else if (p[1] == 2) {
                    count = 0.7 + static_cast<double>(state.turn) / 12.0;
                } else if (p[1] == 3) {
                    count = 0.4 + static_cast<double>(state.turn) / 15.0;
                }
                count = std::min(count, static_cast<double>(p[4]));
                eff.apply_effect_key(p[2], static_cast<double>(p[3]) * count);
            }
            break;
        }
        case 17: {  // Total facility level scale across all 5 facilities (Lv1..5 => sum 5..25)
            if (card.unique_param_count >= 4 && p[2] > 0) {
                const double ratio = std::min(1.0, static_cast<double>(total_facility_lv) / static_cast<double>(p[2]));
                eff.training_bonus += ratio * static_cast<double>(p[3]);
            }
            break;
        }
        case 18:
        case 19:
            break;
        case 20: {  // Bond >= threshold deck-type stat bonus
            const int threshold = (card.unique_param_count >= 3 && p[2] > 0) ? p[2] : 80;
            if (bond >= threshold) {
                int counts[6] = {0, 0, 0, 0, 0, 0};  // 0..4 stats, 5 friend+group
                for (int i = 0; i < 6; ++i) {
                    const int ct = state.persons[i].card.card_type;
                    if (ct >= 0 && ct < 5) counts[ct]++;
                    else if (ct == CARD_FRIEND || ct == CARD_GROUP) counts[5]++;
                }
                const int per_card = (card.unique_param_count >= 4 && p[3] > 0) ? p[3] : 1;
                const int max_per_type = (card.unique_param_count >= 5 && p[4] > 0) ? p[4] : 2;
                for (int i = 0; i < 5; ++i) {
                    const int c = std::min(counts[i], max_per_type);
                    if (c > 0) eff.apply_effect_key(i + 3, static_cast<double>(c * per_card));
                }
                const int fg = std::min(counts[5], max_per_type);
                if (fg > 0) eff.apply_effect_key(30, static_cast<double>(fg * per_card));
            }
            break;
        }
        case 21: {  // Distinct deck card types >= threshold
            if (card.unique_param_count >= 4) {
                bool seen[7] = {false, false, false, false, false, false, false};
                int distinct = 0;
                for (int i = 0; i < 6; ++i) {
                    const int ct = state.persons[i].card.card_type;
                    if (ct >= 0 && ct < 7 && !seen[ct]) {
                        seen[ct] = true;
                        distinct++;
                    }
                }
                if (distinct >= p[1]) {
                    eff.apply_effect_key(p[2], static_cast<double>(p[3]));
                }
            }
            break;
        }
        case 22:
            break;
        default:
            break;
    }

    return eff;
}

}  // namespace uma
