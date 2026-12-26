#pragma once

#include "uma/core/types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace uma {

struct CardLbValues {
    double friendship_bonus = 0.0;
    double mood_bonus = 0.0;
    double training_bonus = 0.0;
    std::array<double, 6> stat_bonus = {0, 0, 0, 0, 0, 0};
    std::array<int, 6> initial_stat = {0, 0, 0, 0, 0, 0};
    int initial_bond = 0;
    double race_bonus = 0.0;
    double fan_bonus = 0.0;
    int hint_level = 0;
    double hint_rate = 0.0;
    std::array<int, 6> hint_bonus = {0, 0, 0, 0, 0, 0};
    double specialty_priority = 0.0;
    double fail_rate_down = 0.0;
    double energy_cost_down = 0.0;
    int wit_energy_bonus = 0;
    double event_recovery_up = 0.0;
    double event_effect_up = 0.0;
};

struct SupportCardData {
    int card_id = 0;
    int chara_id = 0;
    std::string cn_name;
    int card_type = 0;  // 0..4 stat, 5 friend, 6 group
    int unique_effect_type = 0;
    std::array<int, 6> unique_effect_params = {0, 0, 0, 0, 0, 0};
    uint8_t unique_param_count = 0;
    std::array<int, 6> unique_effect_extra_params = {0, 0, 0, 0, 0, 0};
    uint8_t unique_extra_param_count = 0;
    int unique_unlock_level = 30;
    std::array<CardLbValues, 5> lb_values{};
};

struct UmaData {
    int uma_id = 0;
    int chara_id = 0;
    std::string cn_name;
    int default_rarity = 3;
    int unique_skill_id = 0;
    std::array<int, 5> growth_rates = {0, 0, 0, 0, 0};
    std::array<std::array<int, 5>, 6> initial_stats_by_star{};  // index 1..5
    StaticVec<int8_t, 24> mandatory_race_turns{};
    bool is_dirt_primary = false;
    std::array<int8_t, 4> distance_apt_scores = {7, 7, 7, 7};  // short, mile, medium, long
};

struct RaceData {
    int program_id = 0;
    int grade = 0;
    std::string grade_name;
    int ground = 0;  // 0=turf, 1=dirt
    int distance_m = 0;
    int need_fan_count = 0;
    int fans_1st = 0;
    StaticVec<int8_t, 4> valid_turns{};
};

struct OptionalRaceReward {
    int all_stats = 1;
    int skill_pt = 30;
    int energy = -15;
};

struct UraFinaleRace {
    int turn = 73;
    int all_stats = 10;
    int skill_pt = 40;
};

struct TazunaSsrParams {
    int card_id = 30021;
    int chara_id = 9001;
    double unlock_prob_low_bond = 0.1;
    double unlock_prob_high_bond = 0.18;
    int high_bond_threshold = 60;
    double click_event_prob = 0.4;
    bool uses_card_event_multipliers = true;
    std::array<int, 2> cure_stages = {2, 4};  // 1-indexed outing stages
};

struct UraScenarioData {
    int total_turns = 78;
    std::array<int, 5> stat_caps_raw = {1400, 1400, 1400, 1400, 1400};
    std::array<int, 5> stat_caps_internal = {1600, 1600, 1600, 1600, 1600};
    std::array<int, 5> facility_upgrade_thresholds = {0, 4, 8, 12, 16};
    bool summer_camp_forces_lv5 = true;
    std::array<std::array<std::array<int, 7>, 5>, 5> training_basic_values{};  // [train][lv][spd..guts,wit,pt,energy]
    std::array<std::array<int, 5>, 5> fail_rate_basic{};                        // [train][lv] (x10)
    int career_race_all_stats = 3;
    int career_race_skill_pt = 45;
    int career_race_director_bond = 4;
    std::array<OptionalRaceReward, 5> optional_rewards{};  // 0=G1, 1=G2, 2=G3, 3=OP, 4=Pre-OP
    std::array<UraFinaleRace, 3> ura_finale_races{};
    int ura_completion_all_stats = 15;
    int ura_completion_skill_pt = 40;
    TazunaSsrParams tazuna{};
};

struct UafCompetitionConfig {
    int index = 0;
    int turn = 23;
    int required_level = 10;
    int base_stat_under12 = 3;
    int base_stat_12plus = 5;
    int pt_under12 = 30;
    int pt_12plus = 40;
};

struct UafRyokaSsrParams {
    int card_id = 30188;
    int chara_id = 9044;
    double unlock_prob_low_bond = 0.08;
    double unlock_prob_high_bond = 0.15;
    int high_bond_threshold = 60;
    double click_event_prob = 0.40;
    std::array<double, 5> vital_bonus_by_lb = {1.4, 1.45, 1.5, 1.55, 1.6};
    std::array<double, 5> status_bonus_by_lb = {1.2, 1.21, 1.23, 1.25, 1.25};
    int outing_all_sport_level_gain = 1;
};

struct UafScenarioData {
    int total_turns = 78;
    std::array<int, 5> stat_caps_raw = {1700, 1500, 1500, 1500, 1300};
    std::array<int, 5> stat_caps_internal = {2200, 1800, 1800, 1800, 1400};
    int fail_rate_basic = 504;
    std::array<std::array<std::array<std::array<int, 7>, 5>, 5>, 3> training_basic_values{};  // [color][train][lv][spd..wit,pt,energy]
    StaticVec<int, 16> link_chara_ids{};
    int max_sport_level = 100;
    std::array<int, 5> sport_level_thresholds = {0, 20, 30, 40, 50};
    std::array<int, 6> card_num_level_bonus = {0, 1, 2, 2, 3, 3};
    int base_level_gain = 3;
    int shining_level_gain_mult = 2;
    int non_train_prev_turn_level_bonus = 3;
    int heat_buff_level_step = 50;
    int heat_buff_charges_per_trigger = 2;
    std::array<int, 26> win_num_training_bonus{};
    std::array<int, 6> red_buff_bonus = {-1000, 0, 30, 45, 54, 60};
    int blue_buff_pt_bonus = 20;
    std::array<int, 6> link_num_bonus = {-1000, 0, 10, 20, 25, 30};
    std::array<int, 6> link_num_bonus_summer = {-1000, 0, 20, 30, 35, 40};
    int consultations_per_period = 3;
    StaticVec<int, 8> consultation_reset_turns{};
    std::array<UafCompetitionConfig, 5> competitions{};
    int competition_link_uma_stat_bonus = 3;
    int competition_perfect_mood = 1;
    int competition_perfect_energy = 15;
    int finale_all_15_stats = 55;
    int finale_all_15_pt = 180;
    int finale_all_12_stats = 30;
    int finale_all_12_pt = 130;
    int finale_default_stats = 20;
    int finale_default_pt = 70;
    int finale_total_lv_1200_pt = 60;
    int finale_total_lv_under_1200_pt = 20;
    UafRyokaSsrParams ryoka{};

    bool is_link_chara(int id) const noexcept {
        const int cid = (id > 100000) ? (id / 100) : id;
        for (std::size_t i = 0; i < link_chara_ids.size(); ++i) {
            if (link_chara_ids[i] == cid) return true;
        }
        return false;
    }
};

struct LarcMeiParams {
    int ssr_card_id = 30160;
    int r_card_id = 10094;
    int chara_id = 9043;
    double unlock_prob_low_bond = 0.07;
    double unlock_prob_high_bond = 0.14;
    int high_bond_threshold = 60;
    double click_event_prob = 0.40;
    std::array<double, 5> vital_bonus_ssr_by_lb = {1.4, 1.5, 1.6, 1.7, 1.8};
    std::array<double, 5> status_bonus_ssr_by_lb = {1.15, 1.16, 1.18, 1.2, 1.2};
    std::array<double, 5> vital_bonus_r_by_lb = {1.3, 1.32, 1.35, 1.37, 1.4};
    std::array<double, 5> status_bonus_r_by_lb = {1.05, 1.06, 1.08, 1.1, 1.1};
};

struct LarcScenarioData {
    int total_turns = 67;
    std::array<int, 5> stat_caps_raw = {1600, 1600, 1500, 1500, 1300};
    std::array<int, 5> stat_caps_internal = {2000, 2000, 1800, 1800, 1400};
    std::array<bool, 67> is_fixed_race_turn{};
    std::array<std::array<std::array<int, 7>, 6>, 5> training_basic_values{};  // [train][lv 0..5][spd..wit,pt,energy]
    std::array<int, 5> upgrade_id_50p_each_train = {3, 1, 2, 0, 4};
    std::array<int, 10> potential_lv2_costs = {50, 50, 100, 100, 100, 100, 200, 200, 200, 150};
    std::array<int, 8> potential_lv3_costs = {200, 200, 200, 200, 200, 200, 300, 300};
    std::array<int, 41> train_bonus_every_5pct = {
        0, 5, 8, 10, 13, 15, 16, 17, 18, 19,
        20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
        30, 30, 31, 31, 32, 32, 33, 33, 34, 34,
        35, 35, 36, 36, 37, 37, 38, 38, 39, 39,
        40
    };
    int support_pt_per_percent = 1700;
    std::array<int, 67> support_pt_gain_by_turn{};
    StaticVec<int, 16> link_chara_ids{};
    StaticVec<int, 16> link_chara_effects{};
    std::array<int, 13> special_buff_pool_counts = {0, 0, 0, 1, 1, 2, 2, 4, 1, 1, 0, 0, 3};
    LarcMeiParams mei{};
    double pt_score_rate_default = 1.9;
    double pt_score_rate_fast_learner = 2.1;

    bool is_link_chara(int id) const noexcept {
        const int cid = (id > 100000) ? (id / 100) : id;
        for (std::size_t i = 0; i < link_chara_ids.size(); ++i) {
            if (link_chara_ids[i] == cid) return true;
        }
        return false;
    }

    int link_special_effect(int id) const noexcept {
        const int cid = (id > 100000) ? (id / 100) : id;
        for (std::size_t i = 0; i < link_chara_ids.size() && i < link_chara_effects.size(); ++i) {
            if (link_chara_ids[i] == cid) return link_chara_effects[i];
        }
        return 0;
    }
};

struct CoreConstants {
    int total_turns = 78;
    int career_turns = 72;
    int debut_turn = 11;
    std::array<int, 2> inheritance_turns = {29, 53};
    std::array<uint64_t, 2> summer_camp_mask = {0, 0};
    std::array<int, 3> ura_finale_race_turns = {73, 75, 77};
    int new_year_lottery_turn = 48;
    std::array<int, 3> unique_skill_upgrade_turns = {49, 53, 70};

    int initial_energy = 100;
    int initial_max_energy = 100;
    int hard_max_energy = 120;
    int initial_mood = 3;
    int initial_skill_pt = 120;
    int stat_softcap_threshold = 1200;
    std::array<double, 5> mood_training_multipliers = {0.8, 0.9, 1.0, 1.1, 1.2};
    double training_partner_bonus_per_card = 0.05;
    int training_single_gain_cap = 100;
    double pt_score_rate_default = 2.0;
    double pt_score_rate_fast_learner = 2.2;
    int unique_skill_level_score_3star_plus = 170;
    int unique_skill_level_score_1_2star = 120;

    // Failure curve
    double fail_A = 0.025;
    double fail_B = 1.25;
    int max_base_fail_rate = 99;
    int practice_perfect_bias = -2;
    int practice_poor_bias = 2;

    // Bond gains
    int bond_support_training = 7;
    int bond_support_hint = 5;
    int bond_friend_training = 4;
    int bond_director_training = 7;
    int bond_reporter_training = 9;
    int bond_charming_bonus = 2;
    int shining_bond_threshold = 80;
    int max_bond = 100;

    // Card distribution weights
    std::array<uint16_t, 6> weight_stat_card = {100, 100, 100, 100, 100, 50};
    std::array<uint16_t, 6> weight_friend_group = {100, 100, 100, 100, 100, 100};
    std::array<uint16_t, 6> weight_npc = {100, 100, 100, 100, 100, 200};
    int reporter_unlock_turn = 13;
    int max_heads_per_facility = 5;

    // NPC training bonuses
    std::array<int, 4> director_thresholds = {0, 40, 60, 80};
    std::array<int, 4> director_skill_pt_gain = {2, 3, 4, 5};
    std::array<int, 4> reporter_thresholds = {0, 40, 60, 80};
    std::array<int, 4> reporter_stat_gain = {2, 3, 4, 5};
    std::array<int, 4> reporter_finale_all_stats = {0, 0, 3, 5};
    std::array<int, 4> reporter_finale_skill_pt = {5, 10, 10, 20};

    // Unique skill upgrade fan thresholds
    int valentine_fans_turf = 60000;
    int valentine_fans_dirt = 40000;
    int fan_fest_fans_turf = 70000;
    int fan_fest_fans_dirt = 60000;
    int fan_fest_director_bond = 60;
    int christmas_fans_turf = 120000;
    int christmas_fans_dirt = 80000;

    double hint_base_prob = 0.06;

    // Rest & Outing & Infirmary
    double rest_well_prob = 0.25;
    int rest_well_energy = 70;
    double rest_normal_prob = 0.57;
    int rest_normal_energy = 50;
    int rest_sleep_energy = 30;
    double rest_night_owl_prob = 0.25;
    int summer_rest_energy = 40;
    int summer_rest_mood = 1;
    int infirmary_energy = 20;

    // Fail penalties
    int minor_fail_primary = -5;
    int minor_fail_mood = -1;
    double minor_fail_poor_prob = 0.10;
    int major_fail_primary = -10;
    int major_fail_all = -4;
    int major_fail_mood = -3;
    int major_fail_energy = 10;
    double major_fail_poor_prob = 0.50;

    // Inheritance
    int inheritance_init_stat_per_blue = 7;
    int inheritance_turn_stat_per_blue = 6;
    double inheritance_init_cap_per_blue_internal = 10.68;
    int inheritance_turn_cap_per_blue_internal = 2;
    int inheritance_turn_random_cap_max_internal = 7;

    // Generic random events
    double generic_support_event_prob = 0.25;
    int generic_support_strength_default = 20;
    int generic_support_bond_gain = 5;
    double generic_uma_all_stat_3_prob = 0.10;
    double generic_energy_plus_5_prob = 0.10;
    double generic_energy_plus_10_prob = 0.02;
    double generic_mood_up_prob = 0.02;
    double generic_mood_down_prob = 0.04;

    // Status turn trigger probabilities
    double night_owl_trigger_prob = 0.20;
    int night_owl_energy = -10;
    double night_owl_mood_drop_prob = 0.50;
    double slacker_skip_prob = 0.25;
    double skin_outbreak_trigger_prob = 0.15;

    std::vector<int> stat_rating_table;
};

class GameDatabase {
public:
    CoreConstants constants;
    UraScenarioData ura;
    UafScenarioData uaf;
    LarcScenarioData larc;
    std::unordered_map<int, SupportCardData> support_cards;
    std::unordered_map<int, UmaData> umas;
    std::vector<RaceData> races;
    std::array<std::vector<int>, 78> races_by_turn;
    std::unordered_map<std::string, EventContext> events;

    bool load_from_dir(const std::string& data_dir, bool load_events = true, std::string* error_msg = nullptr);

    const SupportCardData* find_card(int card_id) const;
    const UmaData* find_uma(int uma_id) const;
    const EventContext* find_event(const std::string& event_id) const;
    const std::vector<int>& races_at_turn(int turn) const;
    int best_race_index_at_turn(int turn, int current_fans, bool prefer_dirt, uint8_t distance_mask = 0x0Fu) const;

    static int optional_grade_bucket(const std::string& grade_name);
};

}  // namespace uma
