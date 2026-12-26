#include "uma/core/database.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace uma {

namespace {

bool read_json_file(const fs::path& p, json& out, std::string* err) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        if (err) *err = "Failed to open JSON file: " + p.string();
        return false;
    }
    try {
        ifs >> out;
    } catch (const std::exception& e) {
        if (err) *err = "JSON parse error in " + p.string() + ": " + e.what();
        return false;
    }
    return true;
}

int aptitude_rank_score(std::string_view rank) {
    if (rank == "S") return 8;
    if (rank == "A") return 7;
    if (rank == "B") return 6;
    if (rank == "C") return 5;
    if (rank == "D") return 4;
    if (rank == "E") return 3;
    if (rank == "F") return 2;
    return 1;
}

}  // namespace

int GameDatabase::optional_grade_bucket(const std::string& grade_name) {
    if (grade_name == "G1") return 0;
    if (grade_name == "G2") return 1;
    if (grade_name == "G3") return 2;
    if (grade_name == "OP") return 3;
    return 4;  // Pre-OP / Maiden fallback
}

bool GameDatabase::load_from_dir(const std::string& data_dir, bool load_events, std::string* error_msg) {
    const fs::path root(data_dir);
    if (!fs::exists(root)) {
        if (error_msg) *error_msg = "Data directory does not exist: " + data_dir;
        return false;
    }

    // 1. Load core_constants.json
    {
        json j;
        if (!read_json_file(root / "core_constants.json", j, error_msg)) return false;

        constants.total_turns = j.value("total_turns", 78);
        constants.career_turns = j.value("career_turns", 72);
        constants.debut_turn = j.value("debut_turn", 11);

        if (j.contains("inheritance_turns") && j["inheritance_turns"].size() >= 2) {
            constants.inheritance_turns[0] = j["inheritance_turns"][0].get<int>();
            constants.inheritance_turns[1] = j["inheritance_turns"][1].get<int>();
        }
        constants.summer_camp_mask = {0, 0};
        if (j.contains("summer_camp_turns")) {
            for (const auto& tval : j["summer_camp_turns"]) {
                const int t = tval.get<int>();
                if (t >= 0 && t < 64) constants.summer_camp_mask[0] |= (1ULL << t);
                else if (t >= 64 && t < 128) constants.summer_camp_mask[1] |= (1ULL << (t - 64));
            }
        }
        if (j.contains("ura_finale_race_turns") && j["ura_finale_race_turns"].size() >= 3) {
            for (int i = 0; i < 3; ++i) {
                constants.ura_finale_race_turns[i] = j["ura_finale_race_turns"][i].get<int>();
            }
        }
        constants.new_year_lottery_turn = j.value("new_year_lottery_turn", 48);
        if (j.contains("unique_skill_upgrade_turns") && j["unique_skill_upgrade_turns"].size() >= 3) {
            for (int i = 0; i < 3; ++i) {
                constants.unique_skill_upgrade_turns[i] = j["unique_skill_upgrade_turns"][i].get<int>();
            }
        }

        constants.initial_energy = j.value("initial_energy", 100);
        constants.initial_max_energy = j.value("initial_max_energy", 100);
        constants.hard_max_energy = j.value("hard_max_energy", 120);
        constants.initial_mood = j.value("initial_mood", 3);
        constants.initial_skill_pt = j.value("initial_skill_pt", 120);
        constants.stat_softcap_threshold = j.value("stat_softcap_threshold", 1200);
        if (j.contains("mood_training_multipliers") && j["mood_training_multipliers"].size() == 5) {
            for (int i = 0; i < 5; ++i) {
                constants.mood_training_multipliers[i] = j["mood_training_multipliers"][i].get<double>();
            }
        }
        constants.training_partner_bonus_per_card = j.value("training_partner_bonus_per_card", 0.05);
        constants.training_single_gain_cap = j.value("training_single_gain_cap", 100);
        constants.pt_score_rate_default = j.value("pt_score_rate_default", 2.0);
        constants.pt_score_rate_fast_learner = j.value("pt_score_rate_fast_learner", 2.2);
        constants.unique_skill_level_score_3star_plus = j.value("unique_skill_level_score_3star_plus", 170);
        constants.unique_skill_level_score_1_2star = j.value("unique_skill_level_score_1_2star", 120);

        if (j.contains("failure_curve")) {
            const auto& fc = j["failure_curve"];
            constants.fail_A = fc.value("A", 0.025);
            constants.fail_B = fc.value("B", 1.25);
            constants.max_base_fail_rate = fc.value("max_base_fail_rate", 99);
            constants.practice_perfect_bias = fc.value("practice_perfect_bias", -2);
            constants.practice_poor_bias = fc.value("practice_poor_bias", 2);
        }

        if (j.contains("bond_gains")) {
            const auto& bg = j["bond_gains"];
            constants.bond_support_training = bg.value("support_card_training", 7);
            constants.bond_support_hint = bg.value("support_card_hint", 5);
            constants.bond_friend_training = bg.value("friend_card_training", 4);
            constants.bond_director_training = bg.value("director_training", 7);
            constants.bond_reporter_training = bg.value("reporter_training", 9);
            constants.bond_charming_bonus = bg.value("charming_bonus", 2);
            constants.shining_bond_threshold = bg.value("shining_threshold", 80);
            constants.max_bond = bg.value("max_bond", 100);
        }

        if (j.contains("card_distribution_weights")) {
            const auto& dw = j["card_distribution_weights"];
            if (dw.contains("stat_card_base") && dw["stat_card_base"].size() == 6) {
                for (int i = 0; i < 6; ++i) constants.weight_stat_card[i] = dw["stat_card_base"][i].get<uint16_t>();
            }
            if (dw.contains("friend_or_group_card") && dw["friend_or_group_card"].size() == 6) {
                for (int i = 0; i < 6; ++i) constants.weight_friend_group[i] = dw["friend_or_group_card"][i].get<uint16_t>();
            }
            if (dw.contains("npc_director_or_reporter") && dw["npc_director_or_reporter"].size() == 6) {
                for (int i = 0; i < 6; ++i) constants.weight_npc[i] = dw["npc_director_or_reporter"][i].get<uint16_t>();
            }
            constants.reporter_unlock_turn = dw.value("reporter_unlock_turn", 13);
            constants.max_heads_per_facility = dw.value("max_heads_per_facility", 5);
        }

        if (j.contains("npc_training_bonuses")) {
            const auto& nb = j["npc_training_bonuses"];
            if (nb.contains("director")) {
                const auto& d = nb["director"];
                for (int i = 0; i < 4; ++i) {
                    constants.director_thresholds[i] = d["bond_thresholds"][i].get<int>();
                    constants.director_skill_pt_gain[i] = d["skill_pt_gain"][i].get<int>();
                }
            }
            if (nb.contains("reporter")) {
                const auto& r = nb["reporter"];
                for (int i = 0; i < 4; ++i) {
                    constants.reporter_thresholds[i] = r["bond_thresholds"][i].get<int>();
                    constants.reporter_stat_gain[i] = r["primary_stat_gain"][i].get<int>();
                    constants.reporter_finale_all_stats[i] = r["finale_all_stats"][i].get<int>();
                    constants.reporter_finale_skill_pt[i] = r["finale_skill_pt"][i].get<int>();
                }
            }
        }

        if (j.contains("unique_skill_upgrade_rules")) {
            const auto& ur = j["unique_skill_upgrade_rules"];
            constants.valentine_fans_turf = ur.value("valentine_fans_turf", 60000);
            constants.valentine_fans_dirt = ur.value("valentine_fans_dirt", 40000);
            constants.fan_fest_fans_turf = ur.value("fan_fest_fans_turf", 70000);
            constants.fan_fest_fans_dirt = ur.value("fan_fest_fans_dirt", 60000);
            constants.fan_fest_director_bond = ur.value("fan_fest_director_bond", 60);
            constants.christmas_fans_turf = ur.value("christmas_fans_turf", 120000);
            constants.christmas_fans_dirt = ur.value("christmas_fans_dirt", 80000);
        }

        constants.hint_base_prob = j.value("hint_base_prob", 0.06);

        if (j.contains("rest_outcomes") && j["rest_outcomes"].size() >= 3) {
            constants.rest_well_prob = j["rest_outcomes"][0].value("prob", 0.25);
            constants.rest_well_energy = j["rest_outcomes"][0].value("energy", 70);
            constants.rest_normal_prob = j["rest_outcomes"][1].value("prob", 0.57);
            constants.rest_normal_energy = j["rest_outcomes"][1].value("energy", 50);
            constants.rest_sleep_energy = j["rest_outcomes"][2].value("energy", 30);
            constants.rest_night_owl_prob = j["rest_outcomes"][2].value("night_owl_prob", 0.25);
        }
        if (j.contains("summer_rest")) {
            constants.summer_rest_energy = j["summer_rest"].value("energy", 40);
            constants.summer_rest_mood = j["summer_rest"].value("mood", 1);
        }
        if (j.contains("infirmary")) {
            constants.infirmary_energy = j["infirmary"].value("energy", 20);
        }
        if (j.contains("training_fail_penalties")) {
            const auto& fp = j["training_fail_penalties"];
            if (fp.contains("minor")) {
                constants.minor_fail_primary = fp["minor"].value("primary_stat", -5);
                constants.minor_fail_mood = fp["minor"].value("mood", -1);
                constants.minor_fail_poor_prob = fp["minor"].value("practice_poor_prob", 0.1);
            }
            if (fp.contains("major")) {
                constants.major_fail_primary = fp["major"].value("primary_stat", -10);
                constants.major_fail_all = fp["major"].value("all_stats", -4);
                constants.major_fail_mood = fp["major"].value("mood", -3);
                constants.major_fail_energy = fp["major"].value("energy", 10);
                constants.major_fail_poor_prob = fp["major"].value("practice_poor_prob", 0.5);
            }
        }
        if (j.contains("inheritance")) {
            const auto& inh = j["inheritance"];
            constants.inheritance_init_stat_per_blue = inh.value("initial_stat_per_blue_star", 7);
            constants.inheritance_turn_stat_per_blue = inh.value("turn_stat_per_blue_star", 6);
            constants.inheritance_init_cap_per_blue_internal = inh.value("initial_cap_per_blue_star_internal", 10.68);
            constants.inheritance_turn_cap_per_blue_internal = inh.value("turn_cap_per_blue_star_internal", 2);
            constants.inheritance_turn_random_cap_max_internal = inh.value("turn_random_cap_max_internal", 7);
        }
        if (j.contains("generic_random_event_stats")) {
            const auto& ge = j["generic_random_event_stats"];
            constants.generic_support_event_prob = ge.value("support_event_prob", 0.25);
            constants.generic_support_strength_default = ge.value("support_event_strength_default", 20);
            constants.generic_support_bond_gain = ge.value("support_event_bond_gain", 5);
            constants.generic_uma_all_stat_3_prob = ge.value("uma_all_stat_3_prob", 0.1);
            constants.generic_energy_plus_5_prob = ge.value("energy_plus_5_prob", 0.1);
            constants.generic_energy_plus_10_prob = ge.value("energy_plus_10_prob", 0.02);
            constants.generic_mood_up_prob = ge.value("mood_up_prob", 0.02);
            constants.generic_mood_down_prob = ge.value("mood_down_prob", 0.04);
        }
        if (j.contains("status_effects")) {
            const auto& se = j["status_effects"];
            if (se.contains("night_owl")) {
                constants.night_owl_trigger_prob = se["night_owl"].value("turn_trigger_prob", 0.2);
                constants.night_owl_energy = se["night_owl"].value("energy", -10);
                constants.night_owl_mood_drop_prob = se["night_owl"].value("mood_drop_prob", 0.5);
            }
            if (se.contains("slacker")) {
                constants.slacker_skip_prob = se["slacker"].value("training_skip_prob", 0.25);
            }
            if (se.contains("skin_outbreak")) {
                constants.skin_outbreak_trigger_prob = se["skin_outbreak"].value("turn_trigger_prob", 0.15);
            }
        }
        if (j.contains("stat_rating_table")) {
            constants.stat_rating_table = j["stat_rating_table"].get<std::vector<int>>();
        }
    }

    // 2. Load scenarios/ura.json
    {
        json j;
        if (!read_json_file(root / "scenarios" / "ura.json", j, error_msg)) return false;

        ura.total_turns = j.value("total_turns", 78);
        if (j.contains("stat_caps_raw") && j["stat_caps_raw"].size() == 5) {
            for (int i = 0; i < 5; ++i) ura.stat_caps_raw[i] = j["stat_caps_raw"][i].get<int>();
        }
        if (j.contains("stat_caps_internal_doubled") && j["stat_caps_internal_doubled"].size() == 5) {
            for (int i = 0; i < 5; ++i) ura.stat_caps_internal[i] = j["stat_caps_internal_doubled"][i].get<int>();
        }
        if (j.contains("facility_upgrade_thresholds") && j["facility_upgrade_thresholds"].size() == 5) {
            for (int i = 0; i < 5; ++i) ura.facility_upgrade_thresholds[i] = j["facility_upgrade_thresholds"][i].get<int>();
        }
        ura.summer_camp_forces_lv5 = j.value("summer_camp_forces_lv5", true);

        if (j.contains("training_basic_values") && j["training_basic_values"].size() == 5) {
            for (int t = 0; t < 5; ++t) {
                for (int lv = 0; lv < 5; ++lv) {
                    for (int k = 0; k < 7; ++k) {
                        ura.training_basic_values[t][lv][k] = j["training_basic_values"][t][lv][k].get<int>();
                    }
                }
            }
        }
        if (j.contains("fail_rate_basic") && j["fail_rate_basic"].size() == 5) {
            for (int t = 0; t < 5; ++t) {
                for (int lv = 0; lv < 5; ++lv) {
                    ura.fail_rate_basic[t][lv] = j["fail_rate_basic"][t][lv].get<int>();
                }
            }
        }
        if (j.contains("career_race_base_reward")) {
            const auto& cr = j["career_race_base_reward"];
            ura.career_race_all_stats = cr.value("all_stats", 3);
            ura.career_race_skill_pt = cr.value("skill_pt", 45);
            ura.career_race_director_bond = cr.value("director_bond", 4);
        }
        if (j.contains("optional_race_base_rewards")) {
            const auto& opt = j["optional_race_base_rewards"];
            const char* names[5] = {"G1", "G2", "G3", "OP", "Pre-OP"};
            for (int i = 0; i < 5; ++i) {
                if (opt.contains(names[i])) {
                    ura.optional_rewards[i].all_stats = opt[names[i]].value("all_stats", 1);
                    ura.optional_rewards[i].skill_pt = opt[names[i]].value("skill_pt", 30);
                    ura.optional_rewards[i].energy = opt[names[i]].value("energy", -15);
                }
            }
        }
        if (j.contains("ura_finale_races") && j["ura_finale_races"].size() >= 3) {
            for (int i = 0; i < 3; ++i) {
                ura.ura_finale_races[i].turn = j["ura_finale_races"][i].value("turn", 73 + i * 2);
                ura.ura_finale_races[i].all_stats = j["ura_finale_races"][i].value("all_stats", 10);
                ura.ura_finale_races[i].skill_pt = j["ura_finale_races"][i].value("skill_pt", 40 + i * 20);
            }
        }
        if (j.contains("ura_finale_completion_bonus")) {
            ura.ura_completion_all_stats = j["ura_finale_completion_bonus"].value("all_stats", 15);
            ura.ura_completion_skill_pt = j["ura_finale_completion_bonus"].value("skill_pt", 40);
        }
        if (j.contains("friend_tazuna_ssr")) {
            const auto& tz = j["friend_tazuna_ssr"];
            ura.tazuna.card_id = tz.value("card_id", 30021);
            ura.tazuna.chara_id = tz.value("chara_id", 9001);
            ura.tazuna.unlock_prob_low_bond = tz.value("unlock_prob_low_bond", 0.1);
            ura.tazuna.unlock_prob_high_bond = tz.value("unlock_prob_high_bond", 0.18);
            ura.tazuna.high_bond_threshold = tz.value("high_bond_threshold", 60);
            ura.tazuna.click_event_prob = tz.value("click_event_prob", 0.4);
            ura.tazuna.uses_card_event_multipliers = tz.value("uses_card_event_multipliers", true);
            if (tz.contains("cures_negative_status_on_stages") && tz["cures_negative_status_on_stages"].size() >= 2) {
                ura.tazuna.cure_stages[0] = tz["cures_negative_status_on_stages"][0].get<int>();
                ura.tazuna.cure_stages[1] = tz["cures_negative_status_on_stages"][1].get<int>();
            }
        }
    }

    // 2b. Load scenarios/uaf.json
    {
        json j;
        if (!read_json_file(root / "scenarios" / "uaf.json", j, error_msg)) return false;

        uaf.total_turns = j.value("total_turns", 78);
        if (j.contains("stat_caps_raw") && j["stat_caps_raw"].size() == 5) {
            for (int i = 0; i < 5; ++i) uaf.stat_caps_raw[i] = j["stat_caps_raw"][i].get<int>();
        }
        if (j.contains("stat_caps_internal_doubled") && j["stat_caps_internal_doubled"].size() == 5) {
            for (int i = 0; i < 5; ++i) uaf.stat_caps_internal[i] = j["stat_caps_internal_doubled"][i].get<int>();
        }
        uaf.fail_rate_basic = j.value("fail_rate_basic", 504);

        if (j.contains("training_basic_values") && j["training_basic_values"].size() == 3) {
            for (int c = 0; c < 3; ++c) {
                for (int t = 0; t < 5; ++t) {
                    for (int lv = 0; lv < 5; ++lv) {
                        for (int k = 0; k < 7; ++k) {
                            uaf.training_basic_values[c][t][lv][k] = j["training_basic_values"][c][t][lv][k].get<int>();
                        }
                    }
                }
            }
        }
        uaf.link_chara_ids.clear();
        if (j.contains("link_chara_ids") && j["link_chara_ids"].is_array()) {
            for (const auto& cid : j["link_chara_ids"]) {
                uaf.link_chara_ids.push_back(cid.get<int>());
            }
        }
        uaf.max_sport_level = j.value("max_sport_level", 100);
        if (j.contains("sport_level_to_facility_lv_thresholds") && j["sport_level_to_facility_lv_thresholds"].size() == 5) {
            for (int i = 0; i < 5; ++i) uaf.sport_level_thresholds[i] = j["sport_level_to_facility_lv_thresholds"][i].get<int>();
        }
        if (j.contains("card_num_level_bonus") && j["card_num_level_bonus"].size() == 6) {
            for (int i = 0; i < 6; ++i) uaf.card_num_level_bonus[i] = j["card_num_level_bonus"][i].get<int>();
        }
        uaf.base_level_gain = j.value("base_level_gain", 3);
        uaf.shining_level_gain_mult = j.value("shining_level_gain_mult", 2);
        uaf.non_train_prev_turn_level_bonus = j.value("non_train_prev_turn_level_bonus", 3);
        uaf.heat_buff_level_step = j.value("heat_buff_level_step", 50);
        uaf.heat_buff_charges_per_trigger = j.value("heat_buff_charges_per_trigger", 2);

        if (j.contains("win_num_training_bonus") && j["win_num_training_bonus"].size() >= 26) {
            for (int i = 0; i < 26; ++i) uaf.win_num_training_bonus[i] = j["win_num_training_bonus"][i].get<int>();
        }
        if (j.contains("red_buff_bonus") && j["red_buff_bonus"].size() == 6) {
            for (int i = 0; i < 6; ++i) uaf.red_buff_bonus[i] = j["red_buff_bonus"][i].get<int>();
        }
        uaf.blue_buff_pt_bonus = j.value("blue_buff_pt_bonus", 20);
        if (j.contains("link_num_bonus") && j["link_num_bonus"].size() == 6) {
            for (int i = 0; i < 6; ++i) uaf.link_num_bonus[i] = j["link_num_bonus"][i].get<int>();
        }
        if (j.contains("link_num_bonus_summer") && j["link_num_bonus_summer"].size() == 6) {
            for (int i = 0; i < 6; ++i) uaf.link_num_bonus_summer[i] = j["link_num_bonus_summer"][i].get<int>();
        }

        uaf.consultations_per_period = j.value("consultations_per_period", 3);
        uaf.consultation_reset_turns.clear();
        if (j.contains("consultation_reset_turns") && j["consultation_reset_turns"].is_array()) {
            for (const auto& tval : j["consultation_reset_turns"]) {
                uaf.consultation_reset_turns.push_back(tval.get<int>());
            }
        }
        if (j.contains("competitions") && j["competitions"].size() >= 5) {
            for (int i = 0; i < 5; ++i) {
                const auto& cj = j["competitions"][i];
                uaf.competitions[i].index = cj.value("index", i);
                uaf.competitions[i].turn = cj.value("turn", 23 + i * 12);
                uaf.competitions[i].required_level = cj.value("required_level", (i + 1) * 10);
                uaf.competitions[i].base_stat_under12 = cj.value("base_stat_under12", 3);
                uaf.competitions[i].base_stat_12plus = cj.value("base_stat_12plus", 5);
                uaf.competitions[i].pt_under12 = cj.value("pt_under12", 30 + i * 10);
                uaf.competitions[i].pt_12plus = cj.value("pt_12plus", 40 + i * 10);
            }
        }
        uaf.competition_link_uma_stat_bonus = j.value("competition_link_uma_stat_bonus", 3);
        if (j.contains("competition_perfect_15_bonus")) {
            uaf.competition_perfect_mood = j["competition_perfect_15_bonus"].value("mood", 1);
            uaf.competition_perfect_energy = j["competition_perfect_15_bonus"].value("energy", 15);
        }
        if (j.contains("finale_rewards")) {
            const auto& fr = j["finale_rewards"];
            if (fr.contains("all_15_wins")) {
                uaf.finale_all_15_stats = fr["all_15_wins"].value("all_stats", 55);
                uaf.finale_all_15_pt = fr["all_15_wins"].value("skill_pt", 180);
            }
            if (fr.contains("all_12_plus_wins")) {
                uaf.finale_all_12_stats = fr["all_12_plus_wins"].value("all_stats", 30);
                uaf.finale_all_12_pt = fr["all_12_plus_wins"].value("skill_pt", 130);
            }
            if (fr.contains("default")) {
                uaf.finale_default_stats = fr["default"].value("all_stats", 20);
                uaf.finale_default_pt = fr["default"].value("skill_pt", 70);
            }
            uaf.finale_total_lv_1200_pt = fr.value("total_level_1200_pt_bonus", 60);
            uaf.finale_total_lv_under_1200_pt = fr.value("total_level_under_1200_pt_bonus", 20);
        }
        if (j.contains("friend_ryoka_ssr")) {
            const auto& ry = j["friend_ryoka_ssr"];
            uaf.ryoka.card_id = ry.value("card_id", 30188);
            uaf.ryoka.chara_id = ry.value("chara_id", 9044);
            uaf.ryoka.unlock_prob_low_bond = ry.value("unlock_prob_low_bond", 0.08);
            uaf.ryoka.unlock_prob_high_bond = ry.value("unlock_prob_high_bond", 0.15);
            uaf.ryoka.high_bond_threshold = ry.value("high_bond_threshold", 60);
            uaf.ryoka.click_event_prob = ry.value("click_event_prob", 0.40);
            if (ry.contains("vital_bonus_by_lb") && ry["vital_bonus_by_lb"].size() == 5) {
                for (int i = 0; i < 5; ++i) uaf.ryoka.vital_bonus_by_lb[i] = ry["vital_bonus_by_lb"][i].get<double>();
            }
            if (ry.contains("status_bonus_by_lb") && ry["status_bonus_by_lb"].size() == 5) {
                for (int i = 0; i < 5; ++i) uaf.ryoka.status_bonus_by_lb[i] = ry["status_bonus_by_lb"][i].get<double>();
            }
            uaf.ryoka.outing_all_sport_level_gain = ry.value("outing_all_sport_level_gain", 1);
        }
    }

    // 2c. Load scenarios/larc.json
    {
        json j;
        if (!read_json_file(root / "scenarios" / "larc.json", j, error_msg)) return false;

        larc.total_turns = j.value("total_turns", 67);
        if (j.contains("stat_caps_raw") && j["stat_caps_raw"].size() == 5) {
            for (int i = 0; i < 5; ++i) larc.stat_caps_raw[i] = j["stat_caps_raw"][i].get<int>();
        }
        if (j.contains("stat_caps_internal_doubled") && j["stat_caps_internal_doubled"].size() == 5) {
            for (int i = 0; i < 5; ++i) larc.stat_caps_internal[i] = j["stat_caps_internal_doubled"][i].get<int>();
        }
        larc.is_fixed_race_turn.fill(false);
        if (j.contains("fixed_race_turns") && j["fixed_race_turns"].is_array()) {
            for (const auto& tv : j["fixed_race_turns"]) {
                const int t = tv.get<int>();
                if (t >= 0 && t < 67) larc.is_fixed_race_turn[t] = true;
            }
        }
        if (j.contains("training_basic_values") && j["training_basic_values"].size() == 5) {
            for (int t = 0; t < 5; ++t) {
                for (int lv = 0; lv < 6; ++lv) {
                    for (int k = 0; k < 7; ++k) {
                        larc.training_basic_values[t][lv][k] = j["training_basic_values"][t][lv][k].get<int>();
                    }
                }
            }
        }
        if (j.contains("upgrade_id_50p_each_train") && j["upgrade_id_50p_each_train"].size() == 5) {
            for (int i = 0; i < 5; ++i) larc.upgrade_id_50p_each_train[i] = j["upgrade_id_50p_each_train"][i].get<int>();
        }
        if (j.contains("potential_lv2_costs") && j["potential_lv2_costs"].size() == 10) {
            for (int i = 0; i < 10; ++i) larc.potential_lv2_costs[i] = j["potential_lv2_costs"][i].get<int>();
        }
        if (j.contains("potential_lv3_costs") && j["potential_lv3_costs"].size() == 8) {
            for (int i = 0; i < 8; ++i) larc.potential_lv3_costs[i] = j["potential_lv3_costs"][i].get<int>();
        }
        if (j.contains("train_bonus_every_5pct") && j["train_bonus_every_5pct"].size() == 41) {
            for (int i = 0; i < 41; ++i) larc.train_bonus_every_5pct[i] = j["train_bonus_every_5pct"][i].get<int>();
        }
        larc.support_pt_per_percent = j.value("support_pt_per_percent", 1700);
        if (j.contains("support_pt_gain_by_turn") && j["support_pt_gain_by_turn"].size() == 67) {
            for (int i = 0; i < 67; ++i) larc.support_pt_gain_by_turn[i] = j["support_pt_gain_by_turn"][i].get<int>();
        }
        larc.link_chara_ids.clear();
        if (j.contains("link_chara_ids") && j["link_chara_ids"].is_array()) {
            for (const auto& cid : j["link_chara_ids"]) {
                larc.link_chara_ids.push_back(cid.get<int>());
            }
        }
        larc.link_chara_effects.clear();
        if (j.contains("link_chara_effects") && j["link_chara_effects"].is_array()) {
            for (const auto& eff : j["link_chara_effects"]) {
                larc.link_chara_effects.push_back(eff.get<int>());
            }
        }
        if (j.contains("special_buff_pool_counts") && j["special_buff_pool_counts"].size() == 13) {
            for (int i = 0; i < 13; ++i) larc.special_buff_pool_counts[i] = j["special_buff_pool_counts"][i].get<int>();
        }
        if (j.contains("mei_friend") && j["mei_friend"].is_object()) {
            const auto& mf = j["mei_friend"];
            larc.mei.ssr_card_id = mf.value("ssr_card_id", 30160);
            larc.mei.r_card_id = mf.value("r_card_id", 10094);
            larc.mei.chara_id = mf.value("chara_id", 9043);
            larc.mei.unlock_prob_low_bond = mf.value("unlock_prob_low_bond", 0.07);
            larc.mei.unlock_prob_high_bond = mf.value("unlock_prob_high_bond", 0.14);
            larc.mei.high_bond_threshold = mf.value("high_bond_threshold", 60);
            larc.mei.click_event_prob = mf.value("click_event_prob", 0.40);
            if (mf.contains("vital_bonus_ssr_by_lb") && mf["vital_bonus_ssr_by_lb"].size() == 5) {
                for (int i = 0; i < 5; ++i) larc.mei.vital_bonus_ssr_by_lb[i] = mf["vital_bonus_ssr_by_lb"][i].get<double>();
            }
            if (mf.contains("status_bonus_ssr_by_lb") && mf["status_bonus_ssr_by_lb"].size() == 5) {
                for (int i = 0; i < 5; ++i) larc.mei.status_bonus_ssr_by_lb[i] = mf["status_bonus_ssr_by_lb"][i].get<double>();
            }
            if (mf.contains("vital_bonus_r_by_lb") && mf["vital_bonus_r_by_lb"].size() == 5) {
                for (int i = 0; i < 5; ++i) larc.mei.vital_bonus_r_by_lb[i] = mf["vital_bonus_r_by_lb"][i].get<double>();
            }
            if (mf.contains("status_bonus_r_by_lb") && mf["status_bonus_r_by_lb"].size() == 5) {
                for (int i = 0; i < 5; ++i) larc.mei.status_bonus_r_by_lb[i] = mf["status_bonus_r_by_lb"][i].get<double>();
            }
        }
        larc.pt_score_rate_default = j.value("pt_score_rate_default", 1.9);
        larc.pt_score_rate_fast_learner = j.value("pt_score_rate_fast_learner", 2.1);
    }

    // 3. Load support_cards.json
    {
        json j;
        if (!read_json_file(root / "support_cards.json", j, error_msg)) return false;
        support_cards.clear();
        support_cards.reserve(j.size());

        for (auto it = j.begin(); it != j.end(); ++it) {
            const auto& v = it.value();
            SupportCardData card;
            card.card_id = v.value("card_id", 0);
            card.chara_id = v.value("chara_id", 0);
            card.cn_name = v.value("cn_name", std::string{});
            card.card_type = v.value("card_type", 0);
            card.unique_effect_type = v.value("unique_effect_type", 0);
            card.unique_unlock_level = v.value("unique_unlock_level", 30);

            if (v.contains("unique_effect_params")) {
                const auto& p = v["unique_effect_params"];
                card.unique_param_count = static_cast<uint8_t>(std::min<std::size_t>(6, p.size()));
                for (uint8_t i = 0; i < card.unique_param_count; ++i) {
                    card.unique_effect_params[i] = p[i].get<int>();
                }
            }
            if (v.contains("unique_effect_extra_params")) {
                const auto& ep = v["unique_effect_extra_params"];
                card.unique_extra_param_count = static_cast<uint8_t>(std::min<std::size_t>(6, ep.size()));
                for (uint8_t i = 0; i < card.unique_extra_param_count; ++i) {
                    card.unique_effect_extra_params[i] = ep[i].get<int>();
                }
            }

            if (v.contains("lb_values") && v["lb_values"].is_array()) {
                const std::size_t n = std::min<std::size_t>(5, v["lb_values"].size());
                for (std::size_t lb = 0; lb < n; ++lb) {
                    const auto& lv = v["lb_values"][lb];
                    CardLbValues out{};
                    out.friendship_bonus = lv.value("friendship_bonus", 0.0);
                    out.mood_bonus = lv.value("mood_bonus", 0.0);
                    out.training_bonus = lv.value("training_bonus", 0.0);
                    if (lv.contains("stat_bonus") && lv["stat_bonus"].size() == 6) {
                        for (int k = 0; k < 6; ++k) out.stat_bonus[k] = lv["stat_bonus"][k].get<double>();
                    }
                    if (lv.contains("initial_stat") && lv["initial_stat"].size() == 6) {
                        for (int k = 0; k < 6; ++k) out.initial_stat[k] = lv["initial_stat"][k].get<int>();
                    }
                    out.initial_bond = lv.value("initial_bond", 0);
                    out.race_bonus = lv.value("race_bonus", 0.0);
                    out.fan_bonus = lv.value("fan_bonus", 0.0);
                    out.hint_level = lv.value("hint_level", 0);
                    out.hint_rate = lv.value("hint_rate", 0.0);
                    if (lv.contains("hint_bonus") && lv["hint_bonus"].size() == 6) {
                        for (int k = 0; k < 6; ++k) out.hint_bonus[k] = lv["hint_bonus"][k].get<int>();
                    }
                    out.specialty_priority = lv.value("specialty_priority", 0.0);
                    out.fail_rate_down = lv.value("fail_rate_down", 0.0);
                    out.energy_cost_down = lv.value("energy_cost_down", 0.0);
                    out.wit_energy_bonus = lv.value("wit_energy_bonus", 0);
                    out.event_recovery_up = lv.value("event_recovery_up", 0.0);
                    out.event_effect_up = lv.value("event_effect_up", 0.0);
                    card.lb_values[lb] = out;
                }
            }
            support_cards.emplace(card.card_id, std::move(card));
        }
    }

    // 4. Load umas.json
    {
        json j;
        if (!read_json_file(root / "umas.json", j, error_msg)) return false;
        umas.clear();
        umas.reserve(j.size());

        for (auto it = j.begin(); it != j.end(); ++it) {
            const auto& v = it.value();
            UmaData u;
            u.uma_id = v.value("uma_id", 0);
            u.chara_id = v.value("chara_id", 0);
            u.cn_name = v.value("cn_name", std::string{});
            u.default_rarity = v.value("default_rarity", 3);
            u.unique_skill_id = v.value("unique_skill_id", 0);

            if (v.contains("growth_rates") && v["growth_rates"].size() == 5) {
                for (int i = 0; i < 5; ++i) u.growth_rates[i] = v["growth_rates"][i].get<int>();
            }
            std::array<int, 5> stats_5star = {100, 100, 100, 100, 100};
            if (v.contains("initial_stats_5star") && v["initial_stats_5star"].size() == 5) {
                for (int i = 0; i < 5; ++i) stats_5star[i] = v["initial_stats_5star"][i].get<int>();
            }
            for (int star = 1; star <= 5; ++star) {
                u.initial_stats_by_star[star] = stats_5star;
                const std::string key = std::to_string(star);
                if (v.contains("initial_stats_by_star") && v["initial_stats_by_star"].contains(key)) {
                    const auto& arr = v["initial_stats_by_star"][key];
                    if (arr.size() == 5) {
                        for (int i = 0; i < 5; ++i) u.initial_stats_by_star[star][i] = arr[i].get<int>();
                    }
                }
            }
            if (v.contains("mandatory_race_turns")) {
                for (const auto& tval : v["mandatory_race_turns"]) {
                    u.mandatory_race_turns.push_back(static_cast<int8_t>(tval.get<int>()));
                }
            }
            if (v.contains("aptitudes")) {
                const auto& apt = v["aptitudes"];
                const int turf = aptitude_rank_score(apt.value("turf", std::string("G")));
                const int dirt = aptitude_rank_score(apt.value("dirt", std::string("G")));
                u.is_dirt_primary = (dirt > turf);
                u.distance_apt_scores[0] = static_cast<int8_t>(aptitude_rank_score(apt.value("short", std::string("G"))));
                u.distance_apt_scores[1] = static_cast<int8_t>(aptitude_rank_score(apt.value("mile", std::string("G"))));
                u.distance_apt_scores[2] = static_cast<int8_t>(aptitude_rank_score(apt.value("medium", std::string("G"))));
                u.distance_apt_scores[3] = static_cast<int8_t>(aptitude_rank_score(apt.value("long", std::string("G"))));
            }
            umas.emplace(u.uma_id, std::move(u));
        }
    }

    // 5. Load races.json
    {
        json j;
        if (!read_json_file(root / "races.json", j, error_msg)) return false;
        races.clear();
        for (auto& vec : races_by_turn) vec.clear();

        races.reserve(j.size());
        for (const auto& v : j) {
            RaceData r;
            r.program_id = v.value("program_id", 0);
            r.grade = v.value("grade", 0);
            r.grade_name = v.value("grade_name", std::string("OP"));
            r.ground = (v.value("ground", std::string("turf")) == "dirt") ? 1 : 0;
            r.distance_m = v.value("distance_m", 1600);
            r.need_fan_count = v.value("need_fan_count", 0);
            r.fans_1st = v.value("fans_1st", 1000);
            const int race_idx = static_cast<int>(races.size());
            if (v.contains("valid_turns")) {
                for (const auto& tval : v["valid_turns"]) {
                    const int t = tval.get<int>();
                    r.valid_turns.push_back(static_cast<int8_t>(t));
                    if (t >= 0 && t < 78) {
                        races_by_turn[t].push_back(race_idx);
                    }
                }
            }
            races.push_back(std::move(r));
        }
    }

    // 6. Optionally load events.json
    events.clear();
    if (load_events) {
        json j;
        if (!read_json_file(root / "events.json", j, error_msg)) return false;
        events.reserve(j.size());

        for (auto it = j.begin(); it != j.end(); ++it) {
            const auto& v = it.value();
            EventContext ctx;
            ctx.event_id = v.value("event_id", it.key());
            ctx.cn_title = v.value("cn_title", std::string{});
            ctx.category = v.value("category", std::string{});
            ctx.owner_id = v.value("owner_id", 0);
            ctx.chain_step = v.value("chain_step", 0);

            if (v.contains("options") && v["options"].is_array()) {
                for (const auto& opt_j : v["options"]) {
                    EventOption opt;
                    opt.index = opt_j.value("index", static_cast<int>(ctx.options.size()));
                    opt.label = opt_j.value("label", std::string{});
                    if (opt_j.contains("outcomes") && opt_j["outcomes"].is_array()) {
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
                            if (out_j.contains("add_statuses") && out_j["add_statuses"].is_array()) {
                                for (const auto& sname : out_j["add_statuses"]) {
                                    out.add_statuses |= status_from_name(sname.get<std::string>());
                                }
                            }
                            if (out_j.contains("remove_statuses") && out_j["remove_statuses"].is_array()) {
                                for (const auto& sname : out_j["remove_statuses"]) {
                                    const std::string sn = sname.get<std::string>();
                                    if (sn == "all_negative") {
                                        out.remove_all_negative = true;
                                    } else {
                                        out.remove_statuses |= status_from_name(sn);
                                    }
                                }
                            }
                            out.chain_end = out_j.value("chain_end", false);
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
            }
            events.emplace(ctx.event_id, std::move(ctx));
        }
    }

    return true;
}

const SupportCardData* GameDatabase::find_card(int card_id) const {
    auto it = support_cards.find(card_id);
    return it == support_cards.end() ? nullptr : &it->second;
}

const UmaData* GameDatabase::find_uma(int uma_id) const {
    auto it = umas.find(uma_id);
    return it == umas.end() ? nullptr : &it->second;
}

const EventContext* GameDatabase::find_event(const std::string& event_id) const {
    auto it = events.find(event_id);
    return it == events.end() ? nullptr : &it->second;
}

const std::vector<int>& GameDatabase::races_at_turn(int turn) const {
    static const std::vector<int> kEmpty;
    if (turn < 0 || turn >= 78) return kEmpty;
    return races_by_turn[turn];
}

int GameDatabase::best_race_index_at_turn(
    int turn,
    int current_fans,
    bool prefer_dirt,
    uint8_t distance_mask) const {
    const auto& list = races_at_turn(turn);
    if (list.empty()) return -1;

    // Preserve sentinel default fans==1 used when client hasn't OCR'd fan count;
    // enforce need_fan_count strictly for fans==0 and all known fan counts (>1).
    const bool enforce_fans = (current_fans != 1);

    int best_idx = -1;
    int best_score = -1000000;
    for (int idx : list) {
        const RaceData& r = races[idx];
        // Skip Maiden races after debut
        if (r.grade_name == "Maiden") continue;
        if (enforce_fans && current_fans < r.need_fan_count) continue;
        const int dist_cat = (r.distance_m <= 1400) ? 0
                           : (r.distance_m <= 1800) ? 1
                           : (r.distance_m <= 2400) ? 2 : 3;
        if (distance_mask != 0u && ((distance_mask >> dist_cat) & 1u) == 0u) continue;
        // Prefer G1 > G2 > G3 > OP > Pre-OP (lower grade code = higher prestige), matching ground if possible.
        const int ground_bonus = (r.ground == (prefer_dirt ? 1 : 0)) ? 100000 : 0;
        const int grade_score = (1000 - r.grade) * 100;
        const int score = ground_bonus + grade_score + r.fans_1st / 100;
        if (score > best_score) {
            best_score = score;
            best_idx = idx;
        }
    }
    return best_idx;
}

}  // namespace uma
