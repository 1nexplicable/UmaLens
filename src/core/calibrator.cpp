#include "uma/core/calibrator.hpp"

#include "uma/core/core_rules.hpp"
#include "uma/core/rng.hpp"
#include "uma/core/state.hpp"
#include "uma/core/types.hpp"
#include "uma/scenarios/uaf/uaf_scenario.hpp"
#include "uma/scenarios/ura/ura_scenario.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace uma {

namespace {

constexpr const char* kTrainKeys[5] = {"speed", "stamina", "power", "guts", "wit"};
constexpr const char* kStatFieldNames[5] = {
    "stat_speed", "stat_stamina", "stat_power", "stat_guts", "stat_wit"
};

int parse_train_index(const nlohmann::json& v) {
    if (v.is_number_integer()) {
        const int idx = v.get<int>();
        return (idx >= 0 && idx < 5) ? idx : -1;
    }
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "speed" || s == "spd") return STAT_SPD;
        if (s == "stamina" || s == "sta") return STAT_STA;
        if (s == "power" || s == "pow") return STAT_POW;
        if (s == "guts" || s == "gut") return STAT_GUT;
        if (s == "wit" || s == "wisdom") return STAT_WIT;
    }
    return -1;
}

int parse_npc_pid(const nlohmann::json& v) {
    if (v.is_number_integer()) {
        const int id = v.get<int>();
        if (id == 102 || id == 6) return 6;
        if (id == 103 || id == 7) return 7;
        if (id == 111 || id == 8) return 8;
        return -1;
    }
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "director") return 6;
        if (s == "reporter") return 7;
        if (s == "ryoka" || s == "friend" || s == "noncard_friend") return 8;
    }
    return -1;
}

bool apply_training_distribution(const nlohmann::json& td, BaseState& state, std::string* err) {
    if (!td.is_object()) {
        if (err) *err = "'state.training_distribution' must be an object";
        return false;
    }
    for (auto& row : state.distribution) row.fill(-1);
    for (int i = 0; i < 6; ++i) state.persons[i].is_hint = false;

    for (int t = 0; t < 5; ++t) {
        if (!td.contains(kTrainKeys[t])) continue;
        const auto& slot_j = td[kTrainKeys[t]];
        if (!slot_j.is_object()) {
            if (err) *err = std::string("'training_distribution.") + kTrainKeys[t] + "' must be an object";
            return false;
        }
        int pos = 0;
        if (slot_j.contains("npcs")) {
            if (!slot_j["npcs"].is_array()) {
                if (err) *err = "'npcs' must be an array";
                return false;
            }
            for (const auto& nv : slot_j["npcs"]) {
                if (pos >= 5) break;
                const int pid = parse_npc_pid(nv);
                if (pid >= 6 && pid < 9) {
                    state.distribution[t][pos++] = static_cast<int8_t>(pid);
                }
            }
        }
        if (slot_j.contains("cards")) {
            if (!slot_j["cards"].is_array()) {
                if (err) *err = "'cards' must be an array";
                return false;
            }
            for (const auto& cv : slot_j["cards"]) {
                if (pos >= 5) break;
                if (!cv.is_number_integer()) {
                    if (err) *err = "'cards' entries must be integer indices 0..5";
                    return false;
                }
                const int pid = cv.get<int>();
                if (pid >= 0 && pid < 6) {
                    state.distribution[t][pos++] = static_cast<int8_t>(pid);
                }
            }
        }
        if (slot_j.contains("hint_cards")) {
            if (!slot_j["hint_cards"].is_array()) {
                if (err) *err = "'hint_cards' must be an array";
                return false;
            }
            for (const auto& hv : slot_j["hint_cards"]) {
                if (!hv.is_number_integer()) {
                    if (err) *err = "'hint_cards' entries must be integer indices 0..5";
                    return false;
                }
                const int pid = hv.get<int>();
                if (pid >= 0 && pid < 6) {
                    state.persons[pid].is_hint = true;
                }
            }
        }
    }
    return true;
}

bool apply_common_state_fields(
    const nlohmann::json& sample,
    const GameDatabase& db,
    BaseState& state,
    std::string* err) {
    if (sample.contains("uma")) {
        const auto& u = sample["uma"];
        if (!u.is_object()) {
            if (err) *err = "'uma' must be an object";
            return false;
        }
        if (u.contains("growth_rates")) {
            if (!u["growth_rates"].is_array() || u["growth_rates"].size() != 5) {
                if (err) *err = "'uma.growth_rates' must be a 5-element array";
                return false;
            }
            for (int i = 0; i < 5; ++i) {
                state.growth_rates[i] = static_cast<int8_t>(u["growth_rates"][i].get<int>());
            }
        }
        if (u.contains("mandatory_race_turns")) {
            if (!u["mandatory_race_turns"].is_array()) {
                if (err) *err = "'uma.mandatory_race_turns' must be an array";
                return false;
            }
            state.mandatory_race_mask = {0, 0};
            for (const auto& tval : u["mandatory_race_turns"]) {
                state.set_mandatory_race_at(tval.get<int>());
            }
            for (int t : db.constants.ura_finale_race_turns) {
                state.set_mandatory_race_at(t);
            }
        }
    }

    if (!sample.contains("state") || !sample["state"].is_object()) {
        if (err) *err = "Sample missing 'state' object";
        return false;
    }
    const auto& st = sample["state"];
    state.turn = static_cast<int8_t>(std::clamp(st.value("turn", 0), 0, 78));

    if (st.contains("stats")) {
        if (!st["stats"].is_array() || st["stats"].size() != 5) {
            if (err) *err = "'state.stats' must be a 5-element array";
            return false;
        }
        for (int i = 0; i < 5; ++i) {
            state.stats[i] = static_cast<int16_t>(raw_to_internal_stat(st["stats"][i].get<int>()));
        }
    }
    state.skill_pt = static_cast<int16_t>(st.value("skill_pt", static_cast<int>(state.skill_pt)));
    state.energy = static_cast<int8_t>(st.value("energy", static_cast<int>(state.energy)));
    state.max_energy = static_cast<int8_t>(st.value("max_energy", static_cast<int>(state.max_energy)));
    state.mood = static_cast<int8_t>(std::clamp(st.value("mood", static_cast<int>(state.mood)), 1, 5));
    state.fans = st.value("fans", state.fans);

    if (st.contains("statuses")) {
        if (!st["statuses"].is_array()) {
            if (err) *err = "'state.statuses' must be an array";
            return false;
        }
        state.statuses = STATUS_NONE;
        for (const auto& sn : st["statuses"]) {
            state.statuses |= status_from_name(sn.get<std::string>());
        }
    }

    if (st.contains("deck")) {
        if (!st["deck"].is_array()) {
            if (err) *err = "'state.deck' must be an array";
            return false;
        }
        const auto& deck = st["deck"];
        for (std::size_t i = 0; i < std::min<std::size_t>(6, deck.size()); ++i) {
            state.persons[i].bond = static_cast<int8_t>(deck[i].value("bond", static_cast<int>(state.persons[i].bond)));
            state.persons[i].chain_step = static_cast<int8_t>(deck[i].value("chain_step", 0));
        }
    }

    if (st.contains("training_distribution")) {
        if (!apply_training_distribution(st["training_distribution"], state, err)) {
            return false;
        }
    }

    state.is_mandatory_race_turn = state.is_mandatory_race_at(state.turn);
    return true;
}

bool prepare_sample_state(
    const nlohmann::json& sample,
    const std::string& scenario,
    const GameDatabase& db,
    BaseState& state,
    std::string* err) {
    int uma_id = 100101;
    int uma_stars = 3;
    std::array<int, 6> card_ids = (scenario == "uaf")
        ? std::array<int, 6>{30161, 30186, 30183, 30187, 30172, 30188}
        : std::array<int, 6>{30028, 30107, 30021, 30016, 30024, 30010};
    std::array<int, 6> card_lbs = {4, 4, 4, 4, 4, 4};
    std::array<int, 5> inh_blue = {9, 0, 9, 0, 0};
    std::array<int16_t, 6> inh_extra = {30, 20, 30, 10, 10, 100};

    if (sample.contains("uma") && sample["uma"].is_object()) {
        const auto& u = sample["uma"];
        uma_id = u.value("uma_id", uma_id);
        uma_stars = u.value("uma_stars", uma_stars);
        if (u.contains("inheritance_blue") && !u["inheritance_blue"].is_null()) {
            const auto& ib = u["inheritance_blue"];
            if (!ib.is_array() || ib.size() != 5) {
                if (err) *err = "'uma.inheritance_blue' must be a 5-element integer array";
                return false;
            }
            int64_t blue_sum = 0;
            for (int i = 0; i < 5; ++i) {
                if (!ib[i].is_number_integer()) {
                    if (err) *err = "'uma.inheritance_blue' entries must be integers";
                    return false;
                }
                int64_t v = 0;
                if (ib[i].is_number_unsigned()) {
                    const uint64_t uv = ib[i].get<uint64_t>();
                    if (uv > 18u) {
                        if (err) *err = "'uma.inheritance_blue' entries must be in [0, 18]";
                        return false;
                    }
                    v = static_cast<int64_t>(uv);
                } else {
                    v = ib[i].get<int64_t>();
                    if (v < 0 || v > 18) {
                        if (err) *err = "'uma.inheritance_blue' entries must be in [0, 18]";
                        return false;
                    }
                }
                inh_blue[i] = static_cast<int>(v);
                blue_sum += v;
            }
            if (blue_sum > 18) {
                if (err) *err = "'uma.inheritance_blue' sum must be <= 18";
                return false;
            }
        }
        if (u.contains("inheritance_expectation") && u["inheritance_expectation"].is_object()) {
            const auto& ie = u["inheritance_expectation"];
            if (ie.contains("stats") && ie["stats"].size() == 5) {
                for (int i = 0; i < 5; ++i) inh_extra[i] = static_cast<int16_t>(ie["stats"][i].get<int>());
            }
            inh_extra[STAT_PT] = static_cast<int16_t>(ie.value("skill_pt", static_cast<int>(inh_extra[STAT_PT])));
        }
    }

    if (sample.contains("state") && sample["state"].is_object() &&
        sample["state"].contains("deck") && sample["state"]["deck"].is_array()) {
        const auto& deck = sample["state"]["deck"];
        for (std::size_t i = 0; i < std::min<std::size_t>(6, deck.size()); ++i) {
            card_ids[i] = deck[i].value("card_id", card_ids[i]);
            card_lbs[i] = deck[i].value("lb", 4);
        }
    }

    Rng rng(12345);
    if (scenario == "uaf") {
        UafExtraState extra;
        if (!init_uaf_game(state, extra, db, rng, uma_id, uma_stars, card_ids, card_lbs, inh_blue, inh_extra)) {
            if (err) *err = "Failed to initialize UAF state (check uma_id / deck card_ids)";
            return false;
        }
        if (!apply_common_state_fields(sample, db, state, err)) return false;

        const auto& st = sample["state"];
        if (extra.ryoka_card_idx >= 0) {
            if (st.value("friend_outing_unlocked", false)) {
                state.persons[extra.ryoka_card_idx].friend_stage = 2;
            }
            state.friend_outing_used = static_cast<int8_t>(st.value("friend_outing_step", 0));
        }
        if (st.contains("scenario_extra")) {
            if (!UafScenario::extra_from_json(st["scenario_extra"], extra)) {
                if (err) *err = "Invalid 'state.scenario_extra' for UAF";
                return false;
            }
        }
        uaf_check_ryoka_unique(state, extra, db);
        UafScenario::calculate_training(state, extra, db);
        return true;
    }

    if (scenario == "ura") {
        UraExtraState extra;
        if (!init_ura_game(state, extra, db, rng, uma_id, uma_stars, card_ids, card_lbs, inh_blue, inh_extra)) {
            if (err) *err = "Failed to initialize URA state (check uma_id / deck card_ids)";
            return false;
        }
        if (!apply_common_state_fields(sample, db, state, err)) return false;

        const auto& st = sample["state"];
        if (st.contains("facility_levels")) {
            if (!st["facility_levels"].is_array() || st["facility_levels"].size() != 5) {
                if (err) *err = "'state.facility_levels' must be a 5-element array";
                return false;
            }
            for (int i = 0; i < 5; ++i) {
                const int lv = std::clamp(st["facility_levels"][i].get<int>() - 1, 0, 4);
                state.facility_levels[i] = static_cast<int8_t>(lv);
                state.facility_train_counts[i] = static_cast<int8_t>(db.ura.facility_upgrade_thresholds[lv]);
            }
        }
        if (extra.tazuna_card_idx >= 0) {
            if (st.value("friend_outing_unlocked", false)) {
                state.persons[extra.tazuna_card_idx].friend_stage = 2;
            }
            state.friend_outing_used = static_cast<int8_t>(st.value("friend_outing_step", 0));
        }
        if (st.contains("scenario_extra")) {
            if (!UraScenario::extra_from_json(st["scenario_extra"], extra)) {
                if (err) *err = "Invalid 'state.scenario_extra' for URA";
                return false;
            }
        }
        UraScenario::calculate_training(state, extra, db);
        return true;
    }

    if (err) *err = "Unknown scenario: " + scenario;
    return false;
}

void record_check(
    CalibrationReport& rep,
    const std::string& sample_id,
    const std::string& scenario,
    const std::string& train_name,
    const std::string& field,
    int expected,
    int predicted,
    int tolerance) {
    const int abs_err = std::abs(predicted - expected);
    rep.total_checks++;
    if (abs_err <= tolerance) {
        rep.passed_checks++;
    } else {
        rep.failed_checks++;
        rep.mismatches.push_back(CalibrationMismatch{
            sample_id, scenario, train_name, field, expected, predicted, abs_err, tolerance
        });
    }
}

}  // namespace

bool Calibrator::run_from_json(
    const nlohmann::json& doc,
    const GameDatabase& db,
    CalibrationReport& out_report,
    std::string* error_msg) {
    out_report = CalibrationReport{};

    try {
        if (!doc.is_object()) {
            if (error_msg) *error_msg = "Calibration JSON root must be an object";
            return false;
        }
        if (!doc.contains("samples") || !doc["samples"].is_array()) {
            if (error_msg) *error_msg = "Calibration JSON missing 'samples' array";
            return false;
        }

        out_report.tolerances.stat = std::max(0, doc.value("tolerance_stat", 1));
        out_report.tolerances.skill_pt = std::max(0, doc.value("tolerance_pt", 1));
        out_report.tolerances.energy = std::max(0, doc.value("tolerance_energy", 1));
        out_report.tolerances.fail_rate = std::max(0, doc.value("tolerance_fail_rate", 2));

        const std::string default_scenario = doc.value("scenario", std::string{});
        long long sum_abs_stat_err = 0;

        const auto& samples = doc["samples"];
        for (std::size_t sidx = 0; sidx < samples.size(); ++sidx) {
            const auto& sample = samples[sidx];
            if (!sample.is_object()) {
                if (error_msg) *error_msg = "Sample at index " + std::to_string(sidx) + " must be an object";
                return false;
            }
            const std::string sample_id = sample.value("sample_id", "sample_" + std::to_string(sidx));
            const std::string scenario = sample.value("scenario", default_scenario);
            if (scenario != "ura" && scenario != "uaf") {
                if (error_msg) {
                    *error_msg = "Sample '" + sample_id + "' has invalid scenario: '" + scenario + "'";
                }
                return false;
            }

            BaseState state;
            std::string prep_err;
            if (!prepare_sample_state(sample, scenario, db, state, &prep_err)) {
                if (error_msg) *error_msg = "Sample '" + sample_id + "': " + prep_err;
                return false;
            }
            out_report.total_samples++;

            if (!sample.contains("expected_trainings") || !sample["expected_trainings"].is_array()) {
                if (error_msg) {
                    *error_msg = "Sample '" + sample_id + "' missing 'expected_trainings' array";
                }
                return false;
            }

            for (const auto& exp : sample["expected_trainings"]) {
                if (!exp.is_object() || !exp.contains("train")) {
                    if (error_msg) {
                        *error_msg = "Sample '" + sample_id + "' has malformed entry in 'expected_trainings'";
                    }
                    return false;
                }
                const int t = parse_train_index(exp["train"]);
                if (t < 0 || t >= 5) {
                    if (error_msg) {
                        *error_msg = "Sample '" + sample_id + "' has invalid 'train' selector";
                    }
                    return false;
                }
                const std::string train_name = kTrainKeys[t];
                out_report.total_trainings++;

                if (exp.contains("stats")) {
                    if (!exp["stats"].is_array() || exp["stats"].size() != 5) {
                        if (error_msg) {
                            *error_msg = "Sample '" + sample_id + "' train '" + train_name + "' expected stats must be 5 integers";
                        }
                        return false;
                    }
                    for (int i = 0; i < 5; ++i) {
                        const int predicted_raw_gain =
                            internal_to_raw_stat(std::min<int>(state.stat_caps[i], state.stats[i] + state.train_value[t][i])) -
                            internal_to_raw_stat(std::min<int>(state.stat_caps[i], state.stats[i]));
                        const int expected_gain = exp["stats"][i].get<int>();
                        const int err = std::abs(predicted_raw_gain - expected_gain);
                        out_report.stat_checks++;
                        sum_abs_stat_err += err;
                        out_report.max_abs_stat_err = std::max(out_report.max_abs_stat_err, err);
                        record_check(
                            out_report, sample_id, scenario, train_name,
                            kStatFieldNames[i], expected_gain, predicted_raw_gain,
                            out_report.tolerances.stat);
                    }
                }

                if (exp.contains("skill_pt")) {
                    const int predicted_pt = static_cast<int>(state.train_value[t][STAT_PT]);
                    const int expected_pt = exp["skill_pt"].get<int>();
                    out_report.max_abs_pt_err = std::max(out_report.max_abs_pt_err, std::abs(predicted_pt - expected_pt));
                    record_check(
                        out_report, sample_id, scenario, train_name,
                        "skill_pt", expected_pt, predicted_pt,
                        out_report.tolerances.skill_pt);
                }

                if (exp.contains("energy")) {
                    const int predicted_energy = static_cast<int>(state.train_energy[t]);
                    const int expected_energy = exp["energy"].get<int>();
                    out_report.max_abs_energy_err = std::max(out_report.max_abs_energy_err, std::abs(predicted_energy - expected_energy));
                    record_check(
                        out_report, sample_id, scenario, train_name,
                        "energy", expected_energy, predicted_energy,
                        out_report.tolerances.energy);
                }

                if (exp.contains("fail_rate")) {
                    const int predicted_fr = static_cast<int>(state.train_fail_rate[t]);
                    const int expected_fr = exp["fail_rate"].get<int>();
                    out_report.max_abs_fail_rate_err = std::max(out_report.max_abs_fail_rate_err, std::abs(predicted_fr - expected_fr));
                    record_check(
                        out_report, sample_id, scenario, train_name,
                        "fail_rate", expected_fr, predicted_fr,
                        out_report.tolerances.fail_rate);
                }
            }
        }

        if (out_report.stat_checks > 0) {
            out_report.mean_abs_stat_err =
                static_cast<double>(sum_abs_stat_err) / static_cast<double>(out_report.stat_checks);
        }
        return true;
    } catch (const std::exception& e) {
        if (error_msg) *error_msg = std::string("Calibration parse/eval error: ") + e.what();
        return false;
    }
}

bool Calibrator::run_from_file(
    const std::string& json_path,
    const GameDatabase& db,
    CalibrationReport& out_report,
    std::string* error_msg) {
    std::ifstream ifs(json_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (error_msg) *error_msg = "Failed to open calibration JSON file: " + json_path;
        return false;
    }
    nlohmann::json doc;
    try {
        ifs >> doc;
    } catch (const std::exception& e) {
        if (error_msg) *error_msg = "JSON parse error in " + json_path + ": " + e.what();
        return false;
    }
    return run_from_json(doc, db, out_report, error_msg);
}

std::string Calibrator::format_report_text(const CalibrationReport& report) {
    std::ostringstream oss;
    oss << "=== Formula Calibration Report ===\n";
    oss << "Status: " << (report.passed() ? "PASS" : "FAIL") << "\n";
    oss << "Samples: " << report.total_samples
        << ", Trainings: " << report.total_trainings
        << ", Checks: " << report.passed_checks << "/" << report.total_checks
        << " passed (" << report.failed_checks << " failed)\n";
    oss << std::fixed << std::setprecision(4)
        << "Stat error: max_abs=" << report.max_abs_stat_err
        << " (tol=" << report.tolerances.stat << "), mean_abs=" << report.mean_abs_stat_err << "\n";
    oss << "Pt error: max_abs=" << report.max_abs_pt_err
        << " (tol=" << report.tolerances.skill_pt << ")\n";
    oss << "Energy error: max_abs=" << report.max_abs_energy_err
        << " (tol=" << report.tolerances.energy << ")\n";
    oss << "Fail rate error: max_abs=" << report.max_abs_fail_rate_err
        << " (tol=" << report.tolerances.fail_rate << ")\n";

    if (!report.mismatches.empty()) {
        oss << "Mismatches (" << report.mismatches.size() << "):\n";
        for (const auto& m : report.mismatches) {
            oss << "  - [" << m.sample_id << " | " << m.scenario << " | " << m.train
                << "] " << m.field << ": expected=" << m.expected
                << ", predicted=" << m.predicted
                << ", abs_err=" << m.abs_err
                << " (tol=" << m.tolerance << ")\n";
        }
    }
    return oss.str();
}

nlohmann::json Calibrator::report_to_json(const CalibrationReport& report) {
    nlohmann::json mm = nlohmann::json::array();
    for (const auto& m : report.mismatches) {
        mm.push_back({
            {"sample_id", m.sample_id},
            {"scenario", m.scenario},
            {"train", m.train},
            {"field", m.field},
            {"expected", m.expected},
            {"predicted", m.predicted},
            {"abs_err", m.abs_err},
            {"tolerance", m.tolerance}
        });
    }
    return {
        {"passed", report.passed()},
        {"total_samples", report.total_samples},
        {"total_trainings", report.total_trainings},
        {"total_checks", report.total_checks},
        {"passed_checks", report.passed_checks},
        {"failed_checks", report.failed_checks},
        {"max_abs_stat_err", report.max_abs_stat_err},
        {"mean_abs_stat_err", report.mean_abs_stat_err},
        {"max_abs_pt_err", report.max_abs_pt_err},
        {"max_abs_energy_err", report.max_abs_energy_err},
        {"max_abs_fail_rate_err", report.max_abs_fail_rate_err},
        {"tolerances", {
            {"stat", report.tolerances.stat},
            {"skill_pt", report.tolerances.skill_pt},
            {"energy", report.tolerances.energy},
            {"fail_rate", report.tolerances.fail_rate}
        }},
        {"mismatches", std::move(mm)}
    };
}

}  // namespace uma
