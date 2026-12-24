#pragma once

#include "uma/core/database.hpp"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace uma {

struct CalibrationTolerances {
    int stat = 1;
    int skill_pt = 1;
    int energy = 1;
    int fail_rate = 2;
};

struct CalibrationMismatch {
    std::string sample_id;
    std::string scenario;
    std::string train;
    std::string field;
    int expected = 0;
    int predicted = 0;
    int abs_err = 0;
    int tolerance = 0;
};

struct CalibrationReport {
    int total_samples = 0;
    int total_trainings = 0;
    int total_checks = 0;
    int passed_checks = 0;
    int failed_checks = 0;
    int stat_checks = 0;
    int max_abs_stat_err = 0;
    double mean_abs_stat_err = 0.0;
    int max_abs_pt_err = 0;
    int max_abs_energy_err = 0;
    int max_abs_fail_rate_err = 0;
    CalibrationTolerances tolerances{};
    std::vector<CalibrationMismatch> mismatches;

    bool passed() const noexcept {
        return total_checks > 0 && failed_checks == 0;
    }
};

class Calibrator {
public:
    static bool run_from_json(
        const nlohmann::json& doc,
        const GameDatabase& db,
        CalibrationReport& out_report,
        std::string* error_msg = nullptr);

    static bool run_from_file(
        const std::string& json_path,
        const GameDatabase& db,
        CalibrationReport& out_report,
        std::string* error_msg = nullptr);

    static std::string format_report_text(const CalibrationReport& report);
    static nlohmann::json report_to_json(const CalibrationReport& report);
};

}  // namespace uma
