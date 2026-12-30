#include "uma/core/calibrator.hpp"
#include "uma/core/core_rules.hpp"
#include "uma/core/database.hpp"
#include "uma/core/rng.hpp"
#include "uma/core/scenario_concept.hpp"
#include "uma/nn/evaluator.hpp"
#include "uma/nn/selfplay.hpp"
#include "uma/scenarios/uaf/uaf_scenario.hpp"
#include "uma/scenarios/ura/ura_scenario.hpp"
#include "uma/search/heuristic.hpp"
#include "uma/search/mcts.hpp"
#include "uma/server/http_server.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace uma;

namespace {

constexpr int kSampleUmaId = 100101;
constexpr std::array<int, 6> kSampleDeck = {30028, 30107, 30021, 30016, 30024, 30010};
constexpr std::array<int, 6> kUafSampleDeck = {30161, 30186, 30183, 30187, 30172, 30188};
constexpr std::array<int, 6> kSampleLbs = {4, 4, 4, 4, 4, 4};

struct BenchStats {
    double games_per_sec = 0.0;
    double elapsed_ms = 0.0;
    double avg_score = 0.0;
};

template <ScenarioConcept Scenario>
BenchStats run_rollout_benchmark(const GameDatabase& db, int games, int threads) {
    const GoalConfig goal;  // Mode A: Rating
    std::atomic<int> next_game{0};
    std::vector<double> thread_scores(threads, 0.0);

    const auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](int tid) {
        double sum_score = 0.0;
        while (true) {
            const int g = next_game.fetch_add(1, std::memory_order_relaxed);
            if (g >= games) break;

            Rng rng(0x9E3779B97F4A7C15ULL + static_cast<uint64_t>(g) * 1315423911ULL);
            BaseState s;
            typename Scenario::ExtraState extra;
            if constexpr (std::is_same_v<Scenario, UafScenario>) {
                init_uaf_game(s, extra, db, rng, kSampleUmaId, 3, kUafSampleDeck, kSampleLbs);
            } else {
                init_ura_game(s, extra, db, rng, kSampleUmaId, 3, kSampleDeck, kSampleLbs);
            }
            const RolloutResult rr = HeuristicPolicy<Scenario>::rollout_to_end(s, extra, goal, db, rng);
            sum_score += rr.score;
        }
        thread_scores[tid] = sum_score;
    };

    if (threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(threads);
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double total_score = 0.0;
    for (double v : thread_scores) total_score += v;

    BenchStats bs;
    bs.elapsed_ms = ms;
    bs.games_per_sec = (ms > 0.0) ? (static_cast<double>(games) * 1000.0 / ms) : 0.0;
    bs.avg_score = total_score / static_cast<double>(std::max(1, games));
    return bs;
}

template <ScenarioConcept Scenario>
int cmd_bench_scenario(const char* label, const GameDatabase& db, int games, int threads) {
    std::cout << "=== " << label << " Full-Game Simulation Benchmark ===\n";
    std::cout << "Games: " << games << ", Multi-threads: " << threads << "\n\n";

    // Warmup
    (void)run_rollout_benchmark<Scenario>(db, 100, 1);

    const BenchStats st = run_rollout_benchmark<Scenario>(db, games, 1);
    std::cout << std::fixed << std::setprecision(2)
              << "[1-Thread] " << st.games_per_sec << " games/sec ("
              << st.elapsed_ms << " ms, avg_rating=" << st.avg_score << ")\n";

    const BenchStats mt = run_rollout_benchmark<Scenario>(db, games, std::max(1, threads));
    const double speedup = (st.games_per_sec > 0.0) ? (mt.games_per_sec / st.games_per_sec) : 0.0;
    std::cout << "[" << threads << "-Thread] " << mt.games_per_sec << " games/sec ("
              << mt.elapsed_ms << " ms, speedup=" << speedup << "x, avg_rating=" << mt.avg_score << ")\n\n";
    return 0;
}

template <ScenarioConcept Scenario>
void init_sample_scenario_game(BaseState& s, typename Scenario::ExtraState& extra, const GameDatabase& db, Rng& rng) {
    if constexpr (std::is_same_v<Scenario, UafScenario>) {
        init_uaf_game(s, extra, db, rng, kSampleUmaId, 3, kUafSampleDeck, kSampleLbs);
    } else {
        init_ura_game(s, extra, db, rng, kSampleUmaId, 3, kSampleDeck, kSampleLbs);
    }
}

struct EvalCase {
    std::string case_id;
    uint64_t seed = 0;
    GoalMode goal_mode = GoalMode::Rating;
    int uma_id = kSampleUmaId;
    int uma_stars = 3;
    std::array<int, 6> card_ids = kUafSampleDeck;
    std::array<int, 6> card_lbs = kSampleLbs;
    std::array<int, 5> inheritance_blue = {9, 0, 9, 0, 0};
    std::array<int16_t, 6> inheritance_extra = {30, 20, 30, 10, 10, 100};
    std::array<int, 5> stat_targets = {1650, 1100, 1250, 1150, 1200};
    std::string stratum_blue = "fixed_template";
    std::string stratum_difficulty = "normal";
};

struct GamePlayResult {
    double score = 0.0;
    double avg_sims = 0.0;
    int turns = 0;
};

struct PairedStats {
    std::size_t n = 0;
    double mean_a = 0.0;
    double mean_b = 0.0;
    double diff_mean = 0.0;
    double diff_se = 0.0;
    double lcb95 = 0.0;
};

constexpr double kZ95OneSided = 1.6448536269514722;

PairedStats compute_paired_stats(const std::vector<double>& a, const std::vector<double>& b) {
    PairedStats ps;
    const std::size_t n = std::min(a.size(), b.size());
    ps.n = n;
    if (n == 0) return ps;
    double sum_a = 0.0;
    double sum_b = 0.0;
    double sum_d = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum_a += a[i];
        sum_b += b[i];
        sum_d += (a[i] - b[i]);
    }
    const double inv = 1.0 / static_cast<double>(n);
    ps.mean_a = sum_a * inv;
    ps.mean_b = sum_b * inv;
    ps.diff_mean = sum_d * inv;
    if (n >= 2) {
        double sq = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double d = (a[i] - b[i]) - ps.diff_mean;
            sq += d * d;
        }
        const double var = sq / static_cast<double>(n - 1);
        ps.diff_se = std::sqrt(std::max(0.0, var) * inv);
    }
    ps.lcb95 = ps.diff_mean - kZ95OneSided * ps.diff_se;
    return ps;
}

nlohmann::json paired_stats_to_json(const PairedStats& ps) {
    return {
        {"n", ps.n},
        {"mean_a", ps.mean_a},
        {"mean_b", ps.mean_b},
        {"diff_mean", ps.diff_mean},
        {"diff_se", ps.diff_se},
        {"lcb95", ps.lcb95}
    };
}

template <ScenarioConcept Scenario>
void init_eval_case_game(
    BaseState& s,
    typename Scenario::ExtraState& extra,
    const GameDatabase& db,
    Rng& rng,
    const EvalCase& tc) {
    if constexpr (std::is_same_v<Scenario, UafScenario>) {
        if (!init_uaf_game(
                s, extra, db, rng,
                tc.uma_id, tc.uma_stars, tc.card_ids, tc.card_lbs,
                tc.inheritance_blue, tc.inheritance_extra)) {
            std::cerr << "Error: init_uaf_game failed for case '" << tc.case_id
                      << "' (uma_id=" << tc.uma_id << ")\n";
            std::exit(1);
        }
    } else {
        init_ura_game(s, extra, db, rng, tc.uma_id, tc.uma_stars, kSampleDeck, tc.card_lbs);
    }
}

bool load_eval_manifest(
    const std::string& path,
    const GameDatabase& db,
    std::vector<EvalCase>& mode_a_out,
    std::vector<EvalCase>& mode_b_out,
    std::string* err_out) {
    mode_a_out.clear();
    mode_b_out.clear();
    std::ifstream ifs(path);
    if (!ifs) {
        if (err_out) *err_out = "Failed to open eval manifest: " + path;
        return false;
    }
    nlohmann::json root;
    try {
        ifs >> root;
    } catch (const std::exception& e) {
        if (err_out) *err_out = std::string("Invalid JSON in eval manifest: ") + e.what();
        return false;
    }
    const nlohmann::json* cases_ptr = nullptr;
    if (root.is_array()) {
        cases_ptr = &root;
    } else if (root.is_object() && root.contains("cases") && root["cases"].is_array()) {
        cases_ptr = &root["cases"];
    } else {
        if (err_out) *err_out = "Eval manifest must contain a top-level 'cases' array";
        return false;
    }

    try {
        for (std::size_t idx = 0; idx < cases_ptr->size(); ++idx) {
            const auto& j = (*cases_ptr)[idx];
            const std::string ctx = "case[" + std::to_string(idx) + "]";
            if (!j.is_object()) {
                if (err_out) *err_out = ctx + " must be a JSON object";
                return false;
            }
            EvalCase tc;
            if (!j.contains("case_id") || !j["case_id"].is_string()) {
                if (err_out) *err_out = ctx + " missing string 'case_id'";
                return false;
            }
            tc.case_id = j["case_id"].get<std::string>();
            if (!j.contains("seed") || !j["seed"].is_number_integer()) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") missing integer 'seed'";
                return false;
            }
            if (!j["seed"].is_number_unsigned() && j["seed"].get<int64_t>() < 0) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") 'seed' must be non-negative";
                return false;
            }
            tc.seed = j["seed"].get<uint64_t>();
            if (!j.contains("goal_mode") || !j["goal_mode"].is_string()) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") missing string 'goal_mode'";
                return false;
            }
            const std::string gm = j["goal_mode"].get<std::string>();
            if (gm == "rating") tc.goal_mode = GoalMode::Rating;
            else if (gm == "custom_weights") tc.goal_mode = GoalMode::CustomWeights;
            else {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") invalid goal_mode '" + gm + "'";
                return false;
            }
            if (!j.contains("uma_id") || !j["uma_id"].is_number_integer() ||
                !j.contains("uma_stars") || !j["uma_stars"].is_number_integer()) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") missing uma_id/uma_stars";
                return false;
            }
            tc.uma_id = j["uma_id"].get<int>();
            tc.uma_stars = j["uma_stars"].get<int>();
            if (!db.find_uma(tc.uma_id) || tc.uma_stars < 1 || tc.uma_stars > 5) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") invalid uma_id/uma_stars";
                return false;
            }
            if (!j.contains("card_ids") || !j["card_ids"].is_array() || j["card_ids"].size() != 6 ||
                !j.contains("card_lbs") || !j["card_lbs"].is_array() || j["card_lbs"].size() != 6) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") card_ids/card_lbs must be length 6 arrays";
                return false;
            }
            for (int k = 0; k < 6; ++k) {
                if (!j["card_ids"][k].is_number_integer() || !j["card_lbs"][k].is_number_integer()) {
                    if (err_out) *err_out = ctx + " (" + tc.case_id + ") card_ids/card_lbs must contain integers";
                    return false;
                }
                tc.card_ids[k] = j["card_ids"][k].get<int>();
                tc.card_lbs[k] = j["card_lbs"][k].get<int>();
                if (!db.find_card(tc.card_ids[k]) || tc.card_lbs[k] < 0 || tc.card_lbs[k] > 4) {
                    if (err_out) *err_out = ctx + " (" + tc.case_id + ") invalid card_id/lb at slot " + std::to_string(k);
                    return false;
                }
            }
            if (!j.contains("inheritance_blue") || !j["inheritance_blue"].is_array() ||
                j["inheritance_blue"].size() != 5) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") inheritance_blue must be length 5 array";
                return false;
            }
            int blue_sum = 0;
            for (int k = 0; k < 5; ++k) {
                if (!j["inheritance_blue"][k].is_number_integer()) {
                    if (err_out) *err_out = ctx + " (" + tc.case_id + ") inheritance_blue must contain integers";
                    return false;
                }
                const int v = j["inheritance_blue"][k].get<int>();
                if (v < 0 || v > 18) {
                    if (err_out) *err_out = ctx + " (" + tc.case_id + ") inheritance_blue out of range [0,18]";
                    return false;
                }
                tc.inheritance_blue[k] = v;
                blue_sum += v;
            }
            if (blue_sum > 18) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") inheritance_blue sum exceeds 18";
                return false;
            }
            if (!j.contains("inheritance_extra") || !j["inheritance_extra"].is_array() ||
                j["inheritance_extra"].size() != 6) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") inheritance_extra must be length 6 array";
                return false;
            }
            for (int k = 0; k < 6; ++k) {
                if (!j["inheritance_extra"][k].is_number_integer()) {
                    if (err_out) *err_out = ctx + " (" + tc.case_id + ") inheritance_extra must contain integers";
                    return false;
                }
                tc.inheritance_extra[k] = static_cast<int16_t>(j["inheritance_extra"][k].get<int>());
            }
            if (j.contains("stat_targets") && j["stat_targets"].is_array() && j["stat_targets"].size() == 5) {
                for (int k = 0; k < 5; ++k) {
                    if (!j["stat_targets"][k].is_number_integer()) {
                        if (err_out) *err_out = ctx + " (" + tc.case_id + ") stat_targets must contain integers";
                        return false;
                    }
                    tc.stat_targets[k] = j["stat_targets"][k].get<int>();
                }
            } else if (tc.goal_mode == GoalMode::CustomWeights) {
                if (err_out) *err_out = ctx + " (" + tc.case_id + ") custom_weights requires length 5 stat_targets";
                return false;
            }
            tc.stratum_blue = j.value("stratum_blue", std::string("unspecified"));
            tc.stratum_difficulty = j.value("stratum_difficulty", std::string("unspecified"));

            if (tc.goal_mode == GoalMode::Rating) mode_a_out.push_back(std::move(tc));
            else mode_b_out.push_back(std::move(tc));
        }
    } catch (const std::exception& e) {
        if (err_out) *err_out = std::string("Failed to parse eval manifest fields: ") + e.what();
        return false;
    }
    if (mode_a_out.empty() && mode_b_out.empty()) {
        if (err_out) *err_out = "Eval manifest contains no cases";
        return false;
    }
    return true;
}

template <ScenarioConcept Scenario>
double play_random_game(const GameDatabase& db, const GoalConfig& goal, const EvalCase& tc) {
    Rng rng(tc.seed);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_eval_case_game<Scenario>(s, extra, db, rng, tc);
    typename Scenario::ActionList actions;
    while (!Scenario::is_terminal(s, extra)) {
        Scenario::legal_actions(s, extra, db, actions);
        const Action a = actions[rng.next_int(static_cast<int>(actions.size()))];
        Scenario::step(s, extra, a, db, rng);
    }
    return evaluate_final_score(s, goal, db);
}

template <ScenarioConcept Scenario>
double play_heuristic_game(const GameDatabase& db, const GoalConfig& goal, const EvalCase& tc) {
    Rng rng(tc.seed);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_eval_case_game<Scenario>(s, extra, db, rng, tc);
    return HeuristicPolicy<Scenario>::rollout_to_end(s, extra, goal, db, rng).score;
}

template <ScenarioConcept Scenario>
GamePlayResult play_mcts_game(
    const GameDatabase& db,
    const GoalConfig& goal,
    int sims,
    int time_budget_ms,
    int threads,
    int max_depth,
    const EvalCase& tc) {
    Rng rng(tc.seed);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_eval_case_game<Scenario>(s, extra, db, rng, tc);
    SearchConfig cfg;
    cfg.time_budget_ms = time_budget_ms;
    cfg.max_simulations = sims;
    cfg.num_threads = threads;
    cfg.max_depth = max_depth;

    double sum_sims = 0.0;
    int turns = 0;
    while (!Scenario::is_terminal(s, extra)) {
        cfg.seed = rng.next_u64();
        const SearchResult res = StochasticMcts<Scenario>::search(s, extra, goal, cfg, db);
        sum_sims += static_cast<double>(res.simulations_run);
        ++turns;
        Scenario::step(s, extra, res.best_action, db, rng);
    }
    return {
        evaluate_final_score(s, goal, db),
        (turns > 0) ? (sum_sims / static_cast<double>(turns)) : 0.0,
        turns
    };
}

template <ScenarioConcept Scenario>
GamePlayResult play_nn_mcts_game(
    const GameDatabase& db,
    const GoalConfig& goal,
    int sims,
    int time_budget_ms,
    int threads,
    int max_depth,
    int leaf_batch,
    const EvalCase& tc,
    const IUafEvaluator* eval,
    double c_puct = 2.5,
    uint8_t root_select_by_visits = 1,
    double fpu_reduction = 0.8,
    double pw_c = 0.8,
    double pw_alpha = 0.35,
    uint8_t use_afterstate = 0) {
    Rng rng(tc.seed);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_eval_case_game<Scenario>(s, extra, db, rng, tc);
    SearchConfig cfg;
    cfg.time_budget_ms = time_budget_ms;
    cfg.max_simulations = sims;
    cfg.num_threads = threads;
    cfg.max_depth = max_depth;
    cfg.nn_leaf_batch_size = leaf_batch;
    cfg.c_puct = c_puct;
    cfg.fpu_reduction = fpu_reduction;
    cfg.pw_c = pw_c;
    cfg.pw_alpha = pw_alpha;
    cfg.root_select_by_visits = root_select_by_visits;
    cfg.use_afterstate = use_afterstate;

    double sum_sims = 0.0;
    int turns = 0;
    while (!Scenario::is_terminal(s, extra)) {
        cfg.seed = rng.next_u64();
        const SearchResult res = StochasticMcts<Scenario>::search_with_nn(s, extra, goal, cfg, db, eval);
        sum_sims += static_cast<double>(res.simulations_run);
        ++turns;
        Scenario::step(s, extra, res.best_action, db, rng);
    }
    return {
        evaluate_final_score(s, goal, db),
        (turns > 0) ? (sum_sims / static_cast<double>(turns)) : 0.0,
        turns
    };
}

template <ScenarioConcept Scenario>
int cmd_trace_scenario(
    const char* label,
    const GameDatabase& db,
    int sims,
    int threads,
    uint64_t seed,
    GoalMode goal_mode,
    const IUafEvaluator* eval,
    double c_puct = 2.5,
    uint8_t root_select_by_visits = 1,
    double fpu_reduction = 0.8,
    double pw_c = 0.8,
    double pw_alpha = 0.35,
    int max_depth_override = -1,
    uint8_t use_afterstate = 0) {
    GoalConfig goal;
    goal.mode = goal_mode;
    if (goal_mode == GoalMode::CustomWeights) {
        if constexpr (std::is_same_v<Scenario, UafScenario>) {
            goal.stat_targets = {1650, 1100, 1250, 1150, 1200};
        }
    }
    Rng rng(seed);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_sample_scenario_game<Scenario>(s, extra, db, rng);

    SearchConfig cfg;
    cfg.time_budget_ms = 0;
    cfg.max_simulations = std::max(0, sims);
    cfg.num_threads = threads;
    cfg.max_depth = (max_depth_override >= 1) ? max_depth_override : 6;
    cfg.nn_leaf_batch_size = (eval && eval->is_ready() && sims > 0) ? 4 : 1;
    cfg.c_puct = c_puct;
    cfg.fpu_reduction = fpu_reduction;
    cfg.pw_c = pw_c;
    cfg.pw_alpha = pw_alpha;
    cfg.root_select_by_visits = root_select_by_visits;
    cfg.use_afterstate = use_afterstate;

    const char* mode_label = (goal_mode == GoalMode::CustomWeights) ? "custom" : "rating";
    const double score_center = ScenarioNnTraits<Scenario>::supported
        ? uaf_score_center(goal)
        : 0.0;
    const double score_scale = ScenarioNnTraits<Scenario>::supported
        ? ScenarioNnTraits<Scenario>::score_scale(goal)
        : 1.0;

    std::cout << "=== " << label << " Trace (mode=" << mode_label
              << ", sims=" << sims << ", threads=" << threads
              << ", seed=" << seed
              << ", use_afterstate=" << static_cast<int>(cfg.use_afterstate)
              << ", nn=" << (eval && eval->is_ready() ? eval->backend_name() : "none") << ") ===\n";
    while (!Scenario::is_terminal(s, extra)) {
        cfg.seed = rng.next_u64();
        const SearchResult res = StochasticMcts<Scenario>::search_with_nn(s, extra, goal, cfg, db, eval);
        std::cout << "T" << std::setw(2) << static_cast<int>(s.turn)
                  << " E=" << std::setw(3) << static_cast<int>(s.energy)
                  << " M=" << static_cast<int>(s.mood)
                  << " Spd=" << internal_to_raw_stat(s.stats[0])
                  << " Pt=" << s.skill_pt
                  << " -> " << std::setw(14) << action_to_string(res.best_action) << " |";
        const std::size_t show = std::min<std::size_t>(4, res.candidates.size());
        for (std::size_t i = 0; i < show; ++i) {
            const auto& c = res.candidates[i];
            std::cout << " " << action_to_string(c.action)
                      << "(p=" << std::fixed << std::setprecision(2) << c.policy_prior
                      << ",v=" << c.visits
                      << ",q=" << std::setprecision(0) << c.score_mean
                      << ",s=" << c.score_std;
            if constexpr (ScenarioNnTraits<Scenario>::supported) {
                const double mu_n = (c.score_mean - score_center) / score_scale;
                const double sg_n = c.score_std / score_scale;
                std::cout << ",vn=" << std::setprecision(2) << mu_n << "±" << sg_n;
            }
            std::cout << ")";
        }
        std::cout << "\n";
        Scenario::step(s, extra, res.best_action, db, rng);
    }
    const double final_score = evaluate_final_score(s, goal, db);
    std::cout << "Final Score (" << mode_label << "): " << std::fixed << std::setprecision(1) << final_score
              << " | Stats: [" << internal_to_raw_stat(s.stats[0]) << ","
              << internal_to_raw_stat(s.stats[1]) << ","
              << internal_to_raw_stat(s.stats[2]) << ","
              << internal_to_raw_stat(s.stats[3]) << ","
              << internal_to_raw_stat(s.stats[4]) << "] Pt=" << s.skill_pt << "\n";
    return 0;
}

struct EvalArmSpec {
    std::string name;
    std::string display_label;
    std::string model_path;
    const IUafEvaluator* eval = nullptr;
};

struct CompareOptions {
    int games = 100;
    bool games_specified = false;
    int sims = 512;
    int time_budget_ms = 0;
    int threads = 1;
    int threads_per_game = 1;
    int max_depth = 6;
    int leaf_batch = 8;
    double c_puct = 2.5;
    double fpu_reduction = 0.8;
    double pw_c = 0.8;
    double pw_alpha = 0.35;
    uint8_t root_select_by_visits = 1;
    uint8_t use_afterstate = 0;
    bool skip_baselines = false;
    std::string scenario = "uaf";
    std::string eval_manifest_path;
    std::string eval_out_path;
};

std::vector<EvalCase> build_track_a_cases(int games, int mode_idx) {
    std::vector<EvalCase> out;
    out.reserve(static_cast<std::size_t>(games));
    for (int g = 0; g < games; ++g) {
        EvalCase tc;
        tc.case_id = (mode_idx == 0 ? "TA_A_" : "TA_B_") + std::to_string(g);
        tc.seed = 10000ULL + static_cast<uint64_t>(g) * 97ULL + static_cast<uint64_t>(mode_idx) * 100000ULL;
        tc.goal_mode = (mode_idx == 0) ? GoalMode::Rating : GoalMode::CustomWeights;
        tc.uma_id = kSampleUmaId;
        tc.uma_stars = 3;
        tc.card_ids = kUafSampleDeck;
        tc.card_lbs = kSampleLbs;
        tc.inheritance_blue = {9, 0, 9, 0, 0};
        tc.inheritance_extra = {30, 20, 30, 10, 10, 100};
        tc.stat_targets = {1650, 1100, 1250, 1150, 1200};
        tc.stratum_blue = "fixed_template";
        tc.stratum_difficulty = "normal";
        out.push_back(std::move(tc));
    }
    return out;
}

template <ScenarioConcept Scenario>
int cmd_compare_scenario(
    const char* label,
    const GameDatabase& db,
    const CompareOptions& opts,
    const std::vector<EvalArmSpec>& arms,
    const std::vector<EvalCase>& track_b_mode_a,
    const std::vector<EvalCase>& track_b_mode_b) {
    const bool is_track_b = !opts.eval_manifest_path.empty();
    const int threads_per_game = std::max(1, opts.threads_per_game);
    const int max_workers = std::max(1, opts.threads / threads_per_game);
    const int leaf_batch = std::max(1, opts.leaf_batch);
    const int max_depth = std::max(1, opts.max_depth);

    auto find_arm_idx = [&](const std::string& name) -> int {
        for (std::size_t i = 0; i < arms.size(); ++i) {
            if (arms[i].name == name) return static_cast<int>(i);
        }
        return -1;
    };
    const int idx_baseline = find_arm_idx("baseline");
    const int idx_fp32 = find_arm_idx("fp32");
    const int idx_high = find_arm_idx("high");
    const int idx_bal = find_arm_idx("balanced");

    std::cout << "=== " << label << " Policy Comparison (track=" << (is_track_b ? "B-manifest" : "A-fixed")
              << ", sims=" << opts.sims
              << ", time_budget_ms=" << opts.time_budget_ms
              << ", max_depth=" << max_depth
              << ", leaf_batch=" << leaf_batch
              << ", threads_per_game=" << threads_per_game
              << ", workers=" << max_workers
              << ", c_puct=" << opts.c_puct
              << ", fpu=" << opts.fpu_reduction
              << ", pw=" << opts.pw_c << "/" << opts.pw_alpha
              << ", root_select=" << (opts.root_select_by_visits ? "visits" : "lcb")
              << ", use_afterstate=" << static_cast<int>(opts.use_afterstate) << ") ===\n";
    if (is_track_b) {
        std::cout << "Manifest: " << opts.eval_manifest_path << "\n";
    }
    for (const auto& arm : arms) {
        std::cout << "  Arm [" << arm.name << "] (" << arm.display_label << ")"
                  << " backend=" << arm.eval->backend_name()
                  << " model=" << arm.model_path << "\n";
    }

    nlohmann::json report;
    report["schema_version"] = "v0.2.0-eval-report-v1";
    report["track"] = is_track_b ? "B" : "A";
    report["scenario"] = opts.scenario;
    report["manifest_path"] = opts.eval_manifest_path;
    report["config"] = {
        {"games_requested", opts.games_specified ? opts.games : -1},
        {"sims", opts.sims},
        {"time_budget_ms", opts.time_budget_ms},
        {"max_depth", max_depth},
        {"leaf_batch", leaf_batch},
        {"threads_per_game", threads_per_game},
        {"workers", max_workers},
        {"c_puct", opts.c_puct},
        {"fpu_reduction", opts.fpu_reduction},
        {"pw_c", opts.pw_c},
        {"pw_alpha", opts.pw_alpha},
        {"root_select", opts.root_select_by_visits ? "visits" : "lcb"},
        {"use_afterstate", opts.use_afterstate != 0},
        {"skip_baselines", opts.skip_baselines}
    };
    report["models"] = nlohmann::json::object();
    for (const auto& arm : arms) {
        report["models"][arm.name] = {
            {"path", arm.model_path},
            {"backend", std::string(arm.eval->backend_name())}
        };
    }
    report["modes"] = nlohmann::json::object();

    auto print_paired_line = [](const std::string& tag, const PairedStats& ps) {
        std::cout << std::fixed << std::setprecision(1)
                  << "    " << tag << ": n=" << ps.n
                  << " diff=" << std::showpos << ps.diff_mean << std::noshowpos
                  << " +/- " << ps.diff_se
                  << " lcb95=" << std::showpos << ps.lcb95 << std::noshowpos << "\n";
    };

    auto eval_strata = [&](
        const std::vector<EvalCase>& cases,
        const std::vector<double>& a,
        const std::vector<double>& b,
        const std::string& key_name,
        nlohmann::json& out_json,
        nlohmann::json& out_worst) {
        std::map<std::string, std::pair<std::vector<double>, std::vector<double>>> by_blue;
        std::map<std::string, std::pair<std::vector<double>, std::vector<double>>> by_diff;
        for (std::size_t i = 0; i < cases.size(); ++i) {
            by_blue[cases[i].stratum_blue].first.push_back(a[i]);
            by_blue[cases[i].stratum_blue].second.push_back(b[i]);
            by_diff[cases[i].stratum_difficulty].first.push_back(a[i]);
            by_diff[cases[i].stratum_difficulty].second.push_back(b[i]);
        }
        bool has_worst = false;
        std::string worst_dim;
        std::string worst_name;
        PairedStats worst_ps;
        auto consider = [&](const std::string& dim, const std::string& name, const PairedStats& ps) {
            if (ps.n == 0) return;
            if (!has_worst || ps.diff_mean < worst_ps.diff_mean) {
                has_worst = true;
                worst_dim = dim;
                worst_name = name;
                worst_ps = ps;
            }
        };

        out_json["by_blue"][key_name] = nlohmann::json::object();
        for (const auto& [name, vecs] : by_blue) {
            const PairedStats ps = compute_paired_stats(vecs.first, vecs.second);
            out_json["by_blue"][key_name][name] = paired_stats_to_json(ps);
            consider("blue", name, ps);
        }
        out_json["by_difficulty"][key_name] = nlohmann::json::object();
        for (const auto& [name, vecs] : by_diff) {
            const PairedStats ps = compute_paired_stats(vecs.first, vecs.second);
            out_json["by_difficulty"][key_name][name] = paired_stats_to_json(ps);
            consider("difficulty", name, ps);
        }
        if (has_worst) {
            nlohmann::json wj = paired_stats_to_json(worst_ps);
            wj["dimension"] = worst_dim;
            wj["name"] = worst_name;
            out_worst[key_name] = wj;
            std::cout << std::fixed << std::setprecision(1)
                      << "      Strata [" << key_name << "]:";
            for (const auto& [name, vecs] : by_blue) {
                const PairedStats ps = compute_paired_stats(vecs.first, vecs.second);
                std::cout << " blue=" << name << "(n=" << ps.n << ",d="
                          << std::showpos << ps.diff_mean << std::noshowpos << "±" << ps.diff_se << ")";
            }
            for (const auto& [name, vecs] : by_diff) {
                const PairedStats ps = compute_paired_stats(vecs.first, vecs.second);
                std::cout << " diff=" << name << "(n=" << ps.n << ",d="
                          << std::showpos << ps.diff_mean << std::noshowpos << "±" << ps.diff_se << ")";
            }
            std::cout << " | worst=" << worst_dim << ":" << worst_name
                      << "(n=" << worst_ps.n
                      << ",d=" << std::showpos << worst_ps.diff_mean << std::noshowpos
                      << "±" << worst_ps.diff_se
                      << ",lcb95=" << std::showpos << worst_ps.lcb95 << std::noshowpos << ")\n";
        }
    };

    for (int m = 0; m < 2; ++m) {
        std::vector<EvalCase> cases;
        if (is_track_b) {
            const auto& src = (m == 0) ? track_b_mode_a : track_b_mode_b;
            const std::size_t limit = opts.games_specified
                ? std::min<std::size_t>(src.size(), static_cast<std::size_t>(opts.games))
                : src.size();
            cases.assign(src.begin(), src.begin() + static_cast<std::ptrdiff_t>(limit));
        } else {
            cases = build_track_a_cases(opts.games, m);
        }
        if (cases.empty()) continue;

        const std::size_t n_cases = cases.size();
        const int workers = std::min<int>(static_cast<int>(n_cases), max_workers);
        const char* mode_key = (m == 0) ? "rating" : "custom_weights";
        const char* mode_header = (m == 0) ? "[Mode A: Rating]" : "[Mode B: CustomWeights]";

        std::vector<double> g_rand(opts.skip_baselines ? 0 : n_cases, 0.0);
        std::vector<double> g_heur(opts.skip_baselines ? 0 : n_cases, 0.0);
        std::vector<double> g_mcts(opts.skip_baselines ? 0 : n_cases, 0.0);
        std::vector<double> g_mcts_sims(opts.skip_baselines ? 0 : n_cases, 0.0);

        const std::size_t n_arms = arms.size();
        std::vector<std::vector<double>> g_score(n_arms, std::vector<double>(n_cases, 0.0));
        std::vector<std::vector<double>> g_score_0s(n_arms, std::vector<double>(n_cases, 0.0));
        std::vector<std::vector<double>> g_avg_sims(n_arms, std::vector<double>(n_cases, 0.0));
        std::vector<std::vector<int>> g_turns(n_arms, std::vector<int>(n_cases, 0));

        auto run_parallel = [&](auto&& fn) {
            std::atomic<std::size_t> next_g{0};
            auto worker = [&]() {
                while (true) {
                    const std::size_t g = next_g.fetch_add(1, std::memory_order_relaxed);
                    if (g >= n_cases) break;
                    fn(g);
                }
            };
            if (workers <= 1) {
                worker();
            } else {
                std::vector<std::thread> pool;
                pool.reserve(static_cast<std::size_t>(workers));
                for (int t = 0; t < workers; ++t) pool.emplace_back(worker);
                for (auto& th : pool) th.join();
            }
        };

        auto make_goal = [&](const EvalCase& tc) {
            GoalConfig goal;
            goal.mode = tc.goal_mode;
            if (tc.goal_mode == GoalMode::CustomWeights) {
                if constexpr (std::is_same_v<Scenario, UafScenario>) {
                    goal.stat_targets = tc.stat_targets;
                }
            }
            return goal;
        };

        // Run baselines and each arm in separate passes to avoid cross-arm GPU/CPU contention.
        if (!opts.skip_baselines) {
            run_parallel([&](std::size_t g) {
                const EvalCase& tc = cases[g];
                const GoalConfig goal = make_goal(tc);
                g_rand[g] = play_random_game<Scenario>(db, goal, tc);
                g_heur[g] = play_heuristic_game<Scenario>(db, goal, tc);
                const GamePlayResult mr = play_mcts_game<Scenario>(
                    db, goal, opts.sims, opts.time_budget_ms, threads_per_game, max_depth, tc);
                g_mcts[g] = mr.score;
                g_mcts_sims[g] = mr.avg_sims;
            });
        }
        for (std::size_t a = 0; a < n_arms; ++a) {
            run_parallel([&](std::size_t g) {
                const EvalCase& tc = cases[g];
                const GoalConfig goal = make_goal(tc);
                const GamePlayResult sr = play_nn_mcts_game<Scenario>(
                    db, goal, opts.sims, opts.time_budget_ms, threads_per_game, max_depth, leaf_batch,
                    tc, arms[a].eval, opts.c_puct, opts.root_select_by_visits,
                    opts.fpu_reduction, opts.pw_c, opts.pw_alpha, opts.use_afterstate);
                g_score[a][g] = sr.score;
                g_avg_sims[a][g] = sr.avg_sims;
                g_turns[a][g] = sr.turns;
            });
            run_parallel([&](std::size_t g) {
                const EvalCase& tc = cases[g];
                const GoalConfig goal = make_goal(tc);
                const GamePlayResult dr = play_nn_mcts_game<Scenario>(
                    db, goal, 0, 0, 1, 1, 1,
                    tc, arms[a].eval, opts.c_puct, opts.root_select_by_visits,
                    opts.fpu_reduction, opts.pw_c, opts.pw_alpha, opts.use_afterstate);
                g_score_0s[a][g] = dr.score;
            });
        }

        auto mean_of = [](const std::vector<double>& v) -> double {
            if (v.empty()) return 0.0;
            double s = 0.0;
            for (double x : v) s += x;
            return s / static_cast<double>(v.size());
        };

        nlohmann::json mode_json;
        mode_json["num_cases"] = n_cases;

        std::cout << std::fixed << std::setprecision(1)
                  << mode_header << " n=" << n_cases << " | ";
        if (!opts.skip_baselines) {
            const double r_mean = mean_of(g_rand);
            const double h_mean = mean_of(g_heur);
            const double m_mean = mean_of(g_mcts);
            const double m_sims = mean_of(g_mcts_sims);
            std::cout << "Random=" << r_mean
                      << " | Heuristic=" << h_mean
                      << " | PureMCTS=" << m_mean << "(sims=" << m_sims << ")";
            mode_json["baselines"] = {
                {"random_mean", r_mean},
                {"heuristic_mean", h_mean},
                {"pure_mcts_mean", m_mean},
                {"pure_mcts_avg_sims", m_sims}
            };
        } else {
            std::cout << "Baselines=skipped";
            mode_json["baselines"] = nullptr;
        }
        std::cout << "\n";

        // Q1: dSearch (search vs 0S) for each arm
        mode_json["arms"] = nlohmann::json::object();
        if (n_arms > 0) {
            std::cout << "  [Q1 dSearch]\n";
        }
        for (std::size_t a = 0; a < n_arms; ++a) {
            const PairedStats ds = compute_paired_stats(g_score[a], g_score_0s[a]);
            const double avg_sims = mean_of(g_avg_sims[a]);
            std::cout << std::fixed << std::setprecision(1)
                      << "    " << arms[a].display_label << "=" << ds.mean_a
                      << " | " << arms[a].display_label << "-0S=" << ds.mean_b
                      << " | avg_sims=" << avg_sims
                      << " | dSearch=" << std::showpos << ds.diff_mean << std::noshowpos
                      << " +/- " << ds.diff_se
                      << " lcb95=" << std::showpos << ds.lcb95 << std::noshowpos << "\n";
            mode_json["arms"][arms[a].name] = {
                {"mean", ds.mean_a},
                {"mean_0s", ds.mean_b},
                {"avg_sims", avg_sims},
                {"dSearch", paired_stats_to_json(ds)}
            };
        }

        nlohmann::json strata_json = {
            {"by_blue", nlohmann::json::object()},
            {"by_difficulty", nlohmann::json::object()}
        };
        nlohmann::json worst_json = {
            {"dSearch", nlohmann::json::object()},
            {"dVersion", nlohmann::json::object()},
            {"dTier", nlohmann::json::object()}
        };

        // Q2: dVersion (candidate vs baseline)
        mode_json["dVersion"] = nlohmann::json::object();
        if (idx_baseline >= 0) {
            bool printed_hdr = false;
            for (std::size_t a = 0; a < n_arms; ++a) {
                if (static_cast<int>(a) == idx_baseline) continue;
                if (!printed_hdr) {
                    std::cout << "  [Q2 dVersion vs baseline]\n";
                    printed_hdr = true;
                }
                const std::string key = arms[a].name + "_vs_baseline";
                const PairedStats dv = compute_paired_stats(g_score[a], g_score[idx_baseline]);
                print_paired_line(key, dv);
                mode_json["dVersion"][key] = paired_stats_to_json(dv);
                if (is_track_b) {
                    eval_strata(cases, g_score[a], g_score[idx_baseline], key, strata_json, worst_json["dVersion"]);
                }
            }
        }

        // Q3: dTier (quantized arms vs fp32)
        mode_json["dTier"] = nlohmann::json::object();
        if (idx_fp32 >= 0 && (idx_high >= 0 || idx_bal >= 0)) {
            std::cout << "  [Q3 dTier vs fp32]\n";
            if (idx_high >= 0) {
                const PairedStats dt = compute_paired_stats(g_score[idx_high], g_score[idx_fp32]);
                print_paired_line("high_vs_fp32", dt);
                mode_json["dTier"]["high_vs_fp32"] = paired_stats_to_json(dt);
                if (is_track_b) {
                    eval_strata(cases, g_score[idx_high], g_score[idx_fp32], "high_vs_fp32", strata_json, worst_json["dTier"]);
                }
            }
            if (idx_bal >= 0) {
                const PairedStats dt = compute_paired_stats(g_score[idx_bal], g_score[idx_fp32]);
                print_paired_line("balanced_vs_fp32", dt);
                mode_json["dTier"]["balanced_vs_fp32"] = paired_stats_to_json(dt);
                if (is_track_b) {
                    eval_strata(cases, g_score[idx_bal], g_score[idx_fp32], "balanced_vs_fp32", strata_json, worst_json["dTier"]);
                }
            }
        } else if (idx_high >= 0 && idx_bal >= 0) {
            std::cout << "  [Q3 dTier (balanced vs high; no --model-fp32 provided)]\n";
            const PairedStats dt = compute_paired_stats(g_score[idx_bal], g_score[idx_high]);
            print_paired_line("balanced_vs_high", dt);
            mode_json["dTier"]["balanced_vs_high"] = paired_stats_to_json(dt);
            if (is_track_b) {
                eval_strata(cases, g_score[idx_bal], g_score[idx_high], "balanced_vs_high", strata_json, worst_json["dTier"]);
            }
        }

        // Track B per-stratum absolute mean breakdown even when no baseline/pair comparison is requested
        if (is_track_b && mode_json["dVersion"].empty() && mode_json["dTier"].empty() && n_arms > 0) {
            std::cout << "  [Strata dSearch]\n";
            for (std::size_t a = 0; a < n_arms; ++a) {
                eval_strata(cases, g_score[a], g_score_0s[a], arms[a].name + "_dSearch", strata_json, worst_json["dSearch"]);
            }
        }

        mode_json["strata"] = std::move(strata_json);
        mode_json["worst_stratum"] = std::move(worst_json);

        nlohmann::json cases_json = nlohmann::json::array();
        for (std::size_t g = 0; g < n_cases; ++g) {
            const EvalCase& tc = cases[g];
            nlohmann::json cj = {
                {"case_id", tc.case_id},
                {"seed", tc.seed},
                {"goal_mode", mode_key},
                {"uma_id", tc.uma_id},
                {"uma_stars", tc.uma_stars},
                {"stratum_blue", tc.stratum_blue},
                {"stratum_difficulty", tc.stratum_difficulty},
                {"arms", nlohmann::json::object()}
            };
            if (!opts.skip_baselines) {
                cj["baselines"] = {
                    {"random", g_rand[g]},
                    {"heuristic", g_heur[g]},
                    {"pure_mcts", g_mcts[g]},
                    {"pure_mcts_avg_sims", g_mcts_sims[g]}
                };
            }
            for (std::size_t a = 0; a < n_arms; ++a) {
                cj["arms"][arms[a].name] = {
                    {"score", g_score[a][g]},
                    {"score_0s", g_score_0s[a][g]},
                    {"avg_sims", g_avg_sims[a][g]},
                    {"turns", g_turns[a][g]}
                };
            }
            cases_json.push_back(std::move(cj));
        }
        mode_json["cases"] = std::move(cases_json);
        report["modes"][mode_key] = std::move(mode_json);
    }

    if (!opts.eval_out_path.empty()) {
        const std::filesystem::path out_p(opts.eval_out_path);
        if (out_p.has_parent_path()) {
            std::filesystem::create_directories(out_p.parent_path());
        }
        std::ofstream ofs(out_p);
        if (!ofs) {
            std::cerr << "Error: failed to write --eval-out file: " << opts.eval_out_path << "\n";
            return 1;
        }
        ofs << report.dump(2) << "\n";
        std::cout << "Saved eval report JSON: " << opts.eval_out_path << "\n";
    }
    return 0;
}

int cmd_infer_sample(const GameDatabase& db, const std::string& scenario) {
    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg);

    auto run_one = [&](const std::string& key) -> int {
        auto engine = reg.create(key);
        if (!engine) {
            std::cerr << "Failed to resolve engine from registry: " << key << "\n";
            return 1;
        }

        nlohmann::json turn_req;
        if (key == "uaf") {
            turn_req = {
                {"protocol_version", "2.1"},
                {"scenario", "uaf"},
                {"search_config", {
                    {"time_budget_ms", 250},
                    {"max_simulations", 1024},
                    {"num_threads", 4},
                    {"risk_lambda", 0.3}
                }},
                {"goal", {
                    {"mode", "custom_weights"},
                    {"stat_targets", {1650, 1100, 1250, 1150, 1200}},
                    {"weights_below_target", {1.0, 1.2, 1.0, 0.85, 0.9}},
                    {"weights_above_target", {0.25, 0.15, 0.2, 0.15, 0.15}},
                    {"skill_pt_weight", 0.45}
                }},
                {"uma", {
                    {"uma_id", kSampleUmaId},
                    {"uma_stars", 3},
                    {"growth_rates", {20, 0, 10, 0, 0}},
                    {"inheritance_expectation", {{"stats", {65, 45, 50, 20, 30}}, {"skill_pt", 110}}}
                }},
                {"state", {
                    {"turn", 34},
                    {"stats", {820, 560, 640, 510, 610}},
                    {"skill_pt", 1120},
                    {"energy", 58},
                    {"max_energy", 104},
                    {"mood", 4},
                    {"fans", 42000},
                    {"statuses", {"charming"}},
                    {"friend_outing_unlocked", true},
                    {"friend_outing_step", 2},
                    {"deck", {
                        {{"card_id", 30161}, {"lb", 4}, {"bond", 85}, {"chain_step", 2}},
                        {{"card_id", 30186}, {"lb", 4}, {"bond", 85}, {"chain_step", 2}},
                        {{"card_id", 30183}, {"lb", 4}, {"bond", 80}, {"chain_step", 1}},
                        {{"card_id", 30187}, {"lb", 4}, {"bond", 85}, {"chain_step", 2}},
                        {{"card_id", 30172}, {"lb", 4}, {"bond", 80}, {"chain_step", 1}},
                        {{"card_id", 30188}, {"lb", 4}, {"bond", 85}, {"chain_step", 2}}
                    }},
                    {"training_distribution", {
                        {"speed",   {{"cards", {0, 1}}, {"npcs", {"director"}}, {"hint_cards", {0}}}},
                        {"stamina", {{"cards", {}},     {"npcs", {}},           {"hint_cards", {}}}},
                        {"power",   {{"cards", {2, 5}}, {"npcs", {}},           {"hint_cards", {}}}},
                        {"guts",    {{"cards", {3}},    {"npcs", {"reporter"}}, {"hint_cards", {3}}}},
                        {"wit",     {{"cards", {4}},    {"npcs", {}},           {"hint_cards", {}}}}
                    }},
                    {"scenario_extra", {
                        {"turn_facility_colors", {"blue", "red", "yellow", "blue", "red"}},
                        {"uaf_levels", {
                            {"blue",   {22, 18, 25, 19, 20}},
                            {"red",    {24, 21, 18, 20, 22}},
                            {"yellow", {20, 19, 21, 23, 18}}
                        }},
                        {"consultations_left", 2},
                        {"heat_counters", {{"blue", 2}, {"red", 3}, {"yellow", 1}}}
                    }}
                }}
            };
        } else {
            turn_req = {
                {"protocol_version", "2.1"},
                {"scenario", "ura"},
                {"search_config", {
                    {"time_budget_ms", 250},
                    {"max_simulations", 1024},
                    {"num_threads", 4},
                    {"risk_lambda", 0.3}
                }},
                {"goal", {
                    {"mode", "custom_weights"},
                    {"stat_targets", {1350, 950, 1150, 950, 1100}},
                    {"weights_below_target", {1.0, 1.1, 1.0, 0.85, 0.9}},
                    {"weights_above_target", {0.25, 0.15, 0.2, 0.15, 0.15}},
                    {"skill_pt_weight", 0.45}
                }},
                {"uma", {{"uma_id", kSampleUmaId}, {"uma_stars", 3}}},
                {"state", {
                    {"turn", 28},
                    {"stats", {620, 480, 540, 410, 510}},
                    {"skill_pt", 680},
                    {"energy", 62},
                    {"max_energy", 104},
                    {"mood", 4},
                    {"fans", 45000},
                    {"statuses", {"charming"}},
                    {"facility_levels", {3, 2, 3, 1, 2}},
                    {"friend_outing_unlocked", true},
                    {"friend_outing_step", 1},
                    {"deck", {
                        {{"card_id", 30028}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30107}, {"lb", 4}, {"bond", 80}},
                        {{"card_id", 30021}, {"lb", 4}, {"bond", 75}},
                        {{"card_id", 30016}, {"lb", 4}, {"bond", 70}},
                        {{"card_id", 30024}, {"lb", 4}, {"bond", 75}},
                        {{"card_id", 30010}, {"lb", 4}, {"bond", 80}}
                    }}
                }}
            };
        }

        const nlohmann::json turn_resp = engine->infer_turn(turn_req, db);

        nlohmann::json event_req = turn_req;
        event_req["event_context"] = {
            {"event_id", key == "uaf" ? "evt_support_30188_chain_2" : "evt_sample_choice"},
            {"options", {
                {
                    {"index", 0},
                    {"label", "选项一（高属性+体力）"},
                    {"outcomes", {{
                        {"prob", 1.0},
                        {"stats", {25, 0, 15, 0, 0}},
                        {"energy", 20},
                        {"mood", 1},
                        {"skill_pt", 20},
                        {"bond", 5}
                    }}}
                },
                {
                    {"index", 1},
                    {"label", "选项二（少量属性-体力）"},
                    {"outcomes", {{
                        {"prob", 1.0},
                        {"stats", {0, 0, 0, 5, 0}},
                        {"energy", -15},
                        {"mood", 0},
                        {"skill_pt", 10},
                        {"bond", 0}
                    }}}
                }
            }}
        };

        const nlohmann::json event_resp = engine->infer_event(event_req, db);
        const nlohmann::json combined = {
            {"turn_inference", turn_resp},
            {"event_inference", event_resp}
        };
        std::cout << combined.dump(2) << "\n";
        return 0;
    };

    if (scenario == "all") {
        return run_one("ura") | run_one("uaf");
    }
    return run_one(scenario);
}

std::atomic<bool> g_serve_stop_requested{false};

void handle_serve_signal(int /*sig*/) {
    g_serve_stop_requested.store(true, std::memory_order_release);
}

bool parse_backend_pref_strict(const std::string& name, OnnxBackendPref& out) {
    if (name == "auto" || name == "AUTO") { out = OnnxBackendPref::Auto; return true; }
    if (name == "cuda" || name == "CUDA") { out = OnnxBackendPref::Cuda; return true; }
    if (name == "dml" || name == "directml" || name == "DirectML") { out = OnnxBackendPref::DirectML; return true; }
    if (name == "cpu" || name == "CPU") { out = OnnxBackendPref::Cpu; return true; }
    return false;
}

OnnxBackendPref parse_backend_pref(const std::string& name) {
    OnnxBackendPref out = OnnxBackendPref::Auto;
    (void)parse_backend_pref_strict(name, out);
    return out;
}

bool is_int8_model_path(const std::string& path) {
    return path.find("int8") != std::string::npos || path.find("INT8") != std::string::npos;
}

OnnxBackendPref resolve_eval_backend_pref(
    const std::string& explicit_arm_backend,
    const std::string& global_backend,
    const std::string& model_path) {
    if (!explicit_arm_backend.empty() && explicit_arm_backend != "auto") {
        return parse_backend_pref(explicit_arm_backend);
    }
    if (is_int8_model_path(model_path)) {
        return OnnxBackendPref::Cpu;
    }
    if (!global_backend.empty() && global_backend != "auto") {
        return parse_backend_pref(global_backend);
    }
    return OnnxBackendPref::Auto;
}

std::shared_ptr<const IUafEvaluator> make_compare_eval(
    const std::string& path,
    OnnxBackendPref pref) {
    if (path.empty()) return nullptr;
    auto raw = std::make_shared<OnnxUafEvaluator>(path, pref, 1);
    if (!raw->is_ready()) {
        std::cerr << "Error: ONNX model '" << path << "' failed to load (" << raw->status_message() << ")\n";
        return nullptr;
    }
    const std::string_view bname = raw->backend_name();
    if (bname.find("CPU") != std::string_view::npos) {
        return raw;
    }
    return std::make_shared<AsyncBatchedUafEvaluator>(std::move(raw), BatchedEvalConfig{256, 300});
}

std::shared_ptr<const AsyncBatchedUafEvaluator> make_batched_onnx_eval(
    const std::string& path,
    OnnxBackendPref pref,
    int intra_op_threads,
    int max_batch,
    int max_wait_us) {
    if (path.empty()) return nullptr;
    auto raw = std::make_shared<OnnxUafEvaluator>(path, pref, intra_op_threads);
    if (!raw->is_ready()) {
        std::cerr << "Warning: ONNX model '" << path << "' not active (" << raw->status_message() << ")\n";
        return nullptr;
    }
    return std::make_shared<AsyncBatchedUafEvaluator>(std::move(raw), BatchedEvalConfig{max_batch, max_wait_us});
}

int cmd_serve(
    const GameDatabase& db,
    const std::string& host,
    uint16_t port,
    const std::string& profile,
    const std::string& model_single,
    const std::string& model_high_arg,
    const std::string& model_balanced_arg) {
    const HardwareProbeInfo hw = probe_hardware_info();
    PerformanceProfile requested = PerformanceProfile::Auto;
    (void)parse_performance_profile(profile, requested);
    const PerformanceProfile resolved = resolve_performance_profile(requested, hw.logical_cores, hw.has_dml_gpu);

    std::string uaf_high_path = model_high_arg;
    std::string uaf_bal_path = model_balanced_arg;
    if (!model_single.empty()) {
        if (resolved == PerformanceProfile::High && uaf_high_path.empty()) uaf_high_path = model_single;
        else if (resolved == PerformanceProfile::Balanced && uaf_bal_path.empty()) uaf_bal_path = model_single;
    }

    const int bal_intra = std::clamp(static_cast<int>(hw.logical_cores) / 2, 1, 4);
    auto uaf_high_eval = make_batched_onnx_eval(uaf_high_path, OnnxBackendPref::Auto, 1, 64, 300);
    auto uaf_bal_eval = make_batched_onnx_eval(uaf_bal_path, OnnxBackendPref::Cpu, bal_intra, 16, 200);

    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg, uaf_high_eval, uaf_bal_eval);

    HttpServerConfig cfg;
    cfg.host = host;
    cfg.port = port;
    cfg.profile = profile;
    cfg.uaf_high_eval = uaf_high_eval;
    cfg.uaf_balanced_eval = uaf_bal_eval;

    HttpServer server(db, reg, cfg);
    std::string err;
    if (!server.start(&err)) {
        std::cerr << "Failed to start server: " << err << "\n";
        return 1;
    }

    g_serve_stop_requested.store(false, std::memory_order_release);
    std::signal(SIGINT, handle_serve_signal);
    std::signal(SIGTERM, handle_serve_signal);

    const nlohmann::json health = server.build_health_json();
    std::cout << "uma_engine listening on http://" << server.host() << ":" << server.bound_port()
              << " (ws://" << server.host() << ":" << server.bound_port() << "/ws"
              << ", profile=" << server.active_profile_name()
              << ", worker_threads=" << server.worker_threads()
              << ", gpu=" << (hw.gpu_name.empty() ? "none" : hw.gpu_name)
              << " (" << hw.dedicated_vram_mb << " MB)"
              << ", onnx_backend=" << health.value("onnx_backend", std::string("none"))
              << ", events=" << db.events.size() << ")\n"
              << std::flush;

    while (server.is_running() && !g_serve_stop_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    server.stop();
    return 0;
}

template <ScenarioConcept Scenario>
int cmd_bench_nn_for_scenario(
    const char* label,
    const GameDatabase& db,
    const std::string& model_high_arg,
    const std::string& model_balanced_arg) {
    const HardwareProbeInfo hw = probe_hardware_info();
    std::cout << "=== Hardware Probe (" << label << ") ===\n"
              << "Logical Cores: " << hw.logical_cores
              << " | DXGI GPU: " << (hw.gpu_name.empty() ? "none" : hw.gpu_name)
              << " (" << hw.dedicated_vram_mb << " MB)"
              << " | has_dml_gpu: " << (hw.has_dml_gpu ? "true" : "false") << "\n\n";

    Rng rng(20260401ULL);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_sample_scenario_game<Scenario>(s, extra, db, rng);
    const int mid_turns = 34;
    for (int t = 0; t < mid_turns && !Scenario::is_terminal(s, extra); ++t) {
        const Action a = HeuristicPolicy<Scenario>::pick_action(s, extra, GoalConfig{}, db, rng);
        Scenario::step(s, extra, a, db, rng);
    }
    GoalConfig goal;
    goal.mode = GoalMode::CustomWeights;
    goal.stat_targets = std::array<int, 5>{1650, 1100, 1250, 1150, 1200};

    auto run_tier = [&](const char* tier_label,
                        const std::shared_ptr<const AsyncBatchedUafEvaluator>& eval,
                        SearchConfig scfg) {
        std::cout << "[" << tier_label << "] backend=" << (eval ? eval->backend_name() : "none (pure_mcts)")
                  << " | threads=" << scfg.num_threads
                  << " | depth=" << scfg.max_depth
                  << " | leaf_batch=" << scfg.nn_leaf_batch_size
                  << " | budget_ms=" << scfg.time_budget_ms
                  << " | max_sims=" << scfg.max_simulations << "\n";

        (void)StochasticMcts<Scenario>::search_with_nn(s, extra, goal, scfg, db, eval.get());

        constexpr int kIters = 5;
        std::vector<double> latencies;
        latencies.reserve(kIters);
        double sum_sims = 0.0;
        Action last_best{};
        const BatchedEvalStats st_before = eval ? eval->stats() : BatchedEvalStats{};
        for (int i = 0; i < kIters; ++i) {
            scfg.seed = 1000ULL + static_cast<uint64_t>(i);
            const SearchResult res = StochasticMcts<Scenario>::search_with_nn(s, extra, goal, scfg, db, eval.get());
            latencies.push_back(res.latency_ms);
            sum_sims += static_cast<double>(res.simulations_run);
            last_best = res.best_action;
        }
        const BatchedEvalStats st_after = eval ? eval->stats() : BatchedEvalStats{};
        const uint64_t d_items = st_after.total_items - st_before.total_items;
        const uint64_t d_batches = st_after.total_batches - st_before.total_batches;
        const double avg_bs = (d_batches > 0) ? (static_cast<double>(d_items) / static_cast<double>(d_batches)) : 0.0;

        double sum_ms = 0.0;
        for (double v : latencies) sum_ms += v;
        std::sort(latencies.begin(), latencies.end());
        const double mean_ms = sum_ms / static_cast<double>(kIters);
        const double max_ms = latencies.back();

        std::cout << std::fixed << std::setprecision(2)
                  << "  -> mean=" << mean_ms << " ms, p95/max=" << max_ms << " ms"
                  << ", avg_sims=" << (sum_sims / static_cast<double>(kIters))
                  << ", avg_batch_size=" << avg_bs
                  << ", best=" << action_to_string(last_best) << "\n\n";
    };

    if (!model_high_arg.empty()) {
        auto high_eval = make_batched_onnx_eval(model_high_arg, OnnxBackendPref::Auto, 1, 64, 300);
        if (!high_eval) return 1;
        SearchConfig cfg;
        cfg.time_budget_ms = 250;
        cfg.max_simulations = 4096;
        cfg.num_threads = compute_worker_threads(PerformanceProfile::High, hw.logical_cores);
        cfg.max_depth = 4;
        cfg.nn_leaf_batch_size = 8;
        run_tier("High (GPU Auto FP16)", high_eval, cfg);
    }

    if (!model_balanced_arg.empty()) {
        auto bal_eval = make_batched_onnx_eval(model_balanced_arg, OnnxBackendPref::Cpu, 2, 16, 200);
        if (!bal_eval) return 1;
        SearchConfig cfg;
        cfg.time_budget_ms = 400;
        cfg.max_simulations = 2048;
        cfg.num_threads = 2;  // Simulated 4-core CPU (50% core cap)
        cfg.max_depth = 3;
        cfg.nn_leaf_batch_size = 4;
        run_tier("Balanced Sim-4Core (CPU INT8, depth=3)", bal_eval, cfg);

        SearchConfig direct_cfg = cfg;
        direct_cfg.time_budget_ms = 0;
        direct_cfg.max_simulations = 0;
        direct_cfg.num_threads = 1;
        run_tier("Balanced 0-Search Direct (CPU INT8)", bal_eval, direct_cfg);
    }
    return 0;
}

int cmd_calibrate(const GameDatabase& db, const std::string& json_path, bool json_output) {
    CalibrationReport report;
    std::string err;
    if (!Calibrator::run_from_file(json_path, db, report, &err)) {
        if (json_output) {
            std::cout << nlohmann::json({{"passed", false}, {"error", err}}).dump(2) << "\n";
        } else {
            std::cerr << "Calibration error: " << err << "\n";
        }
        return 1;
    }

    if (json_output) {
        std::cout << Calibrator::report_to_json(report).dump(2) << "\n";
    } else {
        std::cout << Calibrator::format_report_text(report);
    }
    return report.passed() ? 0 : 1;
}

int cmd_selfplay(
    const GameDatabase& db,
    const std::string& scenario,
    int games,
    int sims,
    int threads,
    uint64_t seed,
    const std::string& out_dir,
    const std::string& model_path,
    const std::string& backend_arg,
    int concurrent_games_arg,
    int eval_batch_size_arg,
    uint8_t use_afterstate) {
    SelfplayConfig cfg;
    cfg.games = games;
    cfg.sims_per_turn = sims;
    cfg.threads = threads;
    cfg.seed = seed;
    cfg.out_dir = out_dir;
    cfg.use_afterstate = use_afterstate;

    std::shared_ptr<OnnxUafEvaluator> raw_eval;
    std::shared_ptr<AsyncBatchedUafEvaluator> batched;
    const IUafEvaluator* eval_ptr = nullptr;
    if (!model_path.empty()) {
        const bool is_int8 = (model_path.find("int8") != std::string::npos ||
                              model_path.find("INT8") != std::string::npos);
        const OnnxBackendPref pref = (backend_arg == "auto")
            ? (is_int8 ? OnnxBackendPref::Cpu : OnnxBackendPref::Auto)
            : parse_backend_pref(backend_arg);
        raw_eval = std::make_shared<OnnxUafEvaluator>(model_path, pref, 1);
        if (raw_eval->is_ready()) {
            const std::string_view bname = raw_eval->backend_name();
            const bool is_cuda = (bname.find("CUDA") != std::string_view::npos);
            const bool is_cpu = (bname.find("CPU") != std::string_view::npos);
            if (is_cpu) {
                // CPU EP Run() is thread-safe and scales linearly across selfplay game threads without batch-worker contention.
                eval_ptr = raw_eval.get();
                if (concurrent_games_arg > 0) cfg.concurrent_games_per_thread = concurrent_games_arg;
                std::cout << "Selfplay NN backend: " << bname << " [parallel-cpu]\n";
            } else {
                const int eff_batch = (eval_batch_size_arg > 0)
                    ? eval_batch_size_arg
                    : (is_cuda ? 2048 : 64);
                const int eff_wait_us = is_cuda ? 250 : 300;
                if (concurrent_games_arg > 0) {
                    cfg.concurrent_games_per_thread = concurrent_games_arg;
                } else if (is_cuda) {
                    cfg.concurrent_games_per_thread = 32;
                }
                std::vector<std::shared_ptr<const IUafEvaluator>> cuda_evals;
                cuda_evals.push_back(raw_eval);
                if (is_cuda) {
                    auto raw_eval_2 = std::make_shared<OnnxUafEvaluator>(model_path, pref, 1);
                    if (raw_eval_2->is_ready()) {
                        cuda_evals.push_back(std::move(raw_eval_2));
                    }
                }
                batched = std::make_shared<AsyncBatchedUafEvaluator>(
                    std::move(cuda_evals), BatchedEvalConfig{eff_batch, eff_wait_us});
                eval_ptr = batched.get();
                std::cout << "Selfplay NN backend: " << batched->backend_name()
                          << " (max_batch=" << eff_batch
                          << ", wait_us=" << eff_wait_us
                          << ", concurrent_games_per_thread=" << cfg.concurrent_games_per_thread
                          << ", threads=" << cfg.threads << ")\n";
            }
        } else {
            std::cerr << "Warning: --model '" << model_path << "' not active ("
                      << raw_eval->status_message() << "); falling back to pure MCTS selfplay.\n";
        }
    }

    SelfplayStats stats;
    std::string err;
    if (scenario != "uaf") {
        std::cerr << "Selfplay error: unsupported scenario '" << scenario << "' (only 'uaf' is supported)\n";
        return 1;
    }
    const bool ok = generate_uaf_selfplay_shards(db, cfg, eval_ptr, &stats, &err);
    if (!ok) {
        std::cerr << "Selfplay error: " << err << "\n";
        return 1;
    }

    const double elapsed_s = std::max(1e-6, stats.elapsed_ms / 1000.0);
    const double total_sims = static_cast<double>(stats.total_records) * static_cast<double>(std::max(1, cfg.sims_per_turn));
    const double sims_per_s = (cfg.sims_per_turn > 0) ? (total_sims / elapsed_s) : 0.0;
    const double games_per_s = static_cast<double>(stats.games_completed) / elapsed_s;

    if (batched) {
        const BatchedEvalStats bs = batched->stats();
        std::cout << std::fixed << std::setprecision(2)
                  << "Batched NN stats: items=" << bs.total_items
                  << ", batches=" << bs.total_batches
                  << ", avg_batch_size=" << bs.avg_batch_size << "\n";
    }

    const double g_denom = static_cast<double>(std::max(1, stats.games_completed));
    const double r_denom = static_cast<double>(std::max<std::size_t>(1, stats.total_records));
    const double emit_denom = static_cast<double>(std::max<std::size_t>(1, stats.total_records + stats.dropped_records));
    const double adv_game_pct = 100.0 * static_cast<double>(stats.adverse_games) / g_denom;
    const double adv_rec_pct = 100.0 * static_cast<double>(stats.adverse_records) / r_denom;
    const double drop_pct = 100.0 * static_cast<double>(stats.dropped_records) / emit_denom;

    std::cout << std::fixed << std::setprecision(1)
              << "=== UAF Selfplay Generation Complete (Shard v3, " << sizeof(SelfplayRecord) << "B) ===\n"
              << "Games: " << stats.games_completed
              << ", Records: " << stats.total_records
              << ", Shards: " << stats.shards_written
              << ", Elapsed: " << stats.elapsed_ms << " ms\n"
              << "Throughput: " << sims_per_s << " sims/s (" << std::setprecision(2) << games_per_s << " games/s)\n"
              << std::setprecision(1)
              << "Avg Rating Score: " << stats.avg_rating_score
              << " | Avg Custom Score: " << stats.avg_custom_score << "\n"
              << std::setprecision(2)
              << "Adverse Games: " << stats.adverse_games << "/" << stats.games_completed
              << " (" << adv_game_pct << "%)"
              << " [init=" << stats.adverse_init_games
              << ", low_lb=" << stats.adverse_low_lb_games
              << ", non_ryoka=" << stats.adverse_non_ryoka_games
              << ", weak_blue=" << stats.adverse_weak_blue_games
              << ", injected=" << stats.adverse_injected_games
              << ", injections=" << stats.total_injections << "]\n"
              << "Adverse Records: " << stats.adverse_records << "/" << stats.total_records
              << " (" << adv_rec_pct << "%)"
              << " | Dropped Records: " << stats.dropped_records
              << " (" << drop_pct << "% of emitted)\n"
              << "Turn Buckets [0-11,12-23,24-35,36-47,48-59,60-71,72+]: ["
              << stats.turn_buckets[0] << ", " << stats.turn_buckets[1] << ", "
              << stats.turn_buckets[2] << ", " << stats.turn_buckets[3] << ", "
              << stats.turn_buckets[4] << ", " << stats.turn_buckets[5] << ", "
              << stats.turn_buckets[6] << "]\n"
              << "Blue Marginals: power_18=" << stats.blue_power_18_games
              << " (" << (100.0 * static_cast<double>(stats.blue_power_18_games) / g_denom) << "%)"
              << ", high_power_meta=" << stats.blue_high_power_meta_games
              << " (" << (100.0 * static_cast<double>(stats.blue_high_power_meta_games) / g_denom) << "%)"
              << ", random=" << stats.blue_random_games
              << " (" << (100.0 * static_cast<double>(stats.blue_random_games) / g_denom) << "%)"
              << ", weak_sum<=12=" << stats.blue_weak_sum_games
              << ", mean_sum=" << stats.blue_sum_mean
              << ", mean_stats=[" << stats.blue_stat_means[0] << ", "
              << stats.blue_stat_means[1] << ", " << stats.blue_stat_means[2] << ", "
              << stats.blue_stat_means[3] << ", " << stats.blue_stat_means[4] << "]\n"
              << "Uma Stars [1*,2*,3*,4*,5*]: ["
              << stats.uma_star_counts[0] << ", " << stats.uma_star_counts[1] << ", "
              << stats.uma_star_counts[2] << ", " << stats.uma_star_counts[3] << ", "
              << stats.uma_star_counts[4] << "]\n";
    if (eval_ptr != nullptr) {
        std::cout << "NN Fallback Audit: batch_failures=" << stats.nn_batch_failures
                  << ", root_fallbacks=" << stats.nn_root_fallbacks << "\n";
    }
    for (std::size_t i = 0; i < stats.shard_paths.size(); ++i) {
        const std::string sha = (i < stats.shard_sha256s.size()) ? stats.shard_sha256s[i] : std::string("missing");
        std::cout << "  - " << stats.shard_paths[i] << " sha256=" << sha << "\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool do_compare = false;
    bool do_infer = false;
    bool do_serve = false;
    bool do_calibrate = false;
    bool do_selfplay = false;
    bool do_bench_nn = false;
    bool do_trace = false;
    bool json_output = false;
    bool skip_baselines = false;
    bool games_specified = false;
    int games = 10000;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    int threads_per_game = 1;
    int sims = 512;
    int time_budget_ms = 0;
    int leaf_batch = 8;
    int concurrent_games = 0;
    int eval_batch_size = 0;
    double c_puct = 2.5;
    double fpu_reduction = 0.8;
    double pw_c = 0.8;
    double pw_alpha = 0.35;
    int max_depth_override = -1;
    std::string root_select_arg = "visits";
    std::string use_afterstate_arg = "0";
    uint64_t seed = 20260401ULL;
    std::string data_dir = "data";
    std::string scenario = "ura";
    std::string backend_arg = "auto";
    std::string baseline_backend_arg = "auto";
    std::string fp32_backend_arg = "auto";
    std::string high_backend_arg = "auto";
    std::string balanced_backend_arg = "auto";
    std::string mode_arg = "rating";
    std::string host = "127.0.0.1";
    int port = 18765;
    std::string profile = "auto";
    std::string calibrate_path;
    std::string selfplay_out = ".gemini/selfplay_data";
    std::string eval_manifest_path;
    std::string eval_out_path;
    std::string model_path;
    std::string baseline_model_path;
    std::string model_fp32_path;
    std::string model_high_path;
    std::string model_balanced_path;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--bench") do_bench = true;
        else if (arg == "--bench-nn") do_bench_nn = true;
        else if (arg == "--compare") do_compare = true;
        else if (arg == "--infer-sample") do_infer = true;
        else if (arg == "--serve") do_serve = true;
        else if (arg == "--selfplay") do_selfplay = true;
        else if (arg == "--trace") do_trace = true;
        else if (arg == "--json") json_output = true;
        else if (arg == "--calibrate") {
            if (i + 1 >= argc) {
                std::cerr << "Missing file path after --calibrate\n";
                return 1;
            }
            do_calibrate = true;
            calibrate_path = argv[++i];
        }
        else if (arg == "--games" && i + 1 < argc) { games = std::max(1, std::atoi(argv[++i])); games_specified = true; }
        else if (arg == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--threads-per-game" && i + 1 < argc) threads_per_game = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--sims" && i + 1 < argc) sims = std::max(0, std::atoi(argv[++i]));
        else if (arg == "--time-budget-ms" && i + 1 < argc) time_budget_ms = std::max(0, std::atoi(argv[++i]));
        else if (arg == "--leaf-batch" && i + 1 < argc) leaf_batch = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--concurrent-games" && i + 1 < argc) concurrent_games = std::max(0, std::atoi(argv[++i]));
        else if (arg == "--eval-batch-size" && i + 1 < argc) eval_batch_size = std::max(0, std::atoi(argv[++i]));
        else if (arg == "--backend" && i + 1 < argc) backend_arg = argv[++i];
        else if (arg == "--baseline-backend" && i + 1 < argc) baseline_backend_arg = argv[++i];
        else if (arg == "--fp32-backend" && i + 1 < argc) fp32_backend_arg = argv[++i];
        else if (arg == "--high-backend" && i + 1 < argc) high_backend_arg = argv[++i];
        else if (arg == "--balanced-backend" && i + 1 < argc) balanced_backend_arg = argv[++i];
        else if (arg == "--mode" && i + 1 < argc) mode_arg = argv[++i];
        else if (arg == "--c-puct" && i + 1 < argc) c_puct = std::max(0.05, std::atof(argv[++i]));
        else if (arg == "--fpu-reduction" && i + 1 < argc) fpu_reduction = std::max(0.0, std::atof(argv[++i]));
        else if (arg == "--pw-c" && i + 1 < argc) pw_c = std::max(0.05, std::atof(argv[++i]));
        else if (arg == "--pw-alpha" && i + 1 < argc) pw_alpha = std::clamp(std::atof(argv[++i]), 0.0, 1.0);
        else if (arg == "--max-depth" && i + 1 < argc) max_depth_override = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--root-select" && i + 1 < argc) root_select_arg = argv[++i];
        else if (arg == "--use-afterstate" && i + 1 < argc) use_afterstate_arg = argv[++i];
        else if (arg == "--skip-baselines") skip_baselines = true;
        else if (arg == "--seed" && i + 1 < argc) seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--out" && i + 1 < argc) selfplay_out = argv[++i];
        else if (arg == "--eval-manifest" && i + 1 < argc) eval_manifest_path = argv[++i];
        else if (arg == "--eval-out" && i + 1 < argc) eval_out_path = argv[++i];
        else if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--baseline-model" && i + 1 < argc) baseline_model_path = argv[++i];
        else if (arg == "--model-fp32" && i + 1 < argc) model_fp32_path = argv[++i];
        else if (arg == "--model-high" && i + 1 < argc) model_high_path = argv[++i];
        else if (arg == "--model-balanced" && i + 1 < argc) model_balanced_path = argv[++i];
        else if (arg == "--data" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--scenario" && i + 1 < argc) scenario = argv[++i];
        else if (arg == "--host" && i + 1 < argc) host = argv[++i];
        else if (arg == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (arg == "--profile" && i + 1 < argc) profile = argv[++i];
    }

    if (port < 0 || port > 65535) {
        std::cerr << "Invalid --port: " << port << " (must be 0..65535)\n";
        return 1;
    }
    PerformanceProfile parsed_profile = PerformanceProfile::Auto;
    if (!parse_performance_profile(profile, parsed_profile)) {
        std::cerr << "Invalid --profile: " << profile << " (expected auto|high|balanced)\n";
        return 1;
    }
    auto check_backend_flag = [](const char* flag, const std::string& val) -> bool {
        OnnxBackendPref tmp = OnnxBackendPref::Auto;
        if (!parse_backend_pref_strict(val, tmp)) {
            std::cerr << "Invalid " << flag << ": " << val << " (expected auto|cuda|dml|directml|cpu)\n";
            return false;
        }
        return true;
    };
    if (!check_backend_flag("--backend", backend_arg) ||
        !check_backend_flag("--baseline-backend", baseline_backend_arg) ||
        !check_backend_flag("--fp32-backend", fp32_backend_arg) ||
        !check_backend_flag("--high-backend", high_backend_arg) ||
        !check_backend_flag("--balanced-backend", balanced_backend_arg)) {
        return 1;
    }

    if (!do_bench && !do_bench_nn && !do_compare && !do_infer && !do_serve && !do_calibrate && !do_selfplay && !do_trace) {
        do_bench = true;
    }

    GameDatabase db;
    std::string err;
    const bool load_events = do_infer || do_serve;
    if (!db.load_from_dir(data_dir, load_events, &err)) {
        std::cerr << "Database load error: " << err << "\n";
        return 1;
    }

    int rc = 0;
    if (do_bench) {
        if (scenario == "ura" || scenario == "all") rc |= cmd_bench_scenario<UraScenario>("URA", db, games, threads);
        if (scenario == "uaf" || scenario == "all") rc |= cmd_bench_scenario<UafScenario>("UAF", db, games, threads);
    }
    uint8_t use_afterstate = 0u;
    if (use_afterstate_arg == "0") {
        use_afterstate = 0u;
    } else if (use_afterstate_arg == "1") {
        use_afterstate = 1u;
    } else {
        std::cerr << "Invalid --use-afterstate: " << use_afterstate_arg << " (expected 0|1)\n";
        return 1;
    }
    const uint8_t root_select_by_visits = (root_select_arg == "visits" || root_select_arg == "visit") ? 1u : 0u;
    if (do_compare) {
        if (time_budget_ms > 0 && sims == 0) {
            std::cerr << "Error: --time-budget-ms > 0 requires --sims > 0\n";
            return 1;
        }
        CompareOptions cmp_opts;
        cmp_opts.games = games;
        cmp_opts.games_specified = games_specified;
        cmp_opts.sims = (time_budget_ms > 0) ? sims : std::max(16, sims);
        cmp_opts.time_budget_ms = time_budget_ms;
        cmp_opts.threads = threads;
        cmp_opts.threads_per_game = threads_per_game;
        cmp_opts.max_depth = (max_depth_override >= 1) ? max_depth_override : 6;
        cmp_opts.leaf_batch = leaf_batch;
        cmp_opts.c_puct = c_puct;
        cmp_opts.fpu_reduction = fpu_reduction;
        cmp_opts.pw_c = pw_c;
        cmp_opts.pw_alpha = pw_alpha;
        cmp_opts.root_select_by_visits = root_select_by_visits;
        cmp_opts.use_afterstate = use_afterstate;
        cmp_opts.skip_baselines = skip_baselines;
        cmp_opts.scenario = scenario;
        cmp_opts.eval_manifest_path = eval_manifest_path;
        cmp_opts.eval_out_path = eval_out_path;

        std::vector<EvalCase> manifest_a;
        std::vector<EvalCase> manifest_b;
        if (!eval_manifest_path.empty()) {
            std::string merr;
            if (!load_eval_manifest(eval_manifest_path, db, manifest_a, manifest_b, &merr)) {
                std::cerr << "Eval manifest error: " << merr << "\n";
                return 1;
            }
        }

        if (scenario == "ura" || scenario == "all") {
            CompareOptions ura_opts = cmp_opts;
            ura_opts.scenario = "ura";
            if (scenario == "all" && !ura_opts.eval_out_path.empty()) {
                ura_opts.eval_out_path.clear();
            }
            rc |= cmd_compare_scenario<UraScenario>("URA", db, ura_opts, {}, manifest_a, manifest_b);
        }
        if (scenario == "uaf" || scenario == "all") {
            std::vector<std::shared_ptr<const IUafEvaluator>> owned_evals;
            std::vector<EvalArmSpec> arms;
            auto add_arm = [&](const std::string& name,
                               const std::string& display_label,
                               const std::string& mpath,
                               const std::string& arm_backend) -> bool {
                if (mpath.empty()) return true;
                const OnnxBackendPref pref = resolve_eval_backend_pref(arm_backend, backend_arg, mpath);
                auto ev = make_compare_eval(mpath, pref);
                if (!ev) return false;
                arms.push_back({name, display_label, mpath, ev.get()});
                owned_evals.push_back(std::move(ev));
                return true;
            };
            if (!add_arm("baseline", "Baseline", baseline_model_path, baseline_backend_arg) ||
                !add_arm("fp32", "NN-FP32", model_fp32_path, fp32_backend_arg) ||
                !add_arm("high", "NN-High", model_high_path, high_backend_arg) ||
                !add_arm("balanced", "NN-Bal", model_balanced_path, balanced_backend_arg)) {
                return 1;
            }
            CompareOptions uaf_opts = cmp_opts;
            uaf_opts.scenario = "uaf";
            rc |= cmd_compare_scenario<UafScenario>("UAF", db, uaf_opts, arms, manifest_a, manifest_b);
        }
    }
    if (do_infer) rc |= cmd_infer_sample(db, scenario);
    if (do_calibrate) rc |= cmd_calibrate(db, calibrate_path, json_output);
    if (do_selfplay) rc |= cmd_selfplay(db, scenario, games, sims, threads, seed, selfplay_out, model_path, backend_arg, concurrent_games, eval_batch_size, use_afterstate);
    if (do_trace) {
        const GoalMode tr_mode = (mode_arg == "custom" || mode_arg == "custom_weights")
            ? GoalMode::CustomWeights
            : GoalMode::Rating;
        const std::string tr_model = model_balanced_path.empty() ? model_path : model_balanced_path;
        const bool tr_is_int8 = (tr_model.find("int8") != std::string::npos ||
                                 tr_model.find("INT8") != std::string::npos);
        const OnnxBackendPref tr_pref = (backend_arg == "auto")
            ? (tr_is_int8 ? OnnxBackendPref::Cpu : OnnxBackendPref::Auto)
            : parse_backend_pref(backend_arg);
        auto tr_eval = make_batched_onnx_eval(tr_model, tr_pref, 2, 16, 200);
        if (scenario == "uaf") rc |= cmd_trace_scenario<UafScenario>("UAF", db, sims, threads, seed, tr_mode, tr_eval.get(), c_puct, root_select_by_visits, fpu_reduction, pw_c, pw_alpha, max_depth_override, use_afterstate);
        else rc |= cmd_trace_scenario<UraScenario>("URA", db, std::max(16, sims), threads, seed, tr_mode, nullptr, c_puct, root_select_by_visits, fpu_reduction, pw_c, pw_alpha, max_depth_override, use_afterstate);
    }
    if (do_bench_nn) {
        rc |= cmd_bench_nn_for_scenario<UafScenario>("UAF", db, model_high_path, model_balanced_path);
    }
    if (do_serve) {
        rc |= cmd_serve(
            db, host, static_cast<uint16_t>(port), profile,
            model_path, model_high_path, model_balanced_path);
    }
    return rc;
}
