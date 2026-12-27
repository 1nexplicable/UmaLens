#include "uma/core/calibrator.hpp"
#include "uma/core/core_rules.hpp"
#include "uma/core/database.hpp"
#include "uma/core/rng.hpp"
#include "uma/core/scenario_concept.hpp"
#include "uma/nn/evaluator.hpp"
#include "uma/nn/selfplay.hpp"
#include "uma/scenarios/larc/larc_scenario.hpp"
#include "uma/scenarios/uaf/uaf_scenario.hpp"
#include "uma/scenarios/ura/ura_scenario.hpp"
#include "uma/search/heuristic.hpp"
#include "uma/search/mcts.hpp"
#include "uma/server/http_server.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace uma;

namespace {

constexpr int kSampleUmaId = 100101;
constexpr std::array<int, 6> kSampleDeck = {30028, 30107, 30021, 30016, 30024, 30010};
constexpr std::array<int, 6> kUafSampleDeck = {30161, 30186, 30183, 30187, 30172, 30188};
constexpr std::array<int, 6> kLarcSampleDeck = {30161, 30134, 30152, 30147, 30160, 30107};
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
            } else if constexpr (std::is_same_v<Scenario, LarcScenario>) {
                init_larc_game(s, extra, db, rng, kSampleUmaId, 3, kLarcSampleDeck, kSampleLbs);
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
    } else if constexpr (std::is_same_v<Scenario, LarcScenario>) {
        init_larc_game(s, extra, db, rng, kSampleUmaId, 3, kLarcSampleDeck, kSampleLbs);
    } else {
        init_ura_game(s, extra, db, rng, kSampleUmaId, 3, kSampleDeck, kSampleLbs);
    }
}

template <ScenarioConcept Scenario>
double play_random_game(const GameDatabase& db, const GoalConfig& goal, uint64_t seed) {
    Rng rng(seed);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_sample_scenario_game<Scenario>(s, extra, db, rng);
    typename Scenario::ActionList actions;
    while (!Scenario::is_terminal(s, extra)) {
        Scenario::legal_actions(s, extra, db, actions);
        const Action a = actions[rng.next_int(static_cast<int>(actions.size()))];
        Scenario::step(s, extra, a, db, rng);
    }
    return evaluate_final_score(s, goal, db);
}

template <ScenarioConcept Scenario>
double play_heuristic_game(const GameDatabase& db, const GoalConfig& goal, uint64_t seed) {
    Rng rng(seed);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_sample_scenario_game<Scenario>(s, extra, db, rng);
    return HeuristicPolicy<Scenario>::rollout_to_end(s, extra, goal, db, rng).score;
}

template <ScenarioConcept Scenario>
double play_mcts_game(const GameDatabase& db, const GoalConfig& goal, int sims, int threads, uint64_t seed) {
    Rng rng(seed);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_sample_scenario_game<Scenario>(s, extra, db, rng);
    SearchConfig cfg;
    cfg.time_budget_ms = 0;  // Bounded cleanly by simulation count
    cfg.max_simulations = sims;
    cfg.num_threads = threads;
    cfg.max_depth = 4;

    while (!Scenario::is_terminal(s, extra)) {
        cfg.seed = rng.next_u64();
        const SearchResult res = StochasticMcts<Scenario>::search(s, extra, goal, cfg, db);
        Scenario::step(s, extra, res.best_action, db, rng);
    }
    return evaluate_final_score(s, goal, db);
}

template <ScenarioConcept Scenario>
double play_nn_mcts_game(
    const GameDatabase& db,
    const GoalConfig& goal,
    int sims,
    int threads,
    int max_depth,
    int leaf_batch,
    uint64_t seed,
    const IUafEvaluator* eval,
    double c_puct = 2.5,
    uint8_t root_select_by_visits = 1,
    double fpu_reduction = 0.8,
    double pw_c = 0.8,
    double pw_alpha = 0.35) {
    Rng rng(seed);
    BaseState s;
    typename Scenario::ExtraState extra;
    init_sample_scenario_game<Scenario>(s, extra, db, rng);
    SearchConfig cfg;
    cfg.time_budget_ms = 0;
    cfg.max_simulations = sims;
    cfg.num_threads = threads;
    cfg.max_depth = max_depth;
    cfg.nn_leaf_batch_size = leaf_batch;
    cfg.c_puct = c_puct;
    cfg.fpu_reduction = fpu_reduction;
    cfg.pw_c = pw_c;
    cfg.pw_alpha = pw_alpha;
    cfg.root_select_by_visits = root_select_by_visits;

    while (!Scenario::is_terminal(s, extra)) {
        cfg.seed = rng.next_u64();
        const SearchResult res = StochasticMcts<Scenario>::search_with_nn(s, extra, goal, cfg, db, eval);
        Scenario::step(s, extra, res.best_action, db, rng);
    }
    return evaluate_final_score(s, goal, db);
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
    int max_depth_override = -1) {
    GoalConfig goal;
    goal.mode = goal_mode;
    if (goal_mode == GoalMode::CustomWeights) {
        if constexpr (std::is_same_v<Scenario, UafScenario>) {
            goal.stat_targets = {1650, 1100, 1250, 1150, 1200};
        } else if constexpr (std::is_same_v<Scenario, LarcScenario>) {
            goal.stat_targets = {1550, 1100, 1250, 1150, 1200};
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

    const char* mode_label = (goal_mode == GoalMode::CustomWeights) ? "custom" : "rating";
    const double score_center = ScenarioNnTraits<Scenario>::supported
        ? (std::is_same_v<Scenario, UafScenario> ? uaf_score_center(goal) : larc_score_center(goal))
        : 0.0;
    const double score_scale = ScenarioNnTraits<Scenario>::supported
        ? ScenarioNnTraits<Scenario>::score_scale(goal)
        : 1.0;

    std::cout << "=== " << label << " Trace (mode=" << mode_label
              << ", sims=" << sims << ", threads=" << threads
              << ", seed=" << seed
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

template <ScenarioConcept Scenario>
int cmd_compare_scenario(
    const char* label,
    const GameDatabase& db,
    int games,
    int sims,
    int threads,
    const IUafEvaluator* high_eval = nullptr,
    const IUafEvaluator* bal_eval = nullptr,
    double c_puct = 2.5,
    uint8_t root_select_by_visits = 1,
    bool skip_baselines = false,
    double fpu_reduction = 0.8,
    double pw_c = 0.8,
    double pw_alpha = 0.35,
    int max_depth_override = -1) {
    const int high_depth = (max_depth_override >= 1) ? max_depth_override : 6;
    const int bal_depth = (max_depth_override >= 1) ? max_depth_override : 6;
    std::cout << "=== " << label << " Policy Comparison (games=" << games << ", mcts_sims=" << sims
              << ", threads=" << threads << ", c_puct=" << c_puct
              << ", fpu=" << fpu_reduction << ", pw=" << pw_c << "/" << pw_alpha
              << ", depth=" << high_depth << "/" << bal_depth
              << ", root_select=" << (root_select_by_visits ? "visits" : "lcb") << ") ===\n";

    const int workers = std::min(std::max(1, games), std::max(1, threads));
    const bool has_high = (high_eval && high_eval->is_ready());
    const bool has_bal = (bal_eval && bal_eval->is_ready());
    auto paired_diff_stats = [](const std::vector<double>& a, const std::vector<double>& b) -> std::pair<double, double> {
        const std::size_t n = a.size();
        if (n == 0) return {0.0, 0.0};
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) sum += (a[i] - b[i]);
        const double mean = sum / static_cast<double>(n);
        if (n < 2) return {mean, 0.0};
        double sq = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double d = (a[i] - b[i]) - mean;
            sq += d * d;
        }
        const double var = sq / static_cast<double>(n - 1);
        return {mean, std::sqrt(var / static_cast<double>(n))};
    };

    for (int m = 0; m < 2; ++m) {
        GoalConfig goal;
        goal.mode = (m == 0) ? GoalMode::Rating : GoalMode::CustomWeights;
        if (goal.mode == GoalMode::CustomWeights) {
            if constexpr (std::is_same_v<Scenario, UafScenario>) {
                goal.stat_targets = {1650, 1100, 1250, 1150, 1200};
            } else if constexpr (std::is_same_v<Scenario, LarcScenario>) {
                goal.stat_targets = {1550, 1100, 1250, 1150, 1200};
            }
        }
        std::vector<double> t_rand(static_cast<std::size_t>(workers), 0.0);
        std::vector<double> t_heur(static_cast<std::size_t>(workers), 0.0);
        std::vector<double> t_mcts(static_cast<std::size_t>(workers), 0.0);
        std::vector<double> g_nn_high(has_high ? static_cast<std::size_t>(games) : 0, 0.0);
        std::vector<double> g_nn_high_direct(has_high ? static_cast<std::size_t>(games) : 0, 0.0);
        std::vector<double> g_nn_bal(has_bal ? static_cast<std::size_t>(games) : 0, 0.0);
        std::vector<double> g_nn_direct(has_bal ? static_cast<std::size_t>(games) : 0, 0.0);

        std::atomic<int> next_g{0};
        auto run_worker = [&](int tid) {
            while (true) {
                const int g = next_g.fetch_add(1, std::memory_order_relaxed);
                if (g >= games) break;
                const uint64_t seed = 10000ULL + static_cast<uint64_t>(g) * 97ULL + static_cast<uint64_t>(m) * 100000ULL;
                if (!skip_baselines) {
                    t_rand[tid] += play_random_game<Scenario>(db, goal, seed);
                    t_heur[tid] += play_heuristic_game<Scenario>(db, goal, seed);
                    t_mcts[tid] += play_mcts_game<Scenario>(db, goal, sims, 1, seed);
                }
                if (has_high) {
                    g_nn_high[static_cast<std::size_t>(g)] = play_nn_mcts_game<Scenario>(db, goal, sims, 1, high_depth, 8, seed, high_eval, c_puct, root_select_by_visits, fpu_reduction, pw_c, pw_alpha);
                    g_nn_high_direct[static_cast<std::size_t>(g)] = play_nn_mcts_game<Scenario>(db, goal, 0, 1, 1, 1, seed, high_eval, c_puct, root_select_by_visits, fpu_reduction, pw_c, pw_alpha);
                }
                if (has_bal) {
                    g_nn_bal[static_cast<std::size_t>(g)] = play_nn_mcts_game<Scenario>(db, goal, std::min(sims, 512), 1, bal_depth, 4, seed, bal_eval, c_puct, root_select_by_visits, fpu_reduction, pw_c, pw_alpha);
                    g_nn_direct[static_cast<std::size_t>(g)] = play_nn_mcts_game<Scenario>(db, goal, 0, 1, 1, 1, seed, bal_eval, c_puct, root_select_by_visits, fpu_reduction, pw_c, pw_alpha);
                }
            }
        };
        if (workers == 1) {
            run_worker(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<std::size_t>(workers));
            for (int t = 0; t < workers; ++t) pool.emplace_back(run_worker, t);
            for (auto& th : pool) th.join();
        }
        double sum_rand = 0.0, sum_heur = 0.0, sum_mcts = 0.0;
        for (int t = 0; t < workers; ++t) {
            sum_rand += t_rand[t];
            sum_heur += t_heur[t];
            sum_mcts += t_mcts[t];
        }
        double sum_nn_high = 0.0, sum_nn_high_direct = 0.0;
        double sum_nn_bal = 0.0, sum_nn_direct = 0.0;
        for (double v : g_nn_high) sum_nn_high += v;
        for (double v : g_nn_high_direct) sum_nn_high_direct += v;
        for (double v : g_nn_bal) sum_nn_bal += v;
        for (double v : g_nn_direct) sum_nn_direct += v;

        const double inv = 1.0 / static_cast<double>(games);
        std::cout << std::fixed << std::setprecision(1)
                  << (m == 0 ? "[Mode A: Rating] " : "[Mode B: CustomWeights] ");
        if (!skip_baselines) {
            std::cout << "Random=" << (sum_rand * inv)
                      << " | Heuristic=" << (sum_heur * inv)
                      << " | PureMCTS=" << (sum_mcts * inv);
        } else {
            std::cout << "Baselines=skipped";
        }
        if (has_high) {
            const auto [d_mean, d_se] = paired_diff_stats(g_nn_high, g_nn_high_direct);
            std::cout << " | NN-High=" << (sum_nn_high * inv)
                      << " | NN-High-0S=" << (sum_nn_high_direct * inv)
                      << " | dHigh=" << std::showpos << d_mean << std::noshowpos << "±" << d_se;
        }
        if (has_bal) {
            const auto [d_mean, d_se] = paired_diff_stats(g_nn_bal, g_nn_direct);
            std::cout << " | NN-Bal=" << (sum_nn_bal * inv)
                      << " | NN-0Search=" << (sum_nn_direct * inv)
                      << " | dBal=" << std::showpos << d_mean << std::noshowpos << "±" << d_se;
        }
        std::cout << "\n";
    }
    return 0;
}

int cmd_infer_sample(const GameDatabase& db, const std::string& scenario) {
    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg);
    register_larc_engine(reg);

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
        } else if (key == "larc") {
            turn_req = {
                {"protocol_version", "2.1"},
                {"scenario", "larc"},
                {"search_config", {
                    {"time_budget_ms", 250},
                    {"max_simulations", 1024},
                    {"num_threads", 4},
                    {"risk_lambda", 0.3}
                }},
                {"goal", {
                    {"mode", "custom_weights"},
                    {"stat_targets", {1550, 1100, 1250, 1150, 1200}},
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
                    {"turn", 26},
                    {"stats", {720, 520, 580, 480, 560}},
                    {"skill_pt", 820},
                    {"energy", 64},
                    {"max_energy", 104},
                    {"mood", 4},
                    {"fans", 32000},
                    {"statuses", {"charming"}},
                    {"friend_outing_unlocked", true},
                    {"friend_outing_step", 1},
                    {"deck", {
                        {{"card_id", 30161}, {"lb", 4}, {"bond", 85}, {"chain_step", 2}},
                        {{"card_id", 30134}, {"lb", 4}, {"bond", 80}, {"chain_step", 1}},
                        {{"card_id", 30152}, {"lb", 4}, {"bond", 80}, {"chain_step", 1}},
                        {{"card_id", 30147}, {"lb", 4}, {"bond", 85}, {"chain_step", 2}},
                        {{"card_id", 30160}, {"lb", 4}, {"bond", 75}, {"chain_step", 1}},
                        {{"card_id", 30107}, {"lb", 4}, {"bond", 80}, {"chain_step", 1}}
                    }},
                    {"scenario_extra", {
                        {"expectation_pct", 52.0},
                        {"aptitude_pt", 240},
                        {"potential_levels", {2, 2, 1, 1, 0, 0, 0, 0, 0, 0}},
                        {"ss_persons_count", 5},
                        {"is_sss", false},
                        {"ss_win_total", 12}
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
        return run_one("ura") | run_one("uaf") | run_one("larc");
    }
    return run_one(scenario);
}

std::atomic<bool> g_serve_stop_requested{false};

void handle_serve_signal(int /*sig*/) {
    g_serve_stop_requested.store(true, std::memory_order_release);
}

OnnxBackendPref parse_backend_pref(const std::string& name) {
    if (name == "cuda" || name == "CUDA") return OnnxBackendPref::Cuda;
    if (name == "dml" || name == "directml" || name == "DirectML") return OnnxBackendPref::DirectML;
    if (name == "cpu" || name == "CPU") return OnnxBackendPref::Cpu;
    return OnnxBackendPref::Auto;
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
    const std::string& scenario_hint,
    const std::string& model_single,
    const std::string& model_high_arg,
    const std::string& model_balanced_arg,
    const std::string& larc_model_high_arg,
    const std::string& larc_model_balanced_arg) {
    const HardwareProbeInfo hw = probe_hardware_info();
    PerformanceProfile requested = PerformanceProfile::Auto;
    (void)parse_performance_profile(profile, requested);
    const PerformanceProfile resolved = resolve_performance_profile(requested, hw.logical_cores, hw.has_dml_gpu);

    std::string uaf_high_path;
    std::string uaf_bal_path;
    std::string larc_high_path = larc_model_high_arg;
    std::string larc_bal_path = larc_model_balanced_arg;

    if (scenario_hint == "larc") {
        if (larc_high_path.empty()) larc_high_path = model_high_arg;
        if (larc_bal_path.empty()) larc_bal_path = model_balanced_arg;
        if (!model_single.empty()) {
            if (resolved == PerformanceProfile::High && larc_high_path.empty()) larc_high_path = model_single;
            else if (resolved == PerformanceProfile::Balanced && larc_bal_path.empty()) larc_bal_path = model_single;
        }
    } else {
        uaf_high_path = model_high_arg;
        uaf_bal_path = model_balanced_arg;
        if (!model_single.empty()) {
            if (resolved == PerformanceProfile::High && uaf_high_path.empty()) uaf_high_path = model_single;
            else if (resolved == PerformanceProfile::Balanced && uaf_bal_path.empty()) uaf_bal_path = model_single;
        }
    }

    const int bal_intra = std::clamp(static_cast<int>(hw.logical_cores) / 2, 1, 4);
    auto uaf_high_eval = make_batched_onnx_eval(uaf_high_path, OnnxBackendPref::Auto, 1, 64, 300);
    auto uaf_bal_eval = make_batched_onnx_eval(uaf_bal_path, OnnxBackendPref::Cpu, bal_intra, 16, 200);
    auto larc_high_eval = make_batched_onnx_eval(larc_high_path, OnnxBackendPref::Auto, 1, 64, 300);
    auto larc_bal_eval = make_batched_onnx_eval(larc_bal_path, OnnxBackendPref::Cpu, bal_intra, 16, 200);

    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg, uaf_high_eval, uaf_bal_eval);
    register_larc_engine(reg, larc_high_eval, larc_bal_eval);

    HttpServerConfig cfg;
    cfg.host = host;
    cfg.port = port;
    cfg.profile = profile;
    cfg.uaf_high_eval = uaf_high_eval;
    cfg.uaf_balanced_eval = uaf_bal_eval;
    cfg.larc_high_eval = larc_high_eval;
    cfg.larc_balanced_eval = larc_bal_eval;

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
    const int mid_turns = std::is_same_v<Scenario, LarcScenario> ? 24 : 34;
    for (int t = 0; t < mid_turns && !Scenario::is_terminal(s, extra); ++t) {
        const Action a = HeuristicPolicy<Scenario>::pick_action(s, extra, GoalConfig{}, db, rng);
        Scenario::step(s, extra, a, db, rng);
    }
    GoalConfig goal;
    goal.mode = GoalMode::CustomWeights;
    goal.stat_targets = std::is_same_v<Scenario, LarcScenario>
        ? std::array<int, 5>{1550, 1100, 1250, 1150, 1200}
        : std::array<int, 5>{1650, 1100, 1250, 1150, 1200};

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
    int eval_batch_size_arg) {
    SelfplayConfig cfg;
    cfg.games = games;
    cfg.sims_per_turn = sims;
    cfg.threads = threads;
    cfg.seed = seed;
    cfg.out_dir = out_dir;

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
                    : (is_cuda ? 1024 : 64);
                const int eff_wait_us = is_cuda ? 350 : 300;
                if (concurrent_games_arg > 0) {
                    cfg.concurrent_games_per_thread = concurrent_games_arg;
                } else if (is_cuda) {
                    cfg.concurrent_games_per_thread = 24;
                }
                batched = std::make_shared<AsyncBatchedUafEvaluator>(
                    raw_eval, BatchedEvalConfig{eff_batch, eff_wait_us});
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
    const bool is_larc = (scenario == "larc");
    const bool ok = is_larc
        ? generate_larc_selfplay_shards(db, cfg, eval_ptr, &stats, &err)
        : generate_uaf_selfplay_shards(db, cfg, eval_ptr, &stats, &err);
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

    std::cout << std::fixed << std::setprecision(1)
              << "=== " << (is_larc ? "L'Arc" : "UAF") << " Selfplay Generation Complete ===\n"
              << "Games: " << stats.games_completed
              << ", Records: " << stats.total_records
              << ", Shards: " << stats.shards_written
              << ", Elapsed: " << stats.elapsed_ms << " ms\n"
              << "Throughput: " << sims_per_s << " sims/s (" << std::setprecision(2) << games_per_s << " games/s)\n"
              << std::setprecision(1)
              << "Avg Rating Score: " << stats.avg_rating_score
              << " | Avg Custom Score: " << stats.avg_custom_score << "\n";
    for (const auto& p : stats.shard_paths) {
        std::cout << "  - " << p << "\n";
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
    int games = 10000;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    int sims = 512;
    int concurrent_games = 0;
    int eval_batch_size = 0;
    double c_puct = 2.5;
    double fpu_reduction = 0.8;
    double pw_c = 0.8;
    double pw_alpha = 0.35;
    int max_depth_override = -1;
    std::string root_select_arg = "visits";
    uint64_t seed = 20260401ULL;
    std::string data_dir = "data";
    std::string scenario = "ura";
    std::string backend_arg = "auto";
    std::string mode_arg = "rating";
    std::string host = "127.0.0.1";
    int port = 18765;
    std::string profile = "auto";
    std::string calibrate_path;
    std::string selfplay_out = ".gemini/selfplay_data";
    std::string model_path;
    std::string model_high_path;
    std::string model_balanced_path;
    std::string larc_model_high_path;
    std::string larc_model_balanced_path;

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
        else if (arg == "--games" && i + 1 < argc) games = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--sims" && i + 1 < argc) sims = std::max(0, std::atoi(argv[++i]));
        else if (arg == "--concurrent-games" && i + 1 < argc) concurrent_games = std::max(0, std::atoi(argv[++i]));
        else if (arg == "--eval-batch-size" && i + 1 < argc) eval_batch_size = std::max(0, std::atoi(argv[++i]));
        else if (arg == "--backend" && i + 1 < argc) backend_arg = argv[++i];
        else if (arg == "--mode" && i + 1 < argc) mode_arg = argv[++i];
        else if (arg == "--c-puct" && i + 1 < argc) c_puct = std::max(0.05, std::atof(argv[++i]));
        else if (arg == "--fpu-reduction" && i + 1 < argc) fpu_reduction = std::max(0.0, std::atof(argv[++i]));
        else if (arg == "--pw-c" && i + 1 < argc) pw_c = std::max(0.05, std::atof(argv[++i]));
        else if (arg == "--pw-alpha" && i + 1 < argc) pw_alpha = std::clamp(std::atof(argv[++i]), 0.0, 1.0);
        else if (arg == "--max-depth" && i + 1 < argc) max_depth_override = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--root-select" && i + 1 < argc) root_select_arg = argv[++i];
        else if (arg == "--skip-baselines") skip_baselines = true;
        else if (arg == "--seed" && i + 1 < argc) seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (arg == "--out" && i + 1 < argc) selfplay_out = argv[++i];
        else if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--model-high" && i + 1 < argc) model_high_path = argv[++i];
        else if (arg == "--model-balanced" && i + 1 < argc) model_balanced_path = argv[++i];
        else if (arg == "--larc-model-high" && i + 1 < argc) larc_model_high_path = argv[++i];
        else if (arg == "--larc-model-balanced" && i + 1 < argc) larc_model_balanced_path = argv[++i];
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
        if (scenario == "larc" || scenario == "all") rc |= cmd_bench_scenario<LarcScenario>("L'Arc", db, games, threads);
    }
    const uint8_t root_select_by_visits = (root_select_arg == "visits" || root_select_arg == "visit") ? 1u : 0u;
    if (do_compare) {
        const int cmp_games = games;
        const OnnxBackendPref high_pref = parse_backend_pref(backend_arg);
        auto cmp_high = make_batched_onnx_eval(model_high_path, high_pref, 1, 256, 300);
        std::shared_ptr<OnnxUafEvaluator> cmp_bal;
        if (!model_balanced_path.empty()) {
            cmp_bal = std::make_shared<OnnxUafEvaluator>(model_balanced_path, OnnxBackendPref::Cpu, 1);
            if (!cmp_bal->is_ready()) {
                std::cerr << "Warning: ONNX model '" << model_balanced_path << "' not active ("
                          << cmp_bal->status_message() << ")\n";
                cmp_bal.reset();
            }
        }
        if (scenario == "ura" || scenario == "all") rc |= cmd_compare_scenario<UraScenario>("URA", db, cmp_games, std::max(16, sims), threads, nullptr, nullptr, c_puct, root_select_by_visits, skip_baselines, fpu_reduction, pw_c, pw_alpha, max_depth_override);
        if (scenario == "uaf" || scenario == "all") rc |= cmd_compare_scenario<UafScenario>("UAF", db, cmp_games, std::max(16, sims), threads, cmp_high.get(), cmp_bal.get(), c_puct, root_select_by_visits, skip_baselines, fpu_reduction, pw_c, pw_alpha, max_depth_override);
        if (scenario == "larc" || scenario == "all") rc |= cmd_compare_scenario<LarcScenario>("L'Arc", db, cmp_games, std::max(16, sims), threads, cmp_high.get(), cmp_bal.get(), c_puct, root_select_by_visits, skip_baselines, fpu_reduction, pw_c, pw_alpha, max_depth_override);
    }
    if (do_infer) rc |= cmd_infer_sample(db, scenario);
    if (do_calibrate) rc |= cmd_calibrate(db, calibrate_path, json_output);
    if (do_selfplay) rc |= cmd_selfplay(db, scenario, games, sims, threads, seed, selfplay_out, model_path, backend_arg, concurrent_games, eval_batch_size);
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
        if (scenario == "larc") rc |= cmd_trace_scenario<LarcScenario>("L'Arc", db, sims, threads, seed, tr_mode, tr_eval.get(), c_puct, root_select_by_visits, fpu_reduction, pw_c, pw_alpha, max_depth_override);
        else if (scenario == "uaf") rc |= cmd_trace_scenario<UafScenario>("UAF", db, sims, threads, seed, tr_mode, tr_eval.get(), c_puct, root_select_by_visits, fpu_reduction, pw_c, pw_alpha, max_depth_override);
        else rc |= cmd_trace_scenario<UraScenario>("URA", db, std::max(16, sims), threads, seed, tr_mode, nullptr, c_puct, root_select_by_visits, fpu_reduction, pw_c, pw_alpha, max_depth_override);
    }
    if (do_bench_nn) {
        if (scenario == "larc") rc |= cmd_bench_nn_for_scenario<LarcScenario>("L'Arc", db, model_high_path, model_balanced_path);
        else rc |= cmd_bench_nn_for_scenario<UafScenario>("UAF", db, model_high_path, model_balanced_path);
    }
    if (do_serve) {
        rc |= cmd_serve(
            db, host, static_cast<uint16_t>(port), profile, scenario,
            model_path, model_high_path, model_balanced_path,
            larc_model_high_path, larc_model_balanced_path);
    }
    return rc;
}
