#pragma once

#include "uma/core/core_rules.hpp"
#include "uma/core/database.hpp"
#include "uma/core/rng.hpp"
#include "uma/core/scenario_concept.hpp"
#include "uma/core/state.hpp"
#include "uma/core/types.hpp"
#include "uma/nn/evaluator.hpp"
#include "uma/nn/larc_features.hpp"
#include "uma/nn/uaf_features.hpp"
#include "uma/search/heuristic.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

namespace uma {

template <typename Scenario>
struct ScenarioNnTraits {
    static constexpr bool supported = false;
    static int action_to_policy_index(Action) noexcept { return -1; }
    static bool encode_tokens(
        const BaseState&,
        const typename Scenario::ExtraState&,
        const GoalConfig&,
        const GameDatabase&,
        std::span<float>) noexcept {
        return false;
    }
    static double score_scale(const GoalConfig&) noexcept { return 1.0; }
    static double denormalize_score(double v, const GoalConfig&) noexcept { return v; }
};

template <>
struct ScenarioNnTraits<UafScenario> {
    static constexpr bool supported = true;
    static int action_to_policy_index(Action a) noexcept { return uaf_action_to_policy_index(a); }
    static bool encode_tokens(
        const BaseState& s,
        const UafExtraState& extra,
        const GoalConfig& goal,
        const GameDatabase& db,
        std::span<float> out) noexcept {
        return uaf_encode_tokens(s, extra, goal, db, out);
    }
    static double score_scale(const GoalConfig& goal) noexcept { return uaf_score_scale(goal); }
    static double denormalize_score(double v, const GoalConfig& goal) noexcept {
        return uaf_denormalize_score(v, goal);
    }
};

template <>
struct ScenarioNnTraits<LarcScenario> {
    static constexpr bool supported = true;
    static int action_to_policy_index(Action a) noexcept { return larc_action_to_policy_index(a); }
    static bool encode_tokens(
        const BaseState& s,
        const LarcExtraState& extra,
        const GoalConfig& goal,
        const GameDatabase& db,
        std::span<float> out) noexcept {
        return larc_encode_tokens(s, extra, goal, db, out);
    }
    static double score_scale(const GoalConfig& goal) noexcept { return larc_score_scale(goal); }
    static double denormalize_score(double v, const GoalConfig& goal) noexcept {
        return larc_denormalize_score(v, goal);
    }
};

struct CandidateStats {
    Action action{};
    double policy_prior = 0.0;
    int visits = 0;
    double visit_ratio = 0.0;
    double score_mean = 0.0;
    double score_std = 0.0;
    double risk_adjusted_score = 0.0;
    std::array<double, 5> expected_final_stats = {0, 0, 0, 0, 0};
    double expected_final_pt = 0.0;
};

struct SearchResult {
    Action best_action{};
    int simulations_run = 0;
    double latency_ms = 0.0;
    std::vector<CandidateStats> candidates;
};

struct EventOptionScore {
    int index = 0;
    std::string label;
    double score_mean = 0.0;
    double score_std = 0.0;
    double risk_adjusted_score = 0.0;
    double skill_bonus = 0.0;
};

struct EventEvalResult {
    int best_option_index = 0;
    double latency_ms = 0.0;
    std::vector<EventOptionScore> options;
};

template <ScenarioConcept Scenario>
class StochasticMcts {
public:
    using ExtraState = typename Scenario::ExtraState;
    using ActionList = typename Scenario::ActionList;

    static constexpr std::size_t kMaxActions = ActionList::capacity();

    struct DecisionNode {
        ActionList actions{};
        std::array<double, kMaxActions> priors{};
        std::array<int, kMaxActions> visits{};
        std::array<int, kMaxActions> virtual_loss{};
        std::array<double, kMaxActions> mean_score{};
        std::array<double, kMaxActions> m2_score{};
        std::array<double, kMaxActions> sum_residual_var{};
        std::array<std::array<double, 5>, kMaxActions> sum_final_stats{};
        std::array<double, kMaxActions> sum_final_pt{};
        std::array<int, kMaxActions> first_chance_idx{};
        std::array<int, kMaxActions> chance_count{};
        std::array<bool, kMaxActions> warmup_eligible{};
        int total_visits = 0;
        int total_virtual_loss = 0;
        double node_value = 0.0;
        bool has_node_value = false;

        DecisionNode() {
            priors.fill(0.0);
            visits.fill(0);
            virtual_loss.fill(0);
            mean_score.fill(0.0);
            m2_score.fill(0.0);
            sum_residual_var.fill(0.0);
            for (auto& st : sum_final_stats) st.fill(0.0);
            sum_final_pt.fill(0.0);
            first_chance_idx.fill(-1);
            chance_count.fill(0);
            warmup_eligible.fill(false);
        }
    };

    struct ChanceNode {
        BaseState state{};
        ExtraState extra{};
        int decision_node_idx = -1;
        int visits = 0;
        int virtual_loss = 0;
        int pending_batch_slot = -1;
        int next_sibling = -1;
        bool has_cached_nn = false;
        double cached_value_mu = 0.0;
        std::array<float, kUafPolicySize> cached_policy_logits{};
    };

    struct WorkerContext {
        struct PendingSim {
            std::vector<std::pair<int, int>> path_edges;
            std::vector<int> path_chances;
            int leaf_c_idx = -1;
            BaseState leaf_s{};
            ExtraState leaf_e{};
            bool needs_nn = false;
            int batch_slot = -1;
            RolloutResult res{};
        };

        std::vector<DecisionNode> d_nodes;
        std::vector<ChanceNode> c_nodes;
        std::vector<uint64_t> visit_seeds;
        int sims_run = 0;
        Rng rng;

        explicit WorkerContext(uint64_t seed) : rng(seed) {
            d_nodes.reserve(256);
            c_nodes.reserve(1024);
            visit_seeds.reserve(256);
        }

        void reset(uint64_t seed) {
            d_nodes.clear();
            c_nodes.clear();
            visit_seeds.clear();
            sims_run = 0;
            rng = Rng(seed);
        }

        uint64_t get_visit_seed(int k) {
            while (static_cast<int>(visit_seeds.size()) <= k) {
                visit_seeds.push_back(rng.next_u64());
            }
            return visit_seeds[k];
        }

        uint64_t get_depth_chance_seed(int depth, int c_ord) {
            uint64_t z = get_visit_seed(c_ord) ^
                         (static_cast<uint64_t>(depth + 1) * 0x9E3779B97F4A7C15ULL);
            return Rng::splitmix64(z);
        }

        static void fill_priors_from_logits(
            DecisionNode& node,
            const std::array<float, kUafPolicySize>& policy_logits) noexcept {
            const std::size_t n = node.actions.size();
            float max_logit = -std::numeric_limits<float>::infinity();
            std::array<float, kMaxActions> logits{};
            for (std::size_t i = 0; i < n; ++i) {
                const int pidx = ScenarioNnTraits<Scenario>::action_to_policy_index(node.actions[i]);
                float lv = (pidx >= 0 && pidx < kUafPolicySize) ? policy_logits[pidx] : -20.0f;
                if (!std::isfinite(lv)) lv = -20.0f;
                logits[i] = lv;
                if (lv > max_logit) max_logit = lv;
            }
            double sum_exp = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                node.priors[i] = std::exp(std::clamp(static_cast<double>(logits[i] - max_logit), -20.0, 0.0));
                sum_exp += node.priors[i];
            }
            const double inv = sum_exp > 0.0 ? (1.0 / sum_exp) : (1.0 / static_cast<double>(n));
            for (std::size_t i = 0; i < n; ++i) {
                node.priors[i] *= inv;
            }
        }

        int create_decision_node(
            const BaseState& s,
            const ExtraState& extra,
            const GoalConfig& goal,
            const GameDatabase& db,
            const IUafEvaluator* eval = nullptr,
            const std::array<float, kUafPolicySize>* cached_logits = nullptr,
            bool is_root = false,
            const double* cached_value_mu = nullptr) {
            const int idx = static_cast<int>(d_nodes.size());
            d_nodes.emplace_back();
            DecisionNode& node = d_nodes[idx];
            Scenario::legal_actions(s, extra, db, node.actions);
            if (is_root && !goal.allow_optional_race && node.actions.size() > 1) {
                ActionList filtered;
                for (std::size_t i = 0; i < node.actions.size(); ++i) {
                    if (node.actions[i].kind != ACT_RACE) {
                        filtered.push_back(node.actions[i]);
                    }
                }
                if (!filtered.empty()) {
                    node.actions = filtered;
                }
            }

            const std::size_t n = node.actions.size();
            if (n == 0) return idx;

            bool used_nn = false;
            if constexpr (ScenarioNnTraits<Scenario>::supported) {
                if (cached_logits != nullptr) {
                    fill_priors_from_logits(node, *cached_logits);
                    if (cached_value_mu != nullptr) {
                        node.node_value = *cached_value_mu;
                        node.has_node_value = true;
                    }
                    used_nn = true;
                } else if (eval != nullptr && eval->is_ready()) {
                    std::array<float, kUafInputFloats> tokens{};
                    UafEvalOutput nn_out{};
                    if (ScenarioNnTraits<Scenario>::encode_tokens(s, extra, goal, db, tokens) &&
                        eval->evaluate_batch(tokens.data(), 1, &nn_out)) {
                        fill_priors_from_logits(node, nn_out.policy_logits);
                        node.node_value = ScenarioNnTraits<Scenario>::denormalize_score(nn_out.value_mu, goal);
                        node.has_node_value = true;
                        used_nn = true;
                    }
                }
            } else {
                (void)eval;
                (void)cached_logits;
                (void)cached_value_mu;
            }

            if (!used_nn) {
                double max_h = -1e18;
                std::array<double, kMaxActions> h{};
                HeuristicPolicy<Scenario>::score_actions(s, extra, node.actions, goal, db, h);
                for (std::size_t i = 0; i < n; ++i) {
                    if (h[i] > max_h) max_h = h[i];
                }

                constexpr double kTemp = 45.0;
                double sum_exp = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    node.priors[i] = std::exp(std::clamp((h[i] - max_h) / kTemp, -20.0, 0.0));
                    sum_exp += node.priors[i];
                }
                const double inv = sum_exp > 0.0 ? (1.0 / sum_exp) : (1.0 / static_cast<double>(n));
                for (std::size_t i = 0; i < n; ++i) {
                    node.priors[i] *= inv;
                }
            }

            if (n <= 16) {
                for (std::size_t i = 0; i < n; ++i) {
                    node.warmup_eligible[i] = true;
                }
            } else {
                std::array<std::size_t, kMaxActions> order{};
                for (std::size_t i = 0; i < n; ++i) order[i] = i;
                const std::size_t kTop = std::min<std::size_t>(12, n);
                std::partial_sort(order.begin(), order.begin() + kTop, order.begin() + n,
                    [&](std::size_t a, std::size_t b) { return node.priors[a] > node.priors[b]; });
                for (std::size_t rank = 0; rank < kTop; ++rank) {
                    node.warmup_eligible[order[rank]] = true;
                }
                for (std::size_t i = 0; i < n; ++i) {
                    if (node.priors[i] >= 0.015) node.warmup_eligible[i] = true;
                }
            }
            return idx;
        }

        int select_action(
            const DecisionNode& node,
            const SearchConfig& cfg,
            int min_warmup,
            double nn_score_scale = 0.0) const noexcept {
            const std::size_t n = node.actions.size();
            if (n == 0) return -1;

            if (min_warmup > 0) {
                int best_w = -1;
                int min_v = min_warmup;
                double best_p = -1.0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (!node.warmup_eligible[i]) continue;
                    const int v = node.visits[i] + node.virtual_loss[i];
                    if (v < min_v || (v == min_v && v < min_warmup && node.priors[i] > best_p)) {
                        min_v = v;
                        best_p = node.priors[i];
                        best_w = static_cast<int>(i);
                    }
                }
                if (best_w >= 0) return best_w;
            }

            const int total_eff = std::max(1, node.total_visits + node.total_virtual_loss);
            const double sqrt_parent = std::sqrt(static_cast<double>(total_eff));

            double avg_q = 0.0;
            double sum_m2 = 0.0;
            double sum_res_var = 0.0;
            int visited_actions = 0;
            if (node.total_visits > 0) {
                double weighted_sum = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (node.visits[i] > 0) {
                        weighted_sum += node.mean_score[i] * static_cast<double>(node.visits[i]);
                        sum_m2 += node.m2_score[i];
                        sum_res_var += node.sum_residual_var[i];
                        visited_actions++;
                    }
                }
                avg_q = weighted_sum / static_cast<double>(node.total_visits);
            }

            const int dof = node.total_visits - visited_actions;
            const double sample_var = (dof > 0) ? std::max(0.0, sum_m2 / static_cast<double>(dof)) : 0.0;

            double scale = 1.0;
            double fpu = 0.0;
            if (nn_score_scale > 0.0) {
                // Decouple PUCT exploration scale from terminal residual variance (kept only in CandidateStats::score_std).
                const double nn_base_scale = std::max(1.0, 0.04 * nn_score_scale);
                const double min_scale = 0.25 * nn_base_scale;
                const double max_scale = 2.0 * nn_base_scale;
                scale = (dof >= 4 && sample_var > 1e-6)
                    ? std::clamp(std::sqrt(sample_var), min_scale, max_scale)
                    : nn_base_scale;

                double visited_policy_mass = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (node.visits[i] + node.virtual_loss[i] > 0) {
                        visited_policy_mass += node.priors[i];
                    }
                }
                visited_policy_mass = std::clamp(visited_policy_mass, 0.0, 1.0);
                const double base_q = (node.total_visits > 0)
                    ? avg_q
                    : (node.has_node_value ? node.node_value : 0.0);
                fpu = base_q - cfg.fpu_reduction * std::sqrt(visited_policy_mass) * scale;
            } else {
                const double mean_res_var = (node.total_visits > 0)
                    ? (sum_res_var / static_cast<double>(node.total_visits))
                    : 0.0;
                const double total_std = std::sqrt(std::max(0.0, sample_var + mean_res_var));
                const double fallback_scale = std::max(1.0, std::abs(avg_q) * 0.08);
                const bool have_std = (mean_res_var > 1e-6) ? (node.total_visits >= 1) : (dof >= 4);
                scale = (have_std && total_std > 1e-6)
                    ? std::max(total_std, fallback_scale * 0.25)
                    : fallback_scale;
                fpu = avg_q - 0.25 * scale;
            }
            const double c_scale = cfg.c_puct * 0.5 * scale;

            int best_i = 0;
            double best_ucb = -1e18;
            for (std::size_t i = 0; i < n; ++i) {
                const int na_real = node.visits[i];
                const int vl = node.virtual_loss[i];
                const int na_eff = na_real + vl;
                const double q = (na_real > 0)
                    ? ((node.mean_score[i] * static_cast<double>(na_real) + fpu * static_cast<double>(vl)) /
                       static_cast<double>(na_eff))
                    : fpu;
                const double u = c_scale * node.priors[i] * sqrt_parent / (1.0 + static_cast<double>(na_eff));
                const double val = q + u;
                if (val > best_ucb) {
                    best_ucb = val;
                    best_i = static_cast<int>(i);
                }
            }
            return best_i;
        }

        RolloutResult evaluate_leaf(
            const BaseState& s,
            const ExtraState& extra,
            const GoalConfig& goal,
            const GameDatabase& db,
            Rng& active_rng,
            const IUafEvaluator* eval,
            ChanceNode* cache_target = nullptr) {
            if (Scenario::is_terminal(s, extra)) {
                RolloutResult r;
                r.score = evaluate_final_score(s, goal, db);
                for (int i = 0; i < 5; ++i) {
                    const int capped = std::min(static_cast<int>(s.stats[i]), static_cast<int>(s.stat_caps[i]));
                    r.final_raw_stats[i] = internal_to_raw_stat(capped);
                }
                r.final_skill_pt = s.skill_pt;
                r.residual_var = 0.0;
                return r;
            }
            if constexpr (ScenarioNnTraits<Scenario>::supported) {
                if (eval != nullptr && eval->is_ready()) {
                    std::array<float, kUafInputFloats> tokens{};
                    UafEvalOutput nn_out{};
                    if (ScenarioNnTraits<Scenario>::encode_tokens(s, extra, goal, db, tokens) &&
                        eval->evaluate_batch(tokens.data(), 1, &nn_out)) {
                        const double denorm_mu = ScenarioNnTraits<Scenario>::denormalize_score(nn_out.value_mu, goal);
                        if (cache_target != nullptr) {
                            cache_target->cached_policy_logits = nn_out.policy_logits;
                            cache_target->cached_value_mu = denorm_mu;
                            cache_target->has_cached_nn = true;
                        }
                        RolloutResult r;
                        r.score = denorm_mu;
                        const double sigma_raw = std::max(
                            0.0, static_cast<double>(nn_out.value_sigma) * ScenarioNnTraits<Scenario>::score_scale(goal));
                        r.residual_var = sigma_raw * sigma_raw;
                        for (int i = 0; i < 5; ++i) {
                            r.final_raw_stats[i] = static_cast<int>(std::lround(nn_out.aux_final_stats[i]));
                        }
                        r.final_skill_pt = static_cast<int>(std::lround(nn_out.aux_final_pt));
                        return r;
                    }
                }
            } else {
                (void)eval;
                (void)cache_target;
            }
            return HeuristicPolicy<Scenario>::rollout_to_end(s, extra, goal, db, active_rng);
        }

        static double get_nn_score_scale(const GoalConfig& goal, const IUafEvaluator* eval) noexcept {
            if constexpr (ScenarioNnTraits<Scenario>::supported) {
                if (eval != nullptr && eval->is_ready()) {
                    return ScenarioNnTraits<Scenario>::score_scale(goal);
                }
            }
            (void)goal;
            (void)eval;
            return 0.0;
        }

        RolloutResult simulate_root(
            const BaseState& s,
            const ExtraState& extra,
            const GoalConfig& goal,
            const SearchConfig& cfg,
            const GameDatabase& db,
            int warmup,
            const IUafEvaluator* eval = nullptr) {
            const double nn_score_scale = get_nn_score_scale(goal, eval);
            const int a_idx = select_action(d_nodes[0], cfg, warmup, nn_score_scale);
            if (a_idx < 0) {
                return evaluate_leaf(s, extra, goal, db, rng, eval);
            }
            const int visit_k = d_nodes[0].visits[a_idx];
            Rng sim_rng(get_visit_seed(visit_k));
            return simulate_with_action(0, a_idx, s, extra, 0, goal, cfg, db, sim_rng, eval);
        }

        RolloutResult simulate(
            int d_idx,
            const BaseState& s,
            const ExtraState& extra,
            int depth,
            const GoalConfig& goal,
            const SearchConfig& cfg,
            const GameDatabase& db,
            Rng& active_rng,
            const IUafEvaluator* eval = nullptr) {
            if (Scenario::is_terminal(s, extra) || depth >= cfg.max_depth) {
                return evaluate_leaf(s, extra, goal, db, active_rng, eval);
            }

            const double nn_score_scale = get_nn_score_scale(goal, eval);
            const int a_idx = select_action(d_nodes[d_idx], cfg, 0, nn_score_scale);
            if (a_idx < 0) {
                return evaluate_leaf(s, extra, goal, db, active_rng, eval);
            }
            return simulate_with_action(d_idx, a_idx, s, extra, depth, goal, cfg, db, active_rng, eval);
        }

        RolloutResult simulate_with_action(
            int d_idx,
            int a_idx,
            const BaseState& s,
            const ExtraState& extra,
            int depth,
            const GoalConfig& goal,
            const SearchConfig& cfg,
            const GameDatabase& db,
            Rng& active_rng,
            const IUafEvaluator* eval = nullptr) {
            const Action chosen = d_nodes[d_idx].actions[a_idx];
            const int na = d_nodes[d_idx].visits[a_idx];
            const int max_chance = std::max(
                1,
                static_cast<int>(std::ceil(cfg.pw_c * std::pow(static_cast<double>(na + 1), cfg.pw_alpha))));

            int c_idx = -1;
            bool was_new = false;
            if (d_nodes[d_idx].chance_count[a_idx] < max_chance) {
                const int c_ord = d_nodes[d_idx].chance_count[a_idx];
                Rng step_rng(get_depth_chance_seed(depth, c_ord));
                c_idx = static_cast<int>(c_nodes.size());
                c_nodes.emplace_back();
                ChanceNode& cn = c_nodes[c_idx];
                cn.state = s;
                cn.extra = extra;
                Scenario::step(cn.state, cn.extra, chosen, db, step_rng);
                cn.next_sibling = d_nodes[d_idx].first_chance_idx[a_idx];
                d_nodes[d_idx].first_chance_idx[a_idx] = c_idx;
                d_nodes[d_idx].chance_count[a_idx]++;
                was_new = true;
            } else {
                int cur = d_nodes[d_idx].first_chance_idx[a_idx];
                int min_v = std::numeric_limits<int>::max();
                while (cur >= 0) {
                    if (c_nodes[cur].visits < min_v) {
                        min_v = c_nodes[cur].visits;
                        c_idx = cur;
                    }
                    cur = c_nodes[cur].next_sibling;
                }
            }

            RolloutResult res;
            if (was_new || depth + 1 >= cfg.max_depth ||
                Scenario::is_terminal(c_nodes[c_idx].state, c_nodes[c_idx].extra)) {
                res = evaluate_leaf(
                    c_nodes[c_idx].state, c_nodes[c_idx].extra, goal, db, active_rng, eval, &c_nodes[c_idx]);
            } else {
                if (c_nodes[c_idx].decision_node_idx < 0) {
                    const std::array<float, kUafPolicySize>* cached_ptr =
                        c_nodes[c_idx].has_cached_nn ? &c_nodes[c_idx].cached_policy_logits : nullptr;
                    const double* cached_val_ptr =
                        c_nodes[c_idx].has_cached_nn ? &c_nodes[c_idx].cached_value_mu : nullptr;
                    c_nodes[c_idx].decision_node_idx = create_decision_node(
                        c_nodes[c_idx].state, c_nodes[c_idx].extra, goal, db, eval, cached_ptr, false, cached_val_ptr);
                }
                const int child_d = c_nodes[c_idx].decision_node_idx;
                const BaseState child_s = c_nodes[c_idx].state;
                const ExtraState child_e = c_nodes[c_idx].extra;
                res = simulate(child_d, child_s, child_e, depth + 1, goal, cfg, db, active_rng, eval);
            }

            c_nodes[c_idx].visits++;

            // Welford update on DecisionNode[d_idx], action a_idx
            DecisionNode& node = d_nodes[d_idx];
            node.total_visits++;
            const int n_old = node.visits[a_idx];
            const int n_new = n_old + 1;
            const double delta = res.score - node.mean_score[a_idx];
            const double new_mean = node.mean_score[a_idx] + delta / static_cast<double>(n_new);
            const double delta2 = res.score - new_mean;
            node.mean_score[a_idx] = new_mean;
            node.m2_score[a_idx] += delta * delta2;
            node.sum_residual_var[a_idx] += res.residual_var;
            node.visits[a_idx] = n_new;
            for (int i = 0; i < 5; ++i) {
                node.sum_final_stats[a_idx][i] += static_cast<double>(res.final_raw_stats[i]);
            }
            node.sum_final_pt[a_idx] += static_cast<double>(res.final_skill_pt);

            return res;
        }

        void collect_root_batch_nn(
            int batch_k,
            const BaseState& s,
            const ExtraState& extra,
            const GoalConfig& goal,
            const SearchConfig& cfg,
            const GameDatabase& db,
            int warmup,
            std::vector<float>& shared_tokens,
            int& io_global_slot,
            std::vector<PendingSim>& out_sims,
            const IUafEvaluator* fallback_eval = nullptr) {
            out_sims.clear();
            if constexpr (!ScenarioNnTraits<Scenario>::supported) {
                (void)batch_k; (void)s; (void)extra; (void)goal; (void)cfg; (void)db;
                (void)warmup; (void)shared_tokens; (void)io_global_slot; (void)fallback_eval;
                return;
            } else {
                const double nn_score_scale = ScenarioNnTraits<Scenario>::score_scale(goal);
                out_sims.resize(static_cast<std::size_t>(batch_k));
                for (int k = 0; k < batch_k; ++k) {
                    PendingSim& ps = out_sims[static_cast<std::size_t>(k)];
                    int cur_d = 0;
                    BaseState cur_s = s;
                    ExtraState cur_e = extra;
                    int depth = 0;

                    int a_idx = select_action(d_nodes[0], cfg, warmup, nn_score_scale);
                    if (a_idx < 0) {
                        ps.leaf_s = cur_s;
                        ps.leaf_e = cur_e;
                        ps.res = evaluate_leaf(cur_s, cur_e, goal, db, rng, nullptr);
                        continue;
                    }

                    const int visit_k = d_nodes[0].visits[a_idx] + d_nodes[0].virtual_loss[a_idx];
                    Rng active_rng(get_visit_seed(visit_k));

                    while (true) {
                        const int na = d_nodes[cur_d].visits[a_idx] + d_nodes[cur_d].virtual_loss[a_idx];
                        d_nodes[cur_d].virtual_loss[a_idx]++;
                        d_nodes[cur_d].total_virtual_loss++;
                        ps.path_edges.emplace_back(cur_d, a_idx);

                        const Action chosen = d_nodes[cur_d].actions[a_idx];
                        const int max_chance = std::max(
                            1,
                            static_cast<int>(std::ceil(cfg.pw_c * std::pow(static_cast<double>(na + 1), cfg.pw_alpha))));

                        int c_idx = -1;
                        bool was_new = false;
                        if (d_nodes[cur_d].chance_count[a_idx] < max_chance) {
                            const int c_ord = d_nodes[cur_d].chance_count[a_idx];
                            Rng step_rng(get_depth_chance_seed(depth, c_ord));
                            c_idx = static_cast<int>(c_nodes.size());
                            c_nodes.emplace_back();
                            ChanceNode& cn = c_nodes[c_idx];
                            cn.state = cur_s;
                            cn.extra = cur_e;
                            Scenario::step(cn.state, cn.extra, chosen, db, step_rng);
                            cn.next_sibling = d_nodes[cur_d].first_chance_idx[a_idx];
                            d_nodes[cur_d].first_chance_idx[a_idx] = c_idx;
                            d_nodes[cur_d].chance_count[a_idx]++;
                            was_new = true;
                        } else {
                            int cur = d_nodes[cur_d].first_chance_idx[a_idx];
                            int min_v = std::numeric_limits<int>::max();
                            while (cur >= 0) {
                                const int c_eff = c_nodes[cur].visits + c_nodes[cur].virtual_loss;
                                if (c_eff < min_v) {
                                    min_v = c_eff;
                                    c_idx = cur;
                                }
                                cur = c_nodes[cur].next_sibling;
                            }
                        }

                        c_nodes[c_idx].virtual_loss++;
                        ps.path_chances.push_back(c_idx);

                        const bool same_batch_pending = (c_nodes[c_idx].pending_batch_slot >= 0);
                        if (was_new || same_batch_pending || depth + 1 >= cfg.max_depth ||
                            Scenario::is_terminal(c_nodes[c_idx].state, c_nodes[c_idx].extra)) {
                            ps.leaf_c_idx = c_idx;
                            ps.leaf_s = c_nodes[c_idx].state;
                            ps.leaf_e = c_nodes[c_idx].extra;
                            if (Scenario::is_terminal(ps.leaf_s, ps.leaf_e)) {
                                ps.res = evaluate_leaf(ps.leaf_s, ps.leaf_e, goal, db, active_rng, nullptr);
                            } else if (same_batch_pending) {
                                ps.needs_nn = true;
                                ps.batch_slot = c_nodes[c_idx].pending_batch_slot;
                            } else {
                                std::array<float, kUafInputFloats> tok{};
                                if (ScenarioNnTraits<Scenario>::encode_tokens(ps.leaf_s, ps.leaf_e, goal, db, tok)) {
                                    ps.needs_nn = true;
                                    ps.batch_slot = io_global_slot++;
                                    c_nodes[c_idx].pending_batch_slot = ps.batch_slot;
                                    shared_tokens.insert(shared_tokens.end(), tok.begin(), tok.end());
                                } else {
                                    ps.res = HeuristicPolicy<Scenario>::rollout_to_end(
                                        ps.leaf_s, ps.leaf_e, goal, db, active_rng);
                                }
                            }
                            break;
                        }

                        if (c_nodes[c_idx].decision_node_idx < 0) {
                            const std::array<float, kUafPolicySize>* cached_ptr =
                                c_nodes[c_idx].has_cached_nn ? &c_nodes[c_idx].cached_policy_logits : nullptr;
                            const double* cached_val_ptr =
                                c_nodes[c_idx].has_cached_nn ? &c_nodes[c_idx].cached_value_mu : nullptr;
                            c_nodes[c_idx].decision_node_idx = create_decision_node(
                                c_nodes[c_idx].state, c_nodes[c_idx].extra, goal, db, fallback_eval, cached_ptr, false, cached_val_ptr);
                        }
                        cur_d = c_nodes[c_idx].decision_node_idx;
                        cur_s = c_nodes[c_idx].state;
                        cur_e = c_nodes[c_idx].extra;
                        depth++;

                        a_idx = select_action(d_nodes[cur_d], cfg, 0, nn_score_scale);
                        if (a_idx < 0) {
                            ps.leaf_c_idx = c_idx;
                            ps.leaf_s = cur_s;
                            ps.leaf_e = cur_e;
                            ps.res = evaluate_leaf(ps.leaf_s, ps.leaf_e, goal, db, active_rng, nullptr);
                            break;
                        }
                    }
                }
            }
        }

        void finish_root_batch_nn(
            std::vector<PendingSim>& sims,
            const UafEvalOutput* global_batch_out,
            int global_batch_size,
            bool nn_ok,
            const GoalConfig& goal,
            const GameDatabase& db) {
            if constexpr (!ScenarioNnTraits<Scenario>::supported) {
                (void)sims; (void)global_batch_out; (void)global_batch_size;
                (void)nn_ok; (void)goal; (void)db;
                return;
            } else {
                for (auto& ps : sims) {
                    if (!ps.needs_nn) continue;
                    const bool valid_slot = nn_ok && global_batch_out != nullptr &&
                                            ps.batch_slot >= 0 && ps.batch_slot < global_batch_size;
                    if (valid_slot) {
                        const UafEvalOutput& nn_out = global_batch_out[static_cast<std::size_t>(ps.batch_slot)];
                        const double denorm_mu = ScenarioNnTraits<Scenario>::denormalize_score(nn_out.value_mu, goal);
                        if (ps.leaf_c_idx >= 0) {
                            c_nodes[ps.leaf_c_idx].cached_policy_logits = nn_out.policy_logits;
                            c_nodes[ps.leaf_c_idx].cached_value_mu = denorm_mu;
                            c_nodes[ps.leaf_c_idx].has_cached_nn = true;
                        }
                        ps.res.score = denorm_mu;
                        const double sigma_raw = std::max(
                            0.0, static_cast<double>(nn_out.value_sigma) * ScenarioNnTraits<Scenario>::score_scale(goal));
                        ps.res.residual_var = sigma_raw * sigma_raw;
                        for (int i = 0; i < 5; ++i) {
                            ps.res.final_raw_stats[i] = static_cast<int>(std::lround(nn_out.aux_final_stats[i]));
                        }
                        ps.res.final_skill_pt = static_cast<int>(std::lround(nn_out.aux_final_pt));
                    } else {
                        ps.res = HeuristicPolicy<Scenario>::rollout_to_end(ps.leaf_s, ps.leaf_e, goal, db, rng);
                    }
                }

                // Undo virtual-loss counts and pending batch tags before applying exact Welford backups
                for (const auto& ps : sims) {
                    if (ps.leaf_c_idx >= 0) {
                        c_nodes[ps.leaf_c_idx].pending_batch_slot = -1;
                    }
                    for (const auto& [d_i, a_i] : ps.path_edges) {
                        d_nodes[d_i].virtual_loss[a_i]--;
                        d_nodes[d_i].total_virtual_loss--;
                    }
                    for (int c_i : ps.path_chances) {
                        c_nodes[c_i].virtual_loss--;
                    }
                }

                for (const auto& ps : sims) {
                    for (int c_i : ps.path_chances) {
                        c_nodes[c_i].visits++;
                    }
                    for (const auto& [d_i, a_i] : ps.path_edges) {
                        DecisionNode& node = d_nodes[d_i];
                        node.total_visits++;
                        const int n_old = node.visits[a_i];
                        const int n_new = n_old + 1;
                        const double delta = ps.res.score - node.mean_score[a_i];
                        const double new_mean = node.mean_score[a_i] + delta / static_cast<double>(n_new);
                        const double delta2 = ps.res.score - new_mean;
                        node.mean_score[a_i] = new_mean;
                        node.m2_score[a_i] += delta * delta2;
                        node.sum_residual_var[a_i] += ps.res.residual_var;
                        node.visits[a_i] = n_new;
                        for (int i = 0; i < 5; ++i) {
                            node.sum_final_stats[a_i][i] += static_cast<double>(ps.res.final_raw_stats[i]);
                        }
                        node.sum_final_pt[a_i] += static_cast<double>(ps.res.final_skill_pt);
                    }
                }
            }
        }

        void simulate_root_batch_nn(
            int batch_k,
            const BaseState& s,
            const ExtraState& extra,
            const GoalConfig& goal,
            const SearchConfig& cfg,
            const GameDatabase& db,
            int warmup,
            const IUafEvaluator* eval) {
            if constexpr (!ScenarioNnTraits<Scenario>::supported) {
                for (int k = 0; k < batch_k; ++k) {
                    (void)simulate_root(s, extra, goal, cfg, db, warmup, eval);
                }
                return;
            } else {
                if (batch_k <= 1 || eval == nullptr || !eval->is_ready()) {
                    for (int k = 0; k < batch_k; ++k) {
                        (void)simulate_root(s, extra, goal, cfg, db, warmup, eval);
                    }
                    return;
                }

                std::vector<PendingSim> sims;
                std::vector<float> batch_tokens;
                batch_tokens.reserve(static_cast<std::size_t>(batch_k) * static_cast<std::size_t>(kUafInputFloats));
                int pending_n = 0;
                collect_root_batch_nn(
                    batch_k, s, extra, goal, cfg, db, warmup, batch_tokens, pending_n, sims, eval);

                std::vector<UafEvalOutput> batch_out;
                bool nn_ok = false;
                if (pending_n > 0) {
                    batch_out.resize(static_cast<std::size_t>(pending_n));
                    nn_ok = eval->evaluate_batch(batch_tokens.data(), pending_n, batch_out.data());
                }

                finish_root_batch_nn(sims, batch_out.data(), pending_n, nn_ok, goal, db);
            }
        }

        SearchResult finalize_result(const SearchConfig& cfg, const GoalConfig& goal, bool use_nn) const {
            return StochasticMcts<Scenario>::build_search_result_from_workers(
                this, 1, cfg, goal, use_nn, std::chrono::steady_clock::now());
        }
    };

    static SearchResult search(
        const BaseState& root_state,
        const ExtraState& root_extra,
        const GoalConfig& goal,
        const SearchConfig& cfg,
        const GameDatabase& db) {
        return search_internal(root_state, root_extra, goal, cfg, db, nullptr);
    }

    static SearchResult search_with_nn(
        const BaseState& root_state,
        const ExtraState& root_extra,
        const GoalConfig& goal,
        const SearchConfig& cfg,
        const GameDatabase& db,
        const IUafEvaluator* eval) {
        if constexpr (!ScenarioNnTraits<Scenario>::supported) {
            (void)eval;
            return search(root_state, root_extra, goal, cfg, db);
        } else {
            if (eval == nullptr || !eval->is_ready()) {
                return search(root_state, root_extra, goal, cfg, db);
            }
            if (cfg.max_simulations == 0) {
                return direct_nn_eval(root_state, root_extra, goal, cfg, db, eval);
            }
            return search_internal(root_state, root_extra, goal, cfg, db, eval);
        }
    }

    static EventEvalResult evaluate_event_with_nn(
        const BaseState& base_state,
        const ExtraState& base_extra,
        const EventContext& ctx,
        const GoalConfig& goal,
        const SearchConfig& cfg,
        const GameDatabase& db,
        const IUafEvaluator* eval) {
        if constexpr (!ScenarioNnTraits<Scenario>::supported) {
            (void)eval;
            return evaluate_event(base_state, base_extra, ctx, goal, cfg, db);
        } else {
            if (eval == nullptr || !eval->is_ready() || ctx.options.empty()) {
                return evaluate_event(base_state, base_extra, ctx, goal, cfg, db);
            }
            const auto t_start = std::chrono::steady_clock::now();

            struct OutcomeItem {
                std::size_t opt_idx = 0;
                double weight = 0.0;
                double skill_bonus = 0.0;
                bool is_terminal = false;
                double terminal_score = 0.0;
                int batch_pos = -1;
            };

            std::vector<OutcomeItem> items;
            std::vector<float> batch_tokens;
            int total_nn = 0;

            for (std::size_t oi = 0; oi < ctx.options.size(); ++oi) {
                const auto& opt = ctx.options[oi];
                double total_prob = 0.0;
                for (const auto& o : opt.outcomes) total_prob += std::max(0.0, o.prob);
                if (total_prob <= 0.0) total_prob = 1.0;

                for (const auto& outcome : opt.outcomes) {
                    const double w = std::max(0.0, outcome.prob) / total_prob;
                    if (w <= 0.0 && opt.outcomes.size() > 1) continue;

                    BaseState post_s = base_state;
                    ExtraState post_e = base_extra;
                    apply_event_outcome(post_s, outcome, db.constants, ctx.owner_id);

                    OutcomeItem item;
                    item.opt_idx = oi;
                    item.weight = w;
                    item.skill_bonus = compute_event_outcome_skill_bonus(outcome, ctx);
                    if (Scenario::is_terminal(post_s, post_e)) {
                        item.is_terminal = true;
                        item.terminal_score = evaluate_final_score(post_s, goal, db);
                    } else {
                        Scenario::calculate_training(post_s, post_e, db);
                        const std::size_t off = batch_tokens.size();
                        batch_tokens.resize(off + static_cast<std::size_t>(kUafInputFloats));
                        ScenarioNnTraits<Scenario>::encode_tokens(
                            post_s, post_e, goal, db,
                            std::span<float>(batch_tokens.data() + off, kUafInputFloats));
                        item.batch_pos = total_nn++;
                    }
                    items.push_back(item);
                }
            }

            std::vector<UafEvalOutput> batch_out(static_cast<std::size_t>(std::max(1, total_nn)));
            if (total_nn > 0 && !eval->evaluate_batch(batch_tokens.data(), total_nn, batch_out.data())) {
                return evaluate_event(base_state, base_extra, ctx, goal, cfg, db);
            }

            const double scale = ScenarioNnTraits<Scenario>::score_scale(goal);
            EventEvalResult res;
            res.options.resize(ctx.options.size());
            std::vector<double> sum_w_mean(ctx.options.size(), 0.0);
            std::vector<double> sum_w_sq(ctx.options.size(), 0.0);
            std::vector<double> sum_skill_bonus(ctx.options.size(), 0.0);

            for (const auto& item : items) {
                double mu = 0.0;
                double var = 0.0;
                if (item.is_terminal) {
                    mu = item.terminal_score;
                } else {
                    const UafEvalOutput& nn = batch_out[static_cast<std::size_t>(item.batch_pos)];
                    mu = ScenarioNnTraits<Scenario>::denormalize_score(nn.value_mu, goal);
                    const double sig = std::max(0.0, static_cast<double>(nn.value_sigma) * scale);
                    var = sig * sig;
                }
                const double eff_mean = mu + item.skill_bonus;
                sum_w_mean[item.opt_idx] += item.weight * eff_mean;
                sum_w_sq[item.opt_idx] += item.weight * (var + eff_mean * eff_mean);
                sum_skill_bonus[item.opt_idx] += item.weight * item.skill_bonus;
            }

            for (std::size_t oi = 0; oi < ctx.options.size(); ++oi) {
                const double mean = sum_w_mean[oi];
                const double total_var = std::max(0.0, sum_w_sq[oi] - mean * mean);
                const double std_dev = std::sqrt(total_var);
                EventOptionScore& eos = res.options[oi];
                eos.index = ctx.options[oi].index;
                eos.label = ctx.options[oi].label;
                eos.score_mean = mean;
                eos.score_std = std_dev;
                eos.risk_adjusted_score = mean + cfg.risk_lambda * std_dev;
                eos.skill_bonus = sum_skill_bonus[oi];
            }

            auto best_it = std::max_element(res.options.begin(), res.options.end(),
                [](const EventOptionScore& a, const EventOptionScore& b) {
                    return a.risk_adjusted_score < b.risk_adjusted_score;
                });
            if (best_it != res.options.end()) {
                res.best_option_index = best_it->index;
            }
            const auto t_end = std::chrono::steady_clock::now();
            res.latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            return res;
        }
    }

private:
    static SearchResult direct_nn_eval(
        const BaseState& root_state,
        const ExtraState& root_extra,
        const GoalConfig& goal,
        const SearchConfig& cfg,
        const GameDatabase& db,
        const IUafEvaluator* eval) {
        const auto t_start = std::chrono::steady_clock::now();
        SearchResult out;
        if constexpr (!ScenarioNnTraits<Scenario>::supported) {
            (void)root_state; (void)root_extra; (void)goal; (void)cfg; (void)db; (void)eval;
            return out;
        } else {
            if (Scenario::is_terminal(root_state, root_extra)) return out;
            ActionList actions;
            Scenario::legal_actions(root_state, root_extra, db, actions);
            if (!goal.allow_optional_race && actions.size() > 1) {
                ActionList filtered;
                for (std::size_t i = 0; i < actions.size(); ++i) {
                    if (actions[i].kind != ACT_RACE) filtered.push_back(actions[i]);
                }
                if (!filtered.empty()) actions = filtered;
            }
            const std::size_t n = actions.size();
            if (n == 0) return out;

            std::array<float, kUafInputFloats> tokens{};
            UafEvalOutput nn_out{};
            if (!ScenarioNnTraits<Scenario>::encode_tokens(root_state, root_extra, goal, db, tokens) ||
                !eval->evaluate_batch(tokens.data(), 1, &nn_out)) {
                SearchConfig fallback_cfg = cfg;
                fallback_cfg.max_simulations = 64;
                return search(root_state, root_extra, goal, fallback_cfg, db);
            }

            float max_logit = -std::numeric_limits<float>::infinity();
            std::array<float, kMaxActions> logits{};
            for (std::size_t i = 0; i < n; ++i) {
                const int pidx = ScenarioNnTraits<Scenario>::action_to_policy_index(actions[i]);
                float lv = (pidx >= 0 && pidx < kUafPolicySize) ? nn_out.policy_logits[pidx] : -20.0f;
                if (!std::isfinite(lv)) lv = -20.0f;
                logits[i] = lv;
                if (lv > max_logit) max_logit = lv;
            }

            double sum_exp = 0.0;
            std::array<double, kMaxActions> priors{};
            for (std::size_t i = 0; i < n; ++i) {
                priors[i] = std::exp(std::clamp(static_cast<double>(logits[i] - max_logit), -20.0, 0.0));
                sum_exp += priors[i];
            }
            const double inv = sum_exp > 0.0 ? (1.0 / sum_exp) : (1.0 / static_cast<double>(n));
            for (std::size_t i = 0; i < n; ++i) priors[i] *= inv;

            const double mu = ScenarioNnTraits<Scenario>::denormalize_score(nn_out.value_mu, goal);
            const double sigma = std::max(0.0, static_cast<double>(nn_out.value_sigma) * ScenarioNnTraits<Scenario>::score_scale(goal));
            const double risk_score = mu + cfg.risk_lambda * sigma;

            out.candidates.reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                CandidateStats cs;
                cs.action = actions[i];
                cs.policy_prior = priors[i];
                cs.visits = 0;
                cs.visit_ratio = priors[i];
                cs.score_mean = mu;
                cs.score_std = sigma;
                cs.risk_adjusted_score = risk_score;
                for (int k = 0; k < 5; ++k) cs.expected_final_stats[k] = nn_out.aux_final_stats[k];
                cs.expected_final_pt = nn_out.aux_final_pt;
                out.candidates.push_back(cs);
            }
            std::sort(out.candidates.begin(), out.candidates.end(),
                [](const CandidateStats& a, const CandidateStats& b) {
                    return a.policy_prior > b.policy_prior;
                });
            out.best_action = out.candidates.front().action;
            out.simulations_run = 0;
            const auto t_end = std::chrono::steady_clock::now();
            out.latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            return out;
        }
    }

    static SearchResult build_search_result_from_workers(
        const WorkerContext* workers,
        std::size_t num_workers,
        const SearchConfig& cfg,
        const GoalConfig& goal,
        bool use_nn,
        std::chrono::steady_clock::time_point t_start) {
        SearchResult out;
        if (workers == nullptr || num_workers == 0 || workers[0].d_nodes.empty()) {
            return out;
        }

        const DecisionNode& root0 = workers[0].d_nodes[0];
        const std::size_t n_actions = root0.actions.size();
        if (n_actions == 0) return out;

        int total_sims = 0;
        for (std::size_t wi = 0; wi < num_workers; ++wi) {
            total_sims += workers[wi].sims_run;
        }

        out.simulations_run = total_sims;
        out.candidates.reserve(n_actions);

        for (std::size_t a = 0; a < n_actions; ++a) {
            int n_tot = 0;
            double mean_tot = 0.0;
            double m2_tot = 0.0;
            double sum_res_var = 0.0;
            std::array<double, 5> sum_stats = {0, 0, 0, 0, 0};
            double sum_pt = 0.0;

            for (std::size_t wi = 0; wi < num_workers; ++wi) {
                const DecisionNode& r = workers[wi].d_nodes[0];
                const int n_b = r.visits[a];
                if (n_b == 0) continue;

                const double mean_b = r.mean_score[a];
                const double m2_b = r.m2_score[a];
                if (n_tot == 0) {
                    n_tot = n_b;
                    mean_tot = mean_b;
                    m2_tot = m2_b;
                } else {
                    const double delta = mean_b - mean_tot;
                    const double n_a_d = static_cast<double>(n_tot);
                    const double n_b_d = static_cast<double>(n_b);
                    const double n_ab_d = n_a_d + n_b_d;
                    mean_tot += delta * (n_b_d / n_ab_d);
                    m2_tot += m2_b + delta * delta * (n_a_d * n_b_d / n_ab_d);
                    n_tot += n_b;
                }

                sum_res_var += r.sum_residual_var[a];
                for (int k = 0; k < 5; ++k) sum_stats[k] += r.sum_final_stats[a][k];
                sum_pt += r.sum_final_pt[a];
            }

            CandidateStats cs;
            cs.action = root0.actions[a];
            cs.policy_prior = root0.priors[a];
            cs.visits = n_tot;
            cs.visit_ratio = total_sims > 0 ? static_cast<double>(n_tot) / static_cast<double>(total_sims) : 0.0;
            cs.score_mean = mean_tot;
            const double sample_var = (n_tot > 1) ? std::max(0.0, m2_tot / static_cast<double>(n_tot - 1)) : 0.0;
            const double mean_res_var = (n_tot > 0) ? (sum_res_var / static_cast<double>(n_tot)) : 0.0;
            cs.score_std = std::sqrt(std::max(0.0, sample_var + mean_res_var));
            if (cs.action.kind == ACT_RACE && goal.optional_race_bias != 0.0) {
                cs.score_mean += goal.optional_race_bias;
            }
            cs.risk_adjusted_score = cs.score_mean + cfg.risk_lambda * cs.score_std;
            if (n_tot > 0) {
                const double inv_n = 1.0 / static_cast<double>(n_tot);
                for (int k = 0; k < 5; ++k) cs.expected_final_stats[k] = sum_stats[k] * inv_n;
                cs.expected_final_pt = sum_pt * inv_n;
            }
            out.candidates.push_back(cs);
        }

        int max_visits = 0;
        for (const auto& cs : out.candidates) max_visits = std::max(max_visits, cs.visits);
        if (use_nn) {
            if (cfg.root_select_by_visits != 0 && std::abs(cfg.risk_lambda) < 1e-6) {
                std::sort(out.candidates.begin(), out.candidates.end(),
                    [](const CandidateStats& a, const CandidateStats& b) {
                        if (a.visits != b.visits) return a.visits > b.visits;
                        if (std::abs(a.score_mean - b.score_mean) > 1e-9) return a.score_mean > b.score_mean;
                        return a.policy_prior > b.policy_prior;
                    });
            } else {
                const int min_reliable_visits = std::max(16, max_visits / 4);
                const double se_z = (std::abs(cfg.risk_lambda) < 1e-6) ? 0.75 : 0.50;
                auto lcb_key = [se_z](const CandidateStats& cs) noexcept -> double {
                    const double n_d = static_cast<double>(std::max(1, cs.visits));
                    const double se = cs.score_std / std::sqrt(n_d);
                    return cs.risk_adjusted_score - se_z * se;
                };
                std::sort(out.candidates.begin(), out.candidates.end(),
                    [min_reliable_visits, lcb_key](const CandidateStats& a, const CandidateStats& b) {
                        const bool a_rel = a.visits >= min_reliable_visits;
                        const bool b_rel = b.visits >= min_reliable_visits;
                        if (a_rel != b_rel) return a_rel > b_rel;
                        if (a_rel) {
                            const double ka = lcb_key(a);
                            const double kb = lcb_key(b);
                            if (std::abs(ka - kb) > 1e-9) return ka > kb;
                            if (a.visits != b.visits) return a.visits > b.visits;
                            return a.policy_prior > b.policy_prior;
                        }
                        if (a.visits != b.visits) return a.visits > b.visits;
                        return a.risk_adjusted_score > b.risk_adjusted_score;
                    });
            }
        } else {
            const int min_reliable_visits = std::max(1, max_visits / 3);
            std::sort(out.candidates.begin(), out.candidates.end(),
                [min_reliable_visits](const CandidateStats& a, const CandidateStats& b) {
                    const bool a_rel = a.visits >= min_reliable_visits;
                    const bool b_rel = b.visits >= min_reliable_visits;
                    if (a_rel != b_rel) return a_rel > b_rel;
                    return a.risk_adjusted_score > b.risk_adjusted_score;
                });
        }

        if (!out.candidates.empty()) {
            out.best_action = out.candidates.front().action;
        }
        const auto t_end = std::chrono::steady_clock::now();
        out.latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return out;
    }

    static SearchResult search_internal(
        const BaseState& root_state,
        const ExtraState& root_extra,
        const GoalConfig& goal,
        const SearchConfig& cfg,
        const GameDatabase& db,
        const IUafEvaluator* eval) {
        const auto t_start = std::chrono::steady_clock::now();
        const auto deadline = (cfg.time_budget_ms > 0)
            ? (t_start + std::chrono::milliseconds(cfg.time_budget_ms))
            : (t_start + std::chrono::hours(24));

        SearchResult out;
        if (Scenario::is_terminal(root_state, root_extra)) {
            return out;
        }

        const int num_threads = std::max(1, cfg.num_threads);
        const int max_sims = std::max(1, cfg.max_simulations);
        const bool nn_batched_mode =
            (ScenarioNnTraits<Scenario>::supported && eval != nullptr && eval->is_ready() &&
             cfg.nn_leaf_batch_size > 1);
        const int tail_margin_ms = (cfg.time_budget_ms > 0 && nn_batched_mode)
            ? ((num_threads >= 6)
                ? std::min(cfg.time_budget_ms / 4, 55)
                : std::min(cfg.time_budget_ms / 12, 12))
            : 0;
        const auto dispatch_deadline = (cfg.time_budget_ms > 0)
            ? (t_start + std::chrono::milliseconds(std::max(1, cfg.time_budget_ms - tail_margin_ms)))
            : deadline;

        std::vector<WorkerContext> workers;
        workers.reserve(num_threads);
        Rng master_rng(cfg.seed);
        workers.emplace_back(master_rng.split().next_u64());
        workers.back().create_decision_node(root_state, root_extra, goal, db, eval, nullptr, true);
        for (int i = 1; i < num_threads; ++i) {
            workers.emplace_back(master_rng.split().next_u64());
            workers.back().d_nodes.push_back(workers[0].d_nodes[0]);
        }

        const std::size_t n_actions = workers[0].d_nodes[0].actions.size();
        if (n_actions == 0) return out;

        const bool use_nn = (ScenarioNnTraits<Scenario>::supported && eval != nullptr && eval->is_ready());
        const int worker_budget = std::max(1, max_sims / num_threads);
        const int warmup = use_nn
            ? 0
            : std::max(1, std::min(4, worker_budget / std::max(1, static_cast<int>(n_actions) * 2)));

        std::atomic<int> sims_claimed{0};

        auto worker_fn = [&](int tid) {
            WorkerContext& w = workers[tid];
            constexpr int kBatch = 8;
            const int leaf_batch = nn_batched_mode ? cfg.nn_leaf_batch_size : 1;
            const int claim_step = std::max(kBatch, leaf_batch);
            while (true) {
                if (cfg.time_budget_ms > 0 && std::chrono::steady_clock::now() >= dispatch_deadline) break;
                const int start_i = sims_claimed.fetch_add(claim_step, std::memory_order_relaxed);
                if (start_i >= max_sims) break;
                const int end_i = std::min(start_i + claim_step, max_sims);
                if (leaf_batch > 1) {
                    for (int s_idx = start_i; s_idx < end_i;) {
                        if (cfg.time_budget_ms > 0 && std::chrono::steady_clock::now() >= dispatch_deadline) {
                            break;
                        }
                        const int bk = std::min(leaf_batch, end_i - s_idx);
                        w.simulate_root_batch_nn(bk, root_state, root_extra, goal, cfg, db, warmup, eval);
                        w.sims_run += bk;
                        s_idx += bk;
                    }
                } else {
                    for (int s_idx = start_i; s_idx < end_i; ++s_idx) {
                        if (cfg.time_budget_ms > 0 && (s_idx & 7) == 0 &&
                            std::chrono::steady_clock::now() >= dispatch_deadline) {
                            break;
                        }
                        w.simulate_root(root_state, root_extra, goal, cfg, db, warmup, eval);
                        w.sims_run++;
                    }
                }
            }
        };

        if (num_threads == 1) {
            worker_fn(0);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(num_threads);
            for (int t = 0; t < num_threads; ++t) {
                threads.emplace_back(worker_fn, t);
            }
            for (auto& th : threads) th.join();
        }

        return build_search_result_from_workers(
            workers.data(), workers.size(), cfg, goal, use_nn, t_start);
    }

public:
    static EventEvalResult evaluate_event(
        const BaseState& base_state,
        const ExtraState& base_extra,
        const EventContext& ctx,
        const GoalConfig& goal,
        const SearchConfig& cfg,
        const GameDatabase& db) {
        const auto t_start = std::chrono::steady_clock::now();
        EventEvalResult res;
        if (ctx.options.empty()) return res;

        const int rollouts_per_option = std::clamp(cfg.max_simulations / static_cast<int>(ctx.options.size()), 48, 192);
        const int eval_threads = std::min(4, std::max(1, std::min(cfg.num_threads, rollouts_per_option / 16)));
        Rng master_rng(cfg.seed ^ 0x517CC1B727220A95ULL);
        std::vector<uint64_t> eval_seeds(static_cast<std::size_t>(rollouts_per_option));
        for (int r = 0; r < rollouts_per_option; ++r) {
            eval_seeds[r] = master_rng.next_u64();
        }

        for (const auto& opt : ctx.options) {
            double total_prob = 0.0;
            for (const auto& o : opt.outcomes) total_prob += std::max(0.0, o.prob);
            if (total_prob <= 0.0) total_prob = 1.0;

            double sum_w_mean = 0.0;
            double sum_w_sq = 0.0;
            double sum_skill_bonus = 0.0;

            for (const auto& outcome : opt.outcomes) {
                const double w = std::max(0.0, outcome.prob) / total_prob;
                if (w <= 0.0 && opt.outcomes.size() > 1) continue;

                BaseState post_s = base_state;
                ExtraState post_e = base_extra;
                apply_event_outcome(post_s, outcome, db.constants, ctx.owner_id);
                if (!Scenario::is_terminal(post_s, post_e)) {
                    Scenario::calculate_training(post_s, post_e, db);
                }

                std::vector<double> scores(static_cast<std::size_t>(rollouts_per_option), 0.0);
                if (eval_threads <= 1) {
                    for (int r = 0; r < rollouts_per_option; ++r) {
                        Rng rr(eval_seeds[r]);
                        scores[r] = HeuristicPolicy<Scenario>::rollout_to_end(post_s, post_e, goal, db, rr).score;
                    }
                } else {
                    std::vector<std::thread> threads;
                    threads.reserve(static_cast<std::size_t>(eval_threads));
                    for (int tid = 0; tid < eval_threads; ++tid) {
                        const int r_begin = (rollouts_per_option * tid) / eval_threads;
                        const int r_end = (rollouts_per_option * (tid + 1)) / eval_threads;
                        threads.emplace_back([&, r_begin, r_end]() {
                            for (int r = r_begin; r < r_end; ++r) {
                                Rng rr(eval_seeds[r]);
                                scores[r] = HeuristicPolicy<Scenario>::rollout_to_end(post_s, post_e, goal, db, rr).score;
                            }
                        });
                    }
                    for (auto& th : threads) th.join();
                }

                double mean = 0.0;
                double m2 = 0.0;
                for (int r = 0; r < rollouts_per_option; ++r) {
                    const double d1 = scores[r] - mean;
                    mean += d1 / static_cast<double>(r + 1);
                    const double d2 = scores[r] - mean;
                    m2 += d1 * d2;
                }
                const double var = (rollouts_per_option > 1) ? (m2 / static_cast<double>(rollouts_per_option - 1)) : 0.0;
                const double outcome_skill_bonus = compute_event_outcome_skill_bonus(outcome, ctx);
                const double eff_mean = mean + outcome_skill_bonus;
                sum_w_mean += w * eff_mean;
                sum_w_sq += w * (var + eff_mean * eff_mean);
                sum_skill_bonus += w * outcome_skill_bonus;
            }

            const double total_var = std::max(0.0, sum_w_sq - sum_w_mean * sum_w_mean);
            const double std_dev = std::sqrt(total_var);

            EventOptionScore eos;
            eos.index = opt.index;
            eos.label = opt.label;
            eos.score_mean = sum_w_mean;
            eos.score_std = std_dev;
            eos.risk_adjusted_score = sum_w_mean + cfg.risk_lambda * std_dev;
            eos.skill_bonus = sum_skill_bonus;
            res.options.push_back(std::move(eos));
        }

        auto best_it = std::max_element(res.options.begin(), res.options.end(),
            [](const EventOptionScore& a, const EventOptionScore& b) {
                return a.risk_adjusted_score < b.risk_adjusted_score;
            });
        if (best_it != res.options.end()) {
            res.best_option_index = best_it->index;
        }
        const auto t_end = std::chrono::steady_clock::now();
        res.latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return res;
    }
};

}  // namespace uma
