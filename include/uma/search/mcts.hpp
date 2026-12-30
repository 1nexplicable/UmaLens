#pragma once

#include "uma/core/core_rules.hpp"
#include "uma/core/database.hpp"
#include "uma/core/rng.hpp"
#include "uma/core/scenario_concept.hpp"
#include "uma/core/state.hpp"
#include "uma/core/types.hpp"
#include "uma/nn/evaluator.hpp"
#include "uma/nn/uaf_features.hpp"
#include "uma/search/heuristic.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

namespace uma {

namespace detail {

inline bool evaluate_uaf_single_encoded(
    const IUafEvaluator* eval,
    const std::array<float, kUafInputFloats>& tokens_624,
    UafEvalOutput& out) {
    if (eval == nullptr) return false;
    if (eval->num_tokens() == kUafNumTokens) {
        return eval->evaluate_batch(tokens_624.data(), 1, &out);
    }
    std::array<float, kUafInputFloats> packed{};
    pack_uaf_tokens_for_eval(tokens_624.data(), 1, eval->num_tokens(), packed.data());
    return eval->evaluate_batch(packed.data(), 1, &out);
}

inline bool evaluate_uaf_batch_encoded(
    const IUafEvaluator* eval,
    const std::vector<float>& tokens_624_batch,
    int batch_size,
    UafEvalOutput* out_batch) {
    if (eval == nullptr || batch_size <= 0 || out_batch == nullptr) return false;
    if (eval->num_tokens() == kUafNumTokens) {
        return eval->evaluate_batch(tokens_624_batch.data(), batch_size, out_batch);
    }
    std::vector<float> packed(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(eval->eval_stride()));
    pack_uaf_tokens_for_eval(tokens_624_batch.data(), batch_size, eval->num_tokens(), packed.data());
    return eval->evaluate_batch(packed.data(), batch_size, out_batch);
}

inline void log_mcts_diag(std::atomic<uint64_t>& counter, const char* tag, const char* msg) {
    const uint64_t n = counter.fetch_add(1, std::memory_order_relaxed);
    if (n < 8 || (n & 1023u) == 0) {
        std::cerr << "[uma_mcts] " << tag << ": " << msg << " (count=" << (n + 1) << ")\n";
    }
}

inline void clamp_aux_final_panel(
    const BaseState& s,
    const CoreConstants& c,
    const std::array<float, 5>& pred_raw_stats,
    float pred_pt,
    std::array<int, 5>& out_stats,
    int& out_pt,
    const char* site_tag = "clamp_aux") {
    const int rem_inh =
        (static_cast<int>(s.turn) <= c.inheritance_turns[0] ? 1 : 0) +
        (static_cast<int>(s.turn) <= c.inheritance_turns[1] ? 1 : 0);
    const int cap_growth_per_inh =
        18 * c.inheritance_turn_cap_per_blue_internal +
        c.inheritance_turn_random_cap_max_internal;
    for (int i = 0; i < 5; ++i) {
        const int cur_raw = internal_to_raw_stat(static_cast<int>(s.stats[i]));
        const int cur_cap_raw = internal_to_raw_stat(static_cast<int>(s.stat_caps[i]));
        const int lo = std::min(cur_raw, cur_cap_raw);
        int hi = cur_cap_raw;
        if (rem_inh > 0) {
            const int max_cap_internal = std::min(
                2800,
                static_cast<int>(s.stat_caps[i]) + rem_inh * cap_growth_per_inh);
            hi = std::max(lo, internal_to_raw_stat(max_cap_internal));
        }
        if (!std::isfinite(pred_raw_stats[i])) {
            static std::atomic<uint64_t> stat_nf_counter{0};
            log_mcts_diag(stat_nf_counter, site_tag, "non-finite aux_final_stats, clamped to lo");
            out_stats[i] = lo;
        } else {
            const double clamped = std::clamp(
                static_cast<double>(pred_raw_stats[i]),
                static_cast<double>(lo),
                static_cast<double>(hi));
            out_stats[i] = static_cast<int>(std::lround(clamped));
        }
    }
    const int cur_pt = std::max(0, static_cast<int>(s.skill_pt));
    if (!std::isfinite(pred_pt)) {
        static std::atomic<uint64_t> pt_nf_counter{0};
        log_mcts_diag(pt_nf_counter, site_tag, "non-finite aux_final_pt, clamped to cur_pt");
        out_pt = cur_pt;
    } else {
        const double clamped_pt = std::clamp(static_cast<double>(pred_pt), 0.0, 32767.0);
        out_pt = std::max(cur_pt, static_cast<int>(std::lround(clamped_pt)));
    }
}

}  // namespace detail

template <typename Scenario>
struct ScenarioNnTraits {
    static constexpr bool supported = false;
    static int action_to_policy_index(Action) noexcept { return -1; }
    static bool encode_tokens(
        const BaseState&,
        const typename Scenario::ExtraState&,
        const GoalConfig&,
        const GameDatabase&,
        std::span<float>,
        bool = false) noexcept {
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
        std::span<float> out,
        bool is_afterstate = false) noexcept {
        return uaf_encode_tokens(s, extra, goal, db, out, is_afterstate);
    }
    static double score_scale(const GoalConfig& goal) noexcept { return uaf_score_scale(goal); }
    static double denormalize_score(double v, const GoalConfig& goal) noexcept {
        return uaf_denormalize_score(v, goal);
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
    static constexpr int kTerminalRolloutRemTurns = 3;

    static constexpr bool is_endgame_rollout_leaf(
        const BaseState& s,
        const ExtraState& extra,
        int rem_turn_threshold = kTerminalRolloutRemTurns) noexcept {
        return !Scenario::is_terminal(s, extra) &&
               (static_cast<int>(s.total_turns) - static_cast<int>(s.turn) <= rem_turn_threshold);
    }

    struct RootEvalCache {
        bool has_nn_cache = false;
        bool has_root_state = false;
        double value_mu = 0.0;
        double value_sigma = 0.0;
        std::array<float, 5> aux_final_stats = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float aux_final_pt = 0.0f;
        std::array<int16_t, 5> root_stats = {0, 0, 0, 0, 0};
        std::array<int16_t, 5> root_stat_caps = {0, 0, 0, 0, 0};
        int16_t root_skill_pt = 0;
        int8_t root_turn = 0;
    };
    static_assert(std::is_trivially_copyable_v<RootEvalCache>);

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
        int pending_after_slot = -1;
        int pending_dec_slot = -1;
        int next_sibling = -1;
        // Strictly reserved for dec (is_afterstate=0) evaluations; NEVER populated by V_after.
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
            bool is_afterstate_eval = false;
            int batch_slot = -1;
            RolloutResult res{};
        };

        std::vector<DecisionNode> d_nodes;
        std::vector<ChanceNode> c_nodes;
        std::vector<uint64_t> visit_seeds;
        RootEvalCache root_cache{};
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
            root_cache = RootEvalCache{};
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
            const std::array<float, kUafPolicySize>& policy_logits) {
            const std::size_t n = node.actions.size();
            float max_logit = -std::numeric_limits<float>::infinity();
            std::array<float, kMaxActions> logits{};
            bool bad_logit = false;
            for (std::size_t i = 0; i < n; ++i) {
                const int pidx = ScenarioNnTraits<Scenario>::action_to_policy_index(node.actions[i]);
                float lv = (pidx >= 0 && pidx < kUafPolicySize) ? policy_logits[pidx] : -20.0f;
                if (!std::isfinite(lv)) {
                    lv = -20.0f;
                    bad_logit = true;
                }
                logits[i] = lv;
                if (lv > max_logit) max_logit = lv;
            }
            if (bad_logit) {
                static std::atomic<uint64_t> logit_nf_counter{0};
                detail::log_mcts_diag(logit_nf_counter, "policy_logits", "non-finite legal logit clamped to -20");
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
            if (is_root) {
                root_cache = RootEvalCache{};
                root_cache.has_root_state = true;
                root_cache.root_stats = s.stats;
                root_cache.root_stat_caps = s.stat_caps;
                root_cache.root_skill_pt = s.skill_pt;
                root_cache.root_turn = s.turn;
            }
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
                    if (cached_value_mu != nullptr && !std::isfinite(*cached_value_mu)) {
                        static std::atomic<uint64_t> cn_cached_nf_counter{0};
                        detail::log_mcts_diag(
                            cn_cached_nf_counter, "create_decision_node",
                            "non-finite cached value_mu, falling back to heuristic priors");
                    } else {
                        fill_priors_from_logits(node, *cached_logits);
                        if (cached_value_mu != nullptr) {
                            node.node_value = *cached_value_mu;
                            node.has_node_value = true;
                        }
                        used_nn = true;
                    }
                } else if (eval != nullptr && eval->is_ready()) {
                    std::array<float, kUafInputFloats> tokens{};
                    UafEvalOutput nn_out{};
                    if (ScenarioNnTraits<Scenario>::encode_tokens(s, extra, goal, db, tokens) &&
                        detail::evaluate_uaf_single_encoded(eval, tokens, nn_out)) {
                        const bool raw_finite =
                            std::isfinite(nn_out.value_mu) && std::isfinite(nn_out.value_sigma);
                        const double denorm_mu = raw_finite
                            ? ScenarioNnTraits<Scenario>::denormalize_score(nn_out.value_mu, goal)
                            : std::numeric_limits<double>::quiet_NaN();
                        const double sigma_raw = raw_finite
                            ? std::max(0.0, static_cast<double>(nn_out.value_sigma) *
                                            ScenarioNnTraits<Scenario>::score_scale(goal))
                            : std::numeric_limits<double>::quiet_NaN();
                        if (raw_finite && std::isfinite(denorm_mu) && std::isfinite(sigma_raw)) {
                            fill_priors_from_logits(node, nn_out.policy_logits);
                            node.node_value = denorm_mu;
                            node.has_node_value = true;
                            used_nn = true;
                            if (is_root) {
                                std::array<int, 5> clamped_stats{};
                                int clamped_pt = 0;
                                detail::clamp_aux_final_panel(
                                    s, db.constants, nn_out.aux_final_stats, nn_out.aux_final_pt,
                                    clamped_stats, clamped_pt, "root_nn_cache");
                                root_cache.has_nn_cache = true;
                                root_cache.value_mu = denorm_mu;
                                root_cache.value_sigma = sigma_raw;
                                for (int k = 0; k < 5; ++k) {
                                    root_cache.aux_final_stats[k] = static_cast<float>(clamped_stats[k]);
                                }
                                root_cache.aux_final_pt = static_cast<float>(clamped_pt);
                            }
                        } else {
                            static std::atomic<uint64_t> cn_nf_counter{0};
                            detail::log_mcts_diag(
                                cn_nf_counter, "create_decision_node",
                                "non-finite value_mu/value_sigma, falling back to heuristic priors");
                        }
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
            double nn_score_scale = 0.0,
            double root_race_bias = 0.0) const noexcept {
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
                const double q_bias = (root_race_bias != 0.0 && node.actions[i].kind == ACT_RACE)
                    ? root_race_bias
                    : 0.0;
                const double q = (na_real > 0)
                    ? ((node.mean_score[i] * static_cast<double>(na_real) + fpu * static_cast<double>(vl)) /
                       static_cast<double>(na_eff))
                    : fpu;
                const double u = c_scale * node.priors[i] * sqrt_parent / (1.0 + static_cast<double>(na_eff));
                const double val = (q + q_bias) + u;
                if (val > best_ucb) {
                    best_ucb = val;
                    best_i = static_cast<int>(i);
                }
            }
            return best_i;
        }

        static bool use_afterstate_leaf(const SearchConfig& cfg, const IUafEvaluator* eval) noexcept {
            if constexpr (ScenarioNnTraits<Scenario>::supported) {
                return cfg.use_afterstate != 0 && eval != nullptr && eval->is_ready() &&
                       eval->supports_afterstate();
            } else {
                (void)cfg;
                (void)eval;
                return false;
            }
        }

        RolloutResult evaluate_leaf(
            const BaseState& s,
            const ExtraState& extra,
            const GoalConfig& goal,
            const GameDatabase& db,
            Rng& active_rng,
            const IUafEvaluator* eval,
            ChanceNode* cache_target = nullptr,
            bool allow_endgame_rollout = true,
            int terminal_rollout_rem_turns = kTerminalRolloutRemTurns,
            bool is_afterstate = false) {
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
            if (allow_endgame_rollout && is_endgame_rollout_leaf(s, extra, terminal_rollout_rem_turns)) {
                RolloutResult r = HeuristicPolicy<Scenario>::rollout_to_end(s, extra, goal, db, active_rng);
                r.residual_var = 0.0;
                return r;
            }
            if constexpr (ScenarioNnTraits<Scenario>::supported) {
                if (eval != nullptr && eval->is_ready()) {
                    const bool effective_after = is_afterstate && eval->supports_afterstate();
                    std::array<float, kUafInputFloats> tokens{};
                    UafEvalOutput nn_out{};
                    if (ScenarioNnTraits<Scenario>::encode_tokens(s, extra, goal, db, tokens, effective_after) &&
                        detail::evaluate_uaf_single_encoded(eval, tokens, nn_out)) {
                        const bool raw_finite =
                            std::isfinite(nn_out.value_mu) && std::isfinite(nn_out.value_sigma);
                        const double denorm_mu = raw_finite
                            ? ScenarioNnTraits<Scenario>::denormalize_score(nn_out.value_mu, goal)
                            : std::numeric_limits<double>::quiet_NaN();
                        const double sigma_raw = raw_finite
                            ? std::max(0.0, static_cast<double>(nn_out.value_sigma) *
                                            ScenarioNnTraits<Scenario>::score_scale(goal))
                            : std::numeric_limits<double>::quiet_NaN();
                        const double res_var = sigma_raw * sigma_raw;
                        if (raw_finite && std::isfinite(denorm_mu) &&
                            std::isfinite(sigma_raw) && std::isfinite(res_var)) {
                            if (cache_target != nullptr && !effective_after) {
                                cache_target->cached_policy_logits = nn_out.policy_logits;
                                cache_target->cached_value_mu = denorm_mu;
                                cache_target->has_cached_nn = true;
                            }
                            RolloutResult r;
                            r.score = denorm_mu;
                            r.residual_var = res_var;
                            detail::clamp_aux_final_panel(
                                s, db.constants, nn_out.aux_final_stats, nn_out.aux_final_pt,
                                r.final_raw_stats, r.final_skill_pt, "evaluate_leaf");
                            return r;
                        }
                        static std::atomic<uint64_t> leaf_nf_counter{0};
                        detail::log_mcts_diag(
                            leaf_nf_counter, "evaluate_leaf",
                            "non-finite value_mu/value_sigma, falling back to rollout");
                    }
                }
            } else {
                (void)eval;
                (void)cache_target;
                (void)is_afterstate;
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
            const IUafEvaluator* eval = nullptr,
            int terminal_rollout_rem_turns = kTerminalRolloutRemTurns) {
            const double nn_score_scale = get_nn_score_scale(goal, eval);
            const int a_idx = select_action(d_nodes[0], cfg, warmup, nn_score_scale, goal.optional_race_bias);
            if (a_idx < 0) {
                return evaluate_leaf(s, extra, goal, db, rng, eval, nullptr, false, terminal_rollout_rem_turns);
            }
            const int visit_k = d_nodes[0].visits[a_idx];
            Rng sim_rng(get_visit_seed(visit_k));
            return simulate_with_action(
                0, a_idx, s, extra, 0, goal, cfg, db, sim_rng, eval, terminal_rollout_rem_turns);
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
            const IUafEvaluator* eval = nullptr,
            int terminal_rollout_rem_turns = kTerminalRolloutRemTurns) {
            if (Scenario::is_terminal(s, extra) || depth >= cfg.max_depth ||
                (depth >= 1 && is_endgame_rollout_leaf(s, extra, terminal_rollout_rem_turns))) {
                return evaluate_leaf(
                    s, extra, goal, db, active_rng, eval, nullptr, depth >= 1, terminal_rollout_rem_turns);
            }

            const double nn_score_scale = get_nn_score_scale(goal, eval);
            const int a_idx = select_action(d_nodes[d_idx], cfg, 0, nn_score_scale);
            if (a_idx < 0) {
                return evaluate_leaf(
                    s, extra, goal, db, active_rng, eval, nullptr, depth >= 1, terminal_rollout_rem_turns);
            }
            return simulate_with_action(
                d_idx, a_idx, s, extra, depth, goal, cfg, db, active_rng, eval, terminal_rollout_rem_turns);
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
            const IUafEvaluator* eval = nullptr,
            int terminal_rollout_rem_turns = kTerminalRolloutRemTurns) {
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
            const bool use_after = use_afterstate_leaf(cfg, eval);
            const bool is_term = Scenario::is_terminal(c_nodes[c_idx].state, c_nodes[c_idx].extra);
            const bool is_endgame = !is_term &&
                is_endgame_rollout_leaf(c_nodes[c_idx].state, c_nodes[c_idx].extra, terminal_rollout_rem_turns);
            if (is_term || is_endgame) {
                res = evaluate_leaf(
                    c_nodes[c_idx].state, c_nodes[c_idx].extra, goal, db, active_rng, nullptr,
                    nullptr, true, terminal_rollout_rem_turns, false);
            } else if (was_new || depth + 1 >= cfg.max_depth) {
                // M2 Step 1: when use_after is active, evaluate V_after without caching policy_logits.
                res = evaluate_leaf(
                    c_nodes[c_idx].state, c_nodes[c_idx].extra, goal, db, active_rng, eval,
                    use_after ? nullptr : &c_nodes[c_idx], true, terminal_rollout_rem_turns, use_after);
            } else if (use_after && c_nodes[c_idx].decision_node_idx < 0 && !c_nodes[c_idx].has_cached_nn) {
                // M2 Step 2: Visit 2 performs one dec eval to cache policy_logits and backprops V_dec.
                res = evaluate_leaf(
                    c_nodes[c_idx].state, c_nodes[c_idx].extra, goal, db, active_rng, eval,
                    &c_nodes[c_idx], true, terminal_rollout_rem_turns, false);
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
                res = simulate(
                    child_d, child_s, child_e, depth + 1, goal, cfg, db, active_rng, eval, terminal_rollout_rem_turns);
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
            const IUafEvaluator* fallback_eval = nullptr,
            int terminal_rollout_rem_turns = kTerminalRolloutRemTurns) {
            out_sims.clear();
            if constexpr (!ScenarioNnTraits<Scenario>::supported) {
                (void)batch_k; (void)s; (void)extra; (void)goal; (void)cfg; (void)db;
                (void)warmup; (void)shared_tokens; (void)io_global_slot; (void)fallback_eval;
                (void)terminal_rollout_rem_turns;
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

                    int a_idx = select_action(d_nodes[0], cfg, warmup, nn_score_scale, goal.optional_race_bias);
                    if (a_idx < 0) {
                        ps.leaf_s = cur_s;
                        ps.leaf_e = cur_e;
                        ps.res = evaluate_leaf(
                            cur_s, cur_e, goal, db, rng, nullptr, nullptr, false, terminal_rollout_rem_turns);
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

                        const bool use_after = use_afterstate_leaf(cfg, fallback_eval);
                        const bool is_term = Scenario::is_terminal(c_nodes[c_idx].state, c_nodes[c_idx].extra);
                        const bool is_endgame = !is_term &&
                            is_endgame_rollout_leaf(
                                c_nodes[c_idx].state, c_nodes[c_idx].extra, terminal_rollout_rem_turns);
                        if (is_term || is_endgame) {
                            ps.leaf_c_idx = c_idx;
                            ps.leaf_s = c_nodes[c_idx].state;
                            ps.leaf_e = c_nodes[c_idx].extra;
                            ps.res = evaluate_leaf(
                                ps.leaf_s, ps.leaf_e, goal, db, active_rng, nullptr,
                                nullptr, true, terminal_rollout_rem_turns, false);
                            ps.res.residual_var = 0.0;
                            break;
                        }

                        if (use_after) {
                            if (was_new || depth + 1 >= cfg.max_depth) {
                                // M2 Step 1: Visit 1 (or max-depth leaf) -> V_after, coalescing on pending_after_slot.
                                ps.leaf_c_idx = c_idx;
                                ps.leaf_s = c_nodes[c_idx].state;
                                ps.leaf_e = c_nodes[c_idx].extra;
                                ps.is_afterstate_eval = true;
                                if (c_nodes[c_idx].pending_after_slot >= 0) {
                                    ps.needs_nn = true;
                                    ps.batch_slot = c_nodes[c_idx].pending_after_slot;
                                } else {
                                    std::array<float, kUafInputFloats> tok{};
                                    if (ScenarioNnTraits<Scenario>::encode_tokens(ps.leaf_s, ps.leaf_e, goal, db, tok, true)) {
                                        ps.needs_nn = true;
                                        ps.batch_slot = io_global_slot++;
                                        c_nodes[c_idx].pending_after_slot = ps.batch_slot;
                                        shared_tokens.insert(shared_tokens.end(), tok.begin(), tok.end());
                                    } else {
                                        ps.res = HeuristicPolicy<Scenario>::rollout_to_end(
                                            ps.leaf_s, ps.leaf_e, goal, db, active_rng);
                                    }
                                }
                                break;
                            }
                            if (c_nodes[c_idx].decision_node_idx < 0 && !c_nodes[c_idx].has_cached_nn) {
                                // M2 Step 2: Visit 2 -> dec eval, coalescing on pending_dec_slot (zero sync batch=1).
                                ps.leaf_c_idx = c_idx;
                                ps.leaf_s = c_nodes[c_idx].state;
                                ps.leaf_e = c_nodes[c_idx].extra;
                                ps.is_afterstate_eval = false;
                                if (c_nodes[c_idx].pending_dec_slot >= 0) {
                                    ps.needs_nn = true;
                                    ps.batch_slot = c_nodes[c_idx].pending_dec_slot;
                                } else {
                                    std::array<float, kUafInputFloats> tok{};
                                    if (ScenarioNnTraits<Scenario>::encode_tokens(ps.leaf_s, ps.leaf_e, goal, db, tok, false)) {
                                        ps.needs_nn = true;
                                        ps.batch_slot = io_global_slot++;
                                        c_nodes[c_idx].pending_dec_slot = ps.batch_slot;
                                        shared_tokens.insert(shared_tokens.end(), tok.begin(), tok.end());
                                    } else {
                                        ps.res = HeuristicPolicy<Scenario>::rollout_to_end(
                                            ps.leaf_s, ps.leaf_e, goal, db, active_rng);
                                    }
                                }
                                break;
                            }
                            // M2 Step 3: Visit 3+ -> create DecisionNode from cached dec logits and descend.
                        } else {
                            const bool same_batch_pending = (c_nodes[c_idx].pending_dec_slot >= 0);
                            if (was_new || same_batch_pending || depth + 1 >= cfg.max_depth) {
                                ps.leaf_c_idx = c_idx;
                                ps.leaf_s = c_nodes[c_idx].state;
                                ps.leaf_e = c_nodes[c_idx].extra;
                                ps.is_afterstate_eval = false;
                                if (same_batch_pending) {
                                    ps.needs_nn = true;
                                    ps.batch_slot = c_nodes[c_idx].pending_dec_slot;
                                } else {
                                    std::array<float, kUafInputFloats> tok{};
                                    if (ScenarioNnTraits<Scenario>::encode_tokens(ps.leaf_s, ps.leaf_e, goal, db, tok, false)) {
                                        ps.needs_nn = true;
                                        ps.batch_slot = io_global_slot++;
                                        c_nodes[c_idx].pending_dec_slot = ps.batch_slot;
                                        shared_tokens.insert(shared_tokens.end(), tok.begin(), tok.end());
                                    } else {
                                        ps.res = HeuristicPolicy<Scenario>::rollout_to_end(
                                            ps.leaf_s, ps.leaf_e, goal, db, active_rng);
                                    }
                                }
                                break;
                            }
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
                            ps.res = evaluate_leaf(
                                ps.leaf_s, ps.leaf_e, goal, db, active_rng, nullptr,
                                nullptr, true, terminal_rollout_rem_turns);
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
                    bool used_nn_leaf = false;
                    if (valid_slot) {
                        const UafEvalOutput& nn_out = global_batch_out[static_cast<std::size_t>(ps.batch_slot)];
                        const bool raw_finite =
                            std::isfinite(nn_out.value_mu) && std::isfinite(nn_out.value_sigma);
                        const double denorm_mu = raw_finite
                            ? ScenarioNnTraits<Scenario>::denormalize_score(nn_out.value_mu, goal)
                            : std::numeric_limits<double>::quiet_NaN();
                        const double sigma_raw = raw_finite
                            ? std::max(0.0, static_cast<double>(nn_out.value_sigma) *
                                            ScenarioNnTraits<Scenario>::score_scale(goal))
                            : std::numeric_limits<double>::quiet_NaN();
                        const double res_var = sigma_raw * sigma_raw;
                        if (raw_finite && std::isfinite(denorm_mu) &&
                            std::isfinite(sigma_raw) && std::isfinite(res_var)) {
                            // CRITICAL (§7.2): never cache policy_logits/has_cached_nn from an afterstate V_after eval.
                            if (ps.leaf_c_idx >= 0 && !ps.is_afterstate_eval) {
                                c_nodes[ps.leaf_c_idx].cached_policy_logits = nn_out.policy_logits;
                                c_nodes[ps.leaf_c_idx].cached_value_mu = denorm_mu;
                                c_nodes[ps.leaf_c_idx].has_cached_nn = true;
                            }
                            ps.res.score = denorm_mu;
                            ps.res.residual_var = res_var;
                            detail::clamp_aux_final_panel(
                                ps.leaf_s, db.constants, nn_out.aux_final_stats, nn_out.aux_final_pt,
                                ps.res.final_raw_stats, ps.res.final_skill_pt, "finish_root_batch_nn");
                            used_nn_leaf = true;
                        } else {
                            static std::atomic<uint64_t> fb_nf_counter{0};
                            detail::log_mcts_diag(
                                fb_nf_counter, "finish_root_batch_nn",
                                "non-finite value_mu/value_sigma, falling back to rollout");
                        }
                    }
                    if (!used_nn_leaf) {
                        ps.res = HeuristicPolicy<Scenario>::rollout_to_end(ps.leaf_s, ps.leaf_e, goal, db, rng);
                    }
                }

                // Undo virtual-loss counts and pending batch tags before applying exact Welford backups
                for (const auto& ps : sims) {
                    if (ps.leaf_c_idx >= 0) {
                        c_nodes[ps.leaf_c_idx].pending_after_slot = -1;
                        c_nodes[ps.leaf_c_idx].pending_dec_slot = -1;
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
            const IUafEvaluator* eval,
            int terminal_rollout_rem_turns = kTerminalRolloutRemTurns) {
            if constexpr (!ScenarioNnTraits<Scenario>::supported) {
                for (int k = 0; k < batch_k; ++k) {
                    (void)simulate_root(s, extra, goal, cfg, db, warmup, eval, terminal_rollout_rem_turns);
                }
                return;
            } else {
                if (batch_k <= 1 || eval == nullptr || !eval->is_ready()) {
                    for (int k = 0; k < batch_k; ++k) {
                        (void)simulate_root(s, extra, goal, cfg, db, warmup, eval, terminal_rollout_rem_turns);
                    }
                    return;
                }

                std::vector<PendingSim> sims;
                std::vector<float> batch_tokens;
                batch_tokens.reserve(static_cast<std::size_t>(batch_k) * static_cast<std::size_t>(kUafInputFloats));
                int pending_n = 0;
                collect_root_batch_nn(
                    batch_k, s, extra, goal, cfg, db, warmup, batch_tokens, pending_n, sims,
                    eval, terminal_rollout_rem_turns);

                std::vector<UafEvalOutput> batch_out;
                bool nn_ok = false;
                if (pending_n > 0) {
                    batch_out.resize(static_cast<std::size_t>(pending_n));
                    nn_ok = detail::evaluate_uaf_batch_encoded(eval, batch_tokens, pending_n, batch_out.data());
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

            const bool use_after_event =
                (ctx.event_phase == "pre_deal") && eval->supports_afterstate();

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
                        if (!ScenarioNnTraits<Scenario>::encode_tokens(
                                post_s, post_e, goal, db,
                                std::span<float>(batch_tokens.data() + off, kUafInputFloats),
                                use_after_event)) {
                            return evaluate_event(base_state, base_extra, ctx, goal, cfg, db);
                        }
                        item.batch_pos = total_nn++;
                    }
                    items.push_back(item);
                }
            }

            std::vector<UafEvalOutput> batch_out(static_cast<std::size_t>(std::max(1, total_nn)));
            if (total_nn > 0 && !detail::evaluate_uaf_batch_encoded(eval, batch_tokens, total_nn, batch_out.data())) {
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
                    const bool raw_finite = std::isfinite(nn.value_mu) && std::isfinite(nn.value_sigma);
                    mu = raw_finite
                        ? ScenarioNnTraits<Scenario>::denormalize_score(nn.value_mu, goal)
                        : std::numeric_limits<double>::quiet_NaN();
                    const double sig = raw_finite
                        ? std::max(0.0, static_cast<double>(nn.value_sigma) * scale)
                        : std::numeric_limits<double>::quiet_NaN();
                    var = sig * sig;
                    if (!raw_finite || !std::isfinite(mu) || !std::isfinite(sig) || !std::isfinite(var)) {
                        static std::atomic<uint64_t> ev_nf_counter{0};
                        detail::log_mcts_diag(
                            ev_nf_counter, "evaluate_event_with_nn",
                            use_after_event
                                ? "non-finite afterstate value_mu/value_sigma, falling back to evaluate_event"
                                : "non-finite value_mu/value_sigma, falling back to evaluate_event");
                        return evaluate_event(base_state, base_extra, ctx, goal, cfg, db);
                    }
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
                !detail::evaluate_uaf_single_encoded(eval, tokens, nn_out)) {
                SearchConfig fallback_cfg = cfg;
                fallback_cfg.max_simulations = 64;
                return search(root_state, root_extra, goal, fallback_cfg, db);
            }

            const bool raw_val_finite = std::isfinite(nn_out.value_mu) && std::isfinite(nn_out.value_sigma);
            const double mu = raw_val_finite
                ? ScenarioNnTraits<Scenario>::denormalize_score(nn_out.value_mu, goal)
                : std::numeric_limits<double>::quiet_NaN();
            const double sigma = raw_val_finite
                ? std::max(0.0, static_cast<double>(nn_out.value_sigma) * ScenarioNnTraits<Scenario>::score_scale(goal))
                : std::numeric_limits<double>::quiet_NaN();
            if (!raw_val_finite || !std::isfinite(mu) || !std::isfinite(sigma)) {
                static std::atomic<uint64_t> direct_nf_counter{0};
                detail::log_mcts_diag(
                    direct_nf_counter, "direct_nn_eval",
                    "non-finite value_mu/value_sigma, falling back to search");
                SearchConfig fallback_cfg = cfg;
                fallback_cfg.max_simulations = 64;
                return search(root_state, root_extra, goal, fallback_cfg, db);
            }

            float max_logit = -std::numeric_limits<float>::infinity();
            std::array<float, kMaxActions> logits{};
            bool bad_logit = false;
            for (std::size_t i = 0; i < n; ++i) {
                const int pidx = ScenarioNnTraits<Scenario>::action_to_policy_index(actions[i]);
                float lv = (pidx >= 0 && pidx < kUafPolicySize) ? nn_out.policy_logits[pidx] : -20.0f;
                if (!std::isfinite(lv)) {
                    lv = -20.0f;
                    bad_logit = true;
                }
                logits[i] = lv;
                if (lv > max_logit) max_logit = lv;
            }
            if (bad_logit) {
                static std::atomic<uint64_t> direct_logit_nf_counter{0};
                detail::log_mcts_diag(
                    direct_logit_nf_counter, "direct_nn_eval",
                    "non-finite legal policy_logits clamped to -20");
            }

            double sum_exp = 0.0;
            std::array<double, kMaxActions> priors{};
            for (std::size_t i = 0; i < n; ++i) {
                priors[i] = std::exp(std::clamp(static_cast<double>(logits[i] - max_logit), -20.0, 0.0));
                sum_exp += priors[i];
            }
            const double inv = sum_exp > 0.0 ? (1.0 / sum_exp) : (1.0 / static_cast<double>(n));
            for (std::size_t i = 0; i < n; ++i) priors[i] *= inv;

            std::array<int, 5> clamped_stats{};
            int clamped_pt = 0;
            detail::clamp_aux_final_panel(
                root_state, db.constants, nn_out.aux_final_stats, nn_out.aux_final_pt,
                clamped_stats, clamped_pt, "direct_nn_eval");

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
                for (int k = 0; k < 5; ++k) cs.expected_final_stats[k] = static_cast<double>(clamped_stats[k]);
                cs.expected_final_pt = static_cast<double>(clamped_pt);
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

public:
    static SearchResult build_search_result_from_workers(
        const WorkerContext* workers,
        std::size_t num_workers,
        const SearchConfig& cfg,
        const GoalConfig& goal,
        bool use_nn,
        std::chrono::steady_clock::time_point t_start,
        const BaseState* root_state = nullptr,
        const ExtraState* root_extra = nullptr,
        const GameDatabase* db = nullptr) {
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

        if (total_sims == 0) {
            static std::atomic<uint64_t> zero_sims_counter{0};
            detail::log_mcts_diag(
                zero_sims_counter, "zero_sims_fallback",
                "total_sims == 0 with legal actions, activating two-tier fallback");

            const RootEvalCache& rc = workers[0].root_cache;
            static const CoreConstants kDefaultConstants{};
            const CoreConstants& c = (db != nullptr) ? db->constants : kDefaultConstants;

            double fb_mu = 0.0;
            double fb_sigma = 0.0;
            std::array<double, 5> fb_stats = {0.0, 0.0, 0.0, 0.0, 0.0};
            double fb_pt = 0.0;

            const bool valid_root_nn =
                rc.has_nn_cache && std::isfinite(rc.value_mu) && std::isfinite(rc.value_sigma);
            if (valid_root_nn) {
                fb_mu = rc.value_mu;
                fb_sigma = std::max(0.0, rc.value_sigma);
                if (rc.has_root_state) {
                    BaseState snap{};
                    snap.stats = rc.root_stats;
                    snap.stat_caps = rc.root_stat_caps;
                    snap.skill_pt = rc.root_skill_pt;
                    snap.turn = rc.root_turn;
                    std::array<int, 5> cs{};
                    int cp = 0;
                    detail::clamp_aux_final_panel(
                        snap, c, rc.aux_final_stats, rc.aux_final_pt, cs, cp, "zero_sims_tier1");
                    for (int k = 0; k < 5; ++k) fb_stats[k] = static_cast<double>(cs[k]);
                    fb_pt = static_cast<double>(cp);
                } else {
                    for (int k = 0; k < 5; ++k) {
                        if (std::isfinite(rc.aux_final_stats[k])) {
                            fb_stats[k] = static_cast<double>(std::lround(
                                std::clamp(static_cast<double>(rc.aux_final_stats[k]), 0.0, 2000.0)));
                        } else {
                            static std::atomic<uint64_t> t1_ns_counter{0};
                            detail::log_mcts_diag(t1_ns_counter, "zero_sims_tier1", "non-finite aux_final_stats without root state");
                            fb_stats[k] = 0.0;
                        }
                    }
                    if (std::isfinite(rc.aux_final_pt)) {
                        fb_pt = static_cast<double>(std::lround(
                            std::clamp(static_cast<double>(rc.aux_final_pt), 0.0, 32767.0)));
                    } else {
                        static std::atomic<uint64_t> t1_np_counter{0};
                        detail::log_mcts_diag(t1_np_counter, "zero_sims_tier1", "non-finite aux_final_pt without root state");
                        fb_pt = 0.0;
                    }
                }
            } else {
                if (rc.has_nn_cache) {
                    static std::atomic<uint64_t> t1_bad_counter{0};
                    detail::log_mcts_diag(
                        t1_bad_counter, "zero_sims_tier2",
                        "root NN cache had non-finite value_mu/value_sigma, falling through to Tier 2");
                }
                if (root_state != nullptr && root_extra != nullptr && db != nullptr) {
                    Rng fb_rng(cfg.seed ^ 0xA5A5A5A55A5A5A5AULL);
                    RolloutResult rr = HeuristicPolicy<Scenario>::rollout_to_end(
                        *root_state, *root_extra, goal, *db, fb_rng);
                    if (!std::isfinite(rr.score)) {
                        rr.score = evaluate_final_score(*root_state, goal, *db);
                    }
                    fb_mu = std::isfinite(rr.score) ? rr.score : 0.0;
                    fb_sigma = 0.0;
                    std::array<float, 5> raw_f{};
                    for (int k = 0; k < 5; ++k) raw_f[k] = static_cast<float>(rr.final_raw_stats[k]);
                    std::array<int, 5> cs{};
                    int cp = 0;
                    detail::clamp_aux_final_panel(
                        *root_state, c, raw_f, static_cast<float>(rr.final_skill_pt),
                        cs, cp, "zero_sims_tier2");
                    for (int k = 0; k < 5; ++k) fb_stats[k] = static_cast<double>(cs[k]);
                    fb_pt = static_cast<double>(cp);
                } else {
                    for (int k = 0; k < 5; ++k) {
                        const int cur_raw = internal_to_raw_stat(static_cast<int>(rc.root_stats[k]));
                        const int cap_raw = internal_to_raw_stat(static_cast<int>(rc.root_stat_caps[k]));
                        fb_stats[k] = static_cast<double>(std::max(0, std::min(cur_raw, cap_raw)));
                    }
                    fb_pt = static_cast<double>(std::max(0, static_cast<int>(rc.root_skill_pt)));
                    if (root0.has_node_value && std::isfinite(root0.node_value)) {
                        fb_mu = root0.node_value;
                    } else if (goal.mode == GoalMode::CustomWeights) {
                        double sc = 0.0;
                        for (int k = 0; k < 5; ++k) {
                            const double r = fb_stats[k];
                            const double t = static_cast<double>(goal.stat_targets[k]);
                            const double eval_1d = (r <= t)
                                ? (r * goal.weights_below_target[k])
                                : (t * goal.weights_below_target[k] + (r - t) * goal.weights_above_target[k]);
                            sc += eval_1d * 3.0;
                        }
                        sc += fb_pt * goal.skill_pt_weight * 3.0;
                        fb_mu = sc;
                    } else {
                        double sc = 0.0;
                        for (int k = 0; k < 5; ++k) sc += fb_stats[k] * 3.0;
                        sc += fb_pt * 2.0;
                        fb_mu = sc;
                    }
                    fb_sigma = 0.0;
                }
            }

            const double fb_risk = fb_mu + cfg.risk_lambda * fb_sigma;
            for (std::size_t a = 0; a < n_actions; ++a) {
                CandidateStats cs;
                cs.action = root0.actions[a];
                cs.policy_prior = root0.priors[a];
                cs.visits = 0;
                cs.visit_ratio = root0.priors[a];
                cs.score_mean = fb_mu;
                cs.score_std = fb_sigma;
                cs.risk_adjusted_score = fb_risk;
                cs.expected_final_stats = fb_stats;
                cs.expected_final_pt = fb_pt;
                out.candidates.push_back(cs);
            }
            std::sort(out.candidates.begin(), out.candidates.end(),
                [](const CandidateStats& a, const CandidateStats& b) {
                    return a.policy_prior > b.policy_prior;
                });
            out.best_action = out.candidates.front().action;
            const auto t_end = std::chrono::steady_clock::now();
            out.latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
            return out;
        }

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
            if (n_tot > 0 && cs.action.kind == ACT_RACE && goal.optional_race_bias != 0.0) {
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

        sort_candidates_after_search(out.candidates, cfg, use_nn);
        if (!out.candidates.empty()) {
            out.best_action = out.candidates.front().action;
        }
        const auto t_end = std::chrono::steady_clock::now();
        out.latency_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return out;
    }

private:
    static void sort_candidates_after_search(
        std::vector<CandidateStats>& candidates,
        const SearchConfig& cfg,
        bool use_nn) {
        int max_visits = 0;
        for (const auto& cs : candidates) max_visits = std::max(max_visits, cs.visits);
        if (use_nn) {
            if (cfg.root_select_by_visits != 0 && std::abs(cfg.risk_lambda) < 1e-6) {
                std::sort(candidates.begin(), candidates.end(),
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
                std::sort(candidates.begin(), candidates.end(),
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
                        if (std::abs(a.risk_adjusted_score - b.risk_adjusted_score) > 1e-9) {
                            return a.risk_adjusted_score > b.risk_adjusted_score;
                        }
                        return a.policy_prior > b.policy_prior;
                    });
            }
        } else {
            const int min_reliable_visits = std::max(1, max_visits / 3);
            std::sort(candidates.begin(), candidates.end(),
                [min_reliable_visits](const CandidateStats& a, const CandidateStats& b) {
                    const bool a_rel = a.visits >= min_reliable_visits;
                    const bool b_rel = b.visits >= min_reliable_visits;
                    if (a_rel != b_rel) return a_rel > b_rel;
                    if (std::abs(a.risk_adjusted_score - b.risk_adjusted_score) > 1e-9) {
                        return a.risk_adjusted_score > b.risk_adjusted_score;
                    }
                    return a.policy_prior > b.policy_prior;
                });
        }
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
                const bool must_run_first = (tid == 0 && w.sims_run == 0);
                if (!must_run_first && cfg.time_budget_ms > 0 &&
                    std::chrono::steady_clock::now() >= dispatch_deadline) break;
                const int start_i = sims_claimed.fetch_add(claim_step, std::memory_order_relaxed);
                if (start_i >= max_sims) break;
                const int end_i = std::min(start_i + claim_step, max_sims);
                if (leaf_batch > 1) {
                    for (int s_idx = start_i; s_idx < end_i;) {
                        const bool inner_must_run = (tid == 0 && w.sims_run == 0);
                        if (!inner_must_run && cfg.time_budget_ms > 0 &&
                            std::chrono::steady_clock::now() >= dispatch_deadline) {
                            break;
                        }
                        const int bk = std::min(leaf_batch, end_i - s_idx);
                        w.simulate_root_batch_nn(bk, root_state, root_extra, goal, cfg, db, warmup, eval);
                        w.sims_run += bk;
                        s_idx += bk;
                    }
                } else {
                    for (int s_idx = start_i; s_idx < end_i; ++s_idx) {
                        const bool inner_must_run = (tid == 0 && w.sims_run == 0);
                        if (!inner_must_run && cfg.time_budget_ms > 0 && (s_idx & 7) == 0 &&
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
            workers.data(), workers.size(), cfg, goal, use_nn, t_start, &root_state, &root_extra, &db);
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

        constexpr bool kHasDistributeFromAfterstate = requires(
            BaseState& rs, ExtraState& re, const GameDatabase& rdb, Rng& rrng) {
            Scenario::distribute_from_afterstate(rs, re, rdb, rrng);
        };
        const bool redeal_pre_deal = kHasDistributeFromAfterstate && (ctx.event_phase == "pre_deal");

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
                if (!redeal_pre_deal && !Scenario::is_terminal(post_s, post_e)) {
                    Scenario::calculate_training(post_s, post_e, db);
                }

                auto run_single_rollout = [&](int r) -> double {
                    Rng rr(eval_seeds[r]);
                    if constexpr (kHasDistributeFromAfterstate) {
                        if (redeal_pre_deal) {
                            BaseState roll_s = post_s;
                            ExtraState roll_e = post_e;
                            Rng dist_rng = rr.split();
                            Scenario::distribute_from_afterstate(roll_s, roll_e, db, dist_rng);
                            return HeuristicPolicy<Scenario>::rollout_to_end(roll_s, roll_e, goal, db, rr).score;
                        }
                    }
                    return HeuristicPolicy<Scenario>::rollout_to_end(post_s, post_e, goal, db, rr).score;
                };

                std::vector<double> scores(static_cast<std::size_t>(rollouts_per_option), 0.0);
                if (eval_threads <= 1) {
                    for (int r = 0; r < rollouts_per_option; ++r) {
                        scores[r] = run_single_rollout(r);
                    }
                } else {
                    std::vector<std::thread> threads;
                    threads.reserve(static_cast<std::size_t>(eval_threads));
                    for (int tid = 0; tid < eval_threads; ++tid) {
                        const int r_begin = (rollouts_per_option * tid) / eval_threads;
                        const int r_end = (rollouts_per_option * (tid + 1)) / eval_threads;
                        threads.emplace_back([&, r_begin, r_end]() {
                            for (int r = r_begin; r < r_end; ++r) {
                                scores[r] = run_single_rollout(r);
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
