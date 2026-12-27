#include "uma/nn/selfplay.hpp"

#include "uma/core/core_rules.hpp"
#include "uma/core/rng.hpp"
#include "uma/nn/larc_features.hpp"
#include "uma/scenarios/larc/larc_scenario.hpp"
#include "uma/scenarios/uaf/uaf_scenario.hpp"
#include "uma/search/mcts.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <mutex>
#include <span>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

namespace uma {

namespace {

struct CardCatalog {
    std::vector<const SupportCardData*> all_ssr;
    std::array<std::vector<const SupportCardData*>, 5> stat_ssr;
    std::vector<int> all_umas;
    std::vector<int> link_umas;
};

CardCatalog build_catalog(const GameDatabase& db) {
    CardCatalog cat;
    for (const auto& [cid, card] : db.support_cards) {
        if (cid >= 30000) {
            cat.all_ssr.push_back(&card);
            if (card.card_type >= 0 && card.card_type < 5) {
                cat.stat_ssr[card.card_type].push_back(&card);
            }
        }
    }
    if (cat.all_ssr.empty()) {
        for (const auto& [cid, card] : db.support_cards) {
            (void)cid;
            cat.all_ssr.push_back(&card);
        }
    }
    for (const auto& [uid, u] : db.umas) {
        (void)u;
        cat.all_umas.push_back(uid);
        if (db.uaf.is_link_chara(uid)) {
            cat.link_umas.push_back(uid);
        }
    }
    std::sort(cat.all_ssr.begin(), cat.all_ssr.end(),
        [](const SupportCardData* a, const SupportCardData* b) { return a->card_id < b->card_id; });
    for (auto& v : cat.stat_ssr) {
        std::sort(v.begin(), v.end(),
            [](const SupportCardData* a, const SupportCardData* b) { return a->card_id < b->card_id; });
    }
    std::sort(cat.all_umas.begin(), cat.all_umas.end());
    std::sort(cat.link_umas.begin(), cat.link_umas.end());
    return cat;
}

void sample_deck(
    const CardCatalog& cat,
    const GameDatabase& db,
    int trainee_chara_id,
    Rng& rng,
    std::array<int, 6>& out_ids,
    std::array<int, 6>& out_lbs) {
    static constexpr std::array<std::array<int, 6>, 4> kMetaTemplates = {{
        {30161, 30186, 30183, 30187, 30172, 30188},
        {30161, 30134, 30183, 30187, 30147, 30188},
        {30028, 30107, 30186, 30187, 30172, 30188},
        {30161, 30186, 30016, 30183, 30172, 30188}
    }};

    bool use_template = rng.bernoulli(0.40);
    if (use_template) {
        const auto& tmpl = kMetaTemplates[rng.next_int(static_cast<int>(kMetaTemplates.size()))];
        bool valid = true;
        for (int cid : tmpl) {
            const auto* card = db.find_card(cid);
            if (!card || card->chara_id == trainee_chara_id) {
                valid = false;
                break;
            }
        }
        if (valid) {
            out_ids = tmpl;
            for (int i = 0; i < 6; ++i) {
                const int r = rng.next_int(100);
                out_lbs[i] = (r < 60) ? 4 : (r < 85) ? 3 : (r < 95) ? 2 : rng.next_int(2);
            }
            return;
        }
    }

    // Diverse random CN-live SSR mix avoiding trainee chara_id and duplicate chara_id
    std::array<int, 7> used_charas{};
    int used_n = 0;
    if (trainee_chara_id > 0) {
        used_charas[used_n++] = trainee_chara_id;
    }
    auto has_chara = [&](int ch) {
        for (int i = 0; i < used_n; ++i) {
            if (used_charas[i] == ch) return true;
        }
        return false;
    };

    // Slot 5: 75% Ryoka SSR if available, else random friend/stat SSR
    int start_idx = 0;
    if (db.find_card(db.uaf.ryoka.card_id) && rng.bernoulli(0.75)) {
        const auto* ry = db.find_card(db.uaf.ryoka.card_id);
        if (!has_chara(ry->chara_id)) {
            out_ids[5] = ry->card_id;
            used_charas[used_n++] = ry->chara_id;
        } else {
            start_idx = -1;
        }
    } else {
        start_idx = -1;
    }

    const int end_idx = (start_idx == 0) ? 5 : 6;
    for (int i = 0; i < end_idx; ++i) {
        const SupportCardData* picked = nullptr;
        // Encourage balanced stat distribution (spd/wit/pow/gut/sta)
        const int target_type = (i == 0 || i == 1) ? STAT_SPD : (i == 2) ? STAT_WIT : rng.next_int(5);
        const auto& pool = (!cat.stat_ssr[target_type].empty()) ? cat.stat_ssr[target_type] : cat.all_ssr;
        for (int attempt = 0; attempt < 24; ++attempt) {
            const auto* cand = pool[rng.next_int(static_cast<int>(pool.size()))];
            if (!has_chara(cand->chara_id)) {
                picked = cand;
                break;
            }
        }
        if (!picked) {
            for (const auto* cand : cat.all_ssr) {
                if (!has_chara(cand->chara_id)) {
                    picked = cand;
                    break;
                }
            }
        }
        if (!picked) picked = cat.all_ssr[0];
        out_ids[i] = picked->card_id;
        used_charas[used_n++] = picked->chara_id;
    }

    for (int i = 0; i < 6; ++i) {
        const int r = rng.next_int(100);
        out_lbs[i] = (r < 55) ? 4 : (r < 80) ? 3 : (r < 92) ? 2 : rng.next_int(2);
    }
}

void sample_inheritance(
    Rng& rng,
    std::array<int, 5>& out_blue,
    std::array<int16_t, 6>& out_extra) {
    static constexpr std::array<std::array<int, 5>, 6> kBlueTemplates = {{
        {9, 0, 9, 0, 0},
        {6, 6, 6, 0, 0},
        {9, 3, 6, 0, 0},
        {0, 9, 9, 0, 0},
        {6, 0, 6, 6, 0},
        {9, 0, 3, 0, 6}
    }};
    out_blue = kBlueTemplates[rng.next_int(static_cast<int>(kBlueTemplates.size()))];
    for (int i = 0; i < 5; ++i) {
        out_extra[i] = static_cast<int16_t>(10 + rng.next_int(51));
    }
    out_extra[STAT_PT] = static_cast<int16_t>(60 + rng.next_int(81));
}

int sample_uma_id(const CardCatalog& cat, Rng& rng) {
    if (!cat.link_umas.empty() && rng.bernoulli(0.35)) {
        return cat.link_umas[rng.next_int(static_cast<int>(cat.link_umas.size()))];
    }
    if (!cat.all_umas.empty()) {
        return cat.all_umas[rng.next_int(static_cast<int>(cat.all_umas.size()))];
    }
    return 100101;
}

GoalConfig sample_goal_config(Rng& rng) {
    GoalConfig goal;
    if (rng.bernoulli(0.50)) {
        goal.mode = GoalMode::Rating;
        return goal;
    }
    goal.mode = GoalMode::CustomWeights;
    goal.stat_targets = {
        1300 + rng.next_int(5) * 100,  // 1300..1700 spd
        800 + rng.next_int(6) * 100,   // 800..1300 sta
        1000 + rng.next_int(6) * 100,  // 1000..1500 pow
        900 + rng.next_int(6) * 100,   // 900..1400 gut
        1000 + rng.next_int(5) * 100   // 1000..1400 wit
    };
    for (int i = 0; i < 5; ++i) {
        goal.weights_below_target[i] = 0.7 + 0.7 * rng.next_double();
        goal.weights_above_target[i] = 0.10 + 0.25 * rng.next_double();
    }
    goal.skill_pt_weight = 0.30 + 0.40 * rng.next_double();
    return goal;
}

std::string make_shard_filename(const std::string& out_dir, int shard_idx) {
    std::ostringstream oss;
    oss << "uaf_selfplay_" << std::setw(5) << std::setfill('0') << shard_idx << ".bin";
    return (fs::path(out_dir) / oss.str()).string();
}

template <typename NormalizeScoreFn>
void populate_root_q_target(
    SelfplayRecord& rec,
    const SearchResult& sr,
    const GoalConfig& goal,
    NormalizeScoreFn&& normalize_score_fn) {
    double w_sum = 0.0;
    double q_sum = 0.0;
    for (const auto& c : sr.candidates) {
        if (c.visits > 0 && std::isfinite(c.score_mean)) {
            const double w = static_cast<double>(c.visits);
            w_sum += w;
            q_sum += w * c.score_mean;
        }
    }
    if (w_sum > 0.0) {
        const double root_q_raw = q_sum / w_sum;
        if (std::isfinite(root_q_raw)) {
            const float root_q_norm = static_cast<float>(normalize_score_fn(root_q_raw, goal));
            if (std::isfinite(root_q_norm)) {
                rec.root_q_target = root_q_norm;
                rec.flags |= kSelfplayFlagHasRootQ;
            }
        }
    }
}

template <typename ActionList>
Action choose_uaf_selfplay_action(
    const BaseState& s,
    const ActionList& legal,
    const SearchResult& sr,
    int game_idx,
    int& cf_count,
    Rng& rng) {
    Action chosen = sr.candidates.empty() ? legal[0] : sr.best_action;
    if (!sr.candidates.empty() && s.turn < 14) {
        const double u = rng.next_double();
        double acc = 0.0;
        for (const auto& c : sr.candidates) {
            acc += c.visit_ratio;
            if (u <= acc) {
                chosen = c.action;
                break;
            }
        }
        return chosen;
    }

    const bool explore_game = (game_idx % 3 == 0);
    if (explore_game && s.turn >= 14 && s.turn < 70 && cf_count < 2 &&
        !sr.candidates.empty() && rng.bernoulli(0.06)) {
        bool has_rest = false;
        Action rest_act{ACT_REST, 0};
        bool has_outing = false;
        Action outing_act{ACT_OUTING, 0};
        bool found_pref_outing = false;
        for (std::size_t i = 0; i < legal.size(); ++i) {
            const Action& a = legal[i];
            if (a.kind == ACT_REST) {
                has_rest = true;
                rest_act = a;
            } else if (a.kind == ACT_OUTING) {
                if (!has_outing || (!found_pref_outing && a.param == 0)) {
                    has_outing = true;
                    outing_act = a;
                    if (a.param == 0) found_pref_outing = true;
                }
            }
        }

        const double p = rng.next_double();
        if (p < 0.35 && s.energy >= 60 && has_rest) {
            chosen = rest_act;
            cf_count++;
        } else if (p >= 0.35 && p < 0.65 && has_outing) {
            if (chosen.kind == ACT_OUTING) {
                bool found_train = false;
                for (const auto& c : sr.candidates) {
                    if (c.action.kind <= ACT_TRAIN_WIT) {
                        chosen = c.action;
                        found_train = true;
                        break;
                    }
                }
                if (!found_train) {
                    for (std::size_t i = 0; i < legal.size(); ++i) {
                        if (legal[i].kind <= ACT_TRAIN_WIT) {
                            chosen = legal[i];
                            found_train = true;
                            break;
                        }
                    }
                }
                if (found_train) cf_count++;
            } else {
                chosen = outing_act;
                cf_count++;
            }
        } else if (sr.candidates.size() >= 2) {
            const std::size_t max_idx = std::min<std::size_t>(sr.candidates.size(), 6);
            const std::size_t idx = 1 + static_cast<std::size_t>(rng.next_int(static_cast<int>(max_idx - 1)));
            chosen = sr.candidates[idx].action;
            cf_count++;
        }
    }
    return chosen;
}

template <typename Scenario, typename InitGameFn, typename SampleGoalFn, typename EncodeMaskFn, typename NormalizeScoreFn>
void run_interleaved_selfplay_worker(
    const GameDatabase& db,
    const SelfplayConfig& cfg,
    const IUafEvaluator* eval,
    int early_explore_turns,
    bool use_uaf_cf,
    InitGameFn&& init_game_fn,
    SampleGoalFn&& sample_goal_fn,
    EncodeMaskFn&& encode_mask_fn,
    NormalizeScoreFn&& normalize_score_fn,
    std::atomic<int>& next_game,
    std::atomic<bool>& io_failed,
    std::mutex& io_mutex,
    SelfplayStats& stats,
    std::vector<SelfplayRecord>& pending_records,
    int shard_cap,
    double& rating_sum,
    int& rating_count,
    double& custom_sum,
    int& custom_count,
    const std::function<void(std::vector<SelfplayRecord>&)>& flush_shard_locked) {
    using ExtraState = typename Scenario::ExtraState;
    using ActionList = typename Scenario::ActionList;
    using Wctx = typename StochasticMcts<Scenario>::WorkerContext;

    struct GameSlot {
        bool active = false;
        int game_idx = -1;
        int cf_count = 0;
        Rng rng{1};
        BaseState s{};
        ExtraState extra{};
        GoalConfig goal{};
        ActionList legal{};
        std::vector<SelfplayRecord> game_records;
        Wctx wctx{1};
        bool root_ready = false;
        int root_batch_slot = -1;
        SearchConfig scfg{};
        std::vector<typename Wctx::PendingSim> pending_sims;
    };

    const int n_slots = std::max(1, cfg.concurrent_games_per_thread);
    const int leaf_batch = std::max(1, cfg.leaf_batch_size);
    std::vector<GameSlot> slots(static_cast<std::size_t>(n_slots));
    for (auto& sl : slots) {
        sl.game_records.reserve(80);
        sl.pending_sims.reserve(static_cast<std::size_t>(leaf_batch));
    }

    auto claim_new_game = [&](GameSlot& sl) -> bool {
        while (!io_failed.load(std::memory_order_acquire)) {
            const int g = next_game.fetch_add(1, std::memory_order_relaxed);
            if (g >= cfg.games) {
                sl.active = false;
                return false;
            }
            sl.game_idx = g;
            sl.rng = Rng(cfg.seed ^ (static_cast<uint64_t>(g + 1) * 0x9E3779B97F4A7C15ULL));
            sl.goal = sample_goal_fn(sl.rng);
            if (init_game_fn(sl.s, sl.extra, sl.rng)) {
                sl.game_records.clear();
                sl.cf_count = 0;
                sl.root_ready = false;
                sl.root_batch_slot = -1;
                sl.active = true;
                return true;
            }
        }
        sl.active = false;
        return false;
    };

    auto finish_game = [&](GameSlot& sl) {
        const double raw_score = evaluate_final_score(sl.s, sl.goal, db);
        const float norm_val = static_cast<float>(normalize_score_fn(raw_score, sl.goal));
        std::array<float, 5> final_stats{};
        for (int i = 0; i < 5; ++i) {
            const int capped = std::min(static_cast<int>(sl.s.stats[i]), static_cast<int>(sl.s.stat_caps[i]));
            final_stats[i] = static_cast<float>(internal_to_raw_stat(capped));
        }
        const float final_pt = static_cast<float>(sl.s.skill_pt);
        for (auto& rec : sl.game_records) {
            rec.value_target = norm_val;
            rec.final_raw_score = static_cast<float>(raw_score);
            for (int i = 0; i < 5; ++i) rec.final_stats[i] = final_stats[i];
            rec.final_pt = final_pt;
        }
        std::lock_guard<std::mutex> lock(io_mutex);
        if (!io_failed.load(std::memory_order_acquire)) {
            stats.games_completed++;
            stats.total_records += sl.game_records.size();
            if (sl.goal.mode == GoalMode::Rating) {
                rating_sum += raw_score;
                rating_count++;
            } else {
                custom_sum += raw_score;
                custom_count++;
            }
            for (const auto& rec : sl.game_records) {
                pending_records.push_back(rec);
                if (static_cast<int>(pending_records.size()) >= shard_cap) {
                    flush_shard_locked(pending_records);
                    if (io_failed.load(std::memory_order_acquire)) break;
                }
            }
        }
        sl.active = false;
    };

    auto advance_until_decision = [&](GameSlot& sl) {
        while (sl.active && !io_failed.load(std::memory_order_acquire)) {
            if (Scenario::is_terminal(sl.s, sl.extra)) {
                finish_game(sl);
                if (!claim_new_game(sl)) break;
                continue;
            }
            Scenario::legal_actions(sl.s, sl.extra, db, sl.legal);
            if (sl.legal.empty()) {
                Scenario::step(sl.s, sl.extra, Action{ACT_REST, 0}, db, sl.rng);
                continue;
            }
            break;
        }
    };

    auto record_and_step = [&](GameSlot& sl, const SearchResult& sr) {
        SelfplayRecord rec{};
        ScenarioNnTraits<Scenario>::encode_tokens(sl.s, sl.extra, sl.goal, db, rec.tokens);
        encode_mask_fn(sl.legal, rec.legal_mask);
        rec.goal_mode = static_cast<uint8_t>(sl.goal.mode);

        double sum_p = 0.0;
        for (const auto& c : sr.candidates) {
            const int pidx = ScenarioNnTraits<Scenario>::action_to_policy_index(c.action);
            if (pidx >= 0 && pidx < kUafPolicySize && rec.legal_mask[pidx] != 0) {
                const float p = static_cast<float>(std::max(0.0, c.visit_ratio));
                rec.policy_target[pidx] = p;
                sum_p += p;
            }
        }
        if (sum_p > 1e-8) {
            const float inv = static_cast<float>(1.0 / sum_p);
            for (int k = 0; k < kUafPolicySize; ++k) rec.policy_target[k] *= inv;
        } else {
            const float uniform = 1.0f / static_cast<float>(sl.legal.size());
            for (std::size_t i = 0; i < sl.legal.size(); ++i) {
                const int pidx = ScenarioNnTraits<Scenario>::action_to_policy_index(sl.legal[i]);
                if (pidx >= 0 && pidx < kUafPolicySize) rec.policy_target[pidx] = uniform;
            }
        }
        populate_root_q_target(rec, sr, sl.goal, normalize_score_fn);
        sl.game_records.push_back(rec);

        Action chosen = sr.candidates.empty() ? sl.legal[0] : sr.best_action;
        if (use_uaf_cf) {
            chosen = choose_uaf_selfplay_action(sl.s, sl.legal, sr, sl.game_idx, sl.cf_count, sl.rng);
        } else {
            const bool explore_game = (sl.game_idx % 5 == 0);
            if (!sr.candidates.empty() && sl.s.turn < early_explore_turns) {
                const double u = sl.rng.next_double();
                double acc = 0.0;
                for (const auto& c : sr.candidates) {
                    acc += c.visit_ratio;
                    if (u <= acc) {
                        chosen = c.action;
                        break;
                    }
                }
            } else if (explore_game && !sr.candidates.empty() && sl.rng.bernoulli(0.08)) {
                const std::size_t k_pool = std::min<std::size_t>(sr.candidates.size(), 4);
                chosen = sr.candidates[sl.rng.next_int(static_cast<int>(k_pool))].action;
            }
        }
        Scenario::step(sl.s, sl.extra, chosen, db, sl.rng);
        sl.root_ready = false;
    };

    for (auto& sl : slots) {
        if (claim_new_game(sl)) {
            advance_until_decision(sl);
        }
    }

    std::vector<float> shared_tokens;
    shared_tokens.reserve(static_cast<std::size_t>(n_slots) * static_cast<std::size_t>(leaf_batch) * static_cast<std::size_t>(kUafInputFloats));
    std::vector<UafEvalOutput> shared_out;
    shared_out.reserve(static_cast<std::size_t>(n_slots) * static_cast<std::size_t>(leaf_batch));

    while (!io_failed.load(std::memory_order_acquire)) {
        bool any_active = false;
        shared_tokens.clear();
        int global_slot = 0;

        for (auto& sl : slots) {
            if (!sl.active) continue;
            any_active = true;
            if (!sl.root_ready) {
                sl.scfg = SearchConfig{};
                sl.scfg.time_budget_ms = 0;
                sl.scfg.max_simulations = std::max(0, cfg.sims_per_turn);
                sl.scfg.num_threads = 1;
                sl.scfg.max_depth = cfg.max_depth;
                sl.scfg.nn_leaf_batch_size = leaf_batch;
                sl.scfg.seed = sl.rng.next_u64();
                sl.wctx.reset(sl.scfg.seed);

                std::array<float, kUafInputFloats> tok{};
                if (ScenarioNnTraits<Scenario>::encode_tokens(sl.s, sl.extra, sl.goal, db, tok)) {
                    sl.root_batch_slot = global_slot++;
                    shared_tokens.insert(shared_tokens.end(), tok.begin(), tok.end());
                } else {
                    sl.root_batch_slot = -1;
                }
            } else {
                const int bk = std::min(leaf_batch, std::max(1, cfg.sims_per_turn - sl.wctx.sims_run));
                sl.wctx.collect_root_batch_nn(
                    bk, sl.s, sl.extra, sl.goal, sl.scfg, db, 0,
                    shared_tokens, global_slot, sl.pending_sims, nullptr);
            }
        }
        if (!any_active) break;

        bool nn_ok = false;
        if (global_slot > 0) {
            shared_out.resize(static_cast<std::size_t>(global_slot));
            nn_ok = eval->evaluate_batch(shared_tokens.data(), global_slot, shared_out.data());
        }

        for (auto& sl : slots) {
            if (!sl.active) continue;
            if (!sl.root_ready) {
                const bool has_root_nn =
                    nn_ok && sl.root_batch_slot >= 0 && sl.root_batch_slot < global_slot;
                const auto* root_nn = has_root_nn
                    ? &shared_out[static_cast<std::size_t>(sl.root_batch_slot)]
                    : nullptr;
                const std::array<float, kUafPolicySize>* root_logits =
                    root_nn ? &root_nn->policy_logits : nullptr;
                const double root_value_mu = root_nn
                    ? ScenarioNnTraits<Scenario>::denormalize_score(root_nn->value_mu, sl.goal)
                    : 0.0;
                const double* root_val_ptr = root_nn ? &root_value_mu : nullptr;
                sl.wctx.create_decision_node(
                    sl.s, sl.extra, sl.goal, db, nullptr, root_logits, true, root_val_ptr);
                sl.root_ready = true;
                if (cfg.sims_per_turn <= 0) {
                    SearchResult sr;
                    const auto& root0 = sl.wctx.d_nodes[0];
                    sr.candidates.reserve(root0.actions.size());
                    for (std::size_t i = 0; i < root0.actions.size(); ++i) {
                        CandidateStats cs;
                        cs.action = root0.actions[i];
                        cs.policy_prior = root0.priors[i];
                        cs.visit_ratio = root0.priors[i];
                        sr.candidates.push_back(cs);
                    }
                    std::sort(sr.candidates.begin(), sr.candidates.end(),
                        [](const CandidateStats& a, const CandidateStats& b) {
                            return a.policy_prior > b.policy_prior;
                        });
                    if (!sr.candidates.empty()) sr.best_action = sr.candidates.front().action;
                    record_and_step(sl, sr);
                    advance_until_decision(sl);
                }
            } else {
                sl.wctx.finish_root_batch_nn(sl.pending_sims, shared_out.data(), global_slot, nn_ok, sl.goal, db);
                sl.wctx.sims_run += static_cast<int>(sl.pending_sims.size());
                if (sl.wctx.sims_run >= cfg.sims_per_turn) {
                    const SearchResult sr = sl.wctx.finalize_result(sl.scfg, sl.goal, true);
                    record_and_step(sl, sr);
                    advance_until_decision(sl);
                }
            }
        }
    }
}

}  // namespace

bool write_selfplay_shard(
    const std::string& file_path,
    const std::vector<SelfplayRecord>& records,
    std::string* error_msg) {
    std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (error_msg) *error_msg = "Failed to open shard file for writing: " + file_path;
        return false;
    }

    SelfplayShardHeader hdr;
    hdr.num_records = static_cast<uint32_t>(records.size());
    hdr.record_bytes = static_cast<uint32_t>(sizeof(SelfplayRecord));

    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!records.empty()) {
        ofs.write(
            reinterpret_cast<const char*>(records.data()),
            static_cast<std::streamsize>(records.size() * sizeof(SelfplayRecord)));
    }
    ofs.flush();
    if (!ofs.good()) {
        if (error_msg) *error_msg = "Failed writing shard data to: " + file_path;
        return false;
    }
    return true;
}

bool generate_uaf_selfplay_shards(
    const GameDatabase& db,
    const SelfplayConfig& cfg,
    const IUafEvaluator* eval,
    SelfplayStats* out_stats,
    std::string* error_msg) {
    if (cfg.games <= 0) {
        if (error_msg) *error_msg = "Selfplay games must be > 0";
        return false;
    }

    std::error_code ec;
    fs::create_directories(cfg.out_dir, ec);
    if (ec) {
        if (error_msg) *error_msg = "Failed to create selfplay output directory: " + cfg.out_dir;
        return false;
    }

    const CardCatalog cat = build_catalog(db);
    if (cat.all_ssr.empty() || cat.all_umas.empty()) {
        if (error_msg) *error_msg = "GameDatabase missing support cards or umas for selfplay";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int n_threads = std::max(1, std::min(cfg.threads, cfg.games));
    const int shard_cap = std::max(1, cfg.records_per_shard);

    std::atomic<int> next_game{0};
    std::atomic<bool> io_failed{false};
    std::mutex io_mutex;
    std::string io_error;

    std::vector<SelfplayRecord> pending_records;
    pending_records.reserve(static_cast<std::size_t>(shard_cap));
    SelfplayStats stats;

    double rating_sum = 0.0;
    int rating_count = 0;
    double custom_sum = 0.0;
    int custom_count = 0;

    auto flush_shard_locked = [&](std::vector<SelfplayRecord>& buf) {
        if (buf.empty()) return;
        const std::string path = make_shard_filename(cfg.out_dir, stats.shards_written);
        std::string werr;
        if (!write_selfplay_shard(path, buf, &werr)) {
            io_error = std::move(werr);
            io_failed.store(true, std::memory_order_release);
            return;
        }
        stats.shards_written++;
        stats.shard_paths.push_back(path);
        buf.clear();
    };

    auto worker_fn = [&](int /*tid*/) {
        if (cfg.concurrent_games_per_thread > 1 && eval != nullptr && eval->is_ready()) {
            auto init_uaf = [&](BaseState& s, UafExtraState& extra, Rng& rng) -> bool {
                const int uma_id = sample_uma_id(cat, rng);
                const UmaData* uma_data = db.find_uma(uma_id);
                const int trainee_chara_id = uma_data ? uma_data->chara_id : 0;
                const int uma_stars = 3 + rng.next_int(3);
                std::array<int, 6> deck{};
                std::array<int, 6> lbs{};
                sample_deck(cat, db, trainee_chara_id, rng, deck, lbs);
                std::array<int, 5> inh_blue{};
                std::array<int16_t, 6> inh_extra{};
                sample_inheritance(rng, inh_blue, inh_extra);
                return init_uaf_game(s, extra, db, rng, uma_id, uma_stars, deck, lbs, inh_blue, inh_extra);
            };
            run_interleaved_selfplay_worker<UafScenario>(
                db, cfg, eval, 14, true,
                init_uaf,
                [](Rng& r) { return sample_goal_config(r); },
                [](const UafScenario::ActionList& l, std::span<uint8_t> m) { return uaf_encode_legal_mask(l, m); },
                [](double sc, const GoalConfig& g) { return uaf_normalize_score(sc, g); },
                next_game, io_failed, io_mutex, stats, pending_records, shard_cap,
                rating_sum, rating_count, custom_sum, custom_count, flush_shard_locked);
            return;
        }

        std::vector<SelfplayRecord> game_records;
        game_records.reserve(78);

        while (!io_failed.load(std::memory_order_acquire)) {
            const int g = next_game.fetch_add(1, std::memory_order_relaxed);
            if (g >= cfg.games) break;

            Rng rng(cfg.seed ^ (static_cast<uint64_t>(g + 1) * 0x9E3779B97F4A7C15ULL));
            const int uma_id = sample_uma_id(cat, rng);
            const UmaData* uma_data = db.find_uma(uma_id);
            const int trainee_chara_id = uma_data ? uma_data->chara_id : 0;
            const int uma_stars = 3 + rng.next_int(3);

            std::array<int, 6> deck{};
            std::array<int, 6> lbs{};
            sample_deck(cat, db, trainee_chara_id, rng, deck, lbs);
            std::array<int, 5> inh_blue{};
            std::array<int16_t, 6> inh_extra{};
            sample_inheritance(rng, inh_blue, inh_extra);
            const GoalConfig goal = sample_goal_config(rng);

            BaseState s;
            UafExtraState extra;
            if (!init_uaf_game(s, extra, db, rng, uma_id, uma_stars, deck, lbs, inh_blue, inh_extra)) {
                continue;
            }

            game_records.clear();
            int cf_count = 0;
            UafScenario::ActionList legal;

            while (!UafScenario::is_terminal(s, extra)) {
                UafScenario::legal_actions(s, extra, db, legal);
                if (legal.empty()) {
                    UafScenario::step(s, extra, Action{ACT_REST, 0}, db, rng);
                    continue;
                }

                SearchConfig scfg;
                scfg.time_budget_ms = 0;
                scfg.max_simulations = std::max(0, cfg.sims_per_turn);
                scfg.num_threads = 1;
                scfg.max_depth = cfg.max_depth;
                scfg.nn_leaf_batch_size = (eval != nullptr && eval->is_ready()) ? 8 : 1;
                scfg.seed = rng.next_u64();

                const SearchResult sr = StochasticMcts<UafScenario>::search_with_nn(
                    s, extra, goal, scfg, db, eval);

                SelfplayRecord rec{};
                uaf_encode_tokens(s, extra, goal, db, rec.tokens);
                uaf_encode_legal_mask(legal, rec.legal_mask);
                rec.goal_mode = static_cast<uint8_t>(goal.mode);

                double sum_p = 0.0;
                for (const auto& c : sr.candidates) {
                    const int pidx = uaf_action_to_policy_index(c.action);
                    if (pidx >= 0 && pidx < kUafPolicySize && rec.legal_mask[pidx] != 0) {
                        const float p = static_cast<float>(std::max(0.0, c.visit_ratio));
                        rec.policy_target[pidx] = p;
                        sum_p += p;
                    }
                }
                if (sum_p > 1e-8) {
                    const float inv = static_cast<float>(1.0 / sum_p);
                    for (int k = 0; k < kUafPolicySize; ++k) rec.policy_target[k] *= inv;
                } else {
                    const float uniform = 1.0f / static_cast<float>(legal.size());
                    for (std::size_t i = 0; i < legal.size(); ++i) {
                        const int pidx = uaf_action_to_policy_index(legal[i]);
                        if (pidx >= 0 && pidx < kUafPolicySize) rec.policy_target[pidx] = uniform;
                    }
                }
                populate_root_q_target(
                    rec, sr, goal, [](double sc, const GoalConfig& g) { return uaf_normalize_score(sc, g); });
                game_records.push_back(rec);

                // Pick next move: explore early turns (turn < 14) proportional to visit ratio;
                // on explore_game (g % 3 == 0) in [14, 70), inject up to 2 targeted counterfactual
                // perturbations (prob=0.06) while keeping rec.policy_target 100% clean.
                const Action chosen = choose_uaf_selfplay_action(s, legal, sr, g, cf_count, rng);
                UafScenario::step(s, extra, chosen, db, rng);
            }

            const double raw_score = evaluate_final_score(s, goal, db);
            const float norm_val = static_cast<float>(uaf_normalize_score(raw_score, goal));
            std::array<float, 5> final_stats{};
            for (int i = 0; i < 5; ++i) {
                const int capped = std::min(static_cast<int>(s.stats[i]), static_cast<int>(s.stat_caps[i]));
                final_stats[i] = static_cast<float>(internal_to_raw_stat(capped));
            }
            const float final_pt = static_cast<float>(s.skill_pt);

            for (auto& rec : game_records) {
                rec.value_target = norm_val;
                rec.final_raw_score = static_cast<float>(raw_score);
                for (int i = 0; i < 5; ++i) rec.final_stats[i] = final_stats[i];
                rec.final_pt = final_pt;
            }

            std::lock_guard<std::mutex> lock(io_mutex);
            if (io_failed.load(std::memory_order_acquire)) break;
            stats.games_completed++;
            stats.total_records += game_records.size();
            if (goal.mode == GoalMode::Rating) {
                rating_sum += raw_score;
                rating_count++;
            } else {
                custom_sum += raw_score;
                custom_count++;
            }
            for (const auto& rec : game_records) {
                pending_records.push_back(rec);
                if (static_cast<int>(pending_records.size()) >= shard_cap) {
                    flush_shard_locked(pending_records);
                    if (io_failed.load(std::memory_order_acquire)) break;
                }
            }
        }
    };

    if (n_threads == 1) {
        worker_fn(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker_fn, t);
        for (auto& th : pool) th.join();
    }

    {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (!io_failed.load(std::memory_order_acquire) && !pending_records.empty()) {
            flush_shard_locked(pending_records);
        }
    }

    if (io_failed.load(std::memory_order_acquire)) {
        if (error_msg) *error_msg = io_error;
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.avg_rating_score = (rating_count > 0) ? (rating_sum / static_cast<double>(rating_count)) : 0.0;
    stats.avg_custom_score = (custom_count > 0) ? (custom_sum / static_cast<double>(custom_count)) : 0.0;
    if (out_stats) *out_stats = std::move(stats);
    return true;
}

namespace {

void sample_larc_deck(
    const CardCatalog& cat,
    const GameDatabase& db,
    int trainee_chara_id,
    Rng& rng,
    std::array<int, 6>& out_ids,
    std::array<int, 6>& out_lbs) {
    // Popular CN L'Arc SSR templates (featuring Mei Satake 30160)
    static constexpr std::array<std::array<int, 6>, 4> kLarcTemplates = {{
        {30161, 30134, 30152, 30147, 30160, 30107},
        {30161, 30028, 30134, 30147, 30160, 30172},
        {30161, 30152, 30147, 30160, 30016, 30134},
        {30028, 30107, 30134, 30147, 30160, 30161}
    }};

    if (rng.bernoulli(0.35)) {
        const auto& tmpl = kLarcTemplates[rng.next_int(static_cast<int>(kLarcTemplates.size()))];
        bool valid = true;
        for (int cid : tmpl) {
            const auto* card = db.find_card(cid);
            if (!card || card->chara_id == trainee_chara_id) {
                valid = false;
                break;
            }
        }
        if (valid) {
            out_ids = tmpl;
            for (int i = 0; i < 6; ++i) {
                const int r = rng.next_int(100);
                out_lbs[i] = (r < 60) ? 4 : (r < 85) ? 3 : (r < 95) ? 2 : rng.next_int(2);
            }
            return;
        }
    }

    std::array<int, 7> used_charas{};
    int used_n = 0;
    if (trainee_chara_id > 0) used_charas[used_n++] = trainee_chara_id;
    auto has_chara = [&](int ch) {
        for (int i = 0; i < used_n; ++i) {
            if (used_charas[i] == ch) return true;
        }
        return false;
    };

    int end_idx = 6;
    if (db.find_card(db.larc.mei.ssr_card_id) && rng.bernoulli(0.80)) {
        const auto* mei = db.find_card(db.larc.mei.ssr_card_id);
        if (!has_chara(mei->chara_id)) {
            out_ids[5] = mei->card_id;
            used_charas[used_n++] = mei->chara_id;
            end_idx = 5;
        }
    }

    for (int i = 0; i < end_idx; ++i) {
        const SupportCardData* picked = nullptr;
        const int target_type = (i == 0 || i == 1) ? STAT_SPD : (i == 2) ? STAT_WIT : rng.next_int(5);
        const auto& pool = (!cat.stat_ssr[target_type].empty()) ? cat.stat_ssr[target_type] : cat.all_ssr;
        for (int attempt = 0; attempt < 24; ++attempt) {
            const auto* cand = pool[rng.next_int(static_cast<int>(pool.size()))];
            if (!has_chara(cand->chara_id)) {
                picked = cand;
                break;
            }
        }
        if (!picked) {
            for (const auto* cand : cat.all_ssr) {
                if (!has_chara(cand->chara_id)) {
                    picked = cand;
                    break;
                }
            }
        }
        if (!picked) picked = cat.all_ssr[0];
        out_ids[i] = picked->card_id;
        used_charas[used_n++] = picked->chara_id;
    }

    for (int i = 0; i < 6; ++i) {
        const int r = rng.next_int(100);
        out_lbs[i] = (r < 55) ? 4 : (r < 80) ? 3 : (r < 92) ? 2 : rng.next_int(2);
    }
}

GoalConfig sample_larc_goal_config(Rng& rng) {
    GoalConfig goal;
    if (rng.bernoulli(0.50)) {
        goal.mode = GoalMode::Rating;
        return goal;
    }
    goal.mode = GoalMode::CustomWeights;
    goal.stat_targets = {
        1300 + rng.next_int(4) * 100,  // 1300..1600 spd
        800 + rng.next_int(7) * 100,   // 800..1400 sta
        1000 + rng.next_int(6) * 100,  // 1000..1500 pow
        900 + rng.next_int(6) * 100,   // 900..1400 gut
        1000 + rng.next_int(4) * 100   // 1000..1300 wit
    };
    for (int i = 0; i < 5; ++i) {
        goal.weights_below_target[i] = 0.7 + 0.7 * rng.next_double();
        goal.weights_above_target[i] = 0.10 + 0.25 * rng.next_double();
    }
    goal.skill_pt_weight = 0.30 + 0.40 * rng.next_double();
    return goal;
}

std::string make_larc_shard_filename(const std::string& out_dir, int shard_idx) {
    std::ostringstream oss;
    oss << "larc_selfplay_" << std::setw(5) << std::setfill('0') << shard_idx << ".bin";
    return (fs::path(out_dir) / oss.str()).string();
}

}  // namespace

bool generate_larc_selfplay_shards(
    const GameDatabase& db,
    const SelfplayConfig& cfg,
    const IUafEvaluator* eval,
    SelfplayStats* out_stats,
    std::string* error_msg) {
    if (cfg.games <= 0) {
        if (error_msg) *error_msg = "Selfplay games must be > 0";
        return false;
    }

    std::error_code ec;
    fs::create_directories(cfg.out_dir, ec);
    if (ec) {
        if (error_msg) *error_msg = "Failed to create selfplay output directory: " + cfg.out_dir;
        return false;
    }

    CardCatalog cat = build_catalog(db);
    cat.link_umas.clear();
    for (const auto& [uid, u] : db.umas) {
        (void)u;
        if (db.larc.is_link_chara(uid)) cat.link_umas.push_back(uid);
    }
    std::sort(cat.link_umas.begin(), cat.link_umas.end());

    if (cat.all_ssr.empty() || cat.all_umas.empty()) {
        if (error_msg) *error_msg = "GameDatabase missing support cards or umas for selfplay";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int n_threads = std::max(1, std::min(cfg.threads, cfg.games));
    const int shard_cap = std::max(1, cfg.records_per_shard);

    std::atomic<int> next_game{0};
    std::atomic<bool> io_failed{false};
    std::mutex io_mutex;
    std::string io_error;

    std::vector<SelfplayRecord> pending_records;
    pending_records.reserve(static_cast<std::size_t>(shard_cap));
    SelfplayStats stats;

    double rating_sum = 0.0;
    int rating_count = 0;
    double custom_sum = 0.0;
    int custom_count = 0;

    auto flush_shard_locked = [&](std::vector<SelfplayRecord>& buf) {
        if (buf.empty()) return;
        const std::string path = make_larc_shard_filename(cfg.out_dir, stats.shards_written);
        std::string werr;
        if (!write_selfplay_shard(path, buf, &werr)) {
            io_error = std::move(werr);
            io_failed.store(true, std::memory_order_release);
            return;
        }
        stats.shards_written++;
        stats.shard_paths.push_back(path);
        buf.clear();
    };

    auto worker_fn = [&](int /*tid*/) {
        if (cfg.concurrent_games_per_thread > 1 && eval != nullptr && eval->is_ready()) {
            auto init_larc = [&](BaseState& s, LarcExtraState& extra, Rng& rng) -> bool {
                const int uma_id = sample_uma_id(cat, rng);
                const UmaData* uma_data = db.find_uma(uma_id);
                const int trainee_chara_id = uma_data ? uma_data->chara_id : 0;
                const int uma_stars = 3 + rng.next_int(3);
                std::array<int, 6> deck{};
                std::array<int, 6> lbs{};
                sample_larc_deck(cat, db, trainee_chara_id, rng, deck, lbs);
                std::array<int, 5> inh_blue{};
                std::array<int16_t, 6> inh_extra{};
                sample_inheritance(rng, inh_blue, inh_extra);
                return init_larc_game(s, extra, db, rng, uma_id, uma_stars, deck, lbs, inh_blue, inh_extra);
            };
            run_interleaved_selfplay_worker<LarcScenario>(
                db, cfg, eval, 14, false,
                init_larc,
                [](Rng& r) { return sample_larc_goal_config(r); },
                [](const LarcScenario::ActionList& l, std::span<uint8_t> m) { return larc_encode_legal_mask(l, m); },
                [](double sc, const GoalConfig& g) { return larc_normalize_score(sc, g); },
                next_game, io_failed, io_mutex, stats, pending_records, shard_cap,
                rating_sum, rating_count, custom_sum, custom_count, flush_shard_locked);
            return;
        }

        std::vector<SelfplayRecord> game_records;
        game_records.reserve(67);

        while (!io_failed.load(std::memory_order_acquire)) {
            const int g = next_game.fetch_add(1, std::memory_order_relaxed);
            if (g >= cfg.games) break;

            Rng rng(cfg.seed ^ (static_cast<uint64_t>(g + 1) * 0x9E3779B97F4A7C15ULL));
            const int uma_id = sample_uma_id(cat, rng);
            const UmaData* uma_data = db.find_uma(uma_id);
            const int trainee_chara_id = uma_data ? uma_data->chara_id : 0;
            const int uma_stars = 3 + rng.next_int(3);

            std::array<int, 6> deck{};
            std::array<int, 6> lbs{};
            sample_larc_deck(cat, db, trainee_chara_id, rng, deck, lbs);
            std::array<int, 5> inh_blue{};
            std::array<int16_t, 6> inh_extra{};
            sample_inheritance(rng, inh_blue, inh_extra);
            const GoalConfig goal = sample_larc_goal_config(rng);

            BaseState s;
            LarcExtraState extra;
            if (!init_larc_game(s, extra, db, rng, uma_id, uma_stars, deck, lbs, inh_blue, inh_extra)) {
                continue;
            }

            game_records.clear();
            LarcScenario::ActionList legal;

            while (!LarcScenario::is_terminal(s, extra)) {
                LarcScenario::legal_actions(s, extra, db, legal);
                if (legal.empty()) {
                    LarcScenario::step(s, extra, Action{ACT_REST, 0}, db, rng);
                    continue;
                }

                SearchConfig scfg;
                scfg.time_budget_ms = 0;
                scfg.max_simulations = std::max(0, cfg.sims_per_turn);
                scfg.num_threads = 1;
                scfg.max_depth = cfg.max_depth;
                scfg.nn_leaf_batch_size = (eval != nullptr && eval->is_ready()) ? 8 : 1;
                scfg.seed = rng.next_u64();

                const SearchResult sr = StochasticMcts<LarcScenario>::search_with_nn(
                    s, extra, goal, scfg, db, eval);

                SelfplayRecord rec{};
                larc_encode_tokens(s, extra, goal, db, rec.tokens);
                larc_encode_legal_mask(legal, rec.legal_mask);
                rec.goal_mode = static_cast<uint8_t>(goal.mode);

                double sum_p = 0.0;
                for (const auto& c : sr.candidates) {
                    const int pidx = larc_action_to_policy_index(c.action);
                    if (pidx >= 0 && pidx < kLarcPolicySize && rec.legal_mask[pidx] != 0) {
                        const float p = static_cast<float>(std::max(0.0, c.visit_ratio));
                        rec.policy_target[pidx] = p;
                        sum_p += p;
                    }
                }
                if (sum_p > 1e-8) {
                    const float inv = static_cast<float>(1.0 / sum_p);
                    for (int k = 0; k < kLarcPolicySize; ++k) rec.policy_target[k] *= inv;
                } else {
                    const float uniform = 1.0f / static_cast<float>(legal.size());
                    for (std::size_t i = 0; i < legal.size(); ++i) {
                        const int pidx = larc_action_to_policy_index(legal[i]);
                        if (pidx >= 0 && pidx < kLarcPolicySize) rec.policy_target[pidx] = uniform;
                    }
                }
                populate_root_q_target(
                    rec, sr, goal, [](double sc, const GoalConfig& g) { return larc_normalize_score(sc, g); });
                game_records.push_back(rec);

                Action chosen = sr.candidates.empty() ? legal[0] : sr.best_action;
                const bool explore_game = (g % 5 == 0);
                if (!sr.candidates.empty() && s.turn < 14) {
                    const double u = rng.next_double();
                    double acc = 0.0;
                    for (const auto& c : sr.candidates) {
                        acc += c.visit_ratio;
                        if (u <= acc) {
                            chosen = c.action;
                            break;
                        }
                    }
                } else if (explore_game && !sr.candidates.empty() && rng.bernoulli(0.08)) {
                    // Controlled causal contrast on 20% of games so Value Head sees real consequences of alternative moves.
                    const std::size_t k_pool = std::min<std::size_t>(sr.candidates.size(), 4);
                    chosen = sr.candidates[rng.next_int(static_cast<int>(k_pool))].action;
                }
                LarcScenario::step(s, extra, chosen, db, rng);
            }

            const double raw_score = evaluate_final_score(s, goal, db);
            const float norm_val = static_cast<float>(larc_normalize_score(raw_score, goal));
            std::array<float, 5> final_stats{};
            for (int i = 0; i < 5; ++i) {
                const int capped = std::min(static_cast<int>(s.stats[i]), static_cast<int>(s.stat_caps[i]));
                final_stats[i] = static_cast<float>(internal_to_raw_stat(capped));
            }
            const float final_pt = static_cast<float>(s.skill_pt);

            for (auto& rec : game_records) {
                rec.value_target = norm_val;
                rec.final_raw_score = static_cast<float>(raw_score);
                for (int i = 0; i < 5; ++i) rec.final_stats[i] = final_stats[i];
                rec.final_pt = final_pt;
            }

            std::lock_guard<std::mutex> lock(io_mutex);
            if (io_failed.load(std::memory_order_acquire)) break;
            stats.games_completed++;
            stats.total_records += game_records.size();
            if (goal.mode == GoalMode::Rating) {
                rating_sum += raw_score;
                rating_count++;
            } else {
                custom_sum += raw_score;
                custom_count++;
            }
            for (const auto& rec : game_records) {
                pending_records.push_back(rec);
                if (static_cast<int>(pending_records.size()) >= shard_cap) {
                    flush_shard_locked(pending_records);
                    if (io_failed.load(std::memory_order_acquire)) break;
                }
            }
        }
    };

    if (n_threads == 1) {
        worker_fn(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker_fn, t);
        for (auto& th : pool) th.join();
    }

    {
        std::lock_guard<std::mutex> lock(io_mutex);
        if (!io_failed.load(std::memory_order_acquire) && !pending_records.empty()) {
            flush_shard_locked(pending_records);
        }
    }

    if (io_failed.load(std::memory_order_acquire)) {
        if (error_msg) *error_msg = io_error;
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.avg_rating_score = (rating_count > 0) ? (rating_sum / static_cast<double>(rating_count)) : 0.0;
    stats.avg_custom_score = (custom_count > 0) ? (custom_sum / static_cast<double>(custom_count)) : 0.0;
    if (out_stats) *out_stats = std::move(stats);
    return true;
}

}  // namespace uma
