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
#include <cstdio>
#include <filesystem>
#include <fstream>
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
                game_records.push_back(rec);

                // Pick next move: explore early turns proportional to visit ratio;
                // on 20% of games at turn >= 16, inject controlled causal contrast (prob=0.08, Top-4)
                // so Value Head sees real consequences of alternative moves while keeping policy_target clean.
                Action chosen = sr.candidates.empty() ? legal[0] : sr.best_action;
                const bool explore_game = (g % 5 == 0);
                if (!sr.candidates.empty() && s.turn < 16) {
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
                    const std::size_t k_pool = std::min<std::size_t>(sr.candidates.size(), 4);
                    chosen = sr.candidates[rng.next_int(static_cast<int>(k_pool))].action;
                }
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
