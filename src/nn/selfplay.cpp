#include "uma/nn/selfplay.hpp"

#include "uma/core/core_rules.hpp"
#include "uma/core/rng.hpp"
#include "uma/scenarios/uaf/uaf_scenario.hpp"
#include "uma/search/mcts.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <span>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

namespace uma {

namespace {

// ---------------------------------------------------------------------------
// Minimal zero-dependency FIPS 180-4 SHA-256 for per-shard audit checksums.
// ---------------------------------------------------------------------------
struct Sha256Ctx {
    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_bytes = 0;
    std::array<uint8_t, 64> buf{};
    std::size_t buf_len = 0;

    static void compress(std::array<uint32_t, 8>& h_state, const uint8_t block[64]) noexcept {
        static constexpr std::array<uint32_t, 64> k = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        std::array<uint32_t, 64> w{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_state[0], b = h_state[1], c = h_state[2], d = h_state[3];
        uint32_t e = h_state[4], f = h_state[5], g = h_state[6], hh = h_state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_state[0] += a;
        h_state[1] += b;
        h_state[2] += c;
        h_state[3] += d;
        h_state[4] += e;
        h_state[5] += f;
        h_state[6] += g;
        h_state[7] += hh;
    }

    void update(const uint8_t* data, std::size_t len) noexcept {
        total_bytes += static_cast<uint64_t>(len);
        std::size_t off = 0;
        if (buf_len > 0) {
            const std::size_t take = std::min(len, 64 - buf_len);
            std::copy_n(data, take, buf.data() + buf_len);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                compress(h, buf.data());
                buf_len = 0;
            }
        }
        while (off + 64 <= len) {
            compress(h, data + off);
            off += 64;
        }
        if (off < len) {
            buf_len = len - off;
            std::copy_n(data + off, buf_len, buf.data());
        }
    }

    std::string finalize_hex() {
        const uint64_t total_bits = total_bytes * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::fill(buf.begin() + static_cast<std::ptrdiff_t>(buf_len), buf.end(), uint8_t{0});
            compress(h, buf.data());
            buf_len = 0;
        }
        std::fill(buf.begin() + static_cast<std::ptrdiff_t>(buf_len), buf.begin() + 56, uint8_t{0});
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        }
        compress(h, buf.data());

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.resize(64);
        for (int i = 0; i < 8; ++i) {
            for (int b = 0; b < 4; ++b) {
                const uint8_t v = static_cast<uint8_t>((h[i] >> (24 - b * 8)) & 0xFFu);
                out[static_cast<std::size_t>(i * 8 + b * 2)] = kHex[(v >> 4) & 0xFu];
                out[static_cast<std::size_t>(i * 8 + b * 2 + 1)] = kHex[v & 0xFu];
            }
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// §8.1 Explicit Blue-Factor Template Table (sum of weights == 0.55 exactly).
// Remaining 0.45 is full-range legal random (0..18 per stat, sum <= 18).
// ---------------------------------------------------------------------------
struct BlueTemplateEntry {
    std::array<int, 5> blue;
    double weight;
};

inline constexpr std::array<BlueTemplateEntry, 7> kHighPowerMetaBlueTemplates = {{
    {{0, 0, 18, 0, 0}, 0.25},  // 18 power (matches v0.2.0 default assumption)
    {{9, 0, 9, 0, 0},  0.10},  // 9 spd / 9 pow
    {{6, 0, 12, 0, 0}, 0.06},  // 6 spd / 12 pow
    {{3, 0, 15, 0, 0}, 0.05},  // 3 spd / 15 pow
    {{0, 6, 12, 0, 0}, 0.03},  // 6 sta / 12 pow
    {{0, 3, 15, 0, 0}, 0.03},  // 3 sta / 15 pow
    {{0, 0, 12, 6, 0}, 0.03},  // 12 pow / 6 gut
}};

constexpr double high_power_meta_weight_sum() noexcept {
    double s = 0.0;
    for (const auto& e : kHighPowerMetaBlueTemplates) s += e.weight;
    return s;
}

static_assert(high_power_meta_weight_sum() > 0.5499999 && high_power_meta_weight_sum() < 0.5500001);
static_assert([]() constexpr {
    for (const auto& e : kHighPowerMetaBlueTemplates) {
        if (!is_valid_inheritance_blue(e.blue)) return false;
    }
    return true;
}());

void distribute_sum_uniform(int total, int k_slots, std::array<int, 5>& out, const std::array<int, 5>& slot_order, Rng& rng) noexcept {
    out.fill(0);
    if (total <= 0 || k_slots <= 0) return;
    if (k_slots == 1) {
        out[slot_order[0]] = total;
        return;
    }
    // Stars-and-bars uniform composition over all non-negative k_slots-tuples summing to total.
    const int cuts_needed = k_slots - 1;
    const int m = total + cuts_needed;  // <= 18 + 4 == 22
    std::array<int, 22> pool{};
    for (int i = 0; i < m; ++i) pool[i] = i;
    for (int i = 0; i < cuts_needed; ++i) {
        const int j = i + rng.next_int(m - i);
        std::swap(pool[i], pool[j]);
    }
    std::sort(pool.begin(), pool.begin() + cuts_needed);
    int prev = -1;
    for (int i = 0; i < cuts_needed; ++i) {
        out[slot_order[i]] = pool[i] - prev - 1;
        prev = pool[i];
    }
    out[slot_order[cuts_needed]] = (m - 1) - prev;
}

struct CardCatalog {
    std::vector<const SupportCardData*> all_ssr;
    std::array<std::vector<const SupportCardData*>, 5> stat_ssr;
    std::vector<int> all_umas;
    std::vector<int> link_umas;
    std::vector<int> low_rarity_umas;  // default_rarity <= 2 (matching data/umas.json)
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
        cat.all_umas.push_back(uid);
        if (db.uaf.is_link_chara(uid)) {
            cat.link_umas.push_back(uid);
        }
        if (u.default_rarity <= 2) {
            cat.low_rarity_umas.push_back(uid);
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
    std::sort(cat.low_rarity_umas.begin(), cat.low_rarity_umas.end());
    return cat;
}

void sample_uma_and_stars(
    const CardCatalog& cat,
    const GameDatabase& db,
    double low_star_uma_prob,
    Rng& rng,
    int& out_uma_id,
    int& out_uma_stars) {
    const double p_low = std::clamp(low_star_uma_prob, 0.0, 1.0);
    if (!cat.low_rarity_umas.empty() && rng.bernoulli(p_low)) {
        out_uma_id = cat.low_rarity_umas[rng.next_int(static_cast<int>(cat.low_rarity_umas.size()))];
        const UmaData* uma = db.find_uma(out_uma_id);
        const int def_rar = uma ? std::clamp(uma->default_rarity, 1, 2) : 2;
        if (def_rar == 1) {
            out_uma_stars = 1 + rng.next_int(2);  // 1★ or 2★ matching data/umas.json keys
        } else {
            out_uma_stars = 2;
        }
        return;
    }

    if (!cat.link_umas.empty() && rng.bernoulli(0.35)) {
        out_uma_id = cat.link_umas[rng.next_int(static_cast<int>(cat.link_umas.size()))];
    } else if (!cat.all_umas.empty()) {
        out_uma_id = cat.all_umas[rng.next_int(static_cast<int>(cat.all_umas.size()))];
    } else {
        out_uma_id = 100101;
    }
    out_uma_stars = 3 + rng.next_int(3);  // Standard 3..5★ (valid for all 198 umas)
}

void sample_deck(
    const CardCatalog& cat,
    const GameDatabase& db,
    int trainee_chara_id,
    bool adverse_init,
    Rng& rng,
    std::array<int, 6>& out_ids,
    std::array<int, 6>& out_lbs,
    bool& out_low_lb,
    bool& out_non_ryoka) {
    static constexpr std::array<std::array<int, 6>, 4> kMetaTemplates = {{
        {30161, 30186, 30183, 30187, 30172, 30188},
        {30161, 30134, 30183, 30187, 30147, 30188},
        {30028, 30107, 30186, 30187, 30172, 30188},
        {30161, 30186, 30016, 30183, 30172, 30188}
    }};

    const int ryoka_card_id = db.uaf.ryoka.card_id;
    auto finalize_deck_flags = [&]() {
        out_low_lb = true;
        out_non_ryoka = true;
        for (int i = 0; i < 6; ++i) {
            if (out_lbs[i] > 2) out_low_lb = false;
            if (out_ids[i] == ryoka_card_id) out_non_ryoka = false;
        }
    };

    if (!adverse_init && rng.bernoulli(0.40)) {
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
            finalize_deck_flags();
            return;
        }
    }

    // Diverse random CN-live SSR mix avoiding trainee chara_id and duplicate chara_id.
    // On adverse_init games, strictly exclude Ryoka and force low-LB (0..2LB) legitimately.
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

    bool placed_ryoka = false;
    if (!adverse_init && db.find_card(ryoka_card_id) && rng.bernoulli(0.75)) {
        const auto* ry = db.find_card(ryoka_card_id);
        if (!has_chara(ry->chara_id)) {
            out_ids[5] = ry->card_id;
            used_charas[used_n++] = ry->chara_id;
            placed_ryoka = true;
        }
    }

    const int end_idx = placed_ryoka ? 5 : 6;
    for (int i = 0; i < end_idx; ++i) {
        const SupportCardData* picked = nullptr;
        const int target_type = (i == 0 || i == 1) ? STAT_SPD : (i == 2) ? STAT_WIT : rng.next_int(5);
        const auto& pool = (!cat.stat_ssr[target_type].empty()) ? cat.stat_ssr[target_type] : cat.all_ssr;
        for (int attempt = 0; attempt < 32; ++attempt) {
            const auto* cand = pool[rng.next_int(static_cast<int>(pool.size()))];
            if (adverse_init && cand->card_id == ryoka_card_id) continue;
            if (!has_chara(cand->chara_id)) {
                picked = cand;
                break;
            }
        }
        if (!picked) {
            for (const auto* cand : cat.all_ssr) {
                if (adverse_init && cand->card_id == ryoka_card_id) continue;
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
        if (adverse_init) {
            // Legitimate low-LB adverse deck: 30% 0LB, 40% 1LB, 30% 2LB.
            out_lbs[i] = (r < 30) ? 0 : (r < 70) ? 1 : 2;
        } else {
            out_lbs[i] = (r < 55) ? 4 : (r < 80) ? 3 : (r < 92) ? 2 : rng.next_int(2);
        }
    }
    finalize_deck_flags();
}

void sample_inheritance_extra(Rng& rng, std::array<int16_t, 6>& out_extra) noexcept {
    for (int i = 0; i < 5; ++i) {
        out_extra[i] = static_cast<int16_t>(10 + rng.next_int(51));
    }
    out_extra[STAT_PT] = static_cast<int16_t>(60 + rng.next_int(81));
}

GoalConfig sample_goal_config(Rng& rng) noexcept {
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

struct SampledGameMeta {
    int uma_id = 100101;
    int uma_stars = 3;
    std::array<int, 6> deck{};
    std::array<int, 6> lbs{};
    SelfplayBlueSample blue{};
    std::array<int16_t, 6> inh_extra{};
    GoalConfig goal{};
    bool is_adverse_init = false;
    bool deck_is_low_lb = false;
    bool deck_is_non_ryoka = false;
    int scheduled_inject_turn = -1;
};

// Unified deterministic game initializer shared by BOTH single-game and interleaved workers (§8.1).
bool sample_and_init_uaf_game(
    BaseState& s,
    UafExtraState& extra,
    const CardCatalog& cat,
    const GameDatabase& db,
    const SelfplayConfig& cfg,
    Rng& rng,
    SampledGameMeta& out_meta) {
    out_meta = SampledGameMeta{};

    sample_uma_and_stars(cat, db, cfg.low_star_uma_prob, rng, out_meta.uma_id, out_meta.uma_stars);
    const UmaData* uma_data = db.find_uma(out_meta.uma_id);
    const int trainee_chara_id = uma_data ? uma_data->chara_id : 0;

    // 1) Blue factors strictly from 55/45 split (independent of adverse init flag).
    out_meta.blue = sample_uaf_blue_factors(rng);
    sample_inheritance_extra(rng, out_meta.inh_extra);

    // 2) Independent stratified adverse layer (decoupled from the 55/45 blue split).
    const double p_adv = std::clamp(cfg.adverse_game_prob, 0.0, 1.0);
    out_meta.is_adverse_init = rng.bernoulli(p_adv);

    sample_deck(
        cat, db, trainee_chara_id, out_meta.is_adverse_init, rng,
        out_meta.deck, out_meta.lbs, out_meta.deck_is_low_lb, out_meta.deck_is_non_ryoka);
    out_meta.goal = sample_goal_config(rng);

    // 3) Optional bounded early-mid legitimate suboptimal choice schedule in [min_turn, max_turn].
    const double p_inj = std::clamp(cfg.midgame_inject_prob, 0.0, 1.0);
    const int min_t = std::clamp(cfg.midgame_inject_min_turn, 0, 70);
    const int max_t = std::clamp(cfg.midgame_inject_max_turn, min_t, 70);
    if (p_inj > 0.0 && rng.bernoulli(p_inj)) {
        out_meta.scheduled_inject_turn = min_t + rng.next_int(max_t - min_t + 1);
    }

    return init_uaf_game(
        s, extra, db, rng,
        out_meta.uma_id, out_meta.uma_stars,
        out_meta.deck, out_meta.lbs,
        out_meta.blue.blue, out_meta.inh_extra);
}

std::string make_shard_filename(const std::string& out_dir, int shard_idx) {
    std::ostringstream oss;
    oss << "uaf_selfplay_" << std::setw(5) << std::setfill('0') << shard_idx << ".bin";
    return (fs::path(out_dir) / oss.str()).string();
}

void log_selfplay_diag(std::atomic<uint64_t>& counter, const char* msg) {
    const uint64_t n = counter.fetch_add(1, std::memory_order_relaxed);
    if (n < 8 || (n & 1023u) == 0) {
        std::cerr << "[uma_selfplay] " << msg << " (count=" << (n + 1) << ")\n";
    }
}

void populate_root_q_target(SelfplayRecord& rec, const SearchResult& sr, const GoalConfig& goal) {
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
            const float root_q_norm = static_cast<float>(uaf_normalize_score(root_q_raw, goal));
            if (std::isfinite(root_q_norm)) {
                rec.root_q_target = root_q_norm;
                rec.flags |= kSelfplayFlagHasRootQ;
            }
        }
    }
}

struct SelfplayActionChoice {
    Action action{};
    bool injected = false;
};

// Replaces the legacy game_idx % 3 perturbation in [14, 70).
// - Preserves standard AlphaZero opening exploration (turn < early_explore_turns, default 14).
// - Injects at most one bounded legal suboptimal choice in [min_turn, max_turn] when scheduled.
//   Does NOT alter transition physics/probabilities; caller MUST discard all records <= injection turn.
SelfplayActionChoice choose_uaf_selfplay_action(
    const BaseState& s,
    const UafScenario::ActionList& legal,
    const SearchResult& sr,
    const SelfplayConfig& cfg,
    int scheduled_inject_turn,
    int inject_count,
    Rng& rng) {
    const Action best = sr.candidates.empty() ? legal[0] : sr.best_action;
    const int min_t = std::clamp(cfg.midgame_inject_min_turn, 0, 70);
    const int max_t = std::clamp(cfg.midgame_inject_max_turn, min_t, 70);

    if (scheduled_inject_turn >= 0 && inject_count == 0 &&
        s.turn >= scheduled_inject_turn && s.turn <= max_t &&
        !sr.candidates.empty()) {
        // Build a legal suboptimal choice strictly distinct from sr.best_action.
        Action rest_act{ACT_REST, 0};
        bool has_rest = false;
        Action outing_act{ACT_OUTING, 0};
        bool has_outing = false;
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
        if (p < 0.30 && s.energy >= 60 && has_rest && rest_act != best) {
            return {rest_act, true};
        }
        if (p >= 0.30 && p < 0.55 && has_outing && outing_act != best) {
            return {outing_act, true};
        }
        if (sr.candidates.size() >= 2) {
            const std::size_t max_idx = std::min<std::size_t>(sr.candidates.size(), 6);
            const std::size_t idx = 1 + static_cast<std::size_t>(rng.next_int(static_cast<int>(max_idx - 1)));
            const Action alt = sr.candidates[idx].action;
            if (alt != best) {
                return {alt, true};
            }
        }
        for (std::size_t i = 0; i < legal.size(); ++i) {
            if (legal[i] != best) {
                return {legal[i], true};
            }
        }
    }

    const int early_turns = std::clamp(cfg.early_explore_turns, 0, 78);
    if (!sr.candidates.empty() && s.turn < early_turns) {
        Action chosen = best;
        const double u = rng.next_double();
        double acc = 0.0;
        for (const auto& c : sr.candidates) {
            acc += c.visit_ratio;
            if (u <= acc) {
                chosen = c.action;
                break;
            }
        }
        return {chosen, false};
    }

    return {best, false};
}

void build_selfplay_record(
    const BaseState& s,
    const UafExtraState& extra,
    const GoalConfig& goal,
    const GameDatabase& db,
    const UafScenario::ActionList& legal,
    const SearchResult& sr,
    SelfplayRecord& rec) {
    rec = SelfplayRecord{};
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
    populate_root_q_target(rec, sr, goal);
}

struct SharedAccum {
    std::atomic<int> next_game{0};
    std::atomic<bool> io_failed{false};
    std::atomic<uint64_t> nn_batch_failures{0};
    std::atomic<uint64_t> nn_root_fallbacks{0};
    std::mutex io_mutex;
    std::string io_error;
    std::vector<SelfplayRecord> pending_records;
    SelfplayStats stats;
    double rating_sum = 0.0;
    int rating_count = 0;
    double custom_sum = 0.0;
    int custom_count = 0;
    double blue_sum_total = 0.0;
    std::array<double, 5> blue_stat_totals{};
    int shard_cap = 8192;
    std::function<void(std::vector<SelfplayRecord>&)> flush_shard_locked;
};

void finalize_and_record_game(
    const BaseState& s,
    const SampledGameMeta& meta,
    const GameDatabase& db,
    std::vector<SelfplayRecord>& game_records,
    int inject_count,
    std::size_t dropped_records,
    SharedAccum& acc) {
    const double raw_score = evaluate_final_score(s, meta.goal, db);
    const float norm_val = static_cast<float>(uaf_normalize_score(raw_score, meta.goal));
    std::array<float, 5> final_stats{};
    for (int i = 0; i < 5; ++i) {
        const int capped = std::min(static_cast<int>(s.stats[i]), static_cast<int>(s.stat_caps[i]));
        final_stats[i] = static_cast<float>(internal_to_raw_stat(capped));
    }
    const float final_pt = static_cast<float>(s.skill_pt);

    std::array<std::size_t, 7> local_turn_buckets{};
    for (auto& rec : game_records) {
        rec.value_target = norm_val;
        rec.final_raw_score = static_cast<float>(raw_score);
        for (int i = 0; i < 5; ++i) rec.final_stats[i] = final_stats[i];
        rec.final_pt = final_pt;
        const int turn = static_cast<int>(std::lround(rec.tokens[0] * 78.0f));
        const int b = std::clamp(turn / 12, 0, 6);
        local_turn_buckets[static_cast<std::size_t>(b)]++;
    }

    const bool is_adverse_game = meta.is_adverse_init || (inject_count > 0);
    const bool is_power_18 = (meta.blue.blue == std::array<int, 5>{0, 0, 18, 0, 0});
    int blue_sum = 0;
    for (int k = 0; k < 5; ++k) blue_sum += meta.blue.blue[k];

    std::lock_guard<std::mutex> lock(acc.io_mutex);
    if (acc.io_failed.load(std::memory_order_acquire)) return;

    acc.stats.games_completed++;
    acc.stats.total_records += game_records.size();
    acc.stats.dropped_records += dropped_records;
    if (is_adverse_game) {
        acc.stats.adverse_games++;
        acc.stats.adverse_records += game_records.size();
    }
    if (meta.is_adverse_init) {
        acc.stats.adverse_init_games++;
        if (meta.blue.is_weak_sum) acc.stats.adverse_weak_blue_games++;
    }
    if (meta.deck_is_low_lb) acc.stats.adverse_low_lb_games++;
    if (meta.deck_is_non_ryoka) acc.stats.adverse_non_ryoka_games++;
    if (inject_count > 0) {
        acc.stats.adverse_injected_games++;
        acc.stats.total_injections += static_cast<std::size_t>(inject_count);
    }
    for (int b = 0; b < 7; ++b) {
        acc.stats.turn_buckets[static_cast<std::size_t>(b)] += local_turn_buckets[static_cast<std::size_t>(b)];
    }
    if (is_power_18) acc.stats.blue_power_18_games++;
    if (meta.blue.bucket <= 1) acc.stats.blue_high_power_meta_games++;
    else acc.stats.blue_random_games++;
    if (meta.blue.is_weak_sum) acc.stats.blue_weak_sum_games++;
    acc.blue_sum_total += static_cast<double>(blue_sum);
    for (int k = 0; k < 5; ++k) {
        acc.blue_stat_totals[static_cast<std::size_t>(k)] += static_cast<double>(meta.blue.blue[k]);
    }
    if (meta.uma_stars >= 1 && meta.uma_stars <= 5) {
        acc.stats.uma_star_counts[static_cast<std::size_t>(meta.uma_stars - 1)]++;
    }

    if (meta.goal.mode == GoalMode::Rating) {
        acc.rating_sum += raw_score;
        acc.rating_count++;
    } else {
        acc.custom_sum += raw_score;
        acc.custom_count++;
    }
    for (const auto& rec : game_records) {
        acc.pending_records.push_back(rec);
        if (static_cast<int>(acc.pending_records.size()) >= acc.shard_cap) {
            acc.flush_shard_locked(acc.pending_records);
            if (acc.io_failed.load(std::memory_order_acquire)) break;
        }
    }
}

void run_interleaved_selfplay_worker(
    const CardCatalog& cat,
    const GameDatabase& db,
    const SelfplayConfig& cfg,
    const IUafEvaluator* eval,
    SharedAccum& acc) {
    using Wctx = StochasticMcts<UafScenario>::WorkerContext;

    struct GameSlot {
        bool active = false;
        int game_idx = -1;
        int inject_count = 0;
        std::size_t dropped_records = 0;
        Rng rng{1};
        BaseState s{};
        UafExtraState extra{};
        SampledGameMeta meta{};
        UafScenario::ActionList legal{};
        std::vector<SelfplayRecord> game_records;
        Wctx wctx{1};
        bool root_ready = false;
        int root_batch_slot = -1;
        SearchConfig scfg{};
        std::vector<Wctx::PendingSim> pending_sims;
    };

    const int n_slots = std::max(1, cfg.concurrent_games_per_thread);
    const int leaf_batch = std::max(1, cfg.leaf_batch_size);
    std::vector<GameSlot> slots(static_cast<std::size_t>(n_slots));
    for (auto& sl : slots) {
        sl.game_records.reserve(80);
        sl.pending_sims.reserve(static_cast<std::size_t>(leaf_batch));
    }

    auto claim_new_game = [&](GameSlot& sl) -> bool {
        while (!acc.io_failed.load(std::memory_order_acquire)) {
            const int g = acc.next_game.fetch_add(1, std::memory_order_relaxed);
            if (g >= cfg.games) {
                sl.active = false;
                return false;
            }
            sl.game_idx = g;
            sl.rng = Rng(cfg.seed ^ (static_cast<uint64_t>(g + 1) * 0x9E3779B97F4A7C15ULL));
            if (sample_and_init_uaf_game(sl.s, sl.extra, cat, db, cfg, sl.rng, sl.meta)) {
                sl.game_records.clear();
                sl.inject_count = 0;
                sl.dropped_records = 0;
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
        finalize_and_record_game(
            sl.s, sl.meta, db, sl.game_records, sl.inject_count, sl.dropped_records, acc);
        sl.active = false;
    };

    auto advance_until_decision = [&](GameSlot& sl) {
        while (sl.active && !acc.io_failed.load(std::memory_order_acquire)) {
            if (UafScenario::is_terminal(sl.s, sl.extra)) {
                finish_game(sl);
                if (!claim_new_game(sl)) break;
                continue;
            }
            UafScenario::legal_actions(sl.s, sl.extra, db, sl.legal);
            if (sl.legal.empty()) {
                UafScenario::step(sl.s, sl.extra, Action{ACT_REST, 0}, db, sl.rng);
                continue;
            }
            break;
        }
    };

    auto record_and_step = [&](GameSlot& sl, const SearchResult& sr) {
        SelfplayRecord rec{};
        build_selfplay_record(sl.s, sl.extra, sl.meta.goal, db, sl.legal, sr, rec);
        const SelfplayActionChoice choice = choose_uaf_selfplay_action(
            sl.s, sl.legal, sr, cfg, sl.meta.scheduled_inject_turn, sl.inject_count, sl.rng);
        commit_or_discard_selfplay_record(
            sl.game_records, rec, choice.injected, sl.dropped_records, sl.inject_count);
        UafScenario::step(sl.s, sl.extra, choice.action, db, sl.rng);
        sl.root_ready = false;
    };

    for (auto& sl : slots) {
        if (claim_new_game(sl)) {
            advance_until_decision(sl);
        }
    }

    const int eval_tokens = eval->num_tokens();
    const int eval_stride = eval->eval_stride();
    const auto* async_eval = dynamic_cast<const AsyncBatchedUafEvaluator*>(eval);
    const int num_groups = (async_eval != nullptr && n_slots >= 2) ? 2 : 1;

    struct GroupBuf {
        int begin = 0;
        int end = 0;
        int global_slot = 0;
        bool any_active = false;
        bool in_flight = false;
        bool nn_ok = false;
        std::vector<float> shared_tokens;
        std::vector<float> packed_tokens;
        std::vector<UafEvalOutput> shared_out;
        AsyncEvalTicket ticket{};
    };

    std::array<GroupBuf, 2> groups{};
    if (num_groups == 2) {
        const int half = n_slots / 2;
        groups[0].begin = 0;
        groups[0].end = half;
        groups[1].begin = half;
        groups[1].end = n_slots;
    } else {
        groups[0].begin = 0;
        groups[0].end = n_slots;
    }
    for (int g = 0; g < num_groups; ++g) {
        const std::size_t g_slots = static_cast<std::size_t>(groups[g].end - groups[g].begin);
        groups[g].shared_tokens.reserve(
            g_slots * static_cast<std::size_t>(leaf_batch) * static_cast<std::size_t>(kUafInputFloats));
        groups[g].shared_out.reserve(g_slots * static_cast<std::size_t>(leaf_batch));
    }

    auto collect_and_submit = [&](GroupBuf& grp) -> bool {
        grp.any_active = false;
        grp.shared_tokens.clear();
        grp.global_slot = 0;
        grp.in_flight = false;
        grp.nn_ok = false;

        for (int idx = grp.begin; idx < grp.end; ++idx) {
            GameSlot& sl = slots[static_cast<std::size_t>(idx)];
            if (!sl.active) continue;
            grp.any_active = true;
            if (!sl.root_ready) {
                sl.scfg = SearchConfig{};
                sl.scfg.time_budget_ms = 0;
                sl.scfg.max_simulations = std::max(0, cfg.sims_per_turn);
                sl.scfg.num_threads = 1;
                sl.scfg.max_depth = cfg.max_depth;
                sl.scfg.nn_leaf_batch_size = leaf_batch;
                sl.scfg.use_afterstate = cfg.use_afterstate;
                sl.scfg.seed = sl.rng.next_u64();
                sl.wctx.reset(sl.scfg.seed);

                std::array<float, kUafInputFloats> tok{};
                if (uaf_encode_tokens(sl.s, sl.extra, sl.meta.goal, db, tok)) {
                    sl.root_batch_slot = grp.global_slot++;
                    grp.shared_tokens.insert(grp.shared_tokens.end(), tok.begin(), tok.end());
                } else {
                    sl.root_batch_slot = -1;
                }
            } else {
                const int bk = std::min(leaf_batch, std::max(1, cfg.sims_per_turn - sl.wctx.sims_run));
                // Pass eval (not nullptr) so uncached child nodes never silently degrade to heuristic priors.
                sl.wctx.collect_root_batch_nn(
                    bk, sl.s, sl.extra, sl.meta.goal, sl.scfg, db, 0,
                    grp.shared_tokens, grp.global_slot, sl.pending_sims, eval);
            }
        }
        if (!grp.any_active) return false;

        if (grp.global_slot > 0) {
            grp.shared_out.resize(static_cast<std::size_t>(grp.global_slot));
            const float* submit_ptr = grp.shared_tokens.data();
            if (eval_tokens != kUafNumTokens || eval_stride != kUafInputFloats) {
                grp.packed_tokens.resize(
                    static_cast<std::size_t>(grp.global_slot) * static_cast<std::size_t>(eval_stride));
                pack_uaf_tokens_for_eval(
                    grp.shared_tokens.data(), grp.global_slot, eval_tokens, grp.packed_tokens.data());
                submit_ptr = grp.packed_tokens.data();
            }
            if (async_eval != nullptr) {
                grp.ticket.tokens = submit_ptr;
                grp.ticket.count = grp.global_slot;
                grp.ticket.out = grp.shared_out.data();
                if (async_eval->submit_batch(grp.ticket)) {
                    grp.in_flight = true;
                } else {
                    grp.nn_ok = false;
                }
            } else {
                grp.nn_ok = eval->evaluate_batch(submit_ptr, grp.global_slot, grp.shared_out.data());
            }
        }
        return true;
    };

    auto wait_and_finish = [&](GroupBuf& grp) {
        if (grp.in_flight) {
            grp.nn_ok = async_eval->wait_batch(grp.ticket);
            grp.in_flight = false;
        }
        if (grp.global_slot > 0 && !grp.nn_ok) {
            log_selfplay_diag(acc.nn_batch_failures, "interleaved evaluate_batch returned false; falling back to rollout");
        }

        for (int idx = grp.begin; idx < grp.end; ++idx) {
            GameSlot& sl = slots[static_cast<std::size_t>(idx)];
            if (!sl.active) continue;
            if (!sl.root_ready) {
                const bool has_root_nn =
                    grp.nn_ok && sl.root_batch_slot >= 0 && sl.root_batch_slot < grp.global_slot;
                if (!has_root_nn) {
                    log_selfplay_diag(acc.nn_root_fallbacks, "interleaved root NN missing; falling back to heuristic priors");
                }
                const auto* root_nn = has_root_nn
                    ? &grp.shared_out[static_cast<std::size_t>(sl.root_batch_slot)]
                    : nullptr;
                const std::array<float, kUafPolicySize>* root_logits =
                    root_nn ? &root_nn->policy_logits : nullptr;
                const double root_value_mu = root_nn
                    ? uaf_denormalize_score(root_nn->value_mu, sl.meta.goal)
                    : 0.0;
                const double* root_val_ptr = root_nn ? &root_value_mu : nullptr;
                sl.wctx.create_decision_node(
                    sl.s, sl.extra, sl.meta.goal, db, nullptr, root_logits, true, root_val_ptr);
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
                sl.wctx.finish_root_batch_nn(
                    sl.pending_sims, grp.shared_out.data(), grp.global_slot, grp.nn_ok, sl.meta.goal, db);
                sl.wctx.sims_run += static_cast<int>(sl.pending_sims.size());
                if (sl.wctx.sims_run >= cfg.sims_per_turn) {
                    const SearchResult sr = sl.wctx.finalize_result(sl.scfg, sl.meta.goal, true);
                    record_and_step(sl, sr);
                    advance_until_decision(sl);
                }
            }
        }
    };

    // Prime all Ping-Pong groups so GPU begins evaluating group 0 while CPU collects group 1.
    for (int g = 0; g < num_groups; ++g) {
        if (acc.io_failed.load(std::memory_order_acquire)) break;
        (void)collect_and_submit(groups[g]);
    }

    int cur_g = 0;
    while (!acc.io_failed.load(std::memory_order_acquire)) {
        bool any_group_active = false;
        for (int g = 0; g < num_groups; ++g) {
            if (groups[g].any_active) {
                any_group_active = true;
                break;
            }
        }
        if (!any_group_active) break;

        GroupBuf& grp = groups[cur_g];
        if (grp.any_active) {
            wait_and_finish(grp);
            if (!acc.io_failed.load(std::memory_order_acquire)) {
                (void)collect_and_submit(grp);
            } else {
                grp.any_active = false;
            }
        }
        cur_g = (cur_g + 1) % num_groups;
    }

    // Always drain any in-flight async ticket before stack-owned GroupBufs are destroyed.
    for (int g = 0; g < num_groups; ++g) {
        if (groups[g].in_flight && async_eval != nullptr) {
            (void)async_eval->wait_batch(groups[g].ticket);
            groups[g].in_flight = false;
        }
    }
}

}  // namespace

SelfplayBlueSample sample_uaf_blue_factors(Rng& rng) noexcept {
    SelfplayBlueSample sample;
    const double u = rng.next_double();
    if (u < 0.55) {
        double acc = 0.0;
        std::size_t picked = kHighPowerMetaBlueTemplates.size() - 1;
        for (std::size_t i = 0; i < kHighPowerMetaBlueTemplates.size(); ++i) {
            acc += kHighPowerMetaBlueTemplates[i].weight;
            if (u < acc) {
                picked = i;
                break;
            }
        }
        sample.blue = kHighPowerMetaBlueTemplates[picked].blue;
        sample.bucket = (picked == 0) ? 0 : 1;
    } else {
        // 45% full-range legal random blue factors:
        //   20% of random -> total sum uniform in [0, 17] (includes 0 and weak partial parents)
        //   25% of random -> total sum uniform in [6, 12] (weak-to-mid non-meta)
        //   55% of random -> total sum uniform in [13, 18] (full-range strong non-meta)
        const double ru = rng.next_double();
        int total_sum = 0;
        if (ru < 0.20) {
            total_sum = rng.next_int(18);
        } else if (ru < 0.45) {
            total_sum = 6 + rng.next_int(7);
        } else {
            total_sum = 13 + rng.next_int(6);
        }
        std::array<int, 5> order = {0, 1, 2, 3, 4};
        if (total_sum > 0) {
            if (rng.bernoulli(0.50)) {
                distribute_sum_uniform(total_sum, 5, sample.blue, order, rng);
            } else {
                for (int i = 0; i < 4; ++i) {
                    const int j = i + rng.next_int(5 - i);
                    std::swap(order[static_cast<std::size_t>(i)], order[static_cast<std::size_t>(j)]);
                }
                const int k_stats = 1 + rng.next_int(3);
                distribute_sum_uniform(total_sum, k_stats, sample.blue, order, rng);
            }
        }
        sample.bucket = 2;
    }

    int sum = 0;
    for (int i = 0; i < 5; ++i) {
        sample.blue[static_cast<std::size_t>(i)] = std::clamp(sample.blue[static_cast<std::size_t>(i)], 0, 18);
        sum += sample.blue[static_cast<std::size_t>(i)];
    }
    sample.is_weak_sum = (sum <= 12);
    return sample;
}

std::string compute_file_sha256_hex(const std::string& file_path, std::string* error_msg) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (error_msg) *error_msg = "Failed to open file for SHA-256: " + file_path;
        return {};
    }
    Sha256Ctx ctx;
    std::array<uint8_t, 65536> buf{};
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            ctx.update(buf.data(), static_cast<std::size_t>(got));
        }
    }
    if (!ifs.eof()) {
        if (error_msg) *error_msg = "I/O error reading file for SHA-256: " + file_path;
        return {};
    }
    return ctx.finalize_hex();
}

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

    SharedAccum acc;
    acc.shard_cap = std::max(1, cfg.records_per_shard);
    acc.pending_records.reserve(static_cast<std::size_t>(acc.shard_cap));
    acc.flush_shard_locked = [&](std::vector<SelfplayRecord>& buf) {
        if (buf.empty()) return;
        const std::string path = make_shard_filename(cfg.out_dir, acc.stats.shards_written);
        std::string werr;
        if (!write_selfplay_shard(path, buf, &werr)) {
            acc.io_error = std::move(werr);
            acc.io_failed.store(true, std::memory_order_release);
            return;
        }
        const std::string sha = compute_file_sha256_hex(path, &werr);
        if (sha.empty()) {
            acc.io_error = std::move(werr);
            acc.io_failed.store(true, std::memory_order_release);
            return;
        }
        acc.stats.shards_written++;
        acc.stats.shard_paths.push_back(path);
        acc.stats.shard_sha256s.push_back(sha);
        buf.clear();
    };

    auto worker_fn = [&](int /*tid*/) {
        if (cfg.concurrent_games_per_thread > 1 && eval != nullptr && eval->is_ready()) {
            run_interleaved_selfplay_worker(cat, db, cfg, eval, acc);
            return;
        }

        std::vector<SelfplayRecord> game_records;
        game_records.reserve(78);

        while (!acc.io_failed.load(std::memory_order_acquire)) {
            const int g = acc.next_game.fetch_add(1, std::memory_order_relaxed);
            if (g >= cfg.games) break;

            Rng rng(cfg.seed ^ (static_cast<uint64_t>(g + 1) * 0x9E3779B97F4A7C15ULL));
            BaseState s;
            UafExtraState extra;
            SampledGameMeta meta;
            if (!sample_and_init_uaf_game(s, extra, cat, db, cfg, rng, meta)) {
                continue;
            }

            game_records.clear();
            int inject_count = 0;
            std::size_t dropped_records = 0;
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
                scfg.nn_leaf_batch_size = (eval != nullptr && eval->is_ready()) ? std::max(1, cfg.leaf_batch_size) : 1;
                scfg.use_afterstate = cfg.use_afterstate;
                scfg.seed = rng.next_u64();

                const SearchResult sr = StochasticMcts<UafScenario>::search_with_nn(
                    s, extra, meta.goal, scfg, db, eval);

                SelfplayRecord rec{};
                build_selfplay_record(s, extra, meta.goal, db, legal, sr, rec);
                const SelfplayActionChoice choice = choose_uaf_selfplay_action(
                    s, legal, sr, cfg, meta.scheduled_inject_turn, inject_count, rng);
                commit_or_discard_selfplay_record(
                    game_records, rec, choice.injected, dropped_records, inject_count);
                UafScenario::step(s, extra, choice.action, db, rng);
            }

            finalize_and_record_game(s, meta, db, game_records, inject_count, dropped_records, acc);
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
        std::lock_guard<std::mutex> lock(acc.io_mutex);
        if (!acc.io_failed.load(std::memory_order_acquire) && !acc.pending_records.empty()) {
            acc.flush_shard_locked(acc.pending_records);
        }
    }

    if (acc.io_failed.load(std::memory_order_acquire)) {
        if (error_msg) *error_msg = acc.io_error;
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    acc.stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    acc.stats.avg_rating_score = (acc.rating_count > 0) ? (acc.rating_sum / static_cast<double>(acc.rating_count)) : 0.0;
    acc.stats.avg_custom_score = (acc.custom_count > 0) ? (acc.custom_sum / static_cast<double>(acc.custom_count)) : 0.0;
    if (acc.stats.games_completed > 0) {
        const double inv_g = 1.0 / static_cast<double>(acc.stats.games_completed);
        acc.stats.blue_sum_mean = acc.blue_sum_total * inv_g;
        for (int k = 0; k < 5; ++k) {
            acc.stats.blue_stat_means[static_cast<std::size_t>(k)] = acc.blue_stat_totals[static_cast<std::size_t>(k)] * inv_g;
        }
    }
    acc.stats.nn_batch_failures = static_cast<std::size_t>(acc.nn_batch_failures.load(std::memory_order_relaxed));
    acc.stats.nn_root_fallbacks = static_cast<std::size_t>(acc.nn_root_fallbacks.load(std::memory_order_relaxed));
    if (out_stats) *out_stats = std::move(acc.stats);
    return true;
}

}  // namespace uma
