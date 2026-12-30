#include "test_framework.hpp"

#include "uma/core/calibrator.hpp"
#include "uma/core/core_rules.hpp"
#include "uma/core/database.hpp"
#include "uma/core/json_helpers.hpp"
#include "uma/core/rng.hpp"
#include "uma/core/scenario_concept.hpp"
#include "uma/core/support_card_effect.hpp"
#include "uma/nn/evaluator.hpp"
#include "uma/nn/selfplay.hpp"
#include "uma/nn/uaf_features.hpp"
#include "uma/scenarios/uaf/uaf_scenario.hpp"
#include "uma/scenarios/ura/ura_scenario.hpp"
#include "uma/search/heuristic.hpp"
#include "uma/search/mcts.hpp"
#include "uma/server/http_server.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

using namespace uma;

namespace {

const GameDatabase& get_db() {
    static GameDatabase db = []() {
        GameDatabase d;
        std::string err;
        if (!d.load_from_dir("data", true, &err)) {
            std::cerr << "Failed to load data/: " << err << "\n";
            std::abort();
        }
        return d;
    }();
    return db;
}

PersonState make_test_card_person(const GameDatabase& db, int card_id, int lb, int bond) {
    const SupportCardData* cd = db.find_card(card_id);
    PersonState p{};
    if (!cd) return p;
    p.kind = (cd->card_type == CARD_FRIEND) ? PERSON_SCENARIO_FRIEND
           : (cd->card_type == CARD_GROUP)  ? PERSON_GROUP_CARD
                                            : PERSON_SUPPORT_CARD;
    p.bond = static_cast<int8_t>(bond);
    p.card.card_id = cd->card_id;
    p.card.chara_id = cd->chara_id;
    p.card.card_type = cd->card_type;
    p.card.lb = lb;
    p.card.card_level = 30 + lb * 5;
    p.card.unique_unlock_level = cd->unique_unlock_level;
    p.card.unique_effect_type = cd->unique_effect_type;
    p.card.unique_effect_params = cd->unique_effect_params;
    p.card.unique_param_count = cd->unique_param_count;
    p.card.unique_effect_extra_params = cd->unique_effect_extra_params;
    p.card.unique_extra_param_count = cd->unique_extra_param_count;
    p.card.vals = cd->lb_values[lb];
    return p;
}

}  // namespace

// 1. DatabaseLoad
UMA_TEST(DatabaseLoad) {
    const auto& db = get_db();
    EXPECT_EQ(db.support_cards.size(), static_cast<std::size_t>(234));
    EXPECT_EQ(db.umas.size(), static_cast<std::size_t>(198));
    EXPECT_GE(db.races.size(), static_cast<std::size_t>(349));
    EXPECT_EQ(db.events.size(), static_cast<std::size_t>(6639));
    EXPECT_EQ(db.constants.stat_rating_table.size(), static_cast<std::size_t>(2801));

    // URA 3rd-anniv training table checks
    EXPECT_EQ(db.ura.training_basic_values[0][0][0], 11);   // speed Lv1 spd
    EXPECT_EQ(db.ura.training_basic_values[0][0][2], 6);    // speed Lv1 pow
    EXPECT_EQ(db.ura.training_basic_values[0][0][5], 4);    // speed Lv1 pt
    EXPECT_EQ(db.ura.training_basic_values[0][0][6], -21);  // speed Lv1 energy

    EXPECT_EQ(db.ura.training_basic_values[4][0][0], 2);    // wit Lv1 spd
    EXPECT_EQ(db.ura.training_basic_values[4][0][4], 10);   // wit Lv1 wit
    EXPECT_EQ(db.ura.training_basic_values[4][0][5], 5);    // wit Lv1 pt
    EXPECT_EQ(db.ura.training_basic_values[4][0][6], 5);    // wit Lv1 energy

    // card_type enum convention: 5=friend, 6=group
    const auto* tazuna = db.find_card(30021);
    const auto* ancestors = db.find_card(30137);
    EXPECT_TRUE(tazuna != nullptr && tazuna->card_type == CARD_FRIEND);
    EXPECT_TRUE(ancestors != nullptr && ancestors->card_type == CARD_GROUP);
}

// 2. StatSoftcapAndRating
UMA_TEST(StatSoftcapAndRating) {
    const auto& db = get_db();
    EXPECT_EQ(raw_to_internal_stat(1200), 1200);
    EXPECT_EQ(raw_to_internal_stat(1400), 1600);
    EXPECT_EQ(internal_to_raw_stat(1200), 1200);
    EXPECT_EQ(internal_to_raw_stat(1600), 1400);

    EXPECT_EQ(db.constants.stat_rating_table[1200], 3841);
    EXPECT_EQ(db.constants.stat_rating_table[1600], 5665);

    BaseState s;
    s.stats[0] = 1200;
    s.stat_caps[0] = 1600;
    EXPECT_EQ(calculate_real_status_gain(s, 0, 1), 2);
    EXPECT_EQ(calculate_real_status_gain(s, 0, 11), 10);

    add_stat(s, 0, 11);
    EXPECT_EQ(s.stats[0], 1210);  // Even parity above 1200
    add_stat(s, 0, 1000);
    EXPECT_EQ(s.stats[0], 1600);  // Clamped at cap
}

// 3. TrainingMultiplierFormula
UMA_TEST(TrainingMultiplierFormula) {
    const auto& db = get_db();
    BaseState s;
    s.mood = 5;  // +20% mood base
    s.growth_rates = {20, 0, 0, 0, 0};
    s.energy = 80;
    s.max_energy = 100;
    for (auto& row : s.distribution) row.fill(-1);

    // Put 2 identical custom speed cards with shining on speed (Lv1)
    for (int i = 0; i < 2; ++i) {
        PersonState p{};
        p.kind = PERSON_SUPPORT_CARD;
        p.bond = 85;
        p.card.card_type = CARD_SPD;
        p.card.card_level = 50;
        p.card.unique_unlock_level = 30;
        p.card.vals.friendship_bonus = 25.0;
        p.card.vals.training_bonus = 10.0;
        p.card.vals.mood_bonus = 50.0;
        p.card.vals.stat_bonus = {1.0, 0, 0, 0, 0, 1.0};
        p.card.vals.energy_cost_down = 10.0;
        s.persons[i] = p;
        s.distribution[STAT_SPD][i] = static_cast<int8_t>(i);
    }

    // Also put 1 Wit card with wit_energy_bonus = 5 on Wit
    PersonState wp{};
    wp.kind = PERSON_SUPPORT_CARD;
    wp.bond = 85;
    wp.card.card_type = CARD_WIT;
    wp.card.card_level = 50;
    wp.card.unique_unlock_level = 30;
    wp.card.vals.wit_energy_bonus = 5;
    s.persons[2] = wp;
    s.distribution[STAT_WIT][0] = 2;

    const std::array<int, 5> lv = {0, 0, 0, 0, 0};
    calculate_standard_training(
        s, db.ura.training_basic_values, db.ura.fail_rate_basic, lv, true, db);

    // Speed Lv1 base = [11, 0, 6, 0, 0, 4, -21]
    // stat_bonus applied only where base > 0: spd = 11+2 = 13, sta = 0 (not +2!), pow = 6, pt = 4+2 = 6
    // partner = 1 + 0.05*2 = 1.10
    // training = 1 + 0.20 = 1.20
    // mood = 1 + 0.2 * (1 + 1.00) = 1.40
    // friendship = 1.25 * 1.25 = 1.5625
    // card_mult = 1.10 * 1.20 * 1.40 * 1.5625 = 2.8875
    // spd = min(int(13 * 2.8875 * 1.20), 100) = min(int(45.045), 100) = 45
    // pow = min(int(6 * 2.8875 * 1.0), 100) = min(int(17.325), 100) = 17
    // pt  = min(int(6 * 2.8875 * 1.0), 100) = min(int(17.325), 100) = 17
    // energy = -int(21 * 0.9 * 0.9) = -int(17.01) = -17
    EXPECT_EQ(s.train_value[STAT_SPD][STAT_SPD], 45);
    EXPECT_EQ(s.train_value[STAT_SPD][STAT_STA], 0);
    EXPECT_EQ(s.train_value[STAT_SPD][STAT_POW], 17);
    EXPECT_EQ(s.train_value[STAT_SPD][STAT_PT], 17);
    EXPECT_EQ(s.train_energy[STAT_SPD], -17);

    // Wit Lv1 base energy = +5 + wit_energy_bonus(5) = +10
    EXPECT_EQ(s.train_energy[STAT_WIT], 10);
}

// 4. FailureRateCurve
UMA_TEST(FailureRateCurve) {
    const auto& db = get_db();
    const CoreConstants& c = db.constants;
    BaseState s;
    s.energy = 60;
    EXPECT_EQ(calculate_failure_rate(s, 520, 1.0, c), 0);

    // energy=30, x0=52.0 => dif=22 => 0.025*484 + 1.25*22 = 12.1 + 27.5 = 39.6 => 40
    s.energy = 30;
    EXPECT_EQ(calculate_failure_rate(s, 520, 1.0, c), 40);

    // Wit Lv1 x0=32.0, energy=30 => dif=2 => 0.025*4 + 2.5 = 2.6 => 3
    EXPECT_EQ(calculate_failure_rate(s, 320, 1.0, c), 3);

    // fail_rate_down = 25% -> 39.6 * 0.75 = 29.7 -> 30
    EXPECT_EQ(calculate_failure_rate(s, 520, 0.75, c), 30);

    // PracticePerfect (-2) and PracticePoor (+2)
    s.statuses = STATUS_PRACTICE_PERFECT;
    EXPECT_EQ(calculate_failure_rate(s, 520, 1.0, c), 38);
    s.statuses = STATUS_PRACTICE_POOR;
    EXPECT_EQ(calculate_failure_rate(s, 520, 1.0, c), 42);

    // Clamp at 99 without status, 100 with PracticePoor
    s.energy = 0;
    s.statuses = STATUS_NONE;
    EXPECT_EQ(calculate_failure_rate(s, 520, 1.0, c), 99);
    s.statuses = STATUS_PRACTICE_POOR;
    EXPECT_EQ(calculate_failure_rate(s, 520, 1.0, c), 100);
}

// 5. SupportCardUniqueEffects
UMA_TEST(SupportCardUniqueEffects) {
    const auto& db = get_db();
    BaseState s;
    s.fans = 150000;
    s.energy = 50;
    s.max_energy = 120;

    // Lv40 unlock gating: 30087 [耐]目白光明 (unlock_level=40, type=1, bond>=80 -> stat_bonus[1]+=2)
    {
        PersonState p_lb0 = make_test_card_person(db, 30087, 0, 85);  // lv30 < 40
        PersonState p_lb2 = make_test_card_person(db, 30087, 2, 85);  // lv40 >= 40
        const auto e0 = compute_card_effect(p_lb0, s, STAT_STA, true, 1, 1, 0, 5);
        const auto e2 = compute_card_effect(p_lb2, s, STAT_STA, true, 1, 1, 0, 5);
        EXPECT_NEAR(e2.stat_bonus[STAT_STA] - e0.stat_bonus[STAT_STA], 2.0, 0.5);
    }

    // 30137 神团 dual-slot unique effect (bond >= 100 -> friendship +10, mood +15, pt +1)
    {
        PersonState p90 = make_test_card_person(db, 30137, 4, 90);
        PersonState p100 = make_test_card_person(db, 30137, 4, 100);
        const auto e90 = compute_card_effect(p90, s, STAT_SPD, false, 1, 0, 0, 5);
        const auto e100 = compute_card_effect(p100, s, STAT_SPD, false, 1, 0, 0, 5);
        EXPECT_GT(e100.friendship_bonus, e90.friendship_bonus);
        EXPECT_NEAR(e100.mood_bonus - e90.mood_bonus, 15.0, 1e-6);
        EXPECT_NEAR(e100.stat_bonus[STAT_PT] - e90.stat_bonus[STAT_PT], 1.0, 1e-6);
    }

    // Type 3 (off-specialty): 30083 樱花进王 (guts card on speed -> +20 training_bonus)
    {
        PersonState p = make_test_card_person(db, 30083, 4, 85);
        const auto e_on = compute_card_effect(p, s, STAT_GUT, true, 1, 1, 0, 5);
        const auto e_off = compute_card_effect(p, s, STAT_SPD, false, 1, 0, 0, 5);
        EXPECT_NEAR(e_off.training_bonus - e_on.training_bonus, 20.0, 1e-6);
    }

    // Type 4 (fan scaling): 30086 成田路 (150k / 10k = +15 training_bonus)
    {
        PersonState p = make_test_card_person(db, 30086, 4, 80);
        const auto e = compute_card_effect(p, s, STAT_SPD, true, 1, 1, 0, 5);
        EXPECT_NEAR(e.training_bonus - p.card.vals.training_bonus, 15.0, 1e-6);
    }

    // Type 9 (total bond): 30099 生野狄杜斯
    {
        for (int i = 0; i < 6; ++i) s.persons[i].bond = 100;
        PersonState p = make_test_card_person(db, 30099, 4, 100);
        const auto e = compute_card_effect(p, s, STAT_STA, true, 1, 1, 0, 5);
        EXPECT_NEAR(e.training_bonus - p.card.vals.training_bonus, 30.0, 1e-6);
    }

    // Type 10 (card count): 30102 神鹰
    {
        PersonState p = make_test_card_person(db, 30102, 4, 80);
        const auto e1 = compute_card_effect(p, s, STAT_GUT, true, 1, 1, 0, 5);
        const auto e4 = compute_card_effect(p, s, STAT_GUT, true, 4, 1, 0, 5);
        EXPECT_NEAR(e4.training_bonus - e1.training_bonus, 15.0, 1e-6);
    }

    // Type 11 (facility level): 30107 水司机
    {
        PersonState p = make_test_card_person(db, 30107, 4, 80);
        const auto e_lv1 = compute_card_effect(p, s, STAT_SPD, true, 1, 1, 0, 5);
        const auto e_lv5 = compute_card_effect(p, s, STAT_SPD, true, 1, 1, 4, 25);
        EXPECT_NEAR(e_lv5.training_bonus - e_lv1.training_bonus, 20.0, 1e-6);
    }

    // Type 13 (on shining): 30052
    {
        PersonState p = make_test_card_person(db, 30052, 4, 80);
        const auto e0 = compute_card_effect(p, s, STAT_SPD, false, 1, 0, 0, 5);
        const auto e1 = compute_card_effect(p, s, STAT_SPD, false, 2, 1, 0, 5);
        EXPECT_GT(e1.energy_cost_down, e0.energy_cost_down);
    }

    // Type 20 (deck types stat bonus): 30187 黄金巨匠 & Type 21: 30085 爱丽数码
    {
        s.persons[0].card.card_type = CARD_SPD;
        s.persons[1].card.card_type = CARD_STA;
        s.persons[2].card.card_type = CARD_POW;
        s.persons[3].card.card_type = CARD_GUT;
        s.persons[4].card.card_type = CARD_WIT;
        s.persons[5].card.card_type = CARD_FRIEND;
        PersonState p20 = make_test_card_person(db, 30187, 4, 85);
        const auto e20 = compute_card_effect(p20, s, STAT_GUT, true, 1, 1, 0, 5);
        EXPECT_NEAR(e20.stat_bonus[STAT_SPD] - p20.card.vals.stat_bonus[STAT_SPD], 1.0, 1e-6);
        EXPECT_NEAR(e20.stat_bonus[STAT_PT] - p20.card.vals.stat_bonus[STAT_PT], 1.0, 1e-6);

        PersonState p21 = make_test_card_person(db, 30085, 4, 85);
        const auto e21 = compute_card_effect(p21, s, STAT_POW, true, 1, 1, 0, 5);
        EXPECT_NEAR(e21.training_bonus - p21.card.vals.training_bonus, 15.0, 1e-6);
    }
}

// 6. StatusEffectsAndInfirmary
UMA_TEST(StatusEffectsAndInfirmary) {
    const auto& db = get_db();
    const CoreConstants& c = db.constants;
    BaseState s;
    s.persons[0].kind = PERSON_SUPPORT_CARD;
    s.persons[6].kind = PERSON_DIRECTOR;
    s.persons[0].bond = 0;
    s.persons[6].bond = 0;

    s.statuses = STATUS_CHARMING | STATUS_HOT_TOPIC;
    add_bond(s, 0, 7, c);
    add_bond(s, 6, 7, c);
    EXPECT_EQ(s.persons[0].bond, 9);
    EXPECT_EQ(s.persons[6].bond, 9);

    // PositiveThinking absorbs one mood drop
    s.mood = 4;
    s.statuses = STATUS_POSITIVE_THINKING;
    add_mood(s, -1);
    EXPECT_EQ(s.mood, 4);
    EXPECT_EQ(s.statuses & STATUS_POSITIVE_THINKING, 0);

    // Migraine blocks mood up
    s.statuses = STATUS_MIGRAINE;
    add_mood(s, 1);
    EXPECT_EQ(s.mood, 4);

    // SlowMetabolism blocks positive speed gain
    s.stats[STAT_SPD] = 500;
    s.statuses = STATUS_SLOW_METABOLISM;
    add_stat(s, STAT_SPD, 20);
    EXPECT_EQ(s.stats[STAT_SPD], 500);

    // Infirmary cures all negative statuses and restores +20 energy
    s.statuses = STATUS_NIGHT_OWL | STATUS_SLACKER | STATUS_CHARMING;
    s.energy = 50;
    apply_infirmary(s, c);
    EXPECT_TRUE(!has_negative_status(s.statuses));
    EXPECT_TRUE((s.statuses & STATUS_CHARMING) != 0);
    EXPECT_EQ(s.energy, 70);
}

// 7. RaceBonusAndFans
UMA_TEST(RaceBonusAndFans) {
    BaseState s;
    s.stats = {500, 500, 500, 500, 500};
    s.skill_pt = 100;
    s.fans = 1000;
    s.race_bonus_sum = 50.0;  // +50%
    s.fan_bonus_sum = 40.0;   // +40%

    // Verify BOTH all_stats AND skill_pt scale by 1.5x (UmaAi bug fix check)
    apply_race_reward(s, 10, 40, 10000);
    EXPECT_EQ(s.stats[STAT_SPD], 515);
    EXPECT_EQ(s.stats[STAT_WIT], 515);
    EXPECT_EQ(s.skill_pt, 160);  // 100 + floor(1.5 * 40) = 160
    EXPECT_EQ(s.fans, 15000);    // 1000 + floor(1.4 * 10000) = 15000
}

// 8. UraFacilityAndTazuna
UMA_TEST(UraFacilityAndTazuna) {
    const auto& db = get_db();
    BaseState s;
    UraExtraState extra;
    Rng rng(123);
    const std::array<int, 6> deck = {30028, 30107, 30021, 30016, 30024, 30010};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_ura_game(s, extra, db, rng, 100101, 3, deck, lbs));
    EXPECT_EQ(extra.tazuna_card_idx, 2);

    // Facility level thresholds [0,4,8,12,16] and summer camp Lv5 override
    s.facility_train_counts[STAT_SPD] = 4;
    s.facility_levels[STAT_SPD] = 1;
    s.turn = 36;  // summer camp
    UraScenario::calculate_training(s, extra, db);
    // Underlying facility level remains 1 while summer camp calculations use Lv5
    EXPECT_EQ(s.facility_levels[STAT_SPD], 1);

    // Tazuna outing stages 2 & 4 (0-indexed 1 & 3) cure negative statuses
    s.turn = 20;
    s.energy = 40;
    s.max_energy = 104;
    s.persons[extra.tazuna_card_idx].friend_stage = 2;
    s.friend_outing_used = 1;  // Stage 2 (1-indexed)
    s.statuses = STATUS_NIGHT_OWL;
    UraScenario::step(s, extra, Action{ACT_OUTING, 0}, db, rng);
    EXPECT_TRUE(!has_negative_status(s.statuses));
    EXPECT_EQ(s.friend_outing_used, 2);
}

// 9. DualModeGoalScoring
UMA_TEST(DualModeGoalScoring) {
    const auto& db = get_db();
    BaseState s1, s2, s3;
    s1.stats = {1000, 1000, 1000, 1000, 1000};
    s2.stats = {1100, 1000, 1000, 1000, 1000};  // +100 below target
    s3.stats = {1300, 1000, 1000, 1000, 1000};  // +100 above target (1200->1300 raw => 1200->1400 internal)
    s3.stats[0] = static_cast<int16_t>(raw_to_internal_stat(1300));

    GoalConfig mode_a;
    mode_a.mode = GoalMode::Rating;
    EXPECT_GT(evaluate_final_score(s2, mode_a, db), evaluate_final_score(s1, mode_a, db));

    GoalConfig mode_b;
    mode_b.mode = GoalMode::CustomWeights;
    mode_b.stat_targets = {1200, 1000, 1000, 1000, 1000};
    mode_b.weights_below_target = {1.0, 1.0, 1.0, 1.0, 1.0};
    mode_b.weights_above_target = {0.2, 0.2, 0.2, 0.2, 0.2};

    BaseState s_at_target = s1;
    s_at_target.stats[0] = 1200;
    const double gain_below = evaluate_final_score(s_at_target, mode_b, db) - evaluate_final_score(s2, mode_b, db);
    const double gain_above = evaluate_final_score(s3, mode_b, db) - evaluate_final_score(s_at_target, mode_b, db);
    EXPECT_NEAR(gain_below, 100.0, 1e-6);
    EXPECT_NEAR(gain_above, 20.0, 1e-6);
}

// 10. ScenarioConceptAndRegistry
UMA_TEST(ScenarioConceptAndRegistry) {
    static_assert(ScenarioConcept<UraScenario>);
    EngineRegistry reg;
    register_ura_engine(reg);
    EXPECT_TRUE(reg.has("ura"));
    auto engine = reg.create("ura");
    EXPECT_TRUE(engine != nullptr);
    EXPECT_EQ(engine->scenario_key(), std::string_view("ura"));
}

// 11. FullUraRolloutStability
UMA_TEST(FullUraRolloutStability) {
    const auto& db = get_db();
    const GoalConfig goal;
    const std::array<int, 6> deck = {30028, 30107, 30021, 30016, 30024, 30010};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    for (int g = 0; g < 200; ++g) {
        Rng rng(1000ULL + static_cast<uint64_t>(g));
        BaseState s;
        UraExtraState extra;
        EXPECT_TRUE(init_ura_game(s, extra, db, rng, 100101, 3, deck, lbs));
        const RolloutResult res = HeuristicPolicy<UraScenario>::rollout_to_end(s, extra, goal, db, rng);
        EXPECT_TRUE(std::isfinite(res.score));
        EXPECT_GT(res.score, 5000.0);
        EXPECT_GE(res.final_skill_pt, 0);
        for (int i = 0; i < 5; ++i) {
            EXPECT_GE(res.final_raw_stats[i], 1);
            EXPECT_LE(res.final_raw_stats[i], 1600);
        }
    }
}

// 12. MctsAndEventEvaluation
UMA_TEST(MctsAndEventEvaluation) {
    const auto& db = get_db();
    const GoalConfig goal;
    const std::array<int, 6> deck = {30028, 30107, 30021, 30016, 30024, 30010};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    Rng rng(777);
    BaseState s;
    UraExtraState extra;
    EXPECT_TRUE(init_ura_game(s, extra, db, rng, 100101, 3, deck, lbs));

    SearchConfig cfg;
    cfg.time_budget_ms = 0;
    cfg.max_simulations = 256;
    cfg.num_threads = 4;
    cfg.max_depth = 4;
    cfg.seed = 999;

    const SearchResult sr = StochasticMcts<UraScenario>::search(s, extra, goal, cfg, db);
    EXPECT_GT(sr.simulations_run, 0);
    EXPECT_TRUE(!sr.candidates.empty());
    EXPECT_TRUE(std::isfinite(sr.candidates.front().score_mean));
    EXPECT_TRUE(std::isfinite(sr.candidates.front().score_std));

    // Event evaluation: strictly superior option 0 vs inferior option 1
    EventContext evt;
    evt.event_id = "unit_test_evt";
    evt.options.push_back(EventOption{
        0, "good",
        {EventOutcome{1.0, {30, 0, 15, 0, 0}, 20, 0, 1, 30, 5, 0, 0, 0, false, false}}
    });
    evt.options.push_back(EventOption{
        1, "bad",
        {EventOutcome{1.0, {-10, 0, 0, 0, 0}, -20, 0, -1, 0, 0, 0, 0, 0, false, false}}
    });

    const EventEvalResult evr = StochasticMcts<UraScenario>::evaluate_event(s, extra, evt, goal, cfg, db);
    EXPECT_EQ(evr.best_option_index, 0);
    EXPECT_GT(evr.options[0].score_mean, evr.options[1].score_mean);
}

// 13. UafDatabaseAndInit
UMA_TEST(UafDatabaseAndInit) {
    const auto& db = get_db();
    EXPECT_EQ(db.uaf.fail_rate_basic, 504);
    EXPECT_EQ(db.uaf.stat_caps_raw[0], 1700);
    EXPECT_EQ(db.uaf.stat_caps_internal[0], 2200);
    EXPECT_EQ(db.uaf.sport_level_thresholds[2], 30);
    EXPECT_EQ(db.uaf.sport_level_thresholds[4], 50);
    EXPECT_EQ(db.uaf.training_basic_values[UAF_BLUE][STAT_SPD][0][0], 12);
    EXPECT_EQ(db.uaf.training_basic_values[UAF_RED][STAT_SPD][0][5], 10);
    EXPECT_EQ(db.uaf.training_basic_values[UAF_YELLOW][STAT_SPD][0][0], 14);
    EXPECT_TRUE(db.uaf.is_link_chara(9044));
    EXPECT_TRUE(db.uaf.is_link_chara(103501));

    // With Ryoka SSR (30188)
    Rng rng(101);
    BaseState s;
    UafExtraState extra;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));
    EXPECT_EQ(extra.ryoka_card_idx, 5);
    EXPECT_EQ(s.persons[8].kind, PERSON_NONE);
    EXPECT_EQ(s.stat_caps[0], 2200 + static_cast<int>(9 * db.constants.inheritance_init_cap_per_blue_internal));
    EXPECT_EQ(extra.consultations_left, 3);
    EXPECT_TRUE((extra.link_card_mask & (1u << 2)) != 0);
    EXPECT_TRUE((extra.link_card_mask & (1u << 5)) != 0);
    for (int c = 0; c < 3; ++c) {
        for (int t = 0; t < 5; ++t) EXPECT_EQ(extra.sport_levels[c][t], 1);
    }

    // Without Ryoka SSR -> non-card Ryoka in slot 8
    BaseState s_no_ry;
    UafExtraState e_no_ry;
    const std::array<int, 6> deck_no_ry = {30161, 30186, 30183, 30187, 30172, 30010};
    EXPECT_TRUE(init_uaf_game(s_no_ry, e_no_ry, db, rng, 100101, 3, deck_no_ry, lbs));
    EXPECT_EQ(e_no_ry.ryoka_card_idx, -1);
    EXPECT_EQ(s_no_ry.persons[8].kind, PERSON_NONCARD_FRIEND);
}

// 14. UafTrainingFormulaAndBuffs
UMA_TEST(UafTrainingFormulaAndBuffs) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState extra;
    Rng rng(202);
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));

    // Clear distribution & cards to create an exact controlled board on Blue Speed Lv1 + Blue Stamina Lv1
    for (auto& row : s.distribution) row.fill(-1);
    s.turn = 1;
    s.mood = 3;
    s.energy = 80;
    s.max_energy = 100;
    s.growth_rates = {0, 0, 0, 0, 0};
    extra.turn_colors = {UAF_BLUE, UAF_BLUE, UAF_RED, UAF_RED, UAF_YELLOW};
    extra.sport_levels[UAF_BLUE][STAT_SPD] = 1;
    extra.sport_levels[UAF_BLUE][STAT_STA] = 35;  // Lv3 (>=30 -> +2 link bonus on STA)
    extra.heat_buff_charges = {0, 0, 0};
    extra.last_turn_not_train = false;

    UafScenario::calculate_training(s, extra, db);
    // Blue Speed Lv1 base=[12,0,1,0,0,6,-15], color_num=2 => link_num_bonus[2]=+10%, energy=-(15+1)=-16
    // link_basic_bonus[blue]: spd+=1, sta+=2, pt=1
    // spd: lower=12, total=12*1.10=13.2 -> 13; sta: lower=0, total=2 -> 2; pow: 1; pt: (6+1)=7
    EXPECT_EQ(s.train_energy[STAT_SPD], -16);
    EXPECT_EQ(s.train_value[STAT_SPD][STAT_SPD], 13);
    EXPECT_EQ(s.train_value[STAT_SPD][STAT_STA], 2);
    EXPECT_EQ(s.train_value[STAT_SPD][STAT_POW], 1);
    EXPECT_EQ(s.train_value[STAT_SPD][STAT_PT], 7);

    // Wit in UAF never recovers energy (clamped <= 0) even with high wit_energy_bonus
    PersonState wp{};
    wp.kind = PERSON_SUPPORT_CARD;
    wp.bond = 100;
    wp.card.card_type = CARD_WIT;
    wp.card.card_level = 50;
    wp.card.unique_unlock_level = 30;
    wp.card.vals.wit_energy_bonus = 30;
    s.persons[4] = wp;
    s.distribution[STAT_WIT][0] = 4;
    UafScenario::calculate_training(s, extra, db);
    EXPECT_EQ(s.train_energy[STAT_WIT], 0);

    // Blue & Red heat buffs increase gains
    const int spd_no_buff = s.train_value[STAT_SPD][STAT_SPD];
    const int pt_no_buff = s.train_value[STAT_SPD][STAT_PT];
    extra.heat_buff_charges[UAF_RED] = 1;
    extra.heat_buff_charges[UAF_BLUE] = 1;
    UafScenario::calculate_training(s, extra, db);
    EXPECT_GT(s.train_value[STAT_SPD][STAT_SPD], spd_no_buff);
    EXPECT_GE(s.train_value[STAT_SPD][STAT_PT], pt_no_buff + db.uaf.blue_buff_pt_bonus);
}

// 15. UafConsultationAndLegality
UMA_TEST(UafConsultationAndLegality) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState extra;
    Rng rng(303);
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));

    s.turn = 1;
    extra.turn_colors = {UAF_BLUE, UAF_RED, UAF_RED, UAF_YELLOW, UAF_BLUE};
    extra.consultations_left = 2;

    EXPECT_TRUE(uaf_is_consult_legal(extra, UAF_XT_RB));
    EXPECT_TRUE(uaf_is_consult_legal(extra, UAF_XT_ALL_B));
    extra.consultations_left = 1;
    EXPECT_TRUE(!uaf_is_consult_legal(extra, UAF_XT_ALL_B));  // Costs 2

    // Action string round-trip for consultation
    const Action ca{ACT_TRAIN_SPD, UAF_XT_RB};
    const std::string cname = action_to_string(ca);
    EXPECT_EQ(cname, std::string("uaf_consult_red_to_blue_train_speed"));
    Action parsed{};
    EXPECT_TRUE(string_to_action(cname, parsed));
    EXPECT_TRUE(parsed == ca);

    // Legal actions prune meaningless single-color consults on unrelated training
    UafScenario::ActionList acts;
    UafScenario::legal_actions(s, extra, db, acts);
    bool found_meaningless = false;
    for (const auto& a : acts) {
        if (a.kind == ACT_TRAIN_GUT && a.param == UAF_XT_RB) {  // guts is yellow, neither red nor blue
            found_meaningless = true;
        }
    }
    EXPECT_TRUE(!found_meaningless);

    uaf_apply_consult(s, extra, UAF_XT_RB, db);
    EXPECT_EQ(extra.consultations_left, 0);
    EXPECT_EQ(extra.turn_colors[1], UAF_BLUE);
    EXPECT_EQ(extra.turn_colors[2], UAF_BLUE);
    EXPECT_EQ(extra.turn_colors[3], UAF_YELLOW);
}

// 16. UafHeatBuffActivationAndYellowHint
UMA_TEST(UafHeatBuffActivationAndYellowHint) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState extra;
    Rng rng(404);
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));

    s.turn = 20;
    s.energy = 90;
    for (auto& row : s.distribution) row.fill(-1);
    s.distribution[STAT_SPD][0] = 0;  // 30161 on Speed
    s.persons[0].is_hint = true;
    extra.turn_colors = {UAF_YELLOW, UAF_RED, UAF_RED, UAF_BLUE, UAF_BLUE};
    extra.sport_levels[UAF_YELLOW] = {47, 1, 1, 1, 1};  // sum = 51 (>= 50 -> triggers buff after turn)
    extra.heat_buff_activated = {0, 0, 0};
    extra.heat_buff_charges = {0, 0, 1};  // Yellow buff active -> 2x hint bonus & decrements after train

    UafScenario::calculate_training(s, extra, db);
    const int pt_before = s.skill_pt;
    const int expected_train_pt = s.train_value[STAT_SPD][STAT_PT];
    const int expected_hint_pt = s.persons[0].card.vals.hint_bonus[STAT_PT] * 2;

    UafScenario::step(s, extra, Action{ACT_TRAIN_SPD, 0}, db, rng);
    EXPECT_GE(s.skill_pt, pt_before + expected_train_pt + expected_hint_pt);
    // Yellow buff charge decremented from 1->0, then +2 newly triggered from crossing 50 yellow total!
    EXPECT_EQ(extra.heat_buff_activated[UAF_YELLOW], 1);
    EXPECT_EQ(extra.heat_buff_charges[UAF_YELLOW], 2);
}

// 17. UafCompetitionsAndFinale
UMA_TEST(UafCompetitionsAndFinale) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState extra;
    Rng rng(505);
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 102701, 3, deck, lbs));  // 102701 Mejiro Ryan is Link Uma
    EXPECT_TRUE(extra.is_link_uma);

    // Pre-set all 15 sports >= 10 at turn 23, with low energy so year-end gives +20 energy
    s.turn = 23;
    s.energy = 50;
    s.max_energy = 100;
    s.mood = 3;
    s.mandatory_race_mask = {0, 0};
    extra.consultations_left = 0;
    for (int c = 0; c < 3; ++c) extra.sport_levels[c].fill(10);

    const int spd_before = s.stats[STAT_SPD];
    UafScenario::step(s, extra, Action{ACT_REST, 0}, db, rng);
    // Competition 0: 15/15 wins => +5 base + 3 link = +8 all stats, +1 mood, +15 energy, consultations reset to 3
    EXPECT_EQ(extra.consultations_left, 3);
    EXPECT_EQ(extra.win_history_mask[0], static_cast<uint16_t>((1u << 15) - 1u));
    EXPECT_GE(s.stats[STAT_SPD], spd_before + 8);
    EXPECT_GE(s.mood, 4);

    // Finale check at turn 77 with all 15 wins across all 5 comps & total level >= 1200
    s.turn = 77;
    s.is_mandatory_race_turn = true;
    for (int comp = 0; comp < 5; ++comp) {
        extra.win_history_mask[comp] = static_cast<uint16_t>((1u << 15) - 1u);
    }
    for (int c = 0; c < 3; ++c) extra.sport_levels[c].fill(85);  // sum = 1275 >= 1200
    const int pt_before_finale = s.skill_pt;
    UafScenario::step(s, extra, Action{ACT_REST, 0}, db, rng);
    EXPECT_TRUE(UafScenario::is_terminal(s, extra));
    // Finale: 80*race_mult + reporter >=5 + 180 (all15) + 60 (total_lv>=1200) + 30 (epilogue)
    EXPECT_GE(s.skill_pt, pt_before_finale + 80 + 5 + 180 + 60 + 30);
}

// 18. UafRyokaUniqueAndOuting
UMA_TEST(UafRyokaUniqueAndOuting) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState extra;
    Rng rng(606);
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));

    // Ryoka unique activates at bond >= 60, halving absent weight of all 6 deck cards
    const uint16_t absent_before = static_cast<uint16_t>(s.persons[0].dist_cum[5] - s.persons[0].dist_cum[4]);
    s.persons[extra.ryoka_card_idx].bond = 60;
    uaf_check_ryoka_unique(s, extra, db);
    EXPECT_TRUE(extra.ryoka_unique_active);
    const uint16_t absent_after = static_cast<uint16_t>(s.persons[0].dist_cum[5] - s.persons[0].dist_cum[4]);
    EXPECT_EQ(absent_after, absent_before / 2);

    // Ryoka outing raises all 15 sport levels by +1
    s.turn = 20;
    s.energy = 40;
    s.persons[extra.ryoka_card_idx].friend_stage = 2;
    s.friend_outing_used = 0;
    for (int c = 0; c < 3; ++c) extra.sport_levels[c].fill(10);
    UafScenario::step(s, extra, Action{ACT_OUTING, 0}, db, rng);
    EXPECT_EQ(s.friend_outing_used, 1);
    for (int c = 0; c < 3; ++c) {
        for (int t = 0; t < 5; ++t) EXPECT_GE(extra.sport_levels[c][t], 11);
    }
}

// 19. UafScenarioConceptJsonAndRegistry
UMA_TEST(UafScenarioConceptJsonAndRegistry) {
    static_assert(ScenarioConcept<UafScenario>);
    const auto& db = get_db();

    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg);
    EXPECT_TRUE(reg.has("uaf"));
    auto engine = reg.create("uaf");
    EXPECT_TRUE(engine != nullptr);
    EXPECT_EQ(engine->scenario_key(), std::string_view("uaf"));

    // JSON round-trip for UafExtraState
    UafExtraState e1;
    e1.turn_colors = {UAF_BLUE, UAF_RED, UAF_YELLOW, UAF_BLUE, UAF_RED};
    e1.sport_levels[UAF_RED][2] = 42;
    e1.consultations_left = 2;
    e1.heat_buff_charges = {1, 2, 0};
    const nlohmann::json ej = UafScenario::extra_to_json(e1);
    UafExtraState e2;
    EXPECT_TRUE(UafScenario::extra_from_json(ej, e2));
    EXPECT_EQ(e2.turn_colors[2], UAF_YELLOW);
    EXPECT_EQ(e2.sport_levels[UAF_RED][2], 42);
    EXPECT_EQ(e2.consultations_left, 2);
    EXPECT_EQ(e2.heat_buff_charges[UAF_RED], 2);

    // Engine infer_turn & infer_event integration
    const nlohmann::json turn_req = {
        {"protocol_version", "2.1"},
        {"scenario", "uaf"},
        {"search_config", {{"time_budget_ms", 0}, {"max_simulations", 128}, {"num_threads", 2}}},
        {"goal", {
            {"mode", "custom_weights"},
            {"stat_targets", {1650, 1100, 1250, 1150, 1200}},
            {"weights_below_target", {1.0, 1.2, 1.0, 0.85, 0.9}},
            {"weights_above_target", {0.25, 0.15, 0.2, 0.15, 0.15}},
            {"skill_pt_weight", 0.45}
        }},
        {"uma", {{"uma_id", 100101}, {"uma_stars", 3}}},
        {"state", {
            {"turn", 34},
            {"stats", {820, 560, 640, 510, 610}},
            {"skill_pt", 1120},
            {"energy", 58},
            {"max_energy", 104},
            {"mood", 4},
            {"fans", 42000},
            {"deck", {
                {{"card_id", 30161}, {"lb", 4}, {"bond", 85}},
                {{"card_id", 30186}, {"lb", 4}, {"bond", 85}},
                {{"card_id", 30183}, {"lb", 4}, {"bond", 80}},
                {{"card_id", 30187}, {"lb", 4}, {"bond", 85}},
                {{"card_id", 30172}, {"lb", 4}, {"bond", 80}},
                {{"card_id", 30188}, {"lb", 4}, {"bond", 85}}
            }},
            {"scenario_extra", ej}
        }}
    };
    const nlohmann::json turn_resp = engine->infer_turn(turn_req, db);
    EXPECT_TRUE(turn_resp.contains("best_action"));
    EXPECT_TRUE(turn_resp.contains("candidates") && !turn_resp["candidates"].empty());

    nlohmann::json evt_req = turn_req;
    evt_req["event_context"] = {
        {"event_id", "uaf_test_evt"},
        {"options", {
            {{"index", 0}, {"label", "good"}, {"outcomes", {{{"prob", 1.0}, {"stats", {30, 0, 15, 0, 0}}, {"energy", 20}, {"mood", 1}, {"skill_pt", 30}}}}},
            {{"index", 1}, {"label", "bad"}, {"outcomes", {{{"prob", 1.0}, {"stats", {-10, 0, 0, 0, 0}}, {"energy", -20}, {"mood", -1}, {"skill_pt", 0}}}}}
        }}
    };
    const nlohmann::json evt_resp = engine->infer_event(evt_req, db);
    EXPECT_EQ(evt_resp.value("best_option_index", -1), 0);
}

// 20. UafFullRolloutAndMcts
UMA_TEST(UafFullRolloutAndMcts) {
    const auto& db = get_db();
    const GoalConfig goal;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    for (int g = 0; g < 50; ++g) {
        Rng rng(2000ULL + static_cast<uint64_t>(g));
        BaseState s;
        UafExtraState extra;
        EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));
        const RolloutResult res = HeuristicPolicy<UafScenario>::rollout_to_end(s, extra, goal, db, rng);
        EXPECT_TRUE(std::isfinite(res.score));
        EXPECT_GT(res.score, 10000.0);
        EXPECT_GE(res.final_skill_pt, 0);
        for (int i = 0; i < 5; ++i) {
            EXPECT_GE(res.final_raw_stats[i], 1);
            EXPECT_LE(res.final_raw_stats[i], 1900);
        }
    }

    Rng rng(888);
    BaseState s;
    UafExtraState extra;
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));
    SearchConfig cfg;
    cfg.time_budget_ms = 0;
    cfg.max_simulations = 256;
    cfg.num_threads = 4;
    cfg.max_depth = 4;
    cfg.seed = 999;

    const SearchResult sr = StochasticMcts<UafScenario>::search(s, extra, goal, cfg, db);
    EXPECT_GT(sr.simulations_run, 0);
    EXPECT_TRUE(!sr.candidates.empty());
    EXPECT_TRUE(std::isfinite(sr.candidates.front().score_mean));
    EXPECT_TRUE(std::isfinite(sr.candidates.front().score_std));
}

namespace {

#ifdef _WIN32
using TestSock = SOCKET;
constexpr TestSock kTestInvalidSock = INVALID_SOCKET;
void test_close_sock(TestSock s) { if (s != INVALID_SOCKET) ::closesocket(s); }
#else
using TestSock = int;
constexpr TestSock kTestInvalidSock = -1;
void test_close_sock(TestSock s) { if (s >= 0) ::close(s); }
#endif

TestSock connect_loopback(uint16_t port) {
    TestSock s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kTestInvalidSock) return kTestInvalidSock;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(s, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        test_close_sock(s);
        return kTestInvalidSock;
    }
    return s;
}

bool send_raw(TestSock s, const void* data, std::size_t len) {
    const auto* p = static_cast<const char*>(data);
    std::size_t off = 0;
    while (off < len) {
        const int n = ::send(s, p + off, static_cast<int>(len - off), 0);
        if (n <= 0) return false;
        off += static_cast<std::size_t>(n);
    }
    return true;
}

std::string recv_until_eof(TestSock s) {
    std::string out;
    char buf[4096];
    while (true) {
        const int n = ::recv(s, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<std::size_t>(n));
    }
    return out;
}

bool recv_ws_next_frame(TestSock s, std::string& rx_buf, WsFrame& out_frame) {
    while (true) {
        std::size_t consumed = 0;
        const WsParseStatus st = decode_websocket_frame(
            reinterpret_cast<const uint8_t*>(rx_buf.data()),
            rx_buf.size(),
            out_frame,
            consumed);
        if (st == WsParseStatus::Ok) {
            rx_buf.erase(0, consumed);
            return true;
        }
        if (st == WsParseStatus::Error) return false;
        char buf[4096];
        const int n = ::recv(s, buf, static_cast<int>(sizeof(buf)), 0);
        if (n <= 0) return false;
        rx_buf.append(buf, static_cast<std::size_t>(n));
    }
}

nlohmann::json make_sample_uaf_turn_req() {
    return {
        {"protocol_version", "2.1"},
        {"scenario", "uaf"},
        {"search_config", {{"performance_profile", "balanced"}, {"time_budget_ms", 0}, {"max_simulations", 64}}},
        {"goal", {
            {"mode", "custom_weights"},
            {"stat_targets", {1650, 1100, 1250, 1150, 1200}},
            {"weights_below_target", {1.0, 1.2, 1.0, 0.85, 0.9}},
            {"weights_above_target", {0.25, 0.15, 0.2, 0.15, 0.15}},
            {"skill_pt_weight", 0.45}
        }},
        {"uma", {{"uma_id", 100101}, {"uma_stars", 3}}},
        {"state", {
            {"turn", 34},
            {"stats", {820, 560, 640, 510, 610}},
            {"skill_pt", 1120},
            {"energy", 58},
            {"max_energy", 104},
            {"mood", 4},
            {"fans", 42000},
            {"deck", {
                {{"card_id", 30161}, {"lb", 4}, {"bond", 85}},
                {{"card_id", 30186}, {"lb", 4}, {"bond", 85}},
                {{"card_id", 30183}, {"lb", 4}, {"bond", 80}},
                {{"card_id", 30187}, {"lb", 4}, {"bond", 85}},
                {{"card_id", 30172}, {"lb", 4}, {"bond", 80}},
                {{"card_id", 30188}, {"lb", 4}, {"bond", 85}}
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
}

nlohmann::json make_sample_ura_turn_req() {
    return {
        {"protocol_version", "2.1"},
        {"scenario", "ura"},
        {"search_config", {{"time_budget_ms", 0}, {"max_simulations", 64}}},
        {"goal", {{"mode", "rating"}}},
        {"uma", {{"uma_id", 100101}, {"uma_stars", 3}}},
        {"state", {
            {"turn", 28},
            {"stats", {620, 480, 540, 410, 510}},
            {"skill_pt", 680},
            {"energy", 62},
            {"max_energy", 104},
            {"mood", 4},
            {"fans", 45000}
        }}
    };
}

}  // namespace

// 21. WebSocketAcceptAndFrameCodec
UMA_TEST(WebSocketAcceptAndFrameCodec) {
    // RFC 6455 §1.3 test vector
    EXPECT_EQ(
        compute_websocket_accept("dGhlIHNhbXBsZSBub25jZQ=="),
        std::string("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="));
    EXPECT_EQ(
        compute_websocket_accept("  dGhlIHNhbXBsZSBub25jZQ== \t"),
        std::string("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="));

    // Masked client text frame round-trip
    const std::string msg_short = R"({"type":"health","request_id":"1"})";
    const auto encoded_masked = encode_websocket_frame(0x1u, msg_short, true, 0xCAFEBABEu);
    WsFrame decoded{};
    std::size_t consumed = 0;
    EXPECT_EQ(
        decode_websocket_frame(encoded_masked.data(), encoded_masked.size(), decoded, consumed),
        WsParseStatus::Ok);
    EXPECT_EQ(consumed, encoded_masked.size());
    EXPECT_TRUE(decoded.fin);
    EXPECT_EQ(decoded.opcode, static_cast<uint8_t>(0x1u));
    EXPECT_TRUE(decoded.masked);
    EXPECT_EQ(decoded.payload, msg_short);

    // Partial frame returns Incomplete
    WsFrame partial{};
    std::size_t partial_consumed = 999;
    EXPECT_EQ(
        decode_websocket_frame(encoded_masked.data(), encoded_masked.size() - 1, partial, partial_consumed),
        WsParseStatus::Incomplete);

    // Extended 126-length unmasked server frame round-trip (300 bytes)
    const std::string msg_med(300, 'A');
    const auto encoded_med = encode_websocket_frame(0x1u, msg_med, false);
    EXPECT_EQ(
        decode_websocket_frame(encoded_med.data(), encoded_med.size(), decoded, consumed),
        WsParseStatus::Ok);
    EXPECT_EQ(consumed, encoded_med.size());
    EXPECT_TRUE(!decoded.masked);
    EXPECT_EQ(decoded.payload, msg_med);

    // Ping/Pong/Close opcodes
    const auto ping = encode_websocket_frame(0x9u, "ping-data", true, 0x11223344u);
    EXPECT_EQ(decode_websocket_frame(ping.data(), ping.size(), decoded, consumed), WsParseStatus::Ok);
    EXPECT_EQ(decoded.opcode, static_cast<uint8_t>(0x9u));
    EXPECT_EQ(decoded.payload, std::string("ping-data"));
}

// 22. HttpRouterEndpointsAndErrors
UMA_TEST(HttpRouterEndpointsAndErrors) {
    const auto& db = get_db();
    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg);

    HttpServerConfig cfg;
    cfg.port = 0;
    cfg.profile = "balanced";
    HttpServer server(db, reg, cfg);

    // GET /api/v1/health
    {
        HttpRequest req{"GET", "/api/v1/health", "/api/v1/health", {}, ""};
        const HttpResponse resp = server.handle_http_request(req);
        EXPECT_EQ(resp.status_code, 200);
        const auto j = nlohmann::json::parse(resp.body);
        EXPECT_EQ(j.value("status", std::string{}), std::string("ok"));
        EXPECT_EQ(j.value("protocol_version", std::string{}), std::string("2.2"));
        EXPECT_EQ(j.value("active_profile", std::string{}), std::string("balanced"));
        EXPECT_EQ(j.value("onnx_backend", std::string{}), std::string("none (pure_mcts)"));
        EXPECT_EQ(j["scenarios"].size(), static_cast<std::size_t>(2));
        EXPECT_EQ(j["db"]["events"].get<std::size_t>(), static_cast<std::size_t>(6639));
    }

    // OPTIONS CORS preflight
    {
        HttpRequest req{"OPTIONS", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, ""};
        const HttpResponse resp = server.handle_http_request(req);
        EXPECT_EQ(resp.status_code, 204);
        EXPECT_EQ(resp.headers.at("Access-Control-Allow-Origin"), std::string("*"));
    }

    // POST /api/v1/infer/turn (UAF & URA)
    {
        HttpRequest req{"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, make_sample_uaf_turn_req().dump()};
        const HttpResponse resp = server.handle_http_request(req);
        EXPECT_EQ(resp.status_code, 200);
        const auto j = nlohmann::json::parse(resp.body);
        EXPECT_EQ(j.value("protocol_version", std::string{}), std::string("2.2"));
        EXPECT_EQ(j.value("active_profile", std::string{}), std::string("balanced"));
        EXPECT_TRUE(j.contains("best_action") && !j["best_action"].get<std::string>().empty());
        EXPECT_TRUE(j.contains("candidates") && !j["candidates"].empty());
    }
    {
        HttpRequest req{"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, make_sample_ura_turn_req().dump()};
        const HttpResponse resp = server.handle_http_request(req);
        EXPECT_EQ(resp.status_code, 200);
        const auto j = nlohmann::json::parse(resp.body);
        EXPECT_EQ(j.value("protocol_version", std::string{}), std::string("2.2"));
        EXPECT_EQ(j.value("active_profile", std::string{}), std::string("balanced"));
        EXPECT_TRUE(j.contains("best_action"));
    }

    // POST /api/v1/infer/event (inline options & db event_id lookup)
    {
        nlohmann::json evt_inline = make_sample_uaf_turn_req();
        evt_inline["event_context"] = {
            {"event_id", "test_inline"},
            {"options", {
                {{"index", 0}, {"label", "A"}, {"outcomes", {{{"prob", 1.0}, {"stats", {25, 0, 15, 0, 0}}, {"energy", 15}, {"skill_pt", 20}}}}},
                {{"index", 1}, {"label", "B"}, {"outcomes", {{{"prob", 1.0}, {"stats", {0, 0, 0, 5, 0}}, {"energy", -15}, {"skill_pt", 0}}}}}
            }}
        };
        HttpRequest req{"POST", "/api/v1/infer/event", "/api/v1/infer/event", {}, evt_inline.dump()};
        const HttpResponse resp = server.handle_http_request(req);
        EXPECT_EQ(resp.status_code, 200);
        const auto j = nlohmann::json::parse(resp.body);
        EXPECT_EQ(j.value("best_option_index", -1), 0);
        EXPECT_EQ(j.value("protocol_version", std::string{}), std::string("2.2"));
    }
    {
        nlohmann::json evt_db = make_sample_ura_turn_req();
        evt_db["event_context"] = {{"event_id", "evt_501037101"}};
        HttpRequest req{"POST", "/api/v1/infer/event", "/api/v1/infer/event", {}, evt_db.dump()};
        const HttpResponse resp = server.handle_http_request(req);
        EXPECT_EQ(resp.status_code, 200);
        const auto j = nlohmann::json::parse(resp.body);
        EXPECT_EQ(j["options"].size(), static_cast<std::size_t>(3));
        EXPECT_GE(j.value("best_option_index", -1), 0);
    }

    // Error paths: 400 / 404 / 405 / 413
    {
        HttpRequest bad_json{"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, "{not_json"};
        EXPECT_EQ(server.handle_http_request(bad_json).status_code, 400);

        nlohmann::json bad_scen_j = make_sample_uaf_turn_req();
        bad_scen_j["scenario"] = "mant";
        HttpRequest bad_scen{"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, bad_scen_j.dump()};
        EXPECT_EQ(server.handle_http_request(bad_scen).status_code, 400);

        HttpRequest not_found{"GET", "/api/v1/unknown", "/api/v1/unknown", {}, ""};
        EXPECT_EQ(server.handle_http_request(not_found).status_code, 404);

        HttpRequest wrong_method{"GET", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, ""};
        EXPECT_EQ(server.handle_http_request(wrong_method).status_code, 405);

        HttpRequest too_large{"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, std::string(2 * 1024 * 1024 + 1, ' ')};
        EXPECT_EQ(server.handle_http_request(too_large).status_code, 413);
    }
}

// 23. LiveLoopbackHttpAndWebSocket
UMA_TEST(LiveLoopbackHttpAndWebSocket) {
    const auto& db = get_db();
    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg);

    HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;  // ephemeral port
    cfg.profile = "auto";

    HttpServer server(db, reg, cfg);
    std::string err;
    EXPECT_TRUE(server.start(&err));
    const uint16_t port = server.bound_port();
    EXPECT_GT(static_cast<int>(port), 0);

    // 1. Live HTTP GET /api/v1/health
    {
        TestSock s = connect_loopback(port);
        EXPECT_NE(s, kTestInvalidSock);
        if (s != kTestInvalidSock) {
            const std::string req =
                "GET /api/v1/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            EXPECT_TRUE(send_raw(s, req.data(), req.size()));
            const std::string raw = recv_until_eof(s);
            test_close_sock(s);
            const std::size_t sep = raw.find("\r\n\r\n");
            EXPECT_NE(sep, std::string::npos);
            EXPECT_TRUE(raw.rfind("HTTP/1.1 200", 0) == 0);
            if (sep != std::string::npos) {
                const auto j = nlohmann::json::parse(raw.substr(sep + 4));
                EXPECT_EQ(j.value("status", std::string{}), std::string("ok"));
                EXPECT_EQ(j["db"]["events"].get<std::size_t>(), static_cast<std::size_t>(6639));
            }
        }
    }

    // 2. Live HTTP POST /api/v1/infer/turn
    {
        TestSock s = connect_loopback(port);
        EXPECT_NE(s, kTestInvalidSock);
        if (s != kTestInvalidSock) {
            const std::string body = make_sample_uaf_turn_req().dump();
            const std::string req =
                "POST /api/v1/infer/turn HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            EXPECT_TRUE(send_raw(s, req.data(), req.size()));
            const std::string raw = recv_until_eof(s);
            test_close_sock(s);
            const std::size_t sep = raw.find("\r\n\r\n");
            EXPECT_NE(sep, std::string::npos);
            EXPECT_TRUE(raw.rfind("HTTP/1.1 200", 0) == 0);
            if (sep != std::string::npos) {
                const auto j = nlohmann::json::parse(raw.substr(sep + 4));
                EXPECT_TRUE(j.contains("best_action"));
                EXPECT_EQ(j.value("active_profile", std::string{}), std::string("balanced"));
            }
        }
    }

    // 3. Live WebSocket /ws handshake + Ping/Pong + health + infer_turn + infer_event (endpoint form) + Close
    {
        TestSock s = connect_loopback(port);
        EXPECT_NE(s, kTestInvalidSock);
        if (s != kTestInvalidSock) {
            const std::string hs_req =
                "GET /ws HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n";
            EXPECT_TRUE(send_raw(s, hs_req.data(), hs_req.size()));

            std::string rx_buf;
            while (rx_buf.find("\r\n\r\n") == std::string::npos) {
                char buf[2048];
                const int n = ::recv(s, buf, static_cast<int>(sizeof(buf)), 0);
                EXPECT_GT(n, 0);
                if (n <= 0) break;
                rx_buf.append(buf, static_cast<std::size_t>(n));
            }
            const std::size_t hdr_end = rx_buf.find("\r\n\r\n");
            EXPECT_NE(hdr_end, std::string::npos);
            if (hdr_end != std::string::npos) {
                const std::string hdrs = rx_buf.substr(0, hdr_end);
                rx_buf.erase(0, hdr_end + 4);
                EXPECT_TRUE(hdrs.rfind("HTTP/1.1 101", 0) == 0);
                EXPECT_NE(hdrs.find("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="), std::string::npos);

                // Ping -> Pong
                const auto ping_bytes = encode_websocket_frame(0x9u, "hi", true, 0xABCDEF01u);
                EXPECT_TRUE(send_raw(s, ping_bytes.data(), ping_bytes.size()));
                WsFrame f{};
                EXPECT_TRUE(recv_ws_next_frame(s, rx_buf, f));
                EXPECT_EQ(f.opcode, static_cast<uint8_t>(0xAu));
                EXPECT_EQ(f.payload, std::string("hi"));

                // health
                const auto h_bytes = encode_websocket_frame(0x1u, R"({"type":"health","request_id":"h1"})", true, 0x01020304u);
                EXPECT_TRUE(send_raw(s, h_bytes.data(), h_bytes.size()));
                EXPECT_TRUE(recv_ws_next_frame(s, rx_buf, f));
                EXPECT_EQ(f.opcode, static_cast<uint8_t>(0x1u));
                {
                    const auto hj = nlohmann::json::parse(f.payload);
                    EXPECT_EQ(hj.value("type", std::string{}), std::string("result"));
                    EXPECT_EQ(hj.value("request_id", std::string{}), std::string("h1"));
                    EXPECT_EQ(hj["data"].value("status", std::string{}), std::string("ok"));
                }

                // infer_turn -> progress + result
                const nlohmann::json ws_infer = {
                    {"type", "infer_turn"},
                    {"request_id", "t1"},
                    {"payload", make_sample_uaf_turn_req()}
                };
                const auto t_bytes = encode_websocket_frame(0x1u, ws_infer.dump(), true, 0x11223344u);
                EXPECT_TRUE(send_raw(s, t_bytes.data(), t_bytes.size()));
                EXPECT_TRUE(recv_ws_next_frame(s, rx_buf, f));
                {
                    const auto pj = nlohmann::json::parse(f.payload);
                    EXPECT_EQ(pj.value("type", std::string{}), std::string("progress"));
                    EXPECT_EQ(pj.value("request_id", std::string{}), std::string("t1"));
                }
                EXPECT_TRUE(recv_ws_next_frame(s, rx_buf, f));
                {
                    const auto rj = nlohmann::json::parse(f.payload);
                    EXPECT_EQ(rj.value("type", std::string{}), std::string("result"));
                    EXPECT_EQ(rj.value("request_id", std::string{}), std::string("t1"));
                    EXPECT_TRUE(rj["data"].contains("best_action"));
                }

                // raw payload with "endpoint": "/api/v1/infer/event" -> progress + result
                nlohmann::json ws_evt = make_sample_ura_turn_req();
                ws_evt["endpoint"] = "/api/v1/infer/event";
                ws_evt["request_id"] = "e1";
                ws_evt["event_context"] = {{"event_id", "evt_501037101"}};
                const auto e_bytes = encode_websocket_frame(0x1u, ws_evt.dump(), true, 0x22334455u);
                EXPECT_TRUE(send_raw(s, e_bytes.data(), e_bytes.size()));
                EXPECT_TRUE(recv_ws_next_frame(s, rx_buf, f));
                {
                    const auto pj = nlohmann::json::parse(f.payload);
                    EXPECT_EQ(pj.value("type", std::string{}), std::string("progress"));
                    EXPECT_EQ(pj.value("request_id", std::string{}), std::string("e1"));
                }
                EXPECT_TRUE(recv_ws_next_frame(s, rx_buf, f));
                {
                    const auto rj = nlohmann::json::parse(f.payload);
                    EXPECT_EQ(rj.value("type", std::string{}), std::string("result"));
                    EXPECT_EQ(rj.value("request_id", std::string{}), std::string("e1"));
                    EXPECT_GE(rj["data"].value("best_option_index", -1), 0);
                }

                // Close handshake
                const auto c_bytes = encode_websocket_frame(0x8u, std::string("\x03\xE8", 2), true, 0x55667788u);
                EXPECT_TRUE(send_raw(s, c_bytes.data(), c_bytes.size()));
                EXPECT_TRUE(recv_ws_next_frame(s, rx_buf, f));
                EXPECT_EQ(f.opcode, static_cast<uint8_t>(0x8u));
            }
            test_close_sock(s);
        }
    }

    server.stop();
    EXPECT_TRUE(!server.is_running());
}

// 24. CalibratorPassAndFailDetection
UMA_TEST(CalibratorPassAndFailDetection) {
    const auto& db = get_db();

    // Compute exact expected ground-truth values from URA and UAF rules (including 1200+ raw gain)
    BaseState s_uaf;
    UafExtraState e_uaf;
    Rng r1(12345);
    const std::array<int, 6> uaf_deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s_uaf, e_uaf, db, r1, 100101, 3, uaf_deck, lbs));
    s_uaf.turn = 45;
    s_uaf.stats = {
        static_cast<int16_t>(raw_to_internal_stat(1250)),
        800, 900, 700, 750
    };
    s_uaf.energy = 70;
    s_uaf.max_energy = 104;
    s_uaf.mood = 5;
    s_uaf.growth_rates = {20, 0, 10, 0, 0};
    for (int i = 0; i < 6; ++i) s_uaf.persons[i].bond = 85;
    for (auto& row : s_uaf.distribution) row.fill(-1);
    s_uaf.distribution[STAT_SPD][0] = 0;
    s_uaf.distribution[STAT_SPD][1] = 1;
    s_uaf.distribution[STAT_WIT][0] = 4;
    e_uaf.turn_colors = {UAF_BLUE, UAF_BLUE, UAF_RED, UAF_YELLOW, UAF_BLUE};
    e_uaf.sport_levels[UAF_BLUE] = {35, 30, 20, 20, 35};
    e_uaf.heat_buff_charges = {1, 1, 0};
    UafScenario::calculate_training(s_uaf, e_uaf, db);

    auto raw_delta = [](const BaseState& s, int t, int idx) {
        return internal_to_raw_stat(std::min<int>(s.stat_caps[idx], s.stats[idx] + s.train_value[t][idx])) -
               internal_to_raw_stat(std::min<int>(s.stat_caps[idx], s.stats[idx]));
    };

    const std::array<int, 5> uaf_spd_stats = {
        raw_delta(s_uaf, STAT_SPD, 0), raw_delta(s_uaf, STAT_SPD, 1),
        raw_delta(s_uaf, STAT_SPD, 2), raw_delta(s_uaf, STAT_SPD, 3),
        raw_delta(s_uaf, STAT_SPD, 4)
    };
    // Verify 1200+ raw delta is strictly less than doubled internal train_value[STAT_SPD][STAT_SPD]
    EXPECT_GT(static_cast<int>(s_uaf.train_value[STAT_SPD][STAT_SPD]), uaf_spd_stats[0]);

    BaseState s_ura;
    UraExtraState e_ura;
    Rng r2(12345);
    const std::array<int, 6> ura_deck = {30028, 30107, 30021, 30016, 30024, 30010};
    EXPECT_TRUE(init_ura_game(s_ura, e_ura, db, r2, 100101, 3, ura_deck, lbs));
    s_ura.turn = 37;  // summer camp (Lv5)
    s_ura.stats = {
        static_cast<int16_t>(raw_to_internal_stat(1250)),
        700, 800, 600, 700
    };
    s_ura.energy = 35;
    s_ura.max_energy = 104;
    s_ura.mood = 5;
    s_ura.growth_rates = {20, 0, 10, 0, 0};
    for (int i = 0; i < 6; ++i) s_ura.persons[i].bond = 85;
    for (auto& row : s_ura.distribution) row.fill(-1);
    s_ura.distribution[STAT_SPD][0] = 0;
    s_ura.distribution[STAT_SPD][1] = 1;
    s_ura.facility_levels = {2, 1, 2, 1, 2};
    UraScenario::calculate_training(s_ura, e_ura, db);

    const std::array<int, 5> ura_spd_stats = {
        raw_delta(s_ura, STAT_SPD, 0), raw_delta(s_ura, STAT_SPD, 1),
        raw_delta(s_ura, STAT_SPD, 2), raw_delta(s_ura, STAT_SPD, 3),
        raw_delta(s_ura, STAT_SPD, 4)
    };

    const nlohmann::json doc = {
        {"schema_version", "1.0"},
        {"tolerance_stat", 1},
        {"tolerance_pt", 1},
        {"tolerance_energy", 1},
        {"tolerance_fail_rate", 2},
        {"samples", {
            {
                {"sample_id", "uaf_smoke"},
                {"scenario", "uaf"},
                {"uma", {{"uma_id", 100101}, {"uma_stars", 3}, {"growth_rates", {20, 0, 10, 0, 0}}}},
                {"state", {
                    {"turn", 45},
                    {"stats", {1250, 800, 900, 700, 750}},
                    {"skill_pt", 1200},
                    {"energy", 70},
                    {"max_energy", 104},
                    {"mood", 5},
                    {"fans", 85000},
                    {"deck", {
                        {{"card_id", 30161}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30186}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30183}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30187}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30172}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30188}, {"lb", 4}, {"bond", 85}}
                    }},
                    {"training_distribution", {
                        {"speed",   {{"cards", {0, 1}}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                        {"stamina", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                        {"power",   {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                        {"guts",    {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                        {"wit",     {{"cards", {4}},    {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}}
                    }},
                    {"scenario_extra", {
                        {"turn_facility_colors", {"blue", "blue", "red", "yellow", "blue"}},
                        {"uaf_levels", {
                            {"blue",   {35, 30, 20, 20, 35}},
                            {"red",    {1, 1, 1, 1, 1}},
                            {"yellow", {1, 1, 1, 1, 1}}
                        }},
                        {"heat_counters", {{"blue", 1}, {"red", 1}, {"yellow", 0}}}
                    }}
                }},
                {"expected_trainings", nlohmann::json::array({
                    {
                        {"train", "speed"},
                        {"stats", uaf_spd_stats},
                        {"skill_pt", static_cast<int>(s_uaf.train_value[STAT_SPD][STAT_PT])},
                        {"energy", static_cast<int>(s_uaf.train_energy[STAT_SPD])},
                        {"fail_rate", static_cast<int>(s_uaf.train_fail_rate[STAT_SPD])}
                    }
                })}
            },
            {
                {"sample_id", "ura_smoke"},
                {"scenario", "ura"},
                {"uma", {{"uma_id", 100101}, {"uma_stars", 3}, {"growth_rates", {20, 0, 10, 0, 0}}}},
                {"state", {
                    {"turn", 37},
                    {"stats", {1250, 700, 800, 600, 700}},
                    {"skill_pt", 900},
                    {"energy", 35},
                    {"max_energy", 104},
                    {"mood", 5},
                    {"fans", 60000},
                    {"facility_levels", {3, 2, 3, 2, 3}},
                    {"deck", {
                        {{"card_id", 30028}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30107}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30021}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30016}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30024}, {"lb", 4}, {"bond", 85}},
                        {{"card_id", 30010}, {"lb", 4}, {"bond", 85}}
                    }},
                    {"training_distribution", {
                        {"speed",   {{"cards", {0, 1}}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                        {"stamina", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                        {"power",   {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                        {"guts",    {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                        {"wit",     {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}}
                    }}
                }},
                {"expected_trainings", nlohmann::json::array({
                    {
                        {"train", "speed"},
                        {"stats", ura_spd_stats},
                        {"skill_pt", static_cast<int>(s_ura.train_value[STAT_SPD][STAT_PT])},
                        {"energy", static_cast<int>(s_ura.train_energy[STAT_SPD])},
                        {"fail_rate", static_cast<int>(s_ura.train_fail_rate[STAT_SPD])}
                    }
                })}
            }
        }}
    };

    CalibrationReport rep_ok;
    std::string err;
    EXPECT_TRUE(Calibrator::run_from_json(doc, db, rep_ok, &err));
    EXPECT_TRUE(rep_ok.passed());
    EXPECT_EQ(rep_ok.total_samples, 2);
    EXPECT_EQ(rep_ok.total_trainings, 2);
    EXPECT_EQ(rep_ok.total_checks, 16);
    EXPECT_EQ(rep_ok.failed_checks, 0);
    EXPECT_EQ(rep_ok.max_abs_stat_err, 0);
    EXPECT_TRUE(!Calibrator::format_report_text(rep_ok).empty());
    EXPECT_TRUE(Calibrator::report_to_json(rep_ok).value("passed", false));

    // Inject +3 error on UAF speed stat -> must fail with exact mismatch
    nlohmann::json bad_doc = doc;
    bad_doc["samples"][0]["expected_trainings"][0]["stats"][0] = uaf_spd_stats[0] + 3;
    CalibrationReport rep_bad;
    EXPECT_TRUE(Calibrator::run_from_json(bad_doc, db, rep_bad, &err));
    EXPECT_TRUE(!rep_bad.passed());
    EXPECT_EQ(rep_bad.failed_checks, 1);
    EXPECT_EQ(rep_bad.max_abs_stat_err, 3);
    EXPECT_EQ(rep_bad.mismatches.size(), static_cast<std::size_t>(1));
    if (!rep_bad.mismatches.empty()) {
        EXPECT_EQ(rep_bad.mismatches[0].sample_id, std::string("uaf_smoke"));
        EXPECT_EQ(rep_bad.mismatches[0].field, std::string("stat_speed"));
        EXPECT_EQ(rep_bad.mismatches[0].abs_err, 3);
    }
}

// 25. UafFeatureEncoderAndPolicyMapping
UMA_TEST(UafFeatureEncoderAndPolicyMapping) {
    const auto& db = get_db();
    EXPECT_EQ(kUafV1NumTokens, 12);
    EXPECT_EQ(kUafTokenDim, 48);
    EXPECT_EQ(kUafV1InputFloats, 576);
    EXPECT_EQ(kUafNumTokens, 13);
    EXPECT_EQ(kUafInputFloats, 624);
    EXPECT_EQ(kUafPolicySize, 54);

    // Policy index mapping
    EXPECT_EQ(uaf_action_to_policy_index(Action{ACT_TRAIN_SPD, 0}), 0);
    EXPECT_EQ(uaf_action_to_policy_index(Action{ACT_TRAIN_WIT, 0}), 4);
    EXPECT_EQ(uaf_action_to_policy_index(Action{ACT_TRAIN_POW, UAF_XT_RB}), 3 * 5 + 2);
    EXPECT_EQ(uaf_action_to_policy_index(Action{ACT_TRAIN_WIT, UAF_XT_ALL_Y}), 9 * 5 + 4);
    EXPECT_EQ(uaf_action_to_policy_index(Action{ACT_REST, 0}), 50);
    EXPECT_EQ(uaf_action_to_policy_index(Action{ACT_OUTING, 0}), 51);
    EXPECT_EQ(uaf_action_to_policy_index(Action{ACT_INFIRMARY, 0}), 52);
    EXPECT_EQ(uaf_action_to_policy_index(Action{ACT_RACE, 10}), 53);

    Rng rng(123);
    BaseState s;
    UafExtraState extra;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));

    GoalConfig goal;
    goal.mode = GoalMode::CustomWeights;
    goal.stat_targets = {1650, 1100, 1250, 1150, 1200};
    goal.skill_pt_weight = 0.45;

    std::array<float, kUafInputFloats> tokens{};
    EXPECT_TRUE(uaf_encode_tokens(s, extra, goal, db, tokens));
    for (float v : tokens) {
        EXPECT_TRUE(std::isfinite(v));
    }
    EXPECT_NEAR(tokens[15], 1.0f, 1e-6);  // CustomWeights flag
    EXPECT_NEAR(tokens[16], 1650.0f / 2000.0f, 1e-5);
    EXPECT_NEAR(tokens[32], static_cast<float>(extra.consultations_left) / 3.0f, 1e-5);

    // Facility identity one-hots & raw/cap/growth/target-gap features (tok[28..31]) in tokens 7..11
    for (int t = 0; t < 5; ++t) {
        const std::size_t base = static_cast<std::size_t>(7 + t) * kUafTokenDim;
        EXPECT_NEAR(tokens[base + 19 + t], 1.0f, 1e-6);
        EXPECT_NEAR(tokens[base + 24], 1.0f, 1e-6);
        const int raw_st = internal_to_raw_stat(static_cast<int>(s.stats[t]));
        const int raw_cap = internal_to_raw_stat(static_cast<int>(s.stat_caps[t]));
        EXPECT_NEAR(tokens[base + 28], static_cast<float>(raw_st) / 2000.0f, 1e-5);
        EXPECT_NEAR(tokens[base + 29], static_cast<float>(raw_cap) / 2000.0f, 1e-5);
        EXPECT_NEAR(tokens[base + 30], static_cast<float>(s.growth_rates[t]) / 30.0f, 1e-5);
        const float expected_gap = std::clamp(static_cast<float>(goal.stat_targets[t] - raw_st) / 2000.0f, -1.0f, 1.0f);
        EXPECT_NEAR(tokens[base + 31], expected_gap, 1e-5);
    }

    // Legal mask matches legal_actions
    UafScenario::ActionList legal;
    UafScenario::legal_actions(s, extra, db, legal);
    std::array<uint8_t, kUafPolicySize> mask{};
    EXPECT_TRUE(uaf_encode_legal_mask(legal, mask));
    int count_ones = 0;
    for (uint8_t m : mask) count_ones += (m != 0 ? 1 : 0);
    EXPECT_EQ(count_ones, static_cast<int>(legal.size()));

    // Score normalization round-trip for Mode A & Mode B
    GoalConfig mode_a;
    mode_a.mode = GoalMode::Rating;
    const double n_a = uaf_normalize_score(28500.0, mode_a);
    EXPECT_GT(n_a, -2.0);
    EXPECT_LT(n_a, 2.0);
    EXPECT_NEAR(uaf_denormalize_score(n_a, mode_a), 28500.0, 1e-6);

    const double n_b = uaf_normalize_score(7200.0, goal);
    EXPECT_GT(n_b, -2.0);
    EXPECT_LT(n_b, 2.0);
    EXPECT_NEAR(uaf_denormalize_score(n_b, goal), 7200.0, 1e-6);

    // Enhanced UAF rhythm, heat countdown (mod 50), burst proximity & post-consult summary features
    s.turn = 35;  // 1 turn before Y2 Summer Camp (turn 36), Competition 1 check (req Lv20)
    s.mandatory_race_mask = {0, 0};
    extra.consultations_left = 2;
    extra.turn_colors = {UAF_YELLOW, UAF_RED, UAF_RED, UAF_RED, UAF_BLUE};
    // Blue total = 46 -> 4 levels left until Heat (4/50 = 0.08)
    extra.sport_levels[UAF_BLUE] = {20, 10, 5, 5, 6};
    // Red Speed = Lv50 (eff_lv=4 -> 1.0), Yellow Speed = Lv10 (eff_lv=0 -> 0.0)
    extra.sport_levels[UAF_RED] = {50, 25, 25, 25, 25};
    extra.sport_levels[UAF_YELLOW] = {10, 20, 20, 20, 20};
    UafScenario::calculate_training(s, extra, db);

    std::array<float, kUafInputFloats> enh_tokens{};
    EXPECT_TRUE(uaf_encode_tokens(s, extra, goal, db, enh_tokens));
    for (float v : enh_tokens) {
        EXPECT_TRUE(std::isfinite(v));
    }
    const std::size_t card0_base = static_cast<std::size_t>(1) * kUafTokenDim;
    EXPECT_NEAR(enh_tokens[card0_base + 38], 4.0f / 50.0f, 1e-5);   // Blue heat countdown: 50 - 46 = 4
    EXPECT_NEAR(enh_tokens[card0_base + 39], 50.0f / 50.0f, 1e-5);  // Red total 150 -> 50 left
    EXPECT_NEAR(enh_tokens[card0_base + 41], 1.0f / 12.0f, 1e-5);   // 1 turn until turn-35 consult reset
    EXPECT_NEAR(enh_tokens[card0_base + 44], 0.0f, 1e-6);           // Not yet in Summer Camp
    EXPECT_NEAR(enh_tokens[card0_base + 45], 1.0f, 1e-6);           // 1 turn before Summer Camp -> proximity 1.0

    const std::size_t spd_base = static_cast<std::size_t>(7 + STAT_SPD) * kUafTokenDim;
    EXPECT_NEAR(enh_tokens[spd_base + 35 + UAF_RED], 1.0f, 1e-6);     // Red Speed is Lv50 -> eff_lv 4/4
    EXPECT_NEAR(enh_tokens[spd_base + 35 + UAF_YELLOW], 0.0f, 1e-6);  // Yellow Speed is Lv10 -> eff_lv 0/4
    // Consulting to Red (Lv5 + 5-link) yields much higher Pt than Yellow (Lv1) and jumps linked level gain far above pre-consult 1-link Yellow
    EXPECT_GT(enh_tokens[spd_base + 41 + UAF_RED], enh_tokens[spd_base + 41 + UAF_YELLOW]);
    EXPECT_GT(enh_tokens[spd_base + 44 + UAF_RED], static_cast<float>(extra.train_level_gain[STAT_SPD]) / 40.0f + 0.1f);
    // Consulting to Blue adds >= 4 levels to Blue (46 -> 50+), triggering Heat!
    EXPECT_GE(enh_tokens[spd_base + 47], 0.5f);

    // With 0 consultations left, unreachable colors stay 0.0f in post-consult summary
    extra.consultations_left = 0;
    EXPECT_TRUE(uaf_encode_tokens(s, extra, goal, db, enh_tokens));
    EXPECT_NEAR(enh_tokens[spd_base + 38 + UAF_RED], 0.0f, 1e-6);
    EXPECT_GT(enh_tokens[spd_base + 38 + UAF_YELLOW], 0.0f);

    // Heuristic: early game (all unbonded) prefers triggering Yellow Heat over Red Heat on symmetric Lv1 board
    BaseState s_early;
    UafExtraState e_early;
    Rng rng_h(777);
    EXPECT_TRUE(init_uaf_game(s_early, e_early, db, rng_h, 100101, 3, deck, lbs));
    s_early.turn = 4;
    s_early.energy = 85;
    for (int i = 0; i < 6; ++i) s_early.persons[i].bond = 30;
    for (auto& row : s_early.distribution) row.fill(-1);
    s_early.distribution[STAT_SPD][0] = 0;
    s_early.distribution[STAT_STA][0] = 1;
    e_early.consultations_left = 0;
    e_early.heat_buff_charges = {0, 0, 0};
    e_early.heat_buff_activated = {0, 0, 0};
    e_early.turn_colors = {UAF_YELLOW, UAF_RED, UAF_BLUE, UAF_BLUE, UAF_BLUE};
    e_early.sport_levels[UAF_YELLOW] = {43, 1, 1, 1, 1};  // total 47 -> +4 triggers Yellow Heat
    e_early.sport_levels[UAF_RED] = {1, 43, 1, 1, 1};     // total 47 -> +4 triggers Red Heat
    UafScenario::calculate_training(s_early, e_early, db);
    const double sc_yellow_early = HeuristicPolicy<UafScenario>::score_action(
        s_early, e_early, Action{ACT_TRAIN_SPD, 0}, mode_a, db);
    const double sc_red_early = HeuristicPolicy<UafScenario>::score_action(
        s_early, e_early, Action{ACT_TRAIN_STA, 0}, mode_a, db);
    EXPECT_GT(sc_yellow_early, sc_red_early);

    // Heuristic: pre-Summer Camp (turn 35) protects Red+Blue double buff more strongly than normal midgame turn (turn 30)
    BaseState s_pre = s_early;
    UafExtraState e_pre = e_early;
    for (int i = 0; i < 6; ++i) s_pre.persons[i].bond = 90;
    for (int c = 0; c < 3; ++c) e_pre.sport_levels[c].fill(25);
    e_pre.heat_buff_charges = {2, 2, 0};
    e_pre.turn_colors = {UAF_BLUE, UAF_RED, UAF_YELLOW, UAF_RED, UAF_YELLOW};
    s_pre.energy = 60;
    s_pre.turn = 30;
    UafScenario::calculate_training(s_pre, e_pre, db);
    const double diff_turn30 =
        HeuristicPolicy<UafScenario>::score_action(s_pre, e_pre, Action{ACT_REST, 0}, mode_a, db) -
        HeuristicPolicy<UafScenario>::score_action(s_pre, e_pre, Action{ACT_TRAIN_SPD, 0}, mode_a, db);
    s_pre.turn = 35;
    UafScenario::calculate_training(s_pre, e_pre, db);
    const double diff_turn35 =
        HeuristicPolicy<UafScenario>::score_action(s_pre, e_pre, Action{ACT_REST, 0}, mode_a, db) -
        HeuristicPolicy<UafScenario>::score_action(s_pre, e_pre, Action{ACT_TRAIN_SPD, 0}, mode_a, db);
    EXPECT_GT(diff_turn35, diff_turn30 + 80.0);
}

namespace {

class MockUafEvaluator final : public IUafEvaluator {
public:
    mutable std::atomic<int> batch_calls{0};
    mutable std::atomic<int> total_items{0};
    int preferred_policy_idx = 50;  // ACT_REST

    bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const override {
        if (!tokens_batch || !out_batch || batch_size <= 0) return false;
        batch_calls.fetch_add(1, std::memory_order_relaxed);
        total_items.fetch_add(batch_size, std::memory_order_relaxed);

        for (int b = 0; b < batch_size; ++b) {
            const float* tok = tokens_batch + static_cast<std::size_t>(b) * kUafInputFloats;
            UafEvalOutput& out = out_batch[b];
            out.policy_logits.fill(0.0f);
            out.policy_logits[preferred_policy_idx] = 6.0f;
            // Value depends linearly on normalized speed stat + energy
            out.value_mu = 0.25f + 2.0f * tok[1] + 0.5f * tok[7];
            out.value_sigma = 0.12f;
            out.aux_final_stats = {1610.0f, 1080.0f, 1230.0f, 1110.0f, 1190.0f};
            out.aux_final_pt = 3450.0f;
        }
        return true;
    }

    std::string_view backend_name() const noexcept override { return "mock_nn"; }
    bool is_ready() const noexcept override { return true; }
};

}  // namespace

// 26. UafNnGuidedMctsAndEventEval
UMA_TEST(UafNnGuidedMctsAndEventEval) {
    const auto& db = get_db();
    Rng rng(555);
    BaseState s;
    UafExtraState extra;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));

    GoalConfig goal;
    goal.mode = GoalMode::Rating;

    // OnnxUafEvaluator stub when built without ORT
    OnnxUafEvaluator stub_eval("", OnnxBackendPref::Auto, 1);
#ifndef UMA_ENABLE_ONNXRUNTIME
    EXPECT_TRUE(!stub_eval.is_ready());
#endif

    // 1. Balanced 0-search direct mode
    MockUafEvaluator mock;
    mock.preferred_policy_idx = 50;  // ACT_REST
    SearchConfig direct_cfg;
    direct_cfg.max_simulations = 0;
    direct_cfg.time_budget_ms = 0;
    direct_cfg.risk_lambda = 0.2;

    const SearchResult direct_res = StochasticMcts<UafScenario>::search_with_nn(
        s, extra, goal, direct_cfg, db, &mock);
    EXPECT_EQ(direct_res.simulations_run, 0);
    EXPECT_EQ(direct_res.best_action, (Action{ACT_REST, 0}));
    EXPECT_EQ(mock.batch_calls.load(), 1);
    EXPECT_TRUE(!direct_res.candidates.empty());
    EXPECT_NEAR(direct_res.candidates.front().expected_final_stats[0], 1610.0, 1e-3);
    EXPECT_NEAR(direct_res.candidates.front().expected_final_pt, 3450.0, 1e-3);

    // 2. NN-guided shallow MCTS (multi-threaded)
    mock.batch_calls.store(0);
    mock.preferred_policy_idx = 4;  // ACT_TRAIN_WIT
    SearchConfig mcts_cfg;
    mcts_cfg.max_simulations = 48;
    mcts_cfg.num_threads = 2;
    mcts_cfg.max_depth = 3;
    mcts_cfg.time_budget_ms = 0;
    mcts_cfg.seed = 42;

    const SearchResult nn_res = StochasticMcts<UafScenario>::search_with_nn(
        s, extra, goal, mcts_cfg, db, &mock);
    EXPECT_EQ(nn_res.simulations_run, 48);
    EXPECT_GT(mock.batch_calls.load(), 1);
    EXPECT_TRUE(!nn_res.candidates.empty());
    EXPECT_TRUE(std::isfinite(nn_res.candidates.front().score_mean));

    // 2b. Verify Law of Total Variance preserves leaf residual_var in score_std (even with 1 simulation)
    SearchConfig one_sim = mcts_cfg;
    one_sim.max_simulations = 1;
    one_sim.num_threads = 1;
    const SearchResult single_res = StochasticMcts<UafScenario>::search_with_nn(
        s, extra, goal, one_sim, db, &mock);
    EXPECT_EQ(single_res.simulations_run, 1);
    EXPECT_NEAR(single_res.candidates.front().score_std, 0.12 * uaf_score_scale(goal), 1.0);

    // 3. NN-guided event evaluation (batched)
    mock.batch_calls.store(0);
    mock.total_items.store(0);
    EventContext ctx;
    ctx.event_id = "nn_evt";
    ctx.options.push_back(EventOption{
        0, "low_gain",
        {EventOutcome{1.0, {0, 0, 0, 0, 0}, -20, 0, 0, 0, 0, 0, 0, 0, false, false}}
    });
    ctx.options.push_back(EventOption{
        1, "high_gain",
        {EventOutcome{1.0, {80, 0, 0, 0, 0}, 30, 0, 0, 0, 0, 0, 0, 0, false, false}}
    });

    const EventEvalResult ev_res = StochasticMcts<UafScenario>::evaluate_event_with_nn(
        s, extra, ctx, goal, mcts_cfg, db, &mock);
    EXPECT_EQ(mock.batch_calls.load(), 1);
    EXPECT_EQ(mock.total_items.load(), 2);
    EXPECT_EQ(ev_res.best_option_index, 1);
    EXPECT_GT(ev_res.options[1].score_mean, ev_res.options[0].score_mean);
}

// 27. UafSelfplayShardExport
UMA_TEST(UafSelfplayShardExport) {
    const auto& db = get_db();
    const std::string out_dir = ".gemini/test_selfplay_unit";
    std::error_code ec;
    std::filesystem::remove_all(out_dir, ec);

    SelfplayConfig cfg;
    EXPECT_EQ(cfg.max_depth, 6);
    cfg.games = 2;
    cfg.sims_per_turn = 16;
    cfg.threads = 2;
    cfg.max_depth = 3;
    cfg.records_per_shard = 4096;
    cfg.seed = 98765ULL;
    cfg.out_dir = out_dir;

    const nlohmann::json empty_sc_req = {{"search_config", nlohmann::json::object()}};
    EXPECT_EQ(json_helpers::parse_search_config_from_json(empty_sc_req).max_depth, 6);

    SelfplayStats stats;
    std::string err;
    EXPECT_TRUE(generate_uaf_selfplay_shards(db, cfg, nullptr, &stats, &err));
    EXPECT_EQ(stats.games_completed, 2);
    EXPECT_GT(stats.total_records, static_cast<std::size_t>(50));
    EXPECT_EQ(stats.shards_written, 1);
    EXPECT_EQ(stats.shard_paths.size(), static_cast<std::size_t>(1));

    // Read binary shard back and verify exact v3 layout & contents
    std::ifstream ifs(stats.shard_paths[0], std::ios::binary);
    EXPECT_TRUE(ifs.is_open());
    SelfplayShardHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    EXPECT_TRUE(ifs.good());
    EXPECT_EQ(std::string(hdr.magic, 7), std::string("UAFSP01"));
    EXPECT_EQ(hdr.version, 3u);
    EXPECT_EQ(hdr.num_tokens, 13u);
    EXPECT_EQ(hdr.token_dim, 48u);
    EXPECT_EQ(hdr.policy_size, 54u);
    EXPECT_EQ(hdr.num_records, static_cast<uint32_t>(stats.total_records));
    EXPECT_EQ(hdr.record_bytes, static_cast<uint32_t>(sizeof(SelfplayRecord)));
    EXPECT_EQ(sizeof(SelfplayRecord), static_cast<std::size_t>(2804));
    EXPECT_EQ(stats.shard_sha256s.size(), static_cast<std::size_t>(1));
    EXPECT_EQ(stats.shard_sha256s[0].size(), static_cast<std::size_t>(64));

    std::vector<SelfplayRecord> recs(hdr.num_records);
    ifs.read(reinterpret_cast<char*>(recs.data()), static_cast<std::streamsize>(recs.size() * sizeof(SelfplayRecord)));
    EXPECT_TRUE(ifs.good());

    int root_q_count = 0;
    for (const auto& r : recs) {
        for (int f = 0; f < kUafInputFloats; ++f) {
            EXPECT_TRUE(std::isfinite(r.tokens[f]));
        }
        int legal_n = 0;
        float pol_sum = 0.0f;
        for (int k = 0; k < kUafPolicySize; ++k) {
            if (r.legal_mask[k] != 0) legal_n++;
            EXPECT_TRUE(std::isfinite(r.policy_target[k]));
            pol_sum += r.policy_target[k];
        }
        EXPECT_GT(legal_n, 0);
        EXPECT_NEAR(pol_sum, 1.0f, 1e-4);
        EXPECT_TRUE(std::isfinite(r.value_target));
        EXPECT_TRUE(std::isfinite(r.final_raw_score));
        EXPECT_TRUE(std::isfinite(r.final_pt));
        EXPECT_TRUE(std::isfinite(r.root_q_target));
        if ((r.flags & kSelfplayFlagHasRootQ) != 0) root_q_count++;
        EXPECT_GT(r.final_stats[0], 100.0f);
    }
    EXPECT_EQ(root_q_count, static_cast<int>(recs.size()));

    std::filesystem::remove_all(out_dir, ec);
}

// 28. EventSkillHintPreferenceScoring
UMA_TEST(EventSkillHintPreferenceScoring) {
    const auto& db = get_db();

    // 1. Verify db.events loaded skill_hints from data/events.json (e.g. evt_pd_DoUgxoFMaM)
    const EventContext* loaded = db.find_event("evt_pd_DoUgxoFMaM");
    EXPECT_TRUE(loaded != nullptr);
    if (loaded != nullptr) {
        EXPECT_GE(loaded->options.size(), static_cast<std::size_t>(2));
        EXPECT_TRUE(!loaded->options[0].outcomes.empty() && !loaded->options[0].outcomes[0].skill_hints.empty());
        EXPECT_EQ(loaded->options[0].outcomes[0].skill_hints[0].skill_id, 200361);
        EXPECT_EQ(loaded->options[1].outcomes[0].skill_hints[0].skill_id, 200381);
    }

    // 2. Direct evaluate_event & evaluate_event_with_nn: skill_values flips winner from option 0 to option 1
    Rng rng(1010);
    BaseState s;
    UafExtraState extra;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));

    GoalConfig goal;
    goal.mode = GoalMode::Rating;
    SearchConfig cfg;
    cfg.max_simulations = 64;
    cfg.time_budget_ms = 0;

    EventContext ctx;
    ctx.event_id = "skill_pref_test";
    EventOutcome out0{};
    out0.prob = 1.0;
    out0.stats = {40, 20, 40, 20, 20};
    out0.energy = 25;
    out0.mood = 1;
    out0.skill_pt = 60;
    out0.skill_hints.push_back(EventSkillHint{200361, "迅疾如风", 1});
    ctx.options.push_back(EventOption{0, "opt0", {out0}});

    EventOutcome out1{};
    out1.prob = 1.0;
    out1.stats = {0, 0, 0, 0, 0};
    out1.energy = -20;
    out1.mood = -1;
    out1.skill_hints.push_back(EventSkillHint{200381, "喘口气", 1});
    ctx.options.push_back(EventOption{1, "opt1", {out1}});

    // Without skill_values -> option 0 wins
    const EventEvalResult base_ev = StochasticMcts<UafScenario>::evaluate_event(s, extra, ctx, goal, cfg, db);
    EXPECT_EQ(base_ev.best_option_index, 0);
    EXPECT_NEAR(base_ev.options[1].skill_bonus, 0.0, 1e-6);

    // With skill_values favoring option 1 by ID and by name -> option 1 wins
    ctx.skill_values_by_id[200381] = 5000.0;
    const EventEvalResult id_ev = StochasticMcts<UafScenario>::evaluate_event(s, extra, ctx, goal, cfg, db);
    EXPECT_EQ(id_ev.best_option_index, 1);
    EXPECT_NEAR(id_ev.options[1].skill_bonus, 5000.0, 1e-6);

    MockUafEvaluator mock;
    ctx.skill_values_by_id.clear();
    ctx.skill_values_by_name["喘口气"] = 5000.0;
    const EventEvalResult nn_ev = StochasticMcts<UafScenario>::evaluate_event_with_nn(s, extra, ctx, goal, cfg, db, &mock);
    EXPECT_EQ(nn_ev.best_option_index, 1);
    EXPECT_NEAR(nn_ev.options[1].skill_bonus, 5000.0, 1e-6);

    // 3. HTTP POST /api/v1/infer/event with DB event_id + goal.skill_values (by ID & name)
    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg);
    HttpServer server(db, reg, {"127.0.0.1", 0, "balanced"});

    nlohmann::json req_j = make_sample_uaf_turn_req();
    req_j["goal"]["skill_values"] = {{"200381", 5000.0}};
    req_j["event_context"] = {{"event_id", "evt_pd_DoUgxoFMaM"}};
    const HttpResponse resp_uaf = server.handle_http_request(
        HttpRequest{"POST", "/api/v1/infer/event", "/api/v1/infer/event", {}, req_j.dump()});
    EXPECT_EQ(resp_uaf.status_code, 200);
    const auto ru = nlohmann::json::parse(resp_uaf.body);
    EXPECT_EQ(ru.value("best_option_index", -1), 1);
    EXPECT_NEAR(ru["options"][1].value("skill_bonus", 0.0), 5000.0, 1e-3);

    nlohmann::json req_ura = make_sample_ura_turn_req();
    req_ura["event_context"] = {
        {"event_id", "evt_pd_DoUgxoFMaM"},
        {"skill_values", {{"喘口气", 5000.0}}}
    };
    const HttpResponse resp_ura = server.handle_http_request(
        HttpRequest{"POST", "/api/v1/infer/event", "/api/v1/infer/event", {}, req_ura.dump()});
    EXPECT_EQ(resp_ura.status_code, 200);
    const auto rura = nlohmann::json::parse(resp_ura.body);
    EXPECT_EQ(rura.value("best_option_index", -1), 1);
    EXPECT_NEAR(rura["options"][1].value("skill_bonus", 0.0), 5000.0, 1e-3);
}

// 29. AsyncBatchedEvaluatorAndBatchedMcts
UMA_TEST(AsyncBatchedEvaluatorAndBatchedMcts) {
    const auto& db = get_db();
    auto raw_mock = std::make_shared<MockUafEvaluator>();
    raw_mock->preferred_policy_idx = 4;
    AsyncBatchedUafEvaluator batched(raw_mock, BatchedEvalConfig{16, 2000});
    EXPECT_TRUE(batched.is_ready());
    EXPECT_EQ(std::string(batched.backend_name()), std::string("mock_nn [batched]"));

    // 1. Concurrent micro-batching across 8 threads
    constexpr int kThreads = 8;
    std::vector<std::thread> ths;
    std::vector<bool> oks(kThreads, false);
    std::vector<float> mus(kThreads, 0.0f);
    for (int t = 0; t < kThreads; ++t) {
        ths.emplace_back([&, t]() {
            std::array<float, kUafInputFloats> tok{};
            tok[1] = 0.4f + 0.02f * static_cast<float>(t);
            tok[7] = 0.5f;
            UafEvalOutput out{};
            oks[t] = batched.evaluate_batch(tok.data(), 1, &out);
            mus[t] = out.value_mu;
        });
    }
    for (auto& th : ths) th.join();
    for (int t = 0; t < kThreads; ++t) {
        EXPECT_TRUE(oks[t]);
        const float expected_mu = 0.25f + 2.0f * (0.4f + 0.02f * static_cast<float>(t)) + 0.5f * 0.5f;
        EXPECT_NEAR(mus[t], expected_mu, 1e-5);
    }
    const BatchedEvalStats st = batched.stats();
    EXPECT_EQ(st.total_items, static_cast<uint64_t>(kThreads));
    EXPECT_GT(st.avg_batch_size, 1.0);

    // 2. Virtual-loss multi-leaf batched NN MCTS preserves exact simulation count & values
    Rng rng(777);
    BaseState s;
    UafExtraState extra;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));

    GoalConfig goal;
    goal.mode = GoalMode::Rating;
    SearchConfig cfg;
    cfg.max_simulations = 64;
    cfg.num_threads = 2;
    cfg.max_depth = 3;
    cfg.nn_leaf_batch_size = 8;
    cfg.time_budget_ms = 0;
    cfg.seed = 99;

    const int calls_before = raw_mock->batch_calls.load();
    const SearchResult res = StochasticMcts<UafScenario>::search_with_nn(s, extra, goal, cfg, db, &batched);
    EXPECT_EQ(res.simulations_run, 64);
    int sum_visits = 0;
    for (const auto& c : res.candidates) sum_visits += c.visits;
    EXPECT_EQ(sum_visits, 64);
    EXPECT_GT(raw_mock->batch_calls.load(), calls_before);
    EXPECT_TRUE(std::isfinite(res.candidates.front().score_mean));
}

// 30. TwoTierProfileHardwareProbeAndHttpNnWiring
UMA_TEST(TwoTierProfileHardwareProbeAndHttpNnWiring) {
    const auto& db = get_db();

    // 1. Two-tier profile parsing & resolution ("lite" rejected)
    PerformanceProfile parsed = PerformanceProfile::Auto;
    EXPECT_TRUE(parse_performance_profile("auto", parsed));
    EXPECT_TRUE(parse_performance_profile("high", parsed));
    EXPECT_TRUE(parse_performance_profile("balanced", parsed));
    EXPECT_TRUE(!parse_performance_profile("lite", parsed));
    EXPECT_EQ(resolve_performance_profile(PerformanceProfile::Auto, 16, true), PerformanceProfile::High);
    EXPECT_EQ(resolve_performance_profile(PerformanceProfile::Auto, 16, false), PerformanceProfile::Balanced);
    EXPECT_EQ(resolve_performance_profile(PerformanceProfile::Auto, 4, true), PerformanceProfile::High);
    EXPECT_EQ(compute_worker_threads(PerformanceProfile::High, 16), 14);
    EXPECT_EQ(compute_worker_threads(PerformanceProfile::Balanced, 4), 2);

    const HardwareProbeInfo hw = probe_hardware_info();
    EXPECT_GT(hw.logical_cores, 0u);

    // 2. Dual-evaluator HTTP routing (High vs Balanced + 0-search direct + "lite" 400 error)
    class NamedMockEval final : public IUafEvaluator {
    public:
        explicit NamedMockEval(std::string name, int pref) : name_(std::move(name)), pref_(pref) {}
        bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const override {
            if (!tokens_batch || !out_batch || batch_size <= 0) return false;
            for (int b = 0; b < batch_size; ++b) {
                out_batch[b].policy_logits.fill(0.0f);
                out_batch[b].policy_logits[pref_] = 7.0f;
                out_batch[b].value_mu = 0.5f;
                out_batch[b].value_sigma = 0.1f;
                out_batch[b].aux_final_stats = {1620.0f, 1100.0f, 1240.0f, 1120.0f, 1200.0f};
                out_batch[b].aux_final_pt = 3500.0f;
            }
            return true;
        }
        std::string_view backend_name() const noexcept override { return name_; }
        bool is_ready() const noexcept override { return true; }
    private:
        std::string name_;
        int pref_;
    };

    auto high_eval = std::make_shared<NamedMockEval>("mock_high_fp16", 0);      // ACT_TRAIN_SPD
    auto bal_eval = std::make_shared<NamedMockEval>("mock_balanced_int8", 50); // ACT_REST

    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg, high_eval, bal_eval);

    HttpServerConfig cfg;
    cfg.port = 0;
    cfg.profile = "high";
    cfg.uaf_high_eval = high_eval;
    cfg.uaf_balanced_eval = bal_eval;
    HttpServer server(db, reg, cfg);

    // /api/v1/health exposes hardware & models status
    {
        const HttpResponse r = server.handle_http_request({"GET", "/api/v1/health", "/api/v1/health", {}, ""});
        EXPECT_EQ(r.status_code, 200);
        const auto j = nlohmann::json::parse(r.body);
        EXPECT_EQ(j.value("active_profile", std::string{}), std::string("high"));
        EXPECT_EQ(j.value("onnx_backend", std::string{}), std::string("mock_high_fp16"));
        EXPECT_TRUE(j.contains("hardware") && j["hardware"]["logical_cores"].get<unsigned int>() >= 1u);
        EXPECT_TRUE(j["models"].value("high_ready", false));
        EXPECT_TRUE(j["models"].value("balanced_ready", false));
    }

    // Reject "lite" with 400
    {
        nlohmann::json bad = make_sample_uaf_turn_req();
        bad["search_config"]["performance_profile"] = "lite";
        const HttpResponse r = server.handle_http_request(
            {"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, bad.dump()});
        EXPECT_EQ(r.status_code, 400);
    }

    // High profile turn routes to high_eval
    {
        nlohmann::json req = make_sample_uaf_turn_req();
        req["search_config"]["performance_profile"] = "high";
        req["search_config"]["max_simulations"] = 32;
        const HttpResponse r = server.handle_http_request(
            {"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, req.dump()});
        EXPECT_EQ(r.status_code, 200);
        const auto j = nlohmann::json::parse(r.body);
        EXPECT_EQ(j.value("active_profile", std::string{}), std::string("high"));
        EXPECT_EQ(j.value("onnx_backend", std::string{}), std::string("mock_high_fp16"));
    }

    // Balanced 0-search direct routes to bal_eval and chooses ACT_REST
    {
        nlohmann::json req = make_sample_uaf_turn_req();
        req["search_config"]["performance_profile"] = "balanced";
        req["search_config"]["max_simulations"] = 0;
        const HttpResponse r = server.handle_http_request(
            {"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, req.dump()});
        EXPECT_EQ(r.status_code, 200);
        const auto j = nlohmann::json::parse(r.body);
        EXPECT_EQ(j.value("active_profile", std::string{}), std::string("balanced"));
        EXPECT_EQ(j.value("onnx_backend", std::string{}), std::string("mock_balanced_int8"));
        EXPECT_EQ(j.value("simulations_run", -1), 0);
        EXPECT_EQ(j.value("best_action", std::string{}), std::string("rest"));
    }

    // Event inference uses NN backend
    {
        nlohmann::json req = make_sample_uaf_turn_req();
        req["search_config"]["performance_profile"] = "balanced";
        req["event_context"] = {
            {"event_id", "evt_pd_DoUgxoFMaM"},
            {"skill_values", {{"喘口气", 5000.0}}}
        };
        const HttpResponse r = server.handle_http_request(
            {"POST", "/api/v1/infer/event", "/api/v1/infer/event", {}, req.dump()});
        EXPECT_EQ(r.status_code, 200);
        const auto j = nlohmann::json::parse(r.body);
        EXPECT_EQ(j.value("onnx_backend", std::string{}), std::string("mock_balanced_int8"));
        EXPECT_EQ(j.value("best_option_index", -1), 1);
    }

    // "auto" profile with only balanced model mounted must resolve to balanced (not high)
    {
        EngineRegistry reg_bal_only;
        register_ura_engine(reg_bal_only);
        register_uaf_engine(reg_bal_only, nullptr, bal_eval);

        HttpServerConfig cfg_bal;
        cfg_bal.port = 0;
        cfg_bal.profile = "auto";
        cfg_bal.uaf_balanced_eval = bal_eval;
        HttpServer srv_bal(db, reg_bal_only, cfg_bal);
        EXPECT_EQ(srv_bal.active_profile_name(), std::string("balanced"));

        nlohmann::json req = make_sample_uaf_turn_req();
        req["search_config"]["performance_profile"] = "auto";
        req["search_config"]["max_simulations"] = 0;
        const HttpResponse r = srv_bal.handle_http_request(
            {"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, req.dump()});
        EXPECT_EQ(r.status_code, 200);
        const auto j = nlohmann::json::parse(r.body);
        EXPECT_EQ(j.value("active_profile", std::string{}), std::string("balanced"));
        EXPECT_EQ(j.value("onnx_backend", std::string{}), std::string("mock_balanced_int8"));
    }
}

// 31. UraJsonTrainingDistributionAndStatCaps
UMA_TEST(UraJsonTrainingDistributionAndStatCaps) {
    const auto& db = get_db();

    auto make_ura_req = [](bool double_rainbow_speed) -> nlohmann::json {
        nlohmann::json td = {
            {"speed", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
            {"stamina", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
            {"power", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
            {"guts", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
            {"wit", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}}
        };
        if (double_rainbow_speed) {
            td["speed"] = {
                {"cards", {0, 1}},
                {"npcs", {"director"}},
                {"hint_cards", {0}}
            };
        }
        return {
            {"protocol_version", "2.1"},
            {"scenario", "ura"},
            {"search_config", {
                {"time_budget_ms", 0},
                {"max_simulations", 256},
                {"num_threads", 2},
                {"max_depth", 4},
                {"seed", 42}
            }},
            {"goal", {
                {"mode", "rating"},
                {"stat_targets", {1600, 1400, 1400, 1300, 1300}},
                {"weights_below_target", {1.0, 1.0, 1.0, 1.0, 1.0}},
                {"weights_above_target", {0.5, 0.5, 0.5, 0.5, 0.5}},
                {"skill_pt_weight", 0.5}
            }},
            {"uma", {
                {"uma_id", 100601},
                {"uma_stars", 3},
                {"growth_rates", {20, 0, 10, 0, 0}}
            }},
            {"state", {
                {"turn", 25},
                {"stats", {320, 220, 310, 200, 210}},
                {"stat_caps", {1432, 1409, 1425, 1400, 1409}},
                {"skill_pt", 260},
                {"energy", 85},
                {"max_energy", 100},
                {"mood", 5},
                {"fans", 15000},
                {"facility_levels", {1, 1, 1, 1, 1}},
                {"deck", {
                    {{"card_id", 30028}, {"lb", 4}, {"bond", 100}, {"chain_step", 0}},
                    {{"card_id", 30107}, {"lb", 4}, {"bond", 100}, {"chain_step", 0}},
                    {{"card_id", 30021}, {"lb", 4}, {"bond", 60}, {"chain_step", 0}},
                    {{"card_id", 30016}, {"lb", 4}, {"bond", 40}, {"chain_step", 0}},
                    {{"card_id", 30024}, {"lb", 4}, {"bond", 40}, {"chain_step", 0}},
                    {{"card_id", 30010}, {"lb", 4}, {"bond", 40}, {"chain_step", 0}}
                }},
                {"training_distribution", td}
            }}
        };
    };

    BaseState s_rb;
    UraExtraState extra_rb;
    const nlohmann::json req_rb = make_ura_req(true);
    EXPECT_TRUE(build_ura_state_from_json(req_rb, db, s_rb, extra_rb));

    // Verify per-Uma raw stat_caps parsed to internal doubled representation
    EXPECT_EQ(s_rb.stat_caps[STAT_SPD], raw_to_internal_stat(1432));
    EXPECT_EQ(s_rb.stat_caps[STAT_STA], raw_to_internal_stat(1409));
    EXPECT_EQ(s_rb.stat_caps[STAT_POW], raw_to_internal_stat(1425));
    EXPECT_EQ(s_rb.stat_caps[STAT_GUT], raw_to_internal_stat(1400));
    EXPECT_EQ(s_rb.stat_caps[STAT_WIT], raw_to_internal_stat(1409));

    // Verify training_distribution parsed exact NPC + cards + hints (not dummy Rng(12345))
    EXPECT_EQ(s_rb.distribution[STAT_SPD][0], 6);   // director
    EXPECT_EQ(s_rb.distribution[STAT_SPD][1], 0);   // 30028
    EXPECT_EQ(s_rb.distribution[STAT_SPD][2], 1);   // 30107
    EXPECT_EQ(s_rb.distribution[STAT_SPD][3], -1);
    EXPECT_EQ(s_rb.distribution[STAT_POW][0], -1);  // empty power
    EXPECT_TRUE(s_rb.persons[0].is_hint);
    EXPECT_TRUE(!s_rb.persons[1].is_hint);
    EXPECT_EQ(s_rb.train_shining_num[STAT_SPD], 2);

    // Compare against empty distribution: double rainbow must give drastically higher speed delta
    BaseState s_empty;
    UraExtraState extra_empty;
    EXPECT_TRUE(build_ura_state_from_json(make_ura_req(false), db, s_empty, extra_empty));
    EXPECT_EQ(s_empty.distribution[STAT_SPD][0], -1);
    EXPECT_EQ(s_empty.train_shining_num[STAT_SPD], 0);
    EXPECT_GT(s_rb.train_value[STAT_SPD][STAT_SPD], s_empty.train_value[STAT_SPD][STAT_SPD] * 2);

    // Infer turn for URA with double-rainbow speed -> must prefer train_speed
    auto ura_engine = make_ura_engine();
    const nlohmann::json resp = ura_engine->infer_turn(req_rb, db);
    EXPECT_EQ(resp.value("scenario", std::string{}), std::string("ura"));
    EXPECT_EQ(resp.value("best_action", std::string{}), std::string("train_speed"));

    // Verify HttpServer /api/v1/infer/turn also honors URA training_distribution and UAF stat_caps
    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg);
    HttpServer server(db, reg, HttpServerConfig{});
    const HttpResponse r_ura = server.handle_http_request(
        {"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, req_rb.dump()});
    EXPECT_EQ(r_ura.status_code, 200);
    const auto j_ura = nlohmann::json::parse(r_ura.body);
    EXPECT_EQ(j_ura.value("best_action", std::string{}), std::string("train_speed"));

    nlohmann::json req_uaf = make_sample_uaf_turn_req();
    req_uaf["state"]["stat_caps"] = {1432, 1409, 1425, 1400, 1409};
    const HttpResponse r_uaf = server.handle_http_request(
        {"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, req_uaf.dump()});
    EXPECT_EQ(r_uaf.status_code, 200);
}

// 32. UafOptionalRaceFilterEventEnergyAndLarcRemoved
UMA_TEST(UafOptionalRaceFilterEventEnergyAndLarcRemoved) {
    const auto& db = get_db();
    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg);
    HttpServer server(db, reg, {"127.0.0.1", 0, "high"});

    // 1) Health endpoint exposes UAF/URA only and no L'Arc keys
    const HttpResponse hresp = server.handle_http_request({"GET", "/api/v1/health", "/api/v1/health", {}, ""});
    EXPECT_EQ(hresp.status_code, 200);
    const auto hj = nlohmann::json::parse(hresp.body);
    for (const auto& sc : hj["scenarios"]) {
        EXPECT_TRUE(sc.get<std::string>() != "larc");
    }
    EXPECT_TRUE(!hj["models"].contains("larc_high_ready"));
    EXPECT_TRUE(!hj["models"].contains("larc_balanced_ready"));

    // 2) Legacy "larc" infer request returns HTTP 400 cleanly
    nlohmann::json larc_req = {{"protocol_version", "2.1"}, {"scenario", "larc"}};
    const HttpResponse lresp = server.handle_http_request(
        {"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, larc_req.dump()});
    EXPECT_EQ(lresp.status_code, 400);

    // 3) Turn 20 with allow_optional_race=false must exclude "race" from candidates
    nlohmann::json t20_req = {
        {"protocol_version", "2.1"},
        {"scenario", "uaf"},
        {"search_config", {{"time_budget_ms", 0}, {"max_simulations", 64}, {"num_threads", 2}}},
        {"goal", {
            {"mode", "custom_weights"},
            {"stat_targets", {1650, 750, 1300, 1200, 1200}},
            {"weights_below_target", {1.15, 0.85, 1.05, 0.85, 0.90}},
            {"weights_above_target", {0.25, 0.10, 0.22, 0.15, 0.15}},
            {"skill_pt_weight", 0.45},
            {"allow_optional_race", false}
        }},
        {"uma", {{"uma_id", 100601}, {"uma_stars", 3}}},
        {"state", {
            {"turn", 20},
            {"stats", {480, 320, 410, 290, 360}},
            {"skill_pt", 420},
            {"energy", 86},
            {"max_energy", 100},
            {"mood", 3},
            {"deck", {
                {{"card_id", 30161}, {"lb", 4}, {"bond", 60}},
                {{"card_id", 30186}, {"lb", 4}, {"bond", 60}},
                {{"card_id", 30183}, {"lb", 4}, {"bond", 60}},
                {{"card_id", 30187}, {"lb", 4}, {"bond", 60}},
                {{"card_id", 30172}, {"lb", 4}, {"bond", 60}},
                {{"card_id", 30188}, {"lb", 4}, {"bond", 60}}
            }}
        }}
    };
    const HttpResponse t20_resp = server.handle_http_request(
        {"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, t20_req.dump()});
    EXPECT_EQ(t20_resp.status_code, 200);
    const auto t20_j = nlohmann::json::parse(t20_resp.body);
    for (const auto& c : t20_j["candidates"]) {
        EXPECT_TRUE(c["action"].get<std::string>() != "race");
    }

    // 4) CRN event evaluation at low energy (35/100) must value +25 energy positively over neutral/no-op
    nlohmann::json ev_req = t20_req;
    ev_req["state"]["energy"] = 35;
    ev_req["state"]["mood"] = 5;
    ev_req["search_config"] = {{"time_budget_ms", 0}, {"max_simulations", 128}, {"num_threads", 2}};
    ev_req["event_context"] = {
        {"event_id", "evt_energy_test"},
        {"owner_id", 30161},
        {"options", {
            {{"index", 0}, {"label", "no_energy"}, {"outcomes", {{{"prob", 1.0}, {"stats", {5, 0, 0, 0, 0}}, {"energy", 0}, {"skill_pt", 0}, {"bond", 0}}}}},
            {{"index", 1}, {"label", "recover_energy"}, {"outcomes", {{{"prob", 1.0}, {"stats", {0, 0, 0, 0, 0}}, {"energy", 25}, {"skill_pt", 10}, {"bond", 5}}}}}
        }}
    };
    const HttpResponse ev_resp = server.handle_http_request(
        {"POST", "/api/v1/infer/event", "/api/v1/infer/event", {}, ev_req.dump()});
    EXPECT_EQ(ev_resp.status_code, 200);
    const auto ev_j = nlohmann::json::parse(ev_resp.body);
    EXPECT_EQ(ev_j.value("best_option_index", -1), 1);
    EXPECT_GT(ev_j["options"][1]["score_mean"].get<double>(), ev_j["options"][0]["score_mean"].get<double>());
}

// 35. UafPreflightRaceGuardLiveSyncAndCausalSelfplay
UMA_TEST(UafPreflightRaceGuardLiveSyncAndCausalSelfplay) {
    static_assert(std::is_trivially_copyable_v<UafExtraState>);
    const auto& db = get_db();

    // 1) High-energy rest (regular + summer) and non-Ryoka outing guards
    BaseState s;
    UafExtraState extra;
    Rng rng(3501ULL);
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    EXPECT_TRUE(init_uaf_game(s, extra, db, rng, 100101, 3, deck, lbs));

    const GoalConfig goal;
    s.turn = 20;
    s.max_energy = 100;
    s.energy = 92;  // space = 8 <= 12
    s.mood = 5;
    EXPECT_NEAR(HeuristicPolicy<UafScenario>::score_action(s, extra, Action{ACT_REST, 0}, goal, db), -150.0, 1e-6);

    // Non-Ryoka outing at full energy + max mood must also be guarded
    const int8_t saved_ryoka = extra.ryoka_card_idx;
    extra.ryoka_card_idx = -1;
    EXPECT_NEAR(HeuristicPolicy<UafScenario>::score_action(s, extra, Action{ACT_OUTING, 0}, goal, db), -150.0, 1e-6);
    extra.ryoka_card_idx = saved_ryoka;

    // Summer camp rest at full energy + max mood must be guarded
    s.turn = 37;
    EXPECT_TRUE(is_summer_camp(s.turn, db.constants));
    EXPECT_NEAR(HeuristicPolicy<UafScenario>::score_action(s, extra, Action{ACT_REST, 0}, goal, db), -150.0, 1e-6);

    // 2) Optional-race consecutive-race penalty in heuristic & step simulation
    s.turn = 20;
    s.energy = 70;
    s.mood = 4;
    s.fans = 50000;
    const int ridx = db.best_race_index_at_turn(s.turn, s.fans, s.is_dirt_uma);
    EXPECT_GE(ridx, 0);
    // Optional race selection must not be blocked when client fan count defaults to 1
    EXPECT_GE(db.best_race_index_at_turn(22, 1, false), 0);
    const Action race_act{ACT_RACE, static_cast<int16_t>(ridx)};
    s.consecutive_races = 0;
    const double r_score_0 = HeuristicPolicy<UafScenario>::score_action(s, extra, race_act, goal, db);
    s.consecutive_races = 1;
    const double r_score_1 = HeuristicPolicy<UafScenario>::score_action(s, extra, race_act, goal, db);
    s.consecutive_races = 2;
    const double r_score_2 = HeuristicPolicy<UafScenario>::score_action(s, extra, race_act, goal, db);
    EXPECT_NEAR(r_score_0 - r_score_1, 35.0, 1e-6);
    EXPECT_NEAR(r_score_0 - r_score_2, 200.0, 1e-6);

    // Mandatory race increments consecutive_races
    {
        BaseState sm = s;
        UafExtraState em = extra;
        sm.turn = 11;
        sm.is_mandatory_race_turn = true;
        sm.consecutive_races = 0;
        Rng rm(3502ULL);
        UafScenario::step(sm, em, Action{ACT_REST, 0}, db, rm);
        EXPECT_GE(sm.consecutive_races, 1);
    }

    // 3rd consecutive optional race induces mood drop penalty & skin-outbreak risk
    {
        int mood_sum_0 = 0;
        int mood_sum_2 = 0;
        int outbreak_2 = 0;
        for (int k = 0; k < 40; ++k) {
            BaseState s0 = s;
            UafExtraState e0 = extra;
            s0.consecutive_races = 0;
            s0.mood = 4;
            s0.statuses = STATUS_NONE;
            Rng rk0(3600ULL + static_cast<uint64_t>(k));
            UafScenario::step(s0, e0, race_act, db, rk0);
            mood_sum_0 += s0.mood;

            BaseState s2 = s;
            UafExtraState e2 = extra;
            s2.consecutive_races = 2;
            s2.mood = 4;
            s2.statuses = STATUS_NONE;
            Rng rk2(3600ULL + static_cast<uint64_t>(k));
            UafScenario::step(s2, e2, race_act, db, rk2);
            mood_sum_2 += s2.mood;
            if ((s2.statuses & STATUS_SKIN_OUTBREAK) != 0) outbreak_2++;
            EXPECT_EQ(e2.optional_races_won, 1);
            EXPECT_EQ(s2.consecutive_races, 3);
        }
        EXPECT_LT(mood_sum_2, mood_sum_0 - 20);
        EXPECT_GT(outbreak_2, 0);
    }

    // 3) HttpServer: UAF allow_optional_race=false & observed_train_deltas/rainbows live sync
    EngineRegistry reg;
    register_uaf_engine(reg);
    HttpServer server(db, reg, {"127.0.0.1", 0, "balanced"});

    nlohmann::json uaf_req = make_sample_uaf_turn_req();
    uaf_req["search_config"] = {{"time_budget_ms", 0}, {"max_simulations", 128}, {"num_threads", 2}};
    uaf_req["goal"]["allow_optional_race"] = false;
    uaf_req["state"]["turn"] = 20;
    uaf_req["state"]["energy"] = 90;
    uaf_req["state"]["mood"] = 5;
    uaf_req["state"]["training_distribution"] = {
        {"speed", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
        {"stamina", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
        {"power", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
        {"guts", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
        {"wit", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}}
    };
    uaf_req["state"]["observed_train_deltas"] = {
        {"guts", {0, 0, 0, 140, 0, 60}}
    };
    uaf_req["state"]["observed_train_rainbows"] = {
        {"guts", 3}
    };
    const HttpResponse uresp = server.handle_http_request(
        {"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, uaf_req.dump()});
    EXPECT_EQ(uresp.status_code, 200);
    const auto uj = nlohmann::json::parse(uresp.body);
    bool saw_guts = false;
    for (const auto& c : uj["candidates"]) {
        const std::string act = c["action"].get<std::string>();
        EXPECT_TRUE(act.rfind("race", 0) != 0);
        if (act.find("train_guts") != std::string::npos) saw_guts = true;
    }
    EXPECT_TRUE(saw_guts);
    EXPECT_TRUE(uj.value("best_action", std::string{}).find("train_guts") != std::string::npos);

    // 4) UAF causal contrastive selfplay smoke test (5 games ensures g%5==0 path runs)
    SelfplayConfig sp;
    sp.games = 5;
    sp.sims_per_turn = 16;
    sp.threads = 1;
    sp.max_depth = 3;
    sp.seed = 20261220ULL;
    sp.out_dir = ".gemini/test_selfplay_uaf_causal";
    SelfplayStats sp_st;
    std::string sp_err;
    EXPECT_TRUE(generate_uaf_selfplay_shards(db, sp, nullptr, &sp_st, &sp_err));
    EXPECT_EQ(sp_st.games_completed, 5);
    EXPECT_GT(sp_st.total_records, static_cast<std::size_t>(200));
    EXPECT_GE(sp_st.shards_written, 1);
}

// 36. UafConsultCostRemBeforeAndHeatTiming
UMA_TEST(UafConsultCostRemBeforeAndHeatTiming) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState e;
    Rng rng(20261224ULL);
    const std::array<int, 6> cards = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    const std::array<int, 5> inh = {9, 0, 9, 0, 0};
    const std::array<int16_t, 6> inhe = {30, 20, 30, 10, 10, 100};
    EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100601, 3, cards, lbs, inh, inhe));

    GoalConfig goal;
    goal.mode = GoalMode::Rating;
    s.turn = 14;
    s.energy = 90;
    s.mood = 4;
    for (int t = 0; t < 5; ++t) {
        s.distribution[t].fill(-1);
        for (int c = 0; c < 3; ++c) {
            e.sport_levels[c][t] = 15;
        }
    }
    // Board: [Red, Yellow, Red, Yellow, Blue] -> 2 Red, 2 Yellow, 1 Blue
    e.turn_colors = {UAF_RED, UAF_YELLOW, UAF_RED, UAF_YELLOW, UAF_BLUE};
    e.heat_buff_charges = {0, 0, 0};
    e.heat_buff_activated = {1, 1, 1};
    UafScenario::calculate_training(s, e, db);

    // 1) Last consultation (1 -> 0) must incur a real positive cost (not 0.0!)
    // Compare score when remaining=1 vs remaining=3 on the exact same 1-cost consult (blue->red):
    // Spending the last consultation (1->0) must be strictly more expensive than spending 3->2.
    e.consultations_left = 1;
    const double sc_1_to_0 = HeuristicPolicy<UafScenario>::score_action(
        s, e, Action{ACT_TRAIN_SPD, UAF_XT_BR}, goal, db);
    e.consultations_left = 3;
    const double sc_3_to_2 = HeuristicPolicy<UafScenario>::score_action(
        s, e, Action{ACT_TRAIN_SPD, UAF_XT_BR}, goal, db);
    EXPECT_LT(sc_1_to_0, sc_3_to_2 - 120.0);

    // 2) Spending 2 consultations (2 -> 0) must be strictly more expensive than (3 -> 1)
    e.consultations_left = 2;
    const double sc_2_to_0 = HeuristicPolicy<UafScenario>::score_action(
        s, e, Action{ACT_TRAIN_SPD, UAF_XT_ALL_R}, goal, db);
    e.consultations_left = 3;
    const double sc_3_to_1 = HeuristicPolicy<UafScenario>::score_action(
        s, e, Action{ACT_TRAIN_SPD, UAF_XT_ALL_R}, goal, db);
    EXPECT_LT(sc_2_to_0, sc_3_to_1 - 120.0);

    // 3) Active Red Heat lowers consultation opportunity cost & rewards 5-link burst
    e.consultations_left = 3;
    const double no_heat_diff =
        HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_TRAIN_SPD, UAF_XT_ALL_R}, goal, db) -
        HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_TRAIN_SPD, UAF_XT_NONE}, goal, db);
    e.heat_buff_charges[UAF_RED] = 2;
    UafScenario::calculate_training(s, e, db);
    const double red_heat_diff =
        HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_TRAIN_SPD, UAF_XT_ALL_R}, goal, db) -
        HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_TRAIN_SPD, UAF_XT_NONE}, goal, db);
    EXPECT_GT(red_heat_diff, no_heat_diff + 200.0);
}

// 37. V012JsonFriendStageAndConsecutiveRaces
UMA_TEST(V012JsonFriendStageAndConsecutiveRaces) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState e;
    GoalConfig goal;

    // stage=0, unlocked=false, step=0
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["friend_stage"] = 0;
        req["state"]["friend_outing_unlocked"] = false;
        req["state"]["friend_outing_step"] = 0;
        req["state"]["consecutive_races"] = 3;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.persons[e.ryoka_card_idx].friend_stage, 0);
        EXPECT_EQ(s.friend_outing_used, 0);
        EXPECT_EQ(s.consecutive_races, 3);
    }

    // stage=1 explicitly preserved & encoded into NN tokens
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["friend_stage"] = 1;
        req["state"]["friend_outing_unlocked"] = false;
        req["state"]["friend_outing_step"] = 0;
        req["state"]["consecutive_races"] = 15;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.persons[e.ryoka_card_idx].friend_stage, 1);
        EXPECT_EQ(s.friend_outing_used, 0);
        EXPECT_EQ(s.consecutive_races, 10);

        std::array<float, kUafInputFloats> tokens{};
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tokens));
        EXPECT_NEAR(tokens[45], 1.0f / 3.0f, 1e-5);
        EXPECT_NEAR(tokens[(1 + e.ryoka_card_idx) * kUafTokenDim + 30], 1.0f / 3.0f, 1e-5);
    }

    // outing_step > 0 promotes stage >= 2 and clamps to 5
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["friend_stage"] = 1;
        req["state"]["friend_outing_unlocked"] = false;
        req["state"]["friend_outing_step"] = 2;
        req["state"]["consecutive_races"] = -4;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.persons[e.ryoka_card_idx].friend_stage, 2);
        EXPECT_EQ(s.friend_outing_used, 2);
        EXPECT_EQ(s.consecutive_races, 0);

        req["state"]["friend_stage"] = 0;
        req["state"]["friend_outing_step"] = 9;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.persons[e.ryoka_card_idx].friend_stage, 2);
        EXPECT_EQ(s.friend_outing_used, 5);
    }

    // Legacy friend_outing_unlocked=true promotes stage >= 2 even with friend_stage=0 or omitted
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["friend_stage"] = 0;
        req["state"]["friend_outing_unlocked"] = true;
        req["state"]["friend_outing_step"] = 0;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.persons[e.ryoka_card_idx].friend_stage, 2);
        EXPECT_EQ(s.friend_outing_used, 0);

        req["state"].erase("friend_stage");
        req["state"]["friend_outing_step"] = 3;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.persons[e.ryoka_card_idx].friend_stage, 2);
        EXPECT_EQ(s.friend_outing_used, 3);
    }

    // friend_stage clamping [0, 2] and consecutive_races without friend card
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["friend_stage"] = 5;
        req["state"]["friend_outing_unlocked"] = false;
        req["state"]["friend_outing_step"] = -2;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.persons[e.ryoka_card_idx].friend_stage, 2);
        EXPECT_EQ(s.friend_outing_used, 0);

        req["state"]["friend_stage"] = -1;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.persons[e.ryoka_card_idx].friend_stage, 0);

        BaseState plain;
        nlohmann::json st = {{"turn", 10}, {"consecutive_races", 2}};
        json_helpers::apply_common_state_from_json(st, plain, -1);
        EXPECT_EQ(plain.consecutive_races, 2);
    }
}

// 38. V012ObservedTrainDeltasAndRainbows
UMA_TEST(V012ObservedTrainDeltasAndRainbows) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState e;
    GoalConfig goal;

    auto empty_dist = []() {
        return nlohmann::json{
            {"speed", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
            {"stamina", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
            {"power", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
            {"guts", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
            {"wit", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}}
        };
    };

    // 1) Below 1200, crossing 1200, above 1200, clamp 200, negative clamp 0, and STAT_PT unchanged
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["stats"] = {1000, 1190, 1300, 1350, 1200};
        req["state"]["training_distribution"] = empty_dist();
        req["state"]["observed_train_deltas"] = {
            {"speed", {42, 25, 30, 120, -5, 37}}
        };
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        // speed: 1000 + 42 = 1042 -> 42
        EXPECT_EQ(s.train_value[0][0], 42);
        // stamina: 1190 -> 1215 raw (1230 internal) -> 40
        EXPECT_EQ(s.train_value[0][1], 40);
        // power: 1300 raw (1400 int) -> 1330 raw (1460 int) -> 60
        EXPECT_EQ(s.train_value[0][2], 60);
        // guts: 1350 raw + 120 raw -> 240 internal clamped to 200
        EXPECT_EQ(s.train_value[0][3], 200);
        // wit: negative delta clamped to 0
        EXPECT_EQ(s.train_value[0][4], 0);
        // skill_pt unchanged
        EXPECT_EQ(s.train_value[0][5], 37);
        for (int k = 0; k < 6; ++k) {
            EXPECT_LE(e.train_value_lower[0][k], s.train_value[0][k]);
        }
    }

    // 2) observed_train_rainbows recomputes train_level_gain without mutating card bond
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["turn"] = 20;
        req["state"]["deck"] = {
            {{"card_id", 30161}, {"lb", 4}, {"bond", 60}},
            {{"card_id", 30043}, {"lb", 4}, {"bond", 60}},
            {{"card_id", 30101}, {"lb", 4}, {"bond", 60}},
            {{"card_id", 30188}, {"lb", 4}, {"bond", 60}},
            {{"card_id", 30145}, {"lb", 4}, {"bond", 60}},
            {{"card_id", 30141}, {"lb", 4}, {"bond", 60}}
        };
        auto td = empty_dist();
        td["speed"]["cards"] = {2};  // 30101 speed card at bond 60 (<80)
        req["state"]["training_distribution"] = td;
        req["state"]["scenario_extra"]["last_turn_not_train"] = false;
        req["state"].erase("observed_train_deltas");
        req["state"].erase("observed_train_rainbows");

        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        const int link_spd = ((e.link_card_mask & (1u << 2)) != 0) ? 1 : 0;
        const int expected_base_no_sh = db.uaf.base_level_gain + db.uaf.card_num_level_bonus[1] + link_spd;
        EXPECT_EQ(s.train_shining_num[0], 0);
        EXPECT_EQ(e.train_level_gain[0], expected_base_no_sh);

        req["state"]["observed_train_rainbows"] = {{"speed", 1}, {"guts", 2}};
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        const int expected_spd_sh =
            (db.uaf.base_level_gain + db.uaf.card_num_level_bonus[1]) * db.uaf.shining_level_gain_mult + link_spd;
        const int expected_guts_sh =
            (db.uaf.base_level_gain + db.uaf.card_num_level_bonus[2]) * db.uaf.shining_level_gain_mult;
        EXPECT_EQ(s.train_shining_num[0], 1);
        EXPECT_EQ(e.train_level_gain[0], expected_spd_sh);
        EXPECT_EQ(s.train_shining_num[3], 2);
        EXPECT_EQ(e.train_level_gain[3], expected_guts_sh);
        EXPECT_EQ(s.persons[2].bond, 60);  // Future-turn bond untouched

        std::array<float, kUafInputFloats> tokens{};
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tokens));
        EXPECT_NEAR(tokens[7 * kUafTokenDim + 7], static_cast<float>(expected_spd_sh) / 16.0f, 1e-5);
        EXPECT_NEAR(tokens[7 * kUafTokenDim + 16], 1.0f / 5.0f, 1e-5);

        // With last_turn_not_train=true, bonus is preserved on recompute
        req["state"]["scenario_extra"]["last_turn_not_train"] = true;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(e.train_level_gain[0], expected_spd_sh + db.uaf.non_train_prev_turn_level_bonus);

        // Lower observed rainbow count never downgrades simulator shining count
        req["state"]["deck"][2]["bond"] = 90;
        req["state"]["observed_train_rainbows"] = {{"speed", 0}};
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.train_shining_num[0], 1);
        EXPECT_EQ(e.train_level_gain[0], expected_spd_sh + db.uaf.non_train_prev_turn_level_bonus);
    }
}

// 39. V012WinHistoryMaskInference
UMA_TEST(V012WinHistoryMaskInference) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState e;

    auto make_levels = [](int lv) {
        return nlohmann::json{
            {"blue", {lv, lv, lv, lv, lv}},
            {"red", {lv, lv, lv, lv, lv}},
            {"yellow", {lv, lv, lv, lv, lv}}
        };
    };

    // turn=23 (comp 0 not finished yet): omitted win_history_mask remains 0
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["turn"] = 23;
        req["state"]["scenario_extra"]["uaf_levels"] = make_levels(12);
        req["state"]["scenario_extra"].erase("win_history_mask");
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(e.win_history_mask[0], 0);
        EXPECT_EQ(e.scenario_training_bonus, 0);
    }

    // turn=24 with 14/15 meeting req 10 (yellow wit = 9): infers comp 0 only
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["turn"] = 24;
        auto ul = make_levels(12);
        ul["yellow"][4] = 9;
        req["state"]["scenario_extra"]["uaf_levels"] = ul;
        req["state"]["scenario_extra"].erase("win_history_mask");
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        const uint16_t expected_comp0 = static_cast<uint16_t>(((1u << 15) - 1u) & ~(1u << 14));
        EXPECT_EQ(e.win_history_mask[0], expected_comp0);
        EXPECT_EQ(e.win_history_mask[1], 0);
        EXPECT_EQ(e.color_win_count[UAF_BLUE], 5);
        EXPECT_EQ(e.color_win_count[UAF_RED], 5);
        EXPECT_EQ(e.color_win_count[UAF_YELLOW], 4);
        EXPECT_EQ(e.scenario_training_bonus, 7);  // 3 + 3 + 1
    }

    // turn=36 with all levels 25: omitted and null both infer comps 0 & 1
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["turn"] = 36;
        req["state"]["scenario_extra"]["uaf_levels"] = make_levels(25);
        req["state"]["scenario_extra"].erase("win_history_mask");
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(e.win_history_mask[0], static_cast<uint16_t>((1u << 15) - 1u));
        EXPECT_EQ(e.win_history_mask[1], static_cast<uint16_t>((1u << 15) - 1u));
        EXPECT_EQ(e.win_history_mask[2], 0);
        EXPECT_EQ(e.color_win_count[UAF_BLUE], 10);
        EXPECT_EQ(e.scenario_training_bonus, 21);  // 7 * 3

        req["state"]["scenario_extra"]["win_history_mask"] = nullptr;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(e.win_history_mask[0], static_cast<uint16_t>((1u << 15) - 1u));
        EXPECT_EQ(e.win_history_mask[1], static_cast<uint16_t>((1u << 15) - 1u));
    }

    // turn=36 with explicit win_history_mask [0,0,0,0,0]: respected, NOT overwritten
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["turn"] = 36;
        req["state"]["scenario_extra"]["uaf_levels"] = make_levels(25);
        req["state"]["scenario_extra"]["win_history_mask"] = {0, 0, 0, 0, 0};
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(e.win_history_mask[0], 0);
        EXPECT_EQ(e.win_history_mask[1], 0);
        EXPECT_EQ(e.scenario_training_bonus, 0);
    }
}

// 40. V020Stage2AHeuristicRaceAndFeatures
UMA_TEST(V020Stage2AHeuristicRaceAndFeatures) {
    const auto& db = get_db();
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
    const GoalConfig goal;

    // 1) non_train_bonus not duplicated & waste_penalty applied (keeping low-energy rest / infirmary escapes)
    {
        BaseState s;
        UafExtraState e;
        Rng rng(202601);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
        s.turn = 20;
        s.mandatory_race_mask = {0, 0};
        s.fans = 50000;
        s.mood = 4;
        s.energy = 55;
        const double rem = static_cast<double>(s.total_turns - s.turn) / static_cast<double>(s.total_turns);
        const int ridx = db.best_race_index_at_turn(s.turn, s.fans, s.is_dirt_uma, s.distance_apt_mask);
        EXPECT_GE(ridx, 0);
        const Action race_act{ACT_RACE, static_cast<int16_t>(ridx)};

        e.last_turn_not_train = false;
        const double race_f = HeuristicPolicy<UafScenario>::score_action(s, e, race_act, goal, db);
        const double rest_f = HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_REST, 0}, goal, db);
        e.last_turn_not_train = true;
        const double race_t = HeuristicPolicy<UafScenario>::score_action(s, e, race_act, goal, db);
        const double rest_t = HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_REST, 0}, goal, db);
        EXPECT_NEAR(race_f - race_t, 2.0 * 90.0 * rem + 30.0, 1e-5);
        EXPECT_NEAR(rest_f - rest_t, 2.0 * 90.0 * rem + 30.0, 1e-5);

        // Low-energy rest escape hatch (energy < 35): loses duplicate bonus, NO extra waste penalty
        s.energy = 20;
        e.last_turn_not_train = false;
        const double rest_low_f = HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_REST, 0}, goal, db);
        e.last_turn_not_train = true;
        const double rest_low_t = HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_REST, 0}, goal, db);
        EXPECT_NEAR(rest_low_f - rest_low_t, 90.0 * rem, 1e-5);

        // Sick infirmary escape hatch: loses duplicate bonus, NO extra waste penalty
        s.energy = 60;
        s.statuses = STATUS_NIGHT_OWL;
        e.last_turn_not_train = false;
        const double inf_f = HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_INFIRMARY, 0}, goal, db);
        e.last_turn_not_train = true;
        const double inf_t = HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_INFIRMARY, 0}, goal, db);
        EXPECT_NEAR(inf_f - inf_t, 90.0 * rem, 1e-5);
    }

    // 2) Optional race energy gate, fan threshold & distance aptitude filtering
    {
        BaseState s;
        UafExtraState e;
        Rng rng(202602);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
        // Special Week: short=F, mile=C, medium=A, long=A -> mask = 0b1100
        EXPECT_EQ(s.distance_apt_mask, static_cast<uint8_t>(0b1100));

        s.turn = 20;
        s.mandatory_race_mask = {0, 0};
        s.fans = 50000;
        s.energy = 10;
        UafScenario::ActionList legal;
        UafScenario::legal_actions(s, e, db, legal);
        bool has_race_low = false;
        for (std::size_t i = 0; i < legal.size(); ++i) {
            if (legal[i].kind == ACT_RACE) has_race_low = true;
        }
        EXPECT_TRUE(!has_race_low);
        const int ridx_med = db.best_race_index_at_turn(20, 50000, false, s.distance_apt_mask);
        EXPECT_GE(ridx_med, 0);
        EXPECT_GT(db.races[ridx_med].distance_m, 1800);
        EXPECT_NEAR(HeuristicPolicy<UafScenario>::score_action(
            s, e, Action{ACT_RACE, static_cast<int16_t>(ridx_med)}, goal, db), -300.0, 1e-5);

        s.energy = 15;
        UafScenario::legal_actions(s, e, db, legal);
        bool has_race_15 = false;
        for (std::size_t i = 0; i < legal.size(); ++i) {
            if (legal[i].kind == ACT_RACE) has_race_15 = true;
        }
        EXPECT_TRUE(has_race_15);

        // Fan threshold enforcement (sentinel fans==1 preserved; fans==0 blocked; fans==500 skips G1)
        const int r_sent = db.best_race_index_at_turn(22, 1, false);
        const int r_zero = db.best_race_index_at_turn(22, 0, false);
        const int r_500 = db.best_race_index_at_turn(22, 500, false);
        const int r_5k = db.best_race_index_at_turn(22, 5000, false);
        EXPECT_GE(r_sent, 0);
        EXPECT_EQ(r_zero, -1);
        EXPECT_GE(r_500, 0);
        EXPECT_LE(db.races[r_500].need_fan_count, 500);
        EXPECT_NE(db.races[r_500].grade_name, std::string("G1"));
        EXPECT_GE(r_5k, 0);
        EXPECT_EQ(db.races[r_5k].grade_name, std::string("G1"));

        // Direct step() with insufficient energy applies mood penalty (defense in depth)
        int mood_low_sum = 0;
        int mood_ok_sum = 0;
        for (int k = 0; k < 30; ++k) {
            BaseState sl = s;
            UafExtraState el = e;
            sl.energy = 5;
            sl.mood = 4;
            sl.consecutive_races = 0;
            Rng r1(202700ULL + k);
            UafScenario::step(sl, el, Action{ACT_RACE, static_cast<int16_t>(ridx_med)}, db, r1);
            mood_low_sum += sl.mood;

            BaseState so = s;
            UafExtraState eo = e;
            so.energy = 50;
            so.mood = 4;
            so.consecutive_races = 0;
            Rng r2(202700ULL + k);
            UafScenario::step(so, eo, Action{ACT_RACE, static_cast<int16_t>(ridx_med)}, db, r2);
            mood_ok_sum += so.mood;
        }
        EXPECT_LT(mood_low_sum, mood_ok_sum - 15);
    }

    // 3) Ryoka outing: no phantom Lv60 bonus on T60..71 & full-energy max-mood guard
    {
        BaseState s;
        UafExtraState e;
        Rng rng(202603);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
        s.persons[e.ryoka_card_idx].friend_stage = 2;
        s.friend_outing_used = 0;
        s.turn = 65;
        s.mandatory_race_mask = {0, 0};
        s.mood = 5;
        s.energy = 60;
        s.max_energy = 100;
        for (auto& row : e.sport_levels) row.fill(50);
        const double sc_50 = HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_OUTING, 0}, goal, db);
        for (auto& row : e.sport_levels) row.fill(65);
        const double sc_65 = HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_OUTING, 0}, goal, db);
        EXPECT_NEAR(sc_50, sc_65, 1e-6);  // No Lv60 phantom bonus!

        // Full energy + max mood guard drops Ryoka outing sharply
        s.energy = 95;
        const double sc_full = HeuristicPolicy<UafScenario>::score_action(s, e, Action{ACT_OUTING, 0}, goal, db);
        EXPECT_LT(sc_full, sc_65 - 150.0);
    }

    // 4) Feature encoding: Facility Tokens 7..11 tok[18] carries consecutive_races_norm while tok[32..34] keep gap
    {
        BaseState s;
        UafExtraState e;
        Rng rng(202604);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
        s.turn = 20;
        e.turn_colors = {UAF_BLUE, UAF_RED, UAF_YELLOW, UAF_BLUE, UAF_RED};
        e.sport_levels[UAF_BLUE] = {5, 10, 15, 20, 25};
        UafScenario::calculate_training(s, e, db);

        std::array<float, kUafInputFloats> tokens{};
        s.consecutive_races = 0;
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tokens));
        for (int t = 0; t < 5; ++t) {
            const std::size_t base = static_cast<std::size_t>(7 + t) * kUafTokenDim;
            EXPECT_NEAR(tokens[base + 18], 0.0f, 1e-6);
        }
        // Turn 20 -> next comp turn 23, req_lv=10; blue spd=5 -> gap=(10-5)/50=0.10
        EXPECT_NEAR(tokens[7 * kUafTokenDim + 32 + UAF_BLUE], 5.0f / 50.0f, 1e-5);

        s.consecutive_races = 2;
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tokens));
        for (int t = 0; t < 5; ++t) {
            const std::size_t base = static_cast<std::size_t>(7 + t) * kUafTokenDim;
            EXPECT_NEAR(tokens[base + 18], 0.5f, 1e-6);
        }

        s.consecutive_races = 6;
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tokens));
        EXPECT_NEAR(tokens[7 * kUafTokenDim + 18], 1.0f, 1e-6);
    }
}

// 41. PlanAFanEstimationFromSentinel
UMA_TEST(PlanAFanEstimationFromSentinel) {
    const auto& db = get_db();
    BaseState s;
    UafExtraState e;
    GoalConfig goal;

    auto make_req = [](int uma_id, int turn, int fans, bool include_fans = true) {
        auto req = make_sample_uaf_turn_req();
        req["uma"]["uma_id"] = uma_id;
        req["state"]["turn"] = turn;
        req["state"]["energy"] = 80;
        if (include_fans) {
            req["state"]["fans"] = fans;
        } else {
            req["state"].erase("fans");
        }
        return req;
    };

    // 1) Explicit fans==0 stays 0 and blocks optional races; explicit fans==50000 stays untouched
    {
        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 36, 0), db, s, e));
        EXPECT_EQ(s.fans, 0);
        EXPECT_EQ(db.best_race_index_at_turn(36, s.fans, s.is_dirt_uma, s.distance_apt_mask), -1);

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 36, 50000), db, s, e));
        EXPECT_EQ(s.fans, 50000);
    }

    // 2) Sentinel fans==1 (and omitted fans) for Oguri Cap 100601 (turf, mand=[11,32,45,47,67,71], URA=[73,75,77])
    {
        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 10, 1), db, s, e));
        EXPECT_EQ(s.fans, 1);
        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 11, 1), db, s, e));
        EXPECT_EQ(s.fans, 1);

        const int expected_per_career = static_cast<int>(std::floor((1.0 + 0.01 * s.fan_bonus_sum) * 5000.0));
        const int expected_per_finale = static_cast<int>(std::floor((1.0 + 0.01 * s.fan_bonus_sum) * 10000.0));

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 12, 1), db, s, e));
        EXPECT_EQ(s.fans, std::max(5000, 1 + expected_per_career));
        const int fans_t12 = s.fans;
        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 12, 1, false), db, s, e));
        EXPECT_EQ(s.fans, fans_t12);

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 23, 1), db, s, e));
        EXPECT_EQ(s.fans, std::max(5000, 1 + expected_per_career));

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 36, 1), db, s, e));
        EXPECT_EQ(s.fans, std::max(25000, 1 + 2 * expected_per_career));

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 50, 1), db, s, e));
        EXPECT_EQ(s.fans, std::max(db.constants.valentine_fans_turf, 1 + 4 * expected_per_career));

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 54, 1), db, s, e));
        EXPECT_EQ(s.fans, std::max(db.constants.fan_fest_fans_turf, 1 + 4 * expected_per_career));

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 71, 1), db, s, e));
        EXPECT_EQ(s.fans, std::max(db.constants.christmas_fans_turf, 1 + 5 * expected_per_career));

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 76, 1), db, s, e));
        EXPECT_EQ(s.fans, std::max(db.constants.christmas_fans_turf, 1 + 6 * expected_per_career + 2 * expected_per_finale));

        std::array<float, kUafInputFloats> tokens{};
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tokens));
        EXPECT_NEAR(tokens[10], std::min(1.0f, static_cast<float>(s.fans) / 300000.0f), 1e-5);
    }

    // 3) Dirt uma Haru Urara 105201 (mand=[11,49,51,62,68,71]) uses dirt stage floors
    {
        EXPECT_TRUE(build_uaf_state_from_json(make_req(105201, 36, 1), db, s, e));
        EXPECT_TRUE(s.is_dirt_uma);
        EXPECT_EQ(s.fans, 12000);
        EXPECT_TRUE(build_uaf_state_from_json(make_req(105201, 50, 1), db, s, e));
        EXPECT_EQ(s.fans, db.constants.valentine_fans_dirt);
        EXPECT_TRUE(build_uaf_state_from_json(make_req(105201, 54, 1), db, s, e));
        EXPECT_EQ(s.fans, db.constants.fan_fest_fans_dirt);
        EXPECT_TRUE(build_uaf_state_from_json(make_req(105201, 71, 1), db, s, e));
        EXPECT_EQ(s.fans, db.constants.christmas_fans_dirt);
    }

    // 4) T23 fans==1 -> after 1 optional race, MCTS depth>=2 still unlocks T33 G1 (need=6000)
    //    and T34/T35/T45 stage floors cover peak turf G1 thresholds (15k/20k/25k)
    {
        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 23, 1), db, s, e));
        const int r23 = db.best_race_index_at_turn(23, s.fans, s.is_dirt_uma, s.distance_apt_mask);
        EXPECT_GE(r23, 0);
        Rng rng(202641ULL);
        UafScenario::step(s, e, Action{ACT_RACE, static_cast<int16_t>(r23)}, db, rng);
        EXPECT_GT(s.fans, 6000);
        const int r33 = db.best_race_index_at_turn(33, s.fans, s.is_dirt_uma, s.distance_apt_mask);
        EXPECT_GE(r33, 0);
        EXPECT_EQ(db.races[r33].grade_name, std::string("G1"));

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 35, 1), db, s, e));
        const int r35 = db.best_race_index_at_turn(35, s.fans, s.is_dirt_uma, s.distance_apt_mask);
        EXPECT_GE(r35, 0);
        EXPECT_EQ(db.races[r35].grade_name, std::string("G1"));

        EXPECT_TRUE(build_uaf_state_from_json(make_req(100601, 45, 1), db, s, e));
        const int r45 = db.best_race_index_at_turn(45, s.fans, s.is_dirt_uma, s.distance_apt_mask);
        EXPECT_GE(r45, 0);
        EXPECT_EQ(db.races[r45].grade_name, std::string("G1"));
    }

    // 5) High mandatory-race uma (Smart Falcon 104601) keeps mandatory sum when it exceeds stage floor
    {
        EXPECT_TRUE(build_uaf_state_from_json(make_req(104601, 36, 1), db, s, e));
        const int expected_per_career = static_cast<int>(std::floor((1.0 + 0.01 * s.fan_bonus_sum) * 5000.0));
        EXPECT_EQ(s.fans, std::max(12000, 1 + 2 * expected_per_career));
    }
}

// 42. ModeARatingFeatureCanonicalization
UMA_TEST(ModeARatingFeatureCanonicalization) {
    const auto& db = get_db();
    const std::array<int, 6> uaf_deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    const GoalConfig rating_default;
    GoalConfig rating_perturbed;
    rating_perturbed.mode = GoalMode::Rating;
    rating_perturbed.stat_targets = {1650, 1100, 1250, 1150, 1200};
    rating_perturbed.weights_below_target = {1.8, 1.5, 1.3, 0.4, 1.4};
    rating_perturbed.weights_above_target = {0.6, 0.5, 0.4, 0.1, 0.3};
    rating_perturbed.skill_pt_weight = 0.9;

    GoalConfig custom_perturbed = rating_perturbed;
    custom_perturbed.mode = GoalMode::CustomWeights;

    // UAF
    {
        BaseState s;
        UafExtraState e;
        Rng rng(202642ULL);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, uaf_deck, lbs));
        s.turn = 25;
        UafScenario::calculate_training(s, e, db);

        std::array<float, kUafInputFloats> tok_def{};
        std::array<float, kUafInputFloats> tok_pert{};
        std::array<float, kUafInputFloats> tok_cust{};
        EXPECT_TRUE(uaf_encode_tokens(s, e, rating_default, db, tok_def));
        EXPECT_TRUE(uaf_encode_tokens(s, e, rating_perturbed, db, tok_pert));
        EXPECT_TRUE(uaf_encode_tokens(s, e, custom_perturbed, db, tok_cust));
        EXPECT_EQ(std::memcmp(tok_def.data(), tok_pert.data(), tok_def.size() * sizeof(float)), 0);
        EXPECT_NE(std::memcmp(tok_def.data(), tok_cust.data(), tok_def.size() * sizeof(float)), 0);
        EXPECT_NEAR(tok_cust[15], 1.0f, 1e-6);
        EXPECT_NEAR(tok_cust[16], 1650.0f / 2000.0f, 1e-6);
        EXPECT_NEAR(tok_cust[31], 0.9f, 1e-6);
    }
}

// 43. UafCrnDecoupledStreams
UMA_TEST(UafCrnDecoupledStreams) {
    const auto& db = get_db();
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    // Across multiple turns/seeds (including yellow heat active vs inactive),
    // taking completely different actions under the same step RNG must yield
    // identical next-turn facility colors.
    for (int k = 0; k < 20; ++k) {
        BaseState s_base;
        UafExtraState e_base;
        Rng init_rng(20264300ULL + static_cast<uint64_t>(k));
        EXPECT_TRUE(init_uaf_game(s_base, e_base, db, init_rng, 100101, 3, deck, lbs));
        s_base.turn = static_cast<int8_t>(14 + k);
        s_base.mandatory_race_mask = {0, 0};
        s_base.is_mandatory_race_turn = false;
        s_base.energy = 60;
        if (k % 2 == 1) {
            e_base.heat_buff_charges[UAF_YELLOW] = 1;
        }
        UafScenario::calculate_training(s_base, e_base, db);

        BaseState s1 = s_base;
        UafExtraState e1 = e_base;
        Rng r1(987654321ULL + static_cast<uint64_t>(k));
        UafScenario::step(s1, e1, Action{ACT_TRAIN_SPD, 0}, db, r1);

        BaseState s2 = s_base;
        UafExtraState e2 = e_base;
        Rng r2(987654321ULL + static_cast<uint64_t>(k));
        UafScenario::step(s2, e2, Action{ACT_REST, 0}, db, r2);

        EXPECT_EQ(s1.turn, s2.turn);
        for (int t = 0; t < 5; ++t) {
            EXPECT_EQ(e1.turn_colors[t], e2.turn_colors[t]);
        }
    }
}

// 44. StatCapClampsDisplayedTrainingGain
UMA_TEST(StatCapClampsDisplayedTrainingGain) {
    const auto& db = get_db();
    const GoalConfig goal;

    // 1) Direct calculate_real_status_gain clamping semantics
    {
        BaseState s;
        s.stat_caps = {1750, 1500, 1500, 1500, 1300};
        s.stats[STAT_SPD] = 1750;
        EXPECT_EQ(calculate_real_status_gain(s, STAT_SPD, 72), 0);
        EXPECT_EQ(calculate_real_status_gain(s, STAT_SPD, 1), 0);
        EXPECT_EQ(calculate_real_status_gain(s, STAT_PT, 25), 25);  // Skill PT unaffected

        s.stats[STAT_SPD] = 1756;  // Already above cap
        EXPECT_EQ(calculate_real_status_gain(s, STAT_SPD, 10), 0);

        s.stats[STAT_SPD] = 1748;  // Partial headroom (2 internal pts)
        EXPECT_EQ(calculate_real_status_gain(s, STAT_SPD, 15), 2);
        EXPECT_EQ(calculate_real_status_gain(s, STAT_SPD, 1), 2);

        s.stats[STAT_SPD] = 1200;  // Even-step parity above 1200 preserved
        EXPECT_EQ(calculate_real_status_gain(s, STAT_SPD, 1), 2);
        EXPECT_EQ(calculate_real_status_gain(s, STAT_SPD, 11), 10);
    }

    // 2) UafScenario::calculate_training and uaf_encode_tokens clamp displayed speed gain to 0 at cap
    {
        BaseState s;
        UafExtraState e;
        const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
        const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};
        Rng rng(202644ULL);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
        s.turn = 40;
        s.stat_caps[STAT_SPD] = 1750;
        s.stats[STAT_SPD] = 1750;
        e.heat_buff_charges[UAF_RED] = 1;
        e.heat_buff_charges[UAF_BLUE] = 1;
        UafScenario::calculate_training(s, e, db);
        for (int t = 0; t < 5; ++t) {
            EXPECT_EQ(s.train_value[t][STAT_SPD], 0);
            EXPECT_EQ(e.train_value_lower[t][STAT_SPD], 0);
        }

        std::array<float, kUafInputFloats> tokens{};
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tokens));
        for (int t = 0; t < 5; ++t) {
            const float* tok = tokens.data() + (7 + t) * kUafTokenDim;
            EXPECT_NEAR(tok[8 + STAT_SPD], 0.0f, 1e-6);
        }
        // Speed facility token (t=0): post-consultation best_primary[0][c] must also be 0
        const float* spd_tok = tokens.data() + 7 * kUafTokenDim;
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(spd_tok[38 + c], 0.0f, 1e-6);
        }
    }

    // 3) build_uaf_state_from_json clamps observed_train_deltas against stat_caps
    {
        auto req = make_sample_uaf_turn_req();
        req["state"]["stat_caps"] = nlohmann::json::array({1475, 1350, 1350, 1350, 1250});  // raw 1475 -> internal 1750
        req["state"]["stats"] = nlohmann::json::array({1475, 700, 700, 700, 700});
        req["state"]["observed_train_deltas"] = {
            {"speed", nlohmann::json::array({60, 0, 20, 0, 0, 15})}
        };
        BaseState s;
        UafExtraState e;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.stats[STAT_SPD], s.stat_caps[STAT_SPD]);
        EXPECT_EQ(s.train_value[0][STAT_SPD], 0);
        EXPECT_EQ(e.train_value_lower[0][STAT_SPD], 0);
        EXPECT_GT(s.train_value[0][STAT_POW], 0);
        EXPECT_EQ(s.train_value[0][STAT_PT], 15);

        std::array<float, kUafInputFloats> tokens{};
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tokens));
        const float* spd_tok = tokens.data() + 7 * kUafTokenDim;
        EXPECT_NEAR(spd_tok[8 + STAT_SPD], 0.0f, 1e-6);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(spd_tok[38 + c], 0.0f, 1e-6);
        }

        // Partial headroom: 2 raw pts below raw cap (internal headroom = 4)
        req["state"]["stats"] = nlohmann::json::array({1473, 700, 700, 700, 700});
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.stat_caps[STAT_SPD] - s.stats[STAT_SPD], 4);
        EXPECT_EQ(s.train_value[0][STAT_SPD], 4);
    }
}

namespace uma {
void decode_uaf_eval_outputs(
    const float* p_logits,
    const float* p_val,
    const float* p_aux,
    int batch_size,
    UafEvalOutput* out_batch);
}  // namespace uma

namespace {

class ScopedCerrCapture {
public:
    ScopedCerrCapture() : old_buf_(std::cerr.rdbuf(oss_.rdbuf())) {}
    ~ScopedCerrCapture() { std::cerr.rdbuf(old_buf_); }
    std::string str() const { return oss_.str(); }

private:
    std::ostringstream oss_;
    std::streambuf* old_buf_;
};

class ConfigurableMockEvaluator final : public IUafEvaluator {
public:
    mutable std::atomic<int> batch_calls{0};
    mutable std::atomic<int> batch1_calls{0};
    mutable std::atomic<int> total_items{0};
    mutable std::atomic<int> endgame_t76_items{0};

    int preferred_policy_idx = 50;  // ACT_REST (not train_speed)
    float value_mu = 0.4f;
    float value_sigma = 0.15f;
    std::array<float, 5> aux_final_stats = {1600.0f, 1100.0f, 1200.0f, 1100.0f, 1150.0f};
    float aux_final_pt = 2500.0f;
    bool inject_bad_logit = false;
    bool fail_calls = false;
    int sleep_ms = 0;

    bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const override {
        if (!tokens_batch || !out_batch || batch_size <= 0) return false;
        batch_calls.fetch_add(1, std::memory_order_relaxed);
        if (batch_size == 1) {
            batch1_calls.fetch_add(1, std::memory_order_relaxed);
        }
        total_items.fetch_add(batch_size, std::memory_order_relaxed);
        if (sleep_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        }
        if (fail_calls) return false;

        for (int b = 0; b < batch_size; ++b) {
            const float* tok = tokens_batch + static_cast<std::size_t>(b) * kUafInputFloats;
            // tok[0] = turn / total_turns (for UAF: 76 / 78 ~= 0.974359)
            if (tok[0] >= 75.5f / 78.0f && tok[0] < 77.5f / 78.0f) {
                endgame_t76_items.fetch_add(1, std::memory_order_relaxed);
            }
            UafEvalOutput& out = out_batch[b];
            out.policy_logits.fill(0.0f);
            if (preferred_policy_idx >= 0 && preferred_policy_idx < kUafPolicySize) {
                out.policy_logits[preferred_policy_idx] = 6.0f;
            }
            if (inject_bad_logit) {
                out.policy_logits[0] = std::numeric_limits<float>::quiet_NaN();
            }
            out.value_mu = value_mu;
            out.value_sigma = value_sigma;
            out.aux_final_stats = aux_final_stats;
            out.aux_final_pt = aux_final_pt;
        }
        return true;
    }

    std::string_view backend_name() const noexcept override { return "configurable_mock_nn"; }
    bool is_ready() const noexcept override { return true; }
};

void assert_json_all_finite(const nlohmann::json& j) {
    if (j.is_null()) {
        throw std::runtime_error("unexpected JSON null");
    }
    if (j.is_number_float()) {
        const double v = j.get<double>();
        if (!std::isfinite(v)) {
            throw std::runtime_error("unexpected non-finite JSON float");
        }
    } else if (j.is_array()) {
        for (const auto& el : j) assert_json_all_finite(el);
    } else if (j.is_object()) {
        for (auto it = j.begin(); it != j.end(); ++it) assert_json_all_finite(it.value());
    }
}

nlohmann::json serialize_search_result_for_check(const SearchResult& sr) {
    nlohmann::json cands = nlohmann::json::array();
    for (const auto& c : sr.candidates) {
        cands.push_back({
            {"action", action_to_string(c.action)},
            {"policy_prior", c.policy_prior},
            {"visits", c.visits},
            {"visit_ratio", c.visit_ratio},
            {"score_mean", c.score_mean},
            {"score_std", c.score_std},
            {"risk_adjusted_score", c.risk_adjusted_score},
            {"expected_final_stats", c.expected_final_stats},
            {"expected_final_pt", c.expected_final_pt}
        });
    }
    return {
        {"best_action", action_to_string(sr.best_action)},
        {"simulations_run", sr.simulations_run},
        {"candidates", cands}
    };
}

}  // namespace

// 45. V014EndgameLeafTerminalRollout
UMA_TEST(V014EndgameLeafTerminalRollout) {
    using UafMcts = StochasticMcts<UafScenario>;
    EXPECT_EQ(UafMcts::kTerminalRolloutRemTurns, 3);

    const auto& db = get_db();
    const GoalConfig goal;
    const std::array<int, 6> uaf_deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    // 1) UAF evaluate_leaf turn boundary: T72 (rem 6) -> NN, T74 (rem 4) -> NN, T76 (rem 2) -> rollout
    {
        BaseState s;
        UafExtraState e;
        Rng rng(20264501ULL);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, uaf_deck, lbs));
        s.mandatory_race_mask = {0, 0};
        s.is_mandatory_race_turn = false;
        s.energy = 80;
        ConfigurableMockEvaluator eval;
        UafMcts::WorkerContext wc(12345ULL);

        s.turn = 72;  // rem = 6
        UafScenario::calculate_training(s, e, db);
        const RolloutResult r72 = wc.evaluate_leaf(s, e, goal, db, rng, &eval);
        EXPECT_EQ(eval.batch_calls.load(), 1);
        EXPECT_GT(r72.residual_var, 0.0);

        s.turn = 74;  // rem = 4
        UafScenario::calculate_training(s, e, db);
        const RolloutResult r74 = wc.evaluate_leaf(s, e, goal, db, rng, &eval);
        EXPECT_EQ(eval.batch_calls.load(), 2);
        EXPECT_GT(r74.residual_var, 0.0);

        // Custom overload threshold=4 triggers rollout on T74
        const RolloutResult r74_t4 = wc.evaluate_leaf(s, e, goal, db, rng, &eval, nullptr, true, 4);
        EXPECT_EQ(eval.batch_calls.load(), 2);
        EXPECT_NEAR(r74_t4.residual_var, 0.0, 1e-12);

        // Default threshold=3 triggers rollout on T76 (rem = 2)
        s.turn = 76;
        UafScenario::calculate_training(s, e, db);
        UafMcts::ChanceNode cn76;
        const RolloutResult r76 = wc.evaluate_leaf(s, e, goal, db, rng, &eval, &cn76);
        EXPECT_EQ(eval.batch_calls.load(), 2);
        EXPECT_TRUE(!cn76.has_cached_nn);
        EXPECT_NEAR(r76.residual_var, 0.0, 1e-12);
        EXPECT_TRUE(std::isfinite(r76.score));
    }

    // 2) Re-visited T76 leaf from T74 root: zero NN calls & zero re-expansion in BOTH
    //    simulate_with_action (batch=1) and collect_root_batch_nn (batch>1)
    {
        BaseState s;
        UafExtraState e;
        Rng rng(20264503ULL);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, uaf_deck, lbs));
        s.turn = 74;
        s.mandatory_race_mask = {0, 0};
        s.set_mandatory_race_at(73);
        s.set_mandatory_race_at(75);
        s.set_mandatory_race_at(77);
        s.is_mandatory_race_turn = false;
        s.energy = 80;
        UafScenario::calculate_training(s, e, db);

        SearchConfig cfg;
        cfg.max_depth = 6;
        cfg.pw_c = 0.01;     // Force single chance child per action so repeat visits hit was_new == false
        cfg.pw_alpha = 0.0;
        cfg.time_budget_ms = 0;

        // 3a) Single-sim path (simulate_with_action)
        {
            ConfigurableMockEvaluator eval;
            UafMcts::WorkerContext wc(7771ULL);
            wc.create_decision_node(s, e, goal, db, &eval, nullptr, true);
            const int calls_after_root = eval.batch_calls.load();
            EXPECT_EQ(calls_after_root, 1);

            for (int k = 0; k < 4; ++k) {
                Rng sim_rng(9000ULL + static_cast<uint64_t>(k));
                const RolloutResult rr = wc.simulate_with_action(0, 0, s, e, 0, goal, cfg, db, sim_rng, &eval);
                EXPECT_NEAR(rr.residual_var, 0.0, 1e-12);
                EXPECT_TRUE(std::isfinite(rr.score));
            }
            EXPECT_EQ(eval.batch_calls.load(), calls_after_root);
            EXPECT_EQ(eval.endgame_t76_items.load(), 0);
            EXPECT_EQ(wc.c_nodes.size(), static_cast<std::size_t>(1));
            EXPECT_EQ(wc.c_nodes[0].state.turn, 76);
            EXPECT_EQ(wc.c_nodes[0].decision_node_idx, -1);
            EXPECT_TRUE(!wc.c_nodes[0].has_cached_nn);
            EXPECT_EQ(wc.c_nodes[0].visits, 4);
        }

        // 3b) Batched path (collect_root_batch_nn + finish_root_batch_nn)
        {
            ConfigurableMockEvaluator eval;
            UafMcts::WorkerContext wc(7772ULL);
            wc.create_decision_node(s, e, goal, db, &eval, nullptr, true);
            const int calls_after_root = eval.batch_calls.load();

            for (int round = 0; round < 3; ++round) {
                std::vector<float> tokens;
                std::vector<UafMcts::WorkerContext::PendingSim> sims;
                int pending_n = 0;
                wc.collect_root_batch_nn(4, s, e, goal, cfg, db, 0, tokens, pending_n, sims, &eval);
                EXPECT_EQ(pending_n, 0);
                EXPECT_TRUE(tokens.empty());
                wc.finish_root_batch_nn(sims, nullptr, 0, true, goal, db);
            }
            EXPECT_EQ(eval.batch_calls.load(), calls_after_root);
            EXPECT_EQ(eval.endgame_t76_items.load(), 0);
            EXPECT_TRUE(!wc.c_nodes.empty());
            for (const auto& cn : wc.c_nodes) {
                if (cn.state.turn == 76) {
                    EXPECT_EQ(cn.decision_node_idx, -1);
                    EXPECT_TRUE(!cn.has_cached_nn);
                }
            }
        }
    }

    // 4) T76 root is NOT short-circuited: expands all legal actions and reaches T78 terminal
    {
        BaseState s;
        UafExtraState e;
        Rng rng(20264504ULL);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, uaf_deck, lbs));
        s.turn = 76;
        s.mandatory_race_mask = {0, 0};
        s.set_mandatory_race_at(77);
        s.is_mandatory_race_turn = false;
        s.energy = 80;
        UafScenario::calculate_training(s, e, db);

        UafScenario::ActionList legal;
        UafScenario::legal_actions(s, e, db, legal);
        EXPECT_GT(legal.size(), static_cast<std::size_t>(1));

        ConfigurableMockEvaluator eval;
        SearchConfig cfg;
        cfg.time_budget_ms = 0;
        cfg.max_simulations = 24;
        cfg.num_threads = 1;
        cfg.nn_leaf_batch_size = 4;
        cfg.seed = 20264504ULL;

        const SearchResult sr = UafMcts::search_with_nn(s, e, goal, cfg, db, &eval);
        EXPECT_EQ(sr.simulations_run, 24);
        EXPECT_EQ(sr.candidates.size(), legal.size());
        EXPECT_EQ(eval.batch_calls.load(), 1);  // Only the T76 root eval!
        for (const auto& c : sr.candidates) {
            if (c.visits > 0) {
                EXPECT_TRUE(std::isfinite(c.score_mean));
                EXPECT_TRUE(std::isfinite(c.score_std));
            }
        }
    }
}

// 46. V014AuxClampAndNanInfProtection
UMA_TEST(V014AuxClampAndNanInfProtection) {
    using UafMcts = StochasticMcts<UafScenario>;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // 1) decode_uaf_eval_outputs must NOT silently zero NaN/Inf aux or swallow Inf logstd
    {
        ScopedCerrCapture cap;
        std::array<float, kUafPolicySize> logits{};
        logits.fill(0.1f);
        logits[3] = qnan;
        const std::array<float, 2> val_nan = {qnan, qnan};
        const std::array<float, 6> aux_bad = {qnan, pinf, ninf, 1e38f, -0.2f, qnan};
        UafEvalOutput out{};
        uma::decode_uaf_eval_outputs(logits.data(), val_nan.data(), aux_bad.data(), 1, &out);

        EXPECT_TRUE(std::isnan(out.policy_logits[3]));
        EXPECT_TRUE(std::isnan(out.value_mu));
        EXPECT_TRUE(std::isnan(out.value_sigma));
        EXPECT_TRUE(std::isnan(out.aux_final_stats[0]));
        EXPECT_TRUE(!std::isfinite(out.aux_final_stats[1]) && out.aux_final_stats[1] > 0.0f);
        EXPECT_TRUE(!std::isfinite(out.aux_final_stats[2]) && out.aux_final_stats[2] < 0.0f);
        EXPECT_TRUE(!std::isfinite(out.aux_final_stats[3]));
        EXPECT_NEAR(out.aux_final_stats[4], 0.0f, 1e-6);  // Normal finite negative still clamps to 0
        EXPECT_TRUE(std::isnan(out.aux_final_pt));

        // +Inf / -Inf logstd must also stay non-finite
        const std::array<float, 2> val_pinf = {pinf, pinf};
        const std::array<float, 6> aux_ninf_pt = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, ninf};
        uma::decode_uaf_eval_outputs(logits.data(), val_pinf.data(), aux_ninf_pt.data(), 1, &out);
        EXPECT_TRUE(!std::isfinite(out.value_mu));
        EXPECT_TRUE(!std::isfinite(out.value_sigma));
        EXPECT_TRUE(!std::isfinite(out.aux_final_pt));

        const std::array<float, 2> val_ninf = {ninf, ninf};
        uma::decode_uaf_eval_outputs(logits.data(), val_ninf.data(), aux_ninf_pt.data(), 1, &out);
        EXPECT_TRUE(!std::isfinite(out.value_mu));
        EXPECT_TRUE(!std::isfinite(out.value_sigma));

        EXPECT_TRUE(cap.str().find("[uma_onnx]") != std::string::npos);
    }

    const auto& db = get_db();
    const GoalConfig goal;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    // 2) clamp_aux_final_panel: cur > cap, cur == cap, cur < cap, T<=53 vs T54+, Pt, NaN/Inf
    {
        ScopedCerrCapture cap;
        BaseState s{};
        s.turn = 54;  // rem_inh = 0 (strict cap)
        s.stats = {2300, 2200, 1000, 1000, 1000};
        s.stat_caps = {2200, 2200, 1800, 1800, 1400};  // raw caps: 1700, 1700, 1500, 1500, 1300
        s.skill_pt = 900;

        const std::array<float, 5> pred_over = {1900.0f, 1800.0f, 1600.0f, 500.0f, 1200.0f};
        std::array<int, 5> out_s{};
        int out_pt = 0;
        uma::detail::clamp_aux_final_panel(s, db.constants, pred_over, 500.0f, out_s, out_pt, "unit");
        EXPECT_EQ(out_s[0], 1700);  // cur > cap converges to cap_raw without UB
        EXPECT_EQ(out_s[1], 1700);  // cur == cap
        EXPECT_EQ(out_s[2], 1500);  // strict cap at T54+
        EXPECT_EQ(out_s[3], 1000);  // floor at cur_raw
        EXPECT_EQ(out_s[4], 1200);  // inside [lo, hi]
        EXPECT_EQ(out_pt, 900);     // pred_pt < cur_pt clamped to cur_pt

        // T53 (rem_inh = 1): allows +43 internal cap growth (cap 2200 -> 2243 internal -> 1721 raw)
        s.turn = 53;
        s.stats[0] = 2100;
        const std::array<float, 5> pred_t53 = {1721.0f, 1750.0f, 1530.0f, 1000.0f, 1330.0f};
        uma::detail::clamp_aux_final_panel(s, db.constants, pred_t53, 40000.0f, out_s, out_pt, "unit");
        EXPECT_EQ(out_s[0], 1721);
        EXPECT_EQ(out_s[1], 1721);
        EXPECT_EQ(out_s[2], 1521);  // 1800 + 43 = 1843 -> 1521 raw
        EXPECT_EQ(out_s[4], 1321);  // 1400 + 43 = 1443 -> 1321 raw
        EXPECT_EQ(out_pt, 32767);

        // T29 (rem_inh = 2): allows +86 internal cap growth (cap 2200 -> 2286 internal -> 1743 raw)
        s.turn = 29;
        const std::array<float, 5> pred_t29 = {1743.0f, 1800.0f, qnan, pinf, ninf};
        uma::detail::clamp_aux_final_panel(s, db.constants, pred_t29, qnan, out_s, out_pt, "unit");
        EXPECT_EQ(out_s[0], 1743);
        EXPECT_EQ(out_s[1], 1743);
        EXPECT_EQ(out_s[2], 1000);  // NaN -> lo
        EXPECT_EQ(out_s[3], 1000);  // +Inf -> lo
        EXPECT_EQ(out_s[4], 1000);  // -Inf -> lo
        EXPECT_EQ(out_pt, 900);     // NaN -> cur_pt
        EXPECT_TRUE(cap.str().find("[uma_mcts]") != std::string::npos);
    }

    // 3) Full NaN/Inf fallback coverage across all 5 MCTS NN sites
    BaseState s;
    UafExtraState e;
    Rng rng(20264601ULL);
    EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
    s.turn = 60;
    s.stats = {1800, 1200, 1400, 1100, 1200};  // raw: 1500, 1200, 1300, 1100, 1200
    s.skill_pt = 800;
    s.mandatory_race_mask = {0, 0};
    s.is_mandatory_race_turn = false;
    s.energy = 70;
    UafScenario::calculate_training(s, e, db);

    const std::array<float, 3> bad_vals = {qnan, pinf, ninf};
    for (float bv : bad_vals) {
        ScopedCerrCapture cap;
        ConfigurableMockEvaluator bad_eval;
        bad_eval.value_mu = bv;
        bad_eval.value_sigma = 0.1f;
        bad_eval.aux_final_stats = {qnan, pinf, ninf, 10.0f, 10.0f};
        bad_eval.aux_final_pt = bv;
        bad_eval.inject_bad_logit = true;

        // 3a) evaluate_leaf
        UafMcts::WorkerContext wc(101ULL);
        UafMcts::ChanceNode cn;
        const RolloutResult rl = wc.evaluate_leaf(s, e, goal, db, rng, &bad_eval, &cn);
        EXPECT_TRUE(!cn.has_cached_nn);
        EXPECT_TRUE(std::isfinite(rl.score));
        EXPECT_TRUE(std::isfinite(rl.residual_var));

        // 3b) finish_root_batch_nn
        wc.create_decision_node(s, e, goal, db, &bad_eval, nullptr, true);
        EXPECT_TRUE(!wc.d_nodes[0].has_node_value);
        EXPECT_TRUE(!wc.root_cache.has_nn_cache);

        SearchConfig cfg;
        cfg.time_budget_ms = 0;
        cfg.max_simulations = 16;
        cfg.nn_leaf_batch_size = 4;
        std::vector<float> tokens;
        std::vector<UafMcts::WorkerContext::PendingSim> sims;
        int pending_n = 0;
        wc.collect_root_batch_nn(4, s, e, goal, cfg, db, 0, tokens, pending_n, sims, &bad_eval);
        std::vector<UafEvalOutput> bout(static_cast<std::size_t>(std::max(1, pending_n)));
        const bool ok = (pending_n > 0) ? bad_eval.evaluate_batch(tokens.data(), pending_n, bout.data()) : true;
        wc.finish_root_batch_nn(sims, bout.data(), pending_n, ok, goal, db);
        for (const auto& sim : sims) {
            EXPECT_TRUE(std::isfinite(sim.res.score));
            EXPECT_TRUE(std::isfinite(sim.res.residual_var));
            if (sim.leaf_c_idx >= 0) {
                EXPECT_EQ(wc.c_nodes[sim.leaf_c_idx].pending_after_slot, -1);
                EXPECT_EQ(wc.c_nodes[sim.leaf_c_idx].pending_dec_slot, -1);
                EXPECT_TRUE(!wc.c_nodes[sim.leaf_c_idx].has_cached_nn);
            }
        }
        EXPECT_EQ(wc.d_nodes[0].total_virtual_loss, 0);

        // 3c) direct_nn_eval falls back to MCTS search when value_mu/sigma non-finite
        SearchConfig direct_cfg = cfg;
        direct_cfg.max_simulations = 0;
        const SearchResult dr = UafMcts::search_with_nn(s, e, goal, direct_cfg, db, &bad_eval);
        EXPECT_GT(dr.simulations_run, 0);
        assert_json_all_finite(serialize_search_result_for_check(dr));

        // 3d) evaluate_event_with_nn falls back to evaluate_event
        EventContext evt;
        evt.event_id = "nan_evt";
        evt.options.push_back(EventOption{
            0, "opt0",
            {EventOutcome{1.0, {15, 0, 5, 0, 0}, 10, 0, 0, 20, 0, 0, 0, 0, false, false}}
        });
        evt.options.push_back(EventOption{
            1, "opt1",
            {EventOutcome{1.0, {0, 0, 0, 0, 0}, -10, 0, 0, 0, 0, 0, 0, 0, false, false}}
        });
        const EventEvalResult er = UafMcts::evaluate_event_with_nn(s, e, evt, goal, cfg, db, &bad_eval);
        EXPECT_EQ(er.options.size(), static_cast<std::size_t>(2));
        for (const auto& opt : er.options) {
            EXPECT_TRUE(std::isfinite(opt.score_mean));
            EXPECT_TRUE(std::isfinite(opt.score_std));
            EXPECT_TRUE(std::isfinite(opt.risk_adjusted_score));
        }

        // Also test bad value_sigma with finite value_mu
        bad_eval.value_mu = 0.5f;
        bad_eval.value_sigma = bv;
        const RolloutResult rl_sig = wc.evaluate_leaf(s, e, goal, db, rng, &bad_eval, nullptr);
        EXPECT_TRUE(std::isfinite(rl_sig.score));
        EXPECT_TRUE(std::isfinite(rl_sig.residual_var));

        // Bad aux only in direct_nn_eval stays direct (sims == 0) with clamped panel
        bad_eval.value_mu = 0.5f;
        bad_eval.value_sigma = 0.1f;
        const SearchResult dr_aux = UafMcts::search_with_nn(s, e, goal, direct_cfg, db, &bad_eval);
        EXPECT_EQ(dr_aux.simulations_run, 0);
        EXPECT_TRUE(!dr_aux.candidates.empty());
        assert_json_all_finite(serialize_search_result_for_check(dr_aux));
        for (const auto& c : dr_aux.candidates) {
            EXPECT_GE(c.expected_final_stats[0], 1500.0);
            EXPECT_GE(c.expected_final_pt, 800.0);
        }

        EXPECT_TRUE(cap.str().find("[uma_mcts]") != std::string::npos);
    }
}

// 47. V014FirstBatchProtectionAndZeroSimsFallback
UMA_TEST(V014FirstBatchProtectionAndZeroSimsFallback) {
    using UafMcts = StochasticMcts<UafScenario>;
    static_assert(std::is_trivially_copyable_v<UafMcts::RootEvalCache>);
    static_assert(std::is_trivially_copyable_v<BaseState>);
    static_assert(std::is_trivially_copyable_v<UafExtraState>);
    static_assert(std::is_trivially_copyable_v<SearchConfig>);
    static_assert(std::is_trivially_copyable_v<GoalConfig>);

    const auto& db = get_db();
    const GoalConfig goal;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    BaseState s;
    UafExtraState e;
    Rng rng(20264701ULL);
    EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
    s.turn = 60;
    s.stats = {1800, 1200, 1400, 1100, 1200};
    s.skill_pt = 950;
    s.mandatory_race_mask = {0, 0};
    s.is_mandatory_race_turn = false;
    s.energy = 70;
    UafScenario::calculate_training(s, e, db);

    // 1) tid==0 first-batch deadline exemption for BOTH leaf_batch > 1 and leaf_batch == 1
    {
        ConfigurableMockEvaluator slow_eval;
        slow_eval.sleep_ms = 5;  // Exceeds time_budget_ms=1 immediately during root eval

        for (int lb : {4, 1}) {
            SearchConfig cfg;
            cfg.time_budget_ms = 1;
            cfg.max_simulations = 16;
            cfg.num_threads = 1;
            cfg.nn_leaf_batch_size = lb;
            cfg.seed = 20264702ULL;
            const SearchResult sr = UafMcts::search_with_nn(s, e, goal, cfg, db, &slow_eval);
            EXPECT_GT(sr.simulations_run, 0);
            EXPECT_TRUE(!sr.candidates.empty());
            assert_json_all_finite(serialize_search_result_for_check(sr));
        }
    }

    // 2) Direct total_sims == 0 Tier 1 fallback (root NN cache + risk_lambda != 0 LCB mode)
    {
        ScopedCerrCapture cap;
        ConfigurableMockEvaluator eval;
        eval.preferred_policy_idx = uaf_action_to_policy_index(Action{ACT_REST, 0});
        eval.aux_final_stats = {100.0f, 100.0f, 100.0f, 100.0f, 100.0f};  // Below current -> must clamp!
        eval.aux_final_pt = 100.0f;

        UafMcts::WorkerContext wc(20264703ULL);
        wc.create_decision_node(s, e, goal, db, &eval, nullptr, true);
        EXPECT_EQ(wc.sims_run, 0);
        EXPECT_TRUE(wc.root_cache.has_nn_cache);

        SearchConfig cfg;
        cfg.risk_lambda = -0.5;
        const SearchResult sr = wc.finalize_result(cfg, goal, true);
        EXPECT_EQ(sr.simulations_run, 0);
        EXPECT_EQ(sr.best_action, (Action{ACT_REST, 0}));  // NOT default train_speed!
        for (std::size_t i = 0; i < sr.candidates.size(); ++i) {
            EXPECT_NEAR(sr.candidates[i].visit_ratio, sr.candidates[i].policy_prior, 1e-12);
            EXPECT_GE(sr.candidates[i].expected_final_stats[0], 1500.0);
            EXPECT_GE(sr.candidates[i].expected_final_pt, 950.0);
            EXPECT_GT(std::abs(sr.candidates[i].score_mean), 1.0);
            if (i + 1 < sr.candidates.size()) {
                EXPECT_GE(sr.candidates[i].policy_prior, sr.candidates[i + 1].policy_prior);
            }
        }
        EXPECT_TRUE(cap.str().find("zero_sims_fallback") != std::string::npos);

        // Tier 1 -> Tier 2 cascade when cached value_mu is poisoned with NaN
        wc.root_cache.value_mu = std::numeric_limits<double>::quiet_NaN();
        const SearchResult sr_casc = wc.finalize_result(cfg, goal, true);
        EXPECT_EQ(sr_casc.simulations_run, 0);
        EXPECT_EQ(sr_casc.best_action, (Action{ACT_REST, 0}));
        EXPECT_TRUE(std::isfinite(sr_casc.candidates.front().score_mean));
        EXPECT_GT(sr_casc.candidates.front().score_mean, 0.0);
        EXPECT_GE(sr_casc.candidates.front().expected_final_stats[0], 1500.0);
    }

    // 3) Direct total_sims == 0 Tier 2 fallback (no root NN cache, PureMCTS & use_nn=true LCB, plus full rollout path)
    {
        UafMcts::WorkerContext wc(20264704ULL);
        wc.create_decision_node(s, e, goal, db, nullptr, nullptr, true);
        EXPECT_TRUE(!wc.root_cache.has_nn_cache);
        // Set explicit highest prior to ACT_TRAIN_WIT (index != 0)
        auto& root0 = wc.d_nodes[0];
        for (std::size_t i = 0; i < root0.actions.size(); ++i) {
            root0.priors[i] = (root0.actions[i] == Action{ACT_TRAIN_WIT, 0}) ? 0.8 : (0.2 / static_cast<double>(root0.actions.size() - 1));
        }
        SearchConfig cfg;
        cfg.risk_lambda = -0.5;
        const SearchResult sr_pure = wc.finalize_result(cfg, goal, false);
        EXPECT_EQ(sr_pure.simulations_run, 0);
        EXPECT_EQ(sr_pure.best_action, (Action{ACT_TRAIN_WIT, 0}));
        EXPECT_GT(sr_pure.candidates.front().score_mean, 0.0);
        EXPECT_GE(sr_pure.candidates.front().expected_final_stats[0], 1500.0);
        EXPECT_GE(sr_pure.candidates.front().expected_final_pt, 950.0);

        const SearchResult sr_roll = UafMcts::build_search_result_from_workers(
            &wc, 1, cfg, goal, true, std::chrono::steady_clock::now(), &s, &e, &db);
        EXPECT_EQ(sr_roll.simulations_run, 0);
        EXPECT_EQ(sr_roll.best_action, (Action{ACT_TRAIN_WIT, 0}));
        EXPECT_GT(sr_roll.candidates.front().score_mean, 5000.0);
        EXPECT_GE(sr_roll.candidates.front().expected_final_stats[0], 1500.0);
        EXPECT_GE(sr_roll.candidates.front().expected_final_pt, 950.0);
    }

    // 4) Legal sims == 0 boundaries: NN direct eval, PureMCTS max_sims=0, terminal T78, mandatory races T73/T75/T77
    {
        ConfigurableMockEvaluator eval;
        eval.preferred_policy_idx = uaf_action_to_policy_index(Action{ACT_REST, 0});
        eval.aux_final_stats = {100.0f, 100.0f, 100.0f, 100.0f, 100.0f};
        eval.aux_final_pt = 50.0f;
        SearchConfig direct_cfg;
        direct_cfg.max_simulations = 0;
        const SearchResult dr = UafMcts::search_with_nn(s, e, goal, direct_cfg, db, &eval);
        EXPECT_EQ(dr.simulations_run, 0);
        EXPECT_EQ(dr.best_action, (Action{ACT_REST, 0}));
        EXPECT_GE(dr.candidates.front().expected_final_stats[0], 1500.0);
        EXPECT_GE(dr.candidates.front().expected_final_pt, 950.0);

        // PureMCTS max_simulations == 0 still runs at least 1 sim
        SearchConfig pure_cfg;
        pure_cfg.max_simulations = 0;
        pure_cfg.time_budget_ms = 0;
        const SearchResult pr = UafMcts::search_with_nn(s, e, goal, pure_cfg, db, nullptr);
        EXPECT_GE(pr.simulations_run, 1);

        // Terminal T78 & mandatory race turns T73/T75/T77
        for (int t : {73, 75, 77, 78}) {
            BaseState st = s;
            UafExtraState et = e;
            st.turn = static_cast<int8_t>(t);
            st.is_mandatory_race_turn = (t < 78);
            SearchConfig cfg;
            cfg.max_simulations = 32;
            const SearchResult er = UafMcts::search_with_nn(st, et, goal, cfg, db, &eval);
            EXPECT_TRUE(er.candidates.empty());
            EXPECT_EQ(er.simulations_run, 0);
        }
    }
}

// 48. V014SyntheticOodBoundaryRegression
// Note: original live log run_20261228_003203_uaf_110501.jsonl is absent from repo;
// this test provides synthetic OOD boundary coverage per §5.2 degraded path.
UMA_TEST(V014SyntheticOodBoundaryRegression) {
    using UafMcts = StochasticMcts<UafScenario>;
    const auto& db = get_db();
    const GoalConfig goal;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    // Synthetic late-game OOD fixture: underestimated aux + cur > cap + T74->T76 + jitter
    for (int turn : {70, 74, 76}) {
        BaseState s;
        UafExtraState e;
        Rng rng(20264800ULL + static_cast<uint64_t>(turn));
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
        s.turn = static_cast<int8_t>(turn);
        s.mandatory_race_mask = {0, 0};
        s.set_mandatory_race_at(73);
        s.set_mandatory_race_at(75);
        s.set_mandatory_race_at(77);
        s.is_mandatory_race_turn = false;
        s.stat_caps = {2200, 1800, 1800, 1800, 1400};
        s.stats = {2260, 1800, 1700, 1400, 1300};  // spd > cap, sta == cap
        s.skill_pt = 2100;
        s.energy = 60;
        UafScenario::calculate_training(s, e, db);

        ConfigurableMockEvaluator ood_eval;
        ood_eval.value_mu = 0.2f;
        ood_eval.value_sigma = 0.1f;
        ood_eval.aux_final_stats = {900.0f, 900.0f, 900.0f, 900.0f, 900.0f};  // Severe drop
        ood_eval.aux_final_pt = 400.0f;                                      // Severe Pt drop
        ood_eval.sleep_ms = 2;

        SearchConfig cfg;
        cfg.time_budget_ms = 1;
        cfg.max_simulations = 16;
        cfg.max_depth = 4;
        cfg.nn_leaf_batch_size = 4;
        cfg.num_threads = 1;
        cfg.seed = 20264899ULL;

        const SearchResult sr = UafMcts::search_with_nn(s, e, goal, cfg, db, &ood_eval);
        EXPECT_GT(sr.simulations_run, 0);
        EXPECT_EQ(ood_eval.endgame_t76_items.load(), turn == 76 ? 1 : 0);
        assert_json_all_finite(serialize_search_result_for_check(sr));
        for (const auto& c : sr.candidates) {
            if (c.visits > 0) {
                for (int k = 0; k < 5; ++k) {
                    const int lo = std::min(
                        internal_to_raw_stat(static_cast<int>(s.stats[k])),
                        internal_to_raw_stat(static_cast<int>(s.stat_caps[k])));
                    const int cap_raw = internal_to_raw_stat(static_cast<int>(s.stat_caps[k]));
                    // T76 rollout can lose small amount only on training fail; NN aux must never dip below lo
                    if (turn != 76) {
                        EXPECT_GE(c.expected_final_stats[k], static_cast<double>(lo) - 20.0);
                    }
                    EXPECT_LE(c.expected_final_stats[k], static_cast<double>(cap_raw) + 1e-6);
                }
                EXPECT_GE(c.expected_final_pt, static_cast<double>(s.skill_pt) - 1e-6);
            }
        }
    }

    // Verify diagnostic log emitted when NaN aux hits direct_nn_eval
    {
        ScopedCerrCapture cap;
        BaseState s;
        UafExtraState e;
        Rng rng(20264810ULL);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
        s.turn = 70;
        s.mandatory_race_mask = {0, 0};
        s.is_mandatory_race_turn = false;
        UafScenario::calculate_training(s, e, db);
        ConfigurableMockEvaluator nan_eval;
        nan_eval.aux_final_stats[0] = std::numeric_limits<float>::quiet_NaN();
        nan_eval.aux_final_pt = std::numeric_limits<float>::infinity();
        SearchConfig cfg;
        cfg.max_simulations = 0;
        const SearchResult sr = UafMcts::search_with_nn(s, e, goal, cfg, db, &nan_eval);
        EXPECT_EQ(sr.simulations_run, 0);
        assert_json_all_finite(serialize_search_result_for_check(sr));
        EXPECT_TRUE(cap.str().find("[uma_mcts]") != std::string::npos);
    }
}

// 49. V020M0UafLevelGainYear1FlipAndDeficit
UMA_TEST(V020M0UafLevelGainYear1FlipAndDeficit) {
    const auto& db = get_db();
    const GoalConfig goal;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    auto make_board = [&](int turn, int color, int spd_lv, int sta_lv, bool all_bonded, bool yellow_activated) {
        BaseState s;
        UafExtraState e;
        Rng rng(20264901ULL);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
        s.turn = static_cast<int8_t>(turn);
        s.energy = 85;
        s.max_energy = 100;
        s.mood = 3;
        s.growth_rates = {0, 0, 0, 0, 0};
        s.mandatory_race_mask = {0, 0};
        s.is_mandatory_race_turn = false;
        for (auto& row : s.distribution) row.fill(-1);
        for (int i = 0; i < 6; ++i) {
            // Put unbonded cards in slots 0..2 (guaranteed PERSON_SUPPORT_CARD; slot 5 is Ryoka SSR).
            s.persons[i].bond = static_cast<int8_t>((all_bonded || i >= 3) ? 85 : 30);
        }
        e.consultations_left = 0;
        e.heat_buff_charges = {0, 0, 0};
        e.heat_buff_activated = {
            static_cast<int8_t>(yellow_activated ? 1 : 0),
            static_cast<int8_t>(yellow_activated ? 1 : 0),
            static_cast<int8_t>(yellow_activated ? 1 : 0)
        };
        e.last_turn_not_train = false;
        const int8_t c0 = static_cast<int8_t>(color);
        const int8_t o1 = static_cast<int8_t>((color + 1) % 3);
        const int8_t o2 = static_cast<int8_t>((color + 2) % 3);
        e.turn_colors = {c0, o1, o2, o1, o2};
        for (int c = 0; c < 3; ++c) e.sport_levels[c].fill(1);
        e.sport_levels[color] = {
            static_cast<int8_t>(spd_lv),
            static_cast<int8_t>(sta_lv),
            10, 10, 10
        };
        UafScenario::calculate_training(s, e, db);
        return std::pair<BaseState, UafExtraState>{s, e};
    };

    auto marginal_lv_weight = [&](int turn, int color, bool all_bonded, bool yellow_activated) {
        const int max_lv = db.uaf.max_sport_level;
        auto [s_lo, e_lo] = make_board(turn, color, max_lv - 4, 15, all_bonded, yellow_activated);
        auto [s_hi, e_hi] = make_board(turn, color, max_lv - 1, 15, all_bonded, yellow_activated);
        EXPECT_EQ(s_lo.train_value[STAT_SPD], s_hi.train_value[STAT_SPD]);
        EXPECT_EQ(s_lo.train_energy[STAT_SPD], s_hi.train_energy[STAT_SPD]);
        EXPECT_EQ(e_lo.train_level_gain[STAT_SPD], e_hi.train_level_gain[STAT_SPD]);
        const int step = std::max(1, db.uaf.heat_buff_level_step);
        const int d = e_lo.train_level_gain[STAT_SPD];
        EXPECT_EQ(e_lo.color_level_total[color] / step, (e_lo.color_level_total[color] + d) / step);
        EXPECT_EQ(e_hi.color_level_total[color] / step, (e_hi.color_level_total[color] + std::min(1, d)) / step);
        const int d_lo = std::min(4, d);
        const int d_hi = std::min(1, d);
        EXPECT_GT(d_lo, d_hi);
        const double sc_lo = HeuristicPolicy<UafScenario>::score_action(
            s_lo, e_lo, Action{ACT_TRAIN_SPD, 0}, goal, db);
        const double sc_hi = HeuristicPolicy<UafScenario>::score_action(
            s_hi, e_hi, Action{ACT_TRAIN_SPD, 0}, goal, db);
        return (sc_lo - sc_hi) / static_cast<double>(d_lo - d_hi);
    };

    // 1) Year 1 (turn < 24): Yellow = 6.0, Red = 4.0, Blue = 6.0
    EXPECT_NEAR(marginal_lv_weight(10, UAF_YELLOW, true, true), 6.0, 1e-6);
    EXPECT_NEAR(marginal_lv_weight(10, UAF_RED, true, true), 4.0, 1e-6);
    EXPECT_NEAR(marginal_lv_weight(10, UAF_BLUE, true, true), 6.0, 1e-6);
    EXPECT_NEAR(marginal_lv_weight(23, UAF_YELLOW, true, true), 6.0, 1e-6);
    EXPECT_NEAR(marginal_lv_weight(23, UAF_RED, true, true), 4.0, 1e-6);

    // 2) Year 2+ (turn >= 24): restore exact existing weights (Yellow = 4.0, Red/Blue = 6.0),
    //    plus Yellow = 6.0 when yellow_activated == 0 && unbonded >= 3
    EXPECT_NEAR(marginal_lv_weight(24, UAF_YELLOW, true, true), 4.0, 1e-6);
    EXPECT_NEAR(marginal_lv_weight(24, UAF_RED, true, true), 6.0, 1e-6);
    EXPECT_NEAR(marginal_lv_weight(24, UAF_BLUE, true, true), 6.0, 1e-6);
    EXPECT_NEAR(marginal_lv_weight(24, UAF_YELLOW, false, false), 6.0, 1e-6);
    EXPECT_NEAR(marginal_lv_weight(24, UAF_YELLOW, false, true), 4.0, 1e-6);

    // 3) Year-1 Heat trigger bonus with 3 unbonded cards at turn 23:
    //    Yellow trigger must not be penalized below Red trigger; at turn 24 exact existing formula returns.
    auto heat_trigger_bonus = [&](int turn, int color, bool all_bonded) {
        const int step = std::max(1, db.uaf.heat_buff_level_step);
        auto [s_t, e_t] = make_board(turn, color, 55, 14, all_bonded, false);
        const int d = e_t.train_level_gain[STAT_SPD];
        EXPECT_GE(d, 2);
        const int sta_trig = 14 + (step - 1 - (e_t.color_level_total[color] % step));
        const int sta_notrig = sta_trig - (d + 1);
        EXPECT_GE(sta_notrig, 1);
        auto [s_trig, e_trig] = make_board(turn, color, 55, sta_trig, all_bonded, false);
        auto [s_no, e_no] = make_board(turn, color, 55, sta_notrig, all_bonded, false);
        EXPECT_EQ(s_trig.train_value[STAT_SPD], s_no.train_value[STAT_SPD]);
        EXPECT_EQ(s_trig.train_energy[STAT_SPD], s_no.train_energy[STAT_SPD]);
        EXPECT_EQ(e_trig.train_level_gain[STAT_SPD], e_no.train_level_gain[STAT_SPD]);
        EXPECT_GT((e_trig.color_level_total[color] + d) / step, e_trig.color_level_total[color] / step);
        EXPECT_EQ((e_no.color_level_total[color] + d) / step, e_no.color_level_total[color] / step);
        const double sc_trig = HeuristicPolicy<UafScenario>::score_action(
            s_trig, e_trig, Action{ACT_TRAIN_SPD, 0}, goal, db);
        const double sc_no = HeuristicPolicy<UafScenario>::score_action(
            s_no, e_no, Action{ACT_TRAIN_SPD, 0}, goal, db);
        return sc_trig - sc_no;
    };

    const double y_trig_t23 = heat_trigger_bonus(23, UAF_YELLOW, false);
    const double r_trig_t23 = heat_trigger_bonus(23, UAF_RED, false);
    EXPECT_GE(y_trig_t23, r_trig_t23 - 1e-6);

    const double y_trig_t24 = heat_trigger_bonus(24, UAF_YELLOW, false);
    const double r_trig_t24 = heat_trigger_bonus(24, UAF_RED, false);
    EXPECT_LT(y_trig_t24, r_trig_t24 - 1.0);

    // 4) Year-1 competition deficit penalty (lv < target_lv = 10) remains protected even for Red (base_lv_w = 4.0)
    auto [s_def7, e_def7] = make_board(23, UAF_RED, 7, 15, true, true);
    auto [s_def9, e_def9] = make_board(23, UAF_RED, 9, 15, true, true);
    EXPECT_EQ(s_def7.train_value[STAT_SPD], s_def9.train_value[STAT_SPD]);
    EXPECT_EQ(s_def7.train_energy[STAT_SPD], s_def9.train_energy[STAT_SPD]);
    EXPECT_EQ(e_def7.train_level_gain[STAT_SPD], e_def9.train_level_gain[STAT_SPD]);
    const int d_def = e_def7.train_level_gain[STAT_SPD];
    EXPECT_GE(7 + d_def, 10);
    const double sc_def7 = HeuristicPolicy<UafScenario>::score_action(
        s_def7, e_def7, Action{ACT_TRAIN_SPD, 0}, goal, db);
    const double sc_def9 = HeuristicPolicy<UafScenario>::score_action(
        s_def9, e_def9, Action{ACT_TRAIN_SPD, 0}, goal, db);
    // At turn 23, rem_turn = 0 => f1 = 1.0, kTargetFactor = 100.0.
    // Crossing Lv10 from Lv7 removes strictly more deficit penalty than starting at Lv9.
    auto t1_pen = [](int lv) -> double {
        return (lv < 10) ? (-100.0 * (static_cast<double>(10 - lv) + 8.0)) : 0.0;
    };
    const double expected_def_diff =
        (t1_pen(7 + d_def) - t1_pen(7)) - (t1_pen(9 + d_def) - t1_pen(9));
    EXPECT_GT(expected_def_diff, 150.0);
    EXPECT_NEAR(sc_def7 - sc_def9, expected_def_diff, 1e-6);
}

// 50. V020M0OptionalRaceBiasAffectsRootSearch
UMA_TEST(V020M0OptionalRaceBiasAffectsRootSearch) {
    using UafMcts = StochasticMcts<UafScenario>;
    static_assert(std::is_trivially_copyable_v<BaseState>);
    static_assert(std::is_trivially_copyable_v<UafExtraState>);
    static_assert(std::is_trivially_copyable_v<SearchConfig>);
    static_assert(std::is_trivially_copyable_v<GoalConfig>);

    const auto& db = get_db();
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    BaseState s;
    UafExtraState e;
    Rng rng(20265001ULL);
    EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
    s.turn = 20;
    s.energy = 80;
    s.mandatory_race_mask = {0, 0};
    s.is_mandatory_race_turn = false;
    e.consultations_left = 0;
    UafScenario::calculate_training(s, e, db);

    UafScenario::ActionList legal;
    UafScenario::legal_actions(s, e, db, legal);
    Action race_act{};
    bool has_race = false;
    for (std::size_t i = 0; i < legal.size(); ++i) {
        if (legal[i].kind == ACT_RACE) {
            race_act = legal[i];
            has_race = true;
            break;
        }
    }
    EXPECT_TRUE(has_race);

    auto sum_race_visits = [](const SearchResult& sr) {
        int total = 0;
        for (const auto& c : sr.candidates) {
            if (c.action.kind == ACT_RACE) total += c.visits;
        }
        return total;
    };

    const GoalConfig base_goal;
    const double denorm_mu = uaf_denormalize_score(0.2f, base_goal);

    for (int leaf_batch : {4, 1}) {
        SearchConfig cfg;
        cfg.time_budget_ms = 0;
        cfg.max_simulations = 128;
        cfg.max_depth = 1;
        cfg.num_threads = 1;
        cfg.nn_leaf_batch_size = leaf_batch;
        cfg.root_select_by_visits = 1;
        cfg.risk_lambda = 0.0;
        cfg.seed = 20265002ULL;

        ConfigurableMockEvaluator uniform_eval;
        uniform_eval.preferred_policy_idx = -1;
        uniform_eval.value_mu = 0.2f;
        uniform_eval.value_sigma = 0.1f;

        // 1) bias == 0.0 must be deterministic and leave raw scores untouched
        GoalConfig g0 = base_goal;
        g0.optional_race_bias = 0.0;
        const SearchResult sr0_a = UafMcts::search_with_nn(s, e, g0, cfg, db, &uniform_eval);
        const SearchResult sr0_b = UafMcts::search_with_nn(s, e, g0, cfg, db, &uniform_eval);
        EXPECT_EQ(sr0_a.best_action, sr0_b.best_action);
        EXPECT_EQ(sr0_a.candidates.size(), sr0_b.candidates.size());
        for (std::size_t i = 0; i < sr0_a.candidates.size(); ++i) {
            EXPECT_EQ(sr0_a.candidates[i].action, sr0_b.candidates[i].action);
            EXPECT_EQ(sr0_a.candidates[i].visits, sr0_b.candidates[i].visits);
            EXPECT_NEAR(sr0_a.candidates[i].score_mean, sr0_b.candidates[i].score_mean, 1e-12);
            if (sr0_a.candidates[i].visits > 0) {
                EXPECT_NEAR(sr0_a.candidates[i].score_mean, denorm_mu, 1e-6);
            }
        }

        // 2) Realistic UI bias range (-200 / 0 / +100) shifts root visit allocation & action selection
        GoalConfig g_neg = base_goal;
        g_neg.optional_race_bias = -200.0;
        GoalConfig g_pos = base_goal;
        g_pos.optional_race_bias = 100.0;
        const SearchResult sr_neg = UafMcts::search_with_nn(s, e, g_neg, cfg, db, &uniform_eval);
        const SearchResult sr_pos = UafMcts::search_with_nn(s, e, g_pos, cfg, db, &uniform_eval);

        const int v_neg = sum_race_visits(sr_neg);
        const int v_zero = sum_race_visits(sr0_a);
        const int v_pos = sum_race_visits(sr_pos);
        EXPECT_LT(v_neg, v_zero);
        EXPECT_LT(v_zero, v_pos);
        EXPECT_EQ(sr_pos.best_action.kind, ACT_RACE);
        EXPECT_TRUE(sr_neg.best_action.kind != ACT_RACE);

        // Verify exact bias applied once (no double counting) to ACT_RACE score_mean & risk_adjusted_score
        for (const auto& c : sr_pos.candidates) {
            if (c.visits <= 0) continue;
            const double expected = (c.action.kind == ACT_RACE) ? (denorm_mu + 100.0) : denorm_mu;
            EXPECT_NEAR(c.score_mean, expected, 1e-6);
            EXPECT_NEAR(c.risk_adjusted_score, expected, 1e-6);
        }
        for (const auto& c : sr_neg.candidates) {
            if (c.visits <= 0) continue;
            const double expected = (c.action.kind == ACT_RACE) ? (denorm_mu - 200.0) : denorm_mu;
            EXPECT_NEAR(c.score_mean, expected, 1e-6);
            EXPECT_NEAR(c.risk_adjusted_score, expected, 1e-6);
        }

        // 3) Strong bias overrides opposing NN policy prior under root_select_by_visits = 1 && risk_lambda == 0
        ConfigurableMockEvaluator rest_prior_eval;
        rest_prior_eval.preferred_policy_idx = uaf_action_to_policy_index(Action{ACT_REST, 0});
        rest_prior_eval.value_mu = 0.2f;
        rest_prior_eval.value_sigma = 0.1f;
        GoalConfig g_big_pos = base_goal;
        g_big_pos.optional_race_bias = 5000.0;
        const SearchResult sr_big_pos = UafMcts::search_with_nn(s, e, g_big_pos, cfg, db, &rest_prior_eval);
        EXPECT_EQ(sr_big_pos.best_action.kind, ACT_RACE);

        ConfigurableMockEvaluator race_prior_eval;
        race_prior_eval.preferred_policy_idx = uaf_action_to_policy_index(race_act);
        race_prior_eval.value_mu = 0.2f;
        race_prior_eval.value_sigma = 0.1f;
        GoalConfig g_big_neg = base_goal;
        g_big_neg.optional_race_bias = -5000.0;
        const SearchResult sr_big_neg = UafMcts::search_with_nn(s, e, g_big_neg, cfg, db, &race_prior_eval);
        EXPECT_TRUE(sr_big_neg.best_action.kind != ACT_RACE);
        for (const auto& c : sr_big_neg.candidates) {
            if (c.action.kind == ACT_RACE && c.visits == 0) {
                EXPECT_NEAR(c.score_mean, 0.0, 1e-12);
                EXPECT_NEAR(c.risk_adjusted_score, 0.0, 1e-12);
            }
        }
        // Also explicitly verify the unvisited-0 invariant for any zero-visit ACT_RACE candidate.
        for (const auto& c : sr_big_pos.candidates) {
            if (c.action.kind == ACT_RACE && c.visits == 0) {
                EXPECT_NEAR(c.score_mean, 0.0, 1e-12);
                EXPECT_NEAR(c.risk_adjusted_score, 0.0, 1e-12);
            } else if (c.action.kind == ACT_RACE) {
                EXPECT_NEAR(c.score_mean, denorm_mu + 5000.0, 1e-6);
                EXPECT_NEAR(c.risk_adjusted_score, denorm_mu + 5000.0, 1e-6);
            }
        }
    }
}

// 51. V020M1ObsMaskAndEstimator
UMA_TEST(V020M1ObsMaskAndEstimator) {
    static_assert(std::is_trivially_copyable_v<BaseState>);
    const auto& db = get_db();
    const CoreConstants& c = db.constants;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    // Every uma in data/umas.json must have at least one B+ distance aptitude without silent 0->0x0F fallback
    for (const auto& [uid, uma_data] : db.umas) {
        (void)uma_data;
        BaseState s_tmp;
        UafExtraState e_tmp;
        Rng r(42);
        EXPECT_TRUE(init_uaf_game(s_tmp, e_tmp, db, r, uid, 3, deck, lbs));
        EXPECT_NE(s_tmp.distance_apt_mask, static_cast<uint8_t>(0));
        EXPECT_EQ(s_tmp.obs_mask, static_cast<uint8_t>(OBS_ALL));
    }

    // §5.3 deterministic estimator checks (3★ turf, 2★ dirt, fanfest director known vs unknown)
    {
        BaseState s{};
        s.uma_stars = 3;
        s.is_dirt_uma = false;
        s.obs_mask = OBS_DIRECTOR_BOND;
        s.fans = 130000;
        s.persons[6].bond = 59;

        s.turn = 49;  // closed boundary: not yet upgraded
        auto e49 = estimate_unique_skill_and_score(s, c);
        EXPECT_EQ(e49.unique_skill_level, 1);
        EXPECT_EQ(e49.skill_score, 170);

        s.turn = 50;  // Valentine passed
        auto e50 = estimate_unique_skill_and_score(s, c);
        EXPECT_EQ(e50.unique_skill_level, 2);
        EXPECT_EQ(e50.skill_score, 340);

        s.turn = 54;  // FanFest passed, known director bond 59 < 60 -> NOT upgraded
        auto e54_low = estimate_unique_skill_and_score(s, c);
        EXPECT_EQ(e54_low.unique_skill_level, 2);
        EXPECT_EQ(e54_low.skill_score, 340);

        s.persons[6].bond = 60;
        auto e54_ok = estimate_unique_skill_and_score(s, c);
        EXPECT_EQ(e54_ok.unique_skill_level, 3);
        EXPECT_EQ(e54_ok.skill_score, 510);

        s.persons[6].bond = 0;
        s.obs_mask = OBS_NONE;  // unknown director assumes dir_ok=true
        auto e54_unk = estimate_unique_skill_and_score(s, c);
        EXPECT_EQ(e54_unk.unique_skill_level, 3);
        EXPECT_EQ(e54_unk.skill_score, 510);

        s.turn = 71;  // Christmas passed too
        auto e71 = estimate_unique_skill_and_score(s, c);
        EXPECT_EQ(e71.unique_skill_level, 4);
        EXPECT_EQ(e71.skill_score, 680);

        // 2-star dirt uma (base = 120 * 2 = 240, step = 120)
        s.uma_stars = 2;
        s.is_dirt_uma = true;
        s.fans = 85000;
        auto e_dirt = estimate_unique_skill_and_score(s, c);
        EXPECT_EQ(e_dirt.unique_skill_level, 4);
        EXPECT_EQ(e_dirt.skill_score, 240 + 3 * 120);
    }

    // Live build_uaf_state_from_json: T55 unobserved refreshes Lv3/510, keeps obs_mask=0, sets NPC physical prior
    {
        nlohmann::json req = make_sample_uaf_turn_req();
        req["protocol_version"] = "2.2";
        req["state"]["turn"] = 55;
        req["state"]["fans"] = 80000;
        BaseState s;
        UafExtraState e;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.obs_mask, static_cast<uint8_t>(OBS_NONE));
        EXPECT_EQ(s.persons[6].bond, static_cast<int8_t>(66));  // clamp(int(55*1.2), 0, 80)
        EXPECT_EQ(s.persons[7].bond, static_cast<int8_t>(66));
        EXPECT_EQ(s.unique_skill_level, static_cast<int8_t>(3));
        EXPECT_EQ(s.skill_score, static_cast<int16_t>(510));

        GoalConfig goal;
        std::array<float, kUafInputFloats> tok{};
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok));
        const float* t12 = tok.data() + kUafV1NumTokens * kUafTokenDim;
        EXPECT_NEAR(t12[2], 510.0f / 1200.0f, 1e-5);
        EXPECT_NEAR(t12[3], 3.0f / 4.0f, 1e-5);
        EXPECT_NEAR(t12[36], -1.0f, 1e-6);  // unknown director bond
        EXPECT_NEAR(t12[37], 0.0f, 1e-6);   // fanfest passed (55 > 53) -> fixed 0.0f even when unknown
        EXPECT_NEAR(t12[38], -1.0f, 1e-6);  // unknown reporter bond
        EXPECT_NEAR(t12[39], -1.0f, 1e-6);  // unknown reporter finale tier
        EXPECT_NEAR(t12[41], 0.0f, 1e-6);   // fanfest window inactive

        // At T45 (fanfest active) with unknown director -> slot 37 must be -1.0f while MCTS prior is 54
        req["state"]["turn"] = 45;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.persons[6].bond, static_cast<int8_t>(54));
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok));
        EXPECT_NEAR(t12[36], -1.0f, 1e-6);
        EXPECT_NEAR(t12[37], -1.0f, 1e-6);
        EXPECT_NEAR(t12[41], 1.0f, 1e-6);

        // Known director_bond=40 & reporter_bond=65 sets bits & encodes normalized values
        req["state"]["director_bond"] = 40;
        req["state"]["director_bond_known"] = true;
        req["state"]["reporter_bond"] = 65;
        req["state"]["reporter_bond_known"] = true;
        req["state"]["unique_skill_level"] = 2;
        req["state"]["unique_skill_observed"] = true;
        req["state"]["skill_score"] = 340;
        req["state"]["skill_score_observed"] = true;
        EXPECT_TRUE(build_uaf_state_from_json(req, db, s, e));
        EXPECT_EQ(s.obs_mask, static_cast<uint8_t>(OBS_ALL));
        EXPECT_EQ(s.persons[6].bond, static_cast<int8_t>(40));
        EXPECT_EQ(s.persons[7].bond, static_cast<int8_t>(65));
        EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok));
        EXPECT_NEAR(t12[2], 340.0f / 1200.0f, 1e-5);
        EXPECT_NEAR(t12[3], 2.0f / 4.0f, 1e-5);
        EXPECT_NEAR(t12[36], 0.40f, 1e-5);
        EXPECT_NEAR(t12[37], 20.0f / 60.0f, 1e-5);
        EXPECT_NEAR(t12[38], 0.65f, 1e-5);
        EXPECT_NEAR(t12[39], 2.0f / 3.0f, 1e-5);  // bond 65 -> tier 2
    }
}

// 52. V020M1Token12ContractAndV1Parity
UMA_TEST(V020M1Token12ContractAndV1Parity) {
    const auto& db = get_db();
    const CoreConstants& c = db.constants;
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    BaseState s;
    UafExtraState e;
    Rng rng(20265201ULL);
    const std::array<int, 5> blue = {0, 0, 18, 0, 0};
    const std::array<int16_t, 6> extra_inh = {40, 20, 60, 10, 10, 120};
    EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 4, deck, lbs, blue, extra_inh));
    s.turn = 29;  // inh[0]==29 -> both triggers left; rem_inh_count=2
    s.mandatory_race_mask = {0, 0};
    s.set_mandatory_race_at(30);
    s.set_mandatory_race_at(73);
    s.set_mandatory_race_at(75);
    s.set_mandatory_race_at(77);
    s.is_mandatory_race_turn = false;
    s.stat_caps[STAT_POW] = 2780;  // 2800 - 2780 = 20 effective cap gain (not 2*18*2=72!)
    s.stat_caps[STAT_SPD] = 2200;
    s.fans = 35000;
    s.persons[6].bond = 20;
    s.persons[7].bond = 80;
    e.have_lose = true;
    e.win_history_mask[0] = static_cast<uint16_t>((1u << 12) - 1u);  // exactly 12 wins
    e.sport_levels[0].fill(20);  // sum 100
    e.sport_levels[1].fill(40);  // sum 200
    e.sport_levels[2].fill(60);  // sum 300 -> total 600 -> gap 600/1200 = 0.5
    UafScenario::calculate_training(s, e, db);

    GoalConfig goal;
    std::array<float, kUafInputFloats> tok_dec{};
    std::array<float, kUafInputFloats> tok_after{};
    EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok_dec, false));
    EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok_after, true));
    // Tokens 0..11 with is_afterstate=true must be bit-for-bit identical to encode(false) + §7.4 afterstate mask
    std::array<float, kUafInputFloats> tok_dec_masked = tok_dec;
    uaf_apply_afterstate_mask(tok_dec_masked);
    for (int i = 0; i < kUafV1InputFloats; ++i) {
        EXPECT_EQ(tok_dec_masked[i], tok_after[i]);
    }
    const float* t12 = tok_dec.data() + kUafV1NumTokens * kUafTokenDim;
    EXPECT_NEAR(t12[0], 0.0f, 1e-6);
    EXPECT_NEAR(tok_after[kUafV1NumTokens * kUafTokenDim + 0], 1.0f, 1e-6);
    EXPECT_NEAR(t12[1], 4.0f / 5.0f, 1e-6);
    EXPECT_NEAR(t12[4], 0.0f, 1e-6);  // Special Week is turf
    EXPECT_NEAR(t12[5], 0.0f, 1e-6);
    EXPECT_NEAR(t12[6], 0.0f, 1e-6);
    EXPECT_NEAR(t12[7], 1.0f, 1e-6);  // med
    EXPECT_NEAR(t12[8], 1.0f, 1e-6);  // long
    EXPECT_NEAR(t12[9], 1.0f, 1e-6);  // next turn 30 is mandatory
    EXPECT_NEAR(t12[10], 4.0f / 18.0f, 1e-5);
    EXPECT_NEAR(t12[11], static_cast<float>(78 - 29 - 4) / 78.0f, 1e-5);
    EXPECT_NEAR(t12[12], 1.0f / 12.0f, 1e-5);
    EXPECT_NEAR(t12[13], 1.0f, 1e-6);  // turn 29 <= 29
    EXPECT_NEAR(t12[14], 1.0f, 1e-6);  // turn 29 <= 53
    EXPECT_NEAR(t12[17], 18.0f / 18.0f, 1e-6);
    EXPECT_NEAR(t12[22], (2.0f * 18.0f * c.inheritance_turn_stat_per_blue) / 250.0f, 1e-5);
    EXPECT_NEAR(t12[27], 20.0f / 80.0f, 1e-5);  // 2800-clamped effective cap gain!
    EXPECT_NEAR(t12[30], (2.0f * 40.0f) / 200.0f, 1e-5);
    EXPECT_NEAR(t12[35], (2.0f * 120.0f) / 400.0f, 1e-5);
    EXPECT_NEAR(t12[36], 0.20f, 1e-5);
    EXPECT_NEAR(t12[37], 40.0f / 60.0f, 1e-5);
    EXPECT_NEAR(t12[38], 0.80f, 1e-5);
    EXPECT_NEAR(t12[39], 1.0f, 1e-6);   // bond 80 -> tier 3/3
    EXPECT_NEAR(t12[40], (60000.0f - 35000.0f) / 100000.0f, 1e-5);
    EXPECT_NEAR(t12[41], 1.0f, 1e-6);
    EXPECT_NEAR(t12[42], std::clamp(static_cast<float>(s.race_bonus_sum) / 100.0f, 0.0f, 2.0f), 1e-5);
    EXPECT_NEAR(t12[43], std::clamp(static_cast<float>(s.fan_bonus_sum) / 100.0f, 0.0f, 2.0f), 1e-5);
    EXPECT_NEAR(t12[44], 0.0f, 1e-6);   // have_lose == true
    EXPECT_NEAR(t12[45], 1.0f, 1e-6);   // 12 wins >= 12 -> all_12_alive == 1
    EXPECT_NEAR(t12[46], 600.0f / 1200.0f, 1e-5);

    // 11 wins -> all_12_alive == 0; turn 78 (no mandatory races left) -> slot 12 == 1.0f
    e.win_history_mask[0] = static_cast<uint16_t>((1u << 11) - 1u);
    s.turn = 54;
    s.mandatory_race_mask = {0, 0};
    EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok_dec));
    EXPECT_NEAR(t12[12], 1.0f, 1e-6);   // no future mandatory race -> 1.0f
    EXPECT_NEAR(t12[13], 0.0f, 1e-6);
    EXPECT_NEAR(t12[14], 0.0f, 1e-6);
    EXPECT_NEAR(t12[22], 0.0f, 1e-6);
    EXPECT_NEAR(t12[27], 0.0f, 1e-6);
    EXPECT_NEAR(t12[30], 0.0f, 1e-6);
    EXPECT_NEAR(t12[35], 0.0f, 1e-6);
    EXPECT_NEAR(t12[45], 0.0f, 1e-6);

    // Slot 47 (best_opt_race_tier): 0 during summer camp / mandatory / <13 / >=72; matches grade on optional turns
    s.is_mandatory_race_turn = false;
    s.turn = 36;  // summer camp
    EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok_dec));
    EXPECT_NEAR(t12[47], 0.0f, 1e-6);
    s.turn = 12;
    EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok_dec));
    EXPECT_NEAR(t12[47], 0.0f, 1e-6);
    s.turn = 72;
    EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok_dec));
    EXPECT_NEAR(t12[47], 0.0f, 1e-6);
    s.turn = 22;
    s.fans = 50000;
    s.is_mandatory_race_turn = true;
    EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok_dec));
    EXPECT_NEAR(t12[47], 0.0f, 1e-6);
    s.is_mandatory_race_turn = false;
    EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok_dec));
    const int best_r = db.best_race_index_at_turn(22, 50000, s.is_dirt_uma, s.distance_apt_mask);
    EXPECT_GE(best_r, 0);
    if (best_r >= 0) {
        const std::string& g = db.races[best_r].grade_name;
        const float exp_tier = (g == "G1") ? 1.0f : (g == "G2") ? 0.75f : (g == "G3") ? 0.60f : (g == "OP") ? 0.40f : 0.25f;
        EXPECT_NEAR(t12[47], exp_tier, 1e-6);
    }
}

// 53. V020M1ProtocolV22ValidationAndCalibrator
UMA_TEST(V020M1ProtocolV22ValidationAndCalibrator) {
    const auto& db = get_db();
    EngineRegistry reg;
    register_ura_engine(reg);
    register_uaf_engine(reg);
    HttpServer server(db, reg, {"127.0.0.1", 0, "balanced"});

    auto post_turn = [&](const nlohmann::json& j) {
        return server.handle_http_request(
            HttpRequest{"POST", "/api/v1/infer/turn", "/api/v1/infer/turn", {}, j.dump()});
    };
    auto post_event = [&](const nlohmann::json& j) {
        return server.handle_http_request(
            HttpRequest{"POST", "/api/v1/infer/event", "/api/v1/infer/event", {}, j.dump()});
    };

    // v2.1 backward compatibility & v2.2 acceptance
    {
        nlohmann::json r21 = make_sample_uaf_turn_req();
        r21["protocol_version"] = "2.1";
        EXPECT_EQ(post_turn(r21).status_code, 200);

        nlohmann::json r22 = make_sample_uaf_turn_req();
        r22["protocol_version"] = "2.2";
        r22["uma"]["inheritance_blue"] = {0, 0, 18, 0, 0};
        EXPECT_EQ(post_turn(r22).status_code, 200);

        BaseState s_v21, s_v22;
        UafExtraState e_v21, e_v22;
        EXPECT_TRUE(build_uaf_state_from_json(r21, db, s_v21, e_v21));
        EXPECT_TRUE(build_uaf_state_from_json(r22, db, s_v22, e_v22));
        EXPECT_EQ(s_v21.inheritance_blue[STAT_SPD], 9);
        EXPECT_EQ(s_v21.inheritance_blue[STAT_POW], 9);
        EXPECT_EQ(s_v22.inheritance_blue[STAT_SPD], 0);
        EXPECT_EQ(s_v22.inheritance_blue[STAT_POW], 18);

        // Unsupported protocol version rejected with 400
        nlohmann::json r_bad = r22;
        r_bad["protocol_version"] = "1.0";
        EXPECT_EQ(post_turn(r_bad).status_code, 400);
    }

    // inheritance_blue HTTP 400 checks
    {
        nlohmann::json r = make_sample_uaf_turn_req();
        r["protocol_version"] = "2.2";
        r["uma"]["inheritance_blue"] = {9, 9, 1, 0, 0};  // sum=19 > 18
        EXPECT_EQ(post_turn(r).status_code, 400);
        r["uma"]["inheritance_blue"] = {19, 0, 0, 0, 0};  // > 18
        EXPECT_EQ(post_turn(r).status_code, 400);
        r["uma"]["inheritance_blue"] = {-1, 0, 0, 0, 0};  // < 0
        EXPECT_EQ(post_turn(r).status_code, 400);
        r["uma"]["inheritance_blue"] = {9, 0, 9, 0};      // len != 5
        EXPECT_EQ(post_turn(r).status_code, 400);
        r["uma"]["inheritance_blue"] = {4294967296ULL, 0, 0, 0, 0};  // >32-bit wrap guard
        EXPECT_EQ(post_turn(r).status_code, 400);
        r["uma"]["inheritance_blue"] = {std::numeric_limits<uint64_t>::max(), 0, 0, 0, 0};
        EXPECT_EQ(post_turn(r).status_code, 400);
    }

    // director_bond / reporter_bond / unique_skill_level / skill_score HTTP 400 checks
    {
        nlohmann::json r = make_sample_uaf_turn_req();
        r["protocol_version"] = "2.2";
        r["state"]["director_bond_known"] = true;
        EXPECT_EQ(post_turn(r).status_code, 400);  // missing bond when known=true
        r["state"]["director_bond"] = 101;
        EXPECT_EQ(post_turn(r).status_code, 400);
        r["state"]["director_bond"] = 4294967346ULL;  // wraps to 50 if truncated to int32
        EXPECT_EQ(post_turn(r).status_code, 400);
        r["state"]["director_bond"] = 50;
        r["state"]["reporter_bond_known"] = false;
        r["state"]["reporter_bond"] = nullptr;
        EXPECT_EQ(post_turn(r).status_code, 200);

        r["state"]["unique_skill_observed"] = true;
        r["state"]["unique_skill_level"] = 5;  // > 4
        EXPECT_EQ(post_turn(r).status_code, 400);
        r["state"]["unique_skill_level"] = 2;
        r["state"]["skill_score_observed"] = true;
        r["state"]["skill_score"] = -1;
        EXPECT_EQ(post_turn(r).status_code, 400);
    }

    // event_context.event_phase validation, null-safety & default
    {
        nlohmann::json ev = make_sample_uaf_turn_req();
        ev["protocol_version"] = "2.2";
        ev["event_context"] = {
            {"event_id", "phase_evt"},
            {"event_phase", "pre_deal"},
            {"options", {
                {{"index", 0}, {"label", "A"}, {"outcomes", {{{"prob", 1.0}, {"stats", {10, 0, 0, 0, 0}}}}}}
            }}
        };
        EXPECT_EQ(post_event(ev).status_code, 200);
        ev["event_context"]["event_phase"] = "post_deal";
        EXPECT_EQ(post_event(ev).status_code, 200);
        ev["event_context"]["event_phase"] = nullptr;  // must NOT throw type_error.302
        EXPECT_EQ(post_event(ev).status_code, 200);
        ev["event_context"]["event_phase"] = "mid_deal";
        EXPECT_EQ(post_event(ev).status_code, 400);
    }

    // Calibrator parses uma.inheritance_blue and rejects invalid sum / >32-bit wrap
    {
        const nlohmann::json cal_doc = {
            {"tolerance_stat", 1},
            {"samples", {{
                {"sample_id", "inh_check"},
                {"scenario", "uaf"},
                {"uma", {{"uma_id", 100101}, {"uma_stars", 3}, {"inheritance_blue", {0, 0, 18, 0, 0}}}},
                {"state", {{"turn", 1}, {"stats", {300, 300, 300, 300, 300}}}},
                {"expected_trainings", nlohmann::json::array()}
            }}}
        };
        CalibrationReport rep;
        std::string err;
        EXPECT_TRUE(Calibrator::run_from_json(cal_doc, db, rep, &err));

        nlohmann::json bad_cal = cal_doc;
        bad_cal["samples"][0]["uma"]["inheritance_blue"] = {10, 10, 0, 0, 0};
        EXPECT_TRUE(!Calibrator::run_from_json(bad_cal, db, rep, &err));
        bad_cal["samples"][0]["uma"]["inheritance_blue"] = {4294967297ULL, 0, 0, 0, 0};
        EXPECT_TRUE(!Calibrator::run_from_json(bad_cal, db, rep, &err));
    }
}

// 54. V020M1DualStrideAndResidualAux
UMA_TEST(V020M1DualStrideAndResidualAux) {
    const auto& db = get_db();
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    // 1) Residual aux decoder uses tok[7+k][28]*2000 & tok[0][6]*4000 and preserves P0.2 non-finite values
    {
        ScopedCerrCapture cap;
        std::array<float, kUafInputFloats> tok{};
        tok[6] = 800.0f / 4000.0f;
        for (int k = 0; k < 5; ++k) {
            tok[(7 + k) * kUafTokenDim + 28] = (500.0f + 100.0f * k) / 2000.0f;
        }
        std::array<float, kUafPolicySize> logits{};
        const std::array<float, 2> val = {0.1f, -1.0f};
        const std::array<float, 6> aux_res = {0.5f, -0.2f, 0.25f, std::numeric_limits<float>::quiet_NaN(), 0.1f, 0.5f};
        UafEvalOutput out{};
        decode_uaf_eval_outputs(
            logits.data(), val.data(), aux_res.data(), 1, &out,
            UafAuxMode::Residual, tok.data(), kUafInputFloats);
        EXPECT_NEAR(out.aux_final_stats[0], 1000.0f, 1e-4);  // 500 + 0.5*1000
        EXPECT_NEAR(out.aux_final_stats[1], 600.0f, 1e-4);   // 600 + max(0,-200)
        EXPECT_NEAR(out.aux_final_stats[2], 950.0f, 1e-4);   // 700 + 250
        EXPECT_TRUE(std::isnan(out.aux_final_stats[3]));     // NaN preserved
        EXPECT_NEAR(out.aux_final_stats[4], 1000.0f, 1e-4);  // 900 + 100
        EXPECT_NEAR(out.aux_final_pt, 1800.0f, 1e-4);        // 800 + 0.5*2000

        // Null tokens_batch under Residual fails safe to NaN instead of mis-decoding
        decode_uaf_eval_outputs(
            logits.data(), val.data(), aux_res.data(), 1, &out,
            UafAuxMode::Residual, nullptr, 0);
        EXPECT_TRUE(std::isnan(out.aux_final_stats[0]));
        EXPECT_TRUE(std::isnan(out.aux_final_pt));
        EXPECT_TRUE(cap.str().find("[uma_onnx]") != std::string::npos);
    }

    // 2) batch > 1 end-to-end 12-token mock evaluator wrapped in AsyncBatchedUafEvaluator + batched MCTS
    {
        class V1StrideMockEval final : public IUafEvaluator {
        public:
            mutable std::atomic<int> max_batch{0};
            mutable std::atomic<int> calls{0};
            int num_tokens() const noexcept override { return kUafV1NumTokens; }
            bool supports_afterstate() const noexcept override { return false; }
            UafAuxMode aux_mode() const noexcept override { return UafAuxMode::Absolute; }
            std::string_view backend_name() const noexcept override { return "v1_12tok_mock"; }
            bool is_ready() const noexcept override { return true; }
            bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const override {
                calls.fetch_add(1, std::memory_order_relaxed);
                int prev = max_batch.load(std::memory_order_relaxed);
                while (batch_size > prev && !max_batch.compare_exchange_weak(prev, batch_size)) {}
                for (int b = 0; b < batch_size; ++b) {
                    const float* row = tokens_batch + static_cast<std::size_t>(b) * kUafV1InputFloats;
                    out_batch[b].policy_logits.fill(0.0f);
                    out_batch[b].policy_logits[0] = 3.0f;
                    out_batch[b].value_mu = row[0] + row[1];  // turn/78 + spd/cap
                    out_batch[b].value_sigma = 0.1f;
                    out_batch[b].aux_final_stats = {1600.0f, 1100.0f, 1200.0f, 1100.0f, 1150.0f};
                    out_batch[b].aux_final_pt = 2500.0f;
                }
                return true;
            }
        };

        auto v1_mock = std::make_shared<V1StrideMockEval>();
        AsyncBatchedUafEvaluator batched(v1_mock, BatchedEvalConfig{16, 2000});
        EXPECT_EQ(batched.num_tokens(), 12);
        EXPECT_EQ(batched.eval_stride(), 576);
        EXPECT_TRUE(!batched.supports_afterstate());
        EXPECT_EQ(batched.aux_mode(), UafAuxMode::Absolute);

        // Concurrent batch > 1 stride verification
        constexpr int kThreads = 6;
        std::vector<std::thread> ths;
        std::vector<float> got(kThreads, 0.0f);
        for (int t = 0; t < kThreads; ++t) {
            ths.emplace_back([&, t]() {
                std::array<float, kUafV1InputFloats> row{};
                row[0] = 0.1f * static_cast<float>(t);
                row[1] = 0.25f;
                UafEvalOutput o{};
                EXPECT_TRUE(batched.evaluate_batch(row.data(), 1, &o));
                got[t] = o.value_mu;
            });
        }
        for (auto& th : ths) th.join();
        for (int t = 0; t < kThreads; ++t) {
            EXPECT_NEAR(got[t], 0.1f * static_cast<float>(t) + 0.25f, 1e-5);
        }
        EXPECT_GT(v1_mock->max_batch.load(), 1);

        // Batched MCTS (encoding 624 -> packing 576 -> AsyncBatchedUafEvaluator)
        BaseState s;
        UafExtraState e;
        Rng rng(20265401ULL);
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
        GoalConfig goal;
        SearchConfig cfg;
        cfg.time_budget_ms = 0;
        cfg.max_simulations = 48;
        cfg.num_threads = 2;
        cfg.nn_leaf_batch_size = 8;
        cfg.seed = 123;
        const SearchResult sr = StochasticMcts<UafScenario>::search_with_nn(s, e, goal, cfg, db, &batched);
        EXPECT_EQ(sr.simulations_run, 48);
        EXPECT_TRUE(!sr.candidates.empty());
        EXPECT_TRUE(std::isfinite(sr.candidates.front().score_mean));
    }

#ifdef UMA_ENABLE_ONNXRUNTIME
    // 3) Real 12-token ONNX teacher model batch > 1 end-to-end test via AsyncBatchedUafEvaluator
    //    After v0.2.0 promotes 13-token models to models/uaf_standard_*.onnx, load the frozen v0.1.4 backup.
    const std::string v1_backup_fp16 = ".gemini/v020_eval/v014_models_backup/uaf_standard_fp16.onnx";
    const bool has_v1_backup = std::filesystem::exists(v1_backup_fp16);
    const std::string fp16_path = has_v1_backup
        ? v1_backup_fp16
        : "models/uaf_standard_fp16.onnx";
    if (std::filesystem::exists(fp16_path)) {
        auto onnx_v1 = std::make_shared<OnnxUafEvaluator>(fp16_path, OnnxBackendPref::Cpu, 1);
        EXPECT_TRUE(onnx_v1->is_ready());
        if (has_v1_backup) {
            EXPECT_EQ(onnx_v1->num_tokens(), 12);
            EXPECT_EQ(onnx_v1->eval_stride(), 576);
            EXPECT_TRUE(!onnx_v1->supports_afterstate());
            EXPECT_EQ(onnx_v1->aux_mode(), UafAuxMode::Absolute);
        }
        if (onnx_v1->is_ready() && onnx_v1->num_tokens() == 12) {
            EXPECT_EQ(onnx_v1->eval_stride(), 576);
            EXPECT_TRUE(!onnx_v1->supports_afterstate());
            EXPECT_EQ(onnx_v1->aux_mode(), UafAuxMode::Absolute);

            AsyncBatchedUafEvaluator batched_real(onnx_v1, BatchedEvalConfig{16, 500});
            BaseState s;
            UafExtraState e;
            Rng rng(20265402ULL);
            EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));
            GoalConfig goal;
            std::array<float, kUafInputFloats> tok624{};
            EXPECT_TRUE(uaf_encode_tokens(s, e, goal, db, tok624));
            std::vector<float> batch624(static_cast<std::size_t>(4) * kUafInputFloats, 0.0f);
            for (int i = 0; i < 4; ++i) {
                std::copy_n(tok624.data(), kUafInputFloats, batch624.data() + i * kUafInputFloats);
            }
            std::vector<float> packed576(static_cast<std::size_t>(4) * kUafV1InputFloats, 0.0f);
            pack_uaf_tokens_for_eval(batch624.data(), 4, batched_real.num_tokens(), packed576.data());
            std::array<UafEvalOutput, 4> out4{};
            EXPECT_TRUE(batched_real.evaluate_batch(packed576.data(), 4, out4.data()));
            for (int i = 0; i < 4; ++i) {
                EXPECT_TRUE(std::isfinite(out4[i].value_mu));
                EXPECT_TRUE(std::isfinite(out4[i].value_sigma));
            }

            SearchConfig cfg;
            cfg.time_budget_ms = 0;
            cfg.max_simulations = 32;
            cfg.num_threads = 2;
            cfg.nn_leaf_batch_size = 8;
            cfg.seed = 456;
            const SearchResult sr = StochasticMcts<UafScenario>::search_with_nn(s, e, goal, cfg, db, &batched_real);
            EXPECT_EQ(sr.simulations_run, 32);
            EXPECT_TRUE(!sr.candidates.empty());
            EXPECT_TRUE(std::isfinite(sr.candidates.front().score_mean));
        }
    }
#endif
}

// 55. V020M1ShardV3AndUnifiedSelfplay
UMA_TEST(V020M1ShardV3AndUnifiedSelfplay) {
    const auto& db = get_db();
    const std::string base_dir = ".gemini/test_selfplay_m1_v3";
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
    std::filesystem::create_directories(base_dir, ec);

    // 1) Layout, trivial copyability, and binary round-trip
    EXPECT_TRUE(std::is_trivially_copyable_v<SelfplayShardHeader>);
    EXPECT_TRUE(std::is_trivially_copyable_v<SelfplayRecord>);
    EXPECT_EQ(sizeof(SelfplayShardHeader), static_cast<std::size_t>(32));
    EXPECT_EQ(sizeof(SelfplayRecord), static_cast<std::size_t>(2804));
    {
        SelfplayRecord rec{};
        for (int i = 0; i < kUafInputFloats; ++i) rec.tokens[i] = static_cast<float>(i) * 0.001f - 0.1f;
        rec.tokens[12 * kUafTokenDim + 36] = -1.0f;  // director unknown sentinel round-trip
        rec.legal_mask[0] = 1;
        rec.legal_mask[50] = 1;
        rec.goal_mode = 1;
        rec.flags = kSelfplayFlagHasRootQ;
        rec.policy_target[0] = 0.75f;
        rec.policy_target[50] = 0.25f;
        rec.value_target = 0.42f;
        rec.final_raw_score = 35123.5f;
        rec.final_stats[0] = 1650.0f;
        rec.final_stats[4] = 1180.0f;
        rec.final_pt = 2345.0f;
        rec.root_q_target = 0.39f;

        const std::string rt_path = base_dir + "/roundtrip.bin";
        std::string err;
        EXPECT_TRUE(write_selfplay_shard(rt_path, {rec}, &err));
        std::ifstream ifs(rt_path, std::ios::binary);
        SelfplayShardHeader hdr{};
        SelfplayRecord out{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        ifs.read(reinterpret_cast<char*>(&out), sizeof(out));
        EXPECT_TRUE(ifs.good());
        EXPECT_EQ(hdr.version, 3u);
        EXPECT_EQ(hdr.num_tokens, 13u);
        EXPECT_EQ(hdr.token_dim, 48u);
        EXPECT_EQ(hdr.policy_size, 54u);
        EXPECT_EQ(hdr.num_records, 1u);
        EXPECT_EQ(hdr.record_bytes, 2804u);
        EXPECT_EQ(std::memcmp(&rec, &out, sizeof(SelfplayRecord)), 0);
    }

    // 2) FIPS 180-4 SHA-256 known vectors
    {
        const std::string empty_path = base_dir + "/empty.bin";
        { std::ofstream ofs(empty_path, std::ios::binary); }
        EXPECT_EQ(
            compute_file_sha256_hex(empty_path),
            std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));

        const std::string abc_path = base_dir + "/abc.bin";
        { std::ofstream ofs(abc_path, std::ios::binary); ofs.write("abc", 3); }
        EXPECT_EQ(
            compute_file_sha256_hex(abc_path),
            std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    }

    // 3) Blue-factor legality (0..18, sum <= 18) and 55/45 split empirical check
    {
        Rng rng(20265501ULL);
        int meta_n = 0;
        int p18_n = 0;
        int rand_n = 0;
        int weak_n = 0;
        constexpr int kDraws = 2000;
        for (int i = 0; i < kDraws; ++i) {
            const SelfplayBlueSample bs = sample_uaf_blue_factors(rng);
            EXPECT_TRUE(is_valid_inheritance_blue(bs.blue));
            int sum = 0;
            for (int k = 0; k < 5; ++k) {
                EXPECT_GE(bs.blue[k], 0);
                EXPECT_LE(bs.blue[k], 18);
                sum += bs.blue[k];
            }
            EXPECT_LE(sum, 18);
            if (bs.bucket <= 1) meta_n++;
            else rand_n++;
            if (bs.blue == std::array<int, 5>{0, 0, 18, 0, 0}) p18_n++;
            if (sum <= 12) weak_n++;
        }
        EXPECT_EQ(meta_n + rand_n, kDraws);
        EXPECT_GE(meta_n, 1000);
        EXPECT_LE(meta_n, 1200);
        EXPECT_GE(p18_n, 400);
        EXPECT_LE(p18_n, 600);
        EXPECT_GT(weak_n, 100);
    }

    // 4) Double-injection discard invariant (zero cross-injection z contamination)
    {
        std::vector<SelfplayRecord> recs;
        std::size_t dropped = 0;
        int inj_n = 0;
        for (int t = 0; t <= 15; ++t) {
            SelfplayRecord r{};
            r.tokens[0] = static_cast<float>(t) / 78.0f;
            const bool inj = (t == 5 || t == 10);
            commit_or_discard_selfplay_record(recs, r, inj, dropped, inj_n);
        }
        EXPECT_EQ(inj_n, 2);
        EXPECT_EQ(dropped, static_cast<std::size_t>(11));  // T0..T5 (6) + T6..T10 (5)
        EXPECT_EQ(recs.size(), static_cast<std::size_t>(5));
        for (std::size_t i = 0; i < recs.size(); ++i) {
            EXPECT_EQ(static_cast<int>(std::lround(recs[i].tokens[0] * 78.0f)), 11 + static_cast<int>(i));
        }
    }

    // 5) Deterministic fixed-seed reproducibility (single-thread identical SHA-256)
    {
        SelfplayConfig cfg;
        cfg.games = 3;
        cfg.sims_per_turn = 8;
        cfg.threads = 1;
        cfg.max_depth = 3;
        cfg.seed = 20265502ULL;
        cfg.out_dir = base_dir + "/det_a";
        SelfplayStats st_a, st_b;
        std::string err;
        EXPECT_TRUE(generate_uaf_selfplay_shards(db, cfg, nullptr, &st_a, &err));
        cfg.out_dir = base_dir + "/det_b";
        EXPECT_TRUE(generate_uaf_selfplay_shards(db, cfg, nullptr, &st_b, &err));
        EXPECT_EQ(st_a.total_records, st_b.total_records);
        EXPECT_EQ(st_a.dropped_records, st_b.dropped_records);
        EXPECT_EQ(st_a.shard_sha256s.size(), static_cast<std::size_t>(1));
        EXPECT_EQ(st_a.shard_sha256s, st_b.shard_sha256s);
        EXPECT_EQ(st_a.uma_star_counts, st_b.uma_star_counts);
        EXPECT_EQ(st_a.blue_power_18_games, st_b.blue_power_18_games);
        EXPECT_EQ(st_a.turn_buckets, st_b.turn_buckets);
    }

    // 6) End-to-end forced injection + forced adverse init + forced 1-2★ umas
    {
        SelfplayConfig cfg;
        cfg.games = 4;
        cfg.sims_per_turn = 8;
        cfg.threads = 1;
        cfg.max_depth = 3;
        cfg.seed = 20265503ULL;
        cfg.adverse_game_prob = 1.0;
        cfg.low_star_uma_prob = 1.0;
        cfg.midgame_inject_prob = 1.0;
        cfg.midgame_inject_min_turn = 10;
        cfg.midgame_inject_max_turn = 15;
        cfg.out_dir = base_dir + "/forced_adv";
        SelfplayStats st;
        std::string err;
        EXPECT_TRUE(generate_uaf_selfplay_shards(db, cfg, nullptr, &st, &err));
        EXPECT_EQ(st.games_completed, 4);
        EXPECT_EQ(st.adverse_games, static_cast<std::size_t>(4));
        EXPECT_EQ(st.adverse_init_games, static_cast<std::size_t>(4));
        EXPECT_EQ(st.adverse_low_lb_games, static_cast<std::size_t>(4));
        EXPECT_EQ(st.adverse_non_ryoka_games, static_cast<std::size_t>(4));
        EXPECT_EQ(st.adverse_injected_games, static_cast<std::size_t>(4));
        EXPECT_EQ(st.adverse_records, st.total_records);
        EXPECT_EQ(st.uma_star_counts[0] + st.uma_star_counts[1], static_cast<std::size_t>(4));
        EXPECT_EQ(st.uma_star_counts[2] + st.uma_star_counts[3] + st.uma_star_counts[4], static_cast<std::size_t>(0));
        EXPECT_GE(st.dropped_records, static_cast<std::size_t>(4 * 11));
        EXPECT_EQ(st.turn_buckets[0], static_cast<std::size_t>(0));

        // Verify zero surviving records at or prior to turn 10
        std::ifstream ifs(st.shard_paths[0], std::ios::binary);
        SelfplayShardHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        std::vector<SelfplayRecord> recs(hdr.num_records);
        ifs.read(reinterpret_cast<char*>(recs.data()), static_cast<std::streamsize>(recs.size() * sizeof(SelfplayRecord)));
        EXPECT_TRUE(ifs.good());
        for (const auto& r : recs) {
            const int turn = static_cast<int>(std::lround(r.tokens[0] * 78.0f));
            EXPECT_GT(turn, 10);
            for (int f = 0; f < kUafInputFloats; ++f) {
                EXPECT_TRUE(std::isfinite(r.tokens[f]));
            }
        }
    }

#ifdef UMA_ENABLE_ONNXRUNTIME
    // 7) Real batch > 1 interleaved selfplay smoke with 12-token v0.1.4 teacher ONNX
    //    After v0.2.0 promotes 13-token models to models/uaf_standard_*.onnx, load the frozen v0.1.4 backup.
    const std::string v1_backup_fp16 = ".gemini/v020_eval/v014_models_backup/uaf_standard_fp16.onnx";
    const bool has_v1_backup = std::filesystem::exists(v1_backup_fp16);
    const std::string fp16_path = has_v1_backup
        ? v1_backup_fp16
        : "models/uaf_standard_fp16.onnx";
    if (std::filesystem::exists(fp16_path)) {
        auto onnx_v1 = std::make_shared<OnnxUafEvaluator>(fp16_path, OnnxBackendPref::Cpu, 1);
        EXPECT_TRUE(onnx_v1->is_ready());
        if (has_v1_backup) {
            EXPECT_EQ(onnx_v1->num_tokens(), 12);
            EXPECT_EQ(onnx_v1->eval_stride(), 576);
        }
        if (onnx_v1->is_ready() && onnx_v1->num_tokens() == 12) {
            EXPECT_EQ(onnx_v1->eval_stride(), 576);
            AsyncBatchedUafEvaluator batched(onnx_v1, BatchedEvalConfig{32, 1000});

            SelfplayConfig cfg;
            cfg.games = 4;
            cfg.sims_per_turn = 8;
            cfg.threads = 1;
            cfg.max_depth = 3;
            cfg.concurrent_games_per_thread = 4;
            cfg.leaf_batch_size = 4;
            cfg.midgame_inject_prob = 0.0;
            cfg.seed = 20265504ULL;
            cfg.out_dir = base_dir + "/interleaved_12tok";

            SelfplayStats st;
            std::string err;
            EXPECT_TRUE(generate_uaf_selfplay_shards(db, cfg, &batched, &st, &err));
            const BatchedEvalStats bs = batched.stats();
            EXPECT_EQ(st.games_completed, 4);
            EXPECT_EQ(st.nn_batch_failures, static_cast<std::size_t>(0));
            EXPECT_EQ(st.nn_root_fallbacks, static_cast<std::size_t>(0));
            EXPECT_GT(bs.total_batches, static_cast<uint64_t>(0));
            EXPECT_GT(bs.avg_batch_size, 1.0);
            EXPECT_EQ(st.shards_written, 1);
            EXPECT_EQ(st.shard_sha256s.size(), static_cast<std::size_t>(1));

            std::ifstream ifs(st.shard_paths[0], std::ios::binary);
            SelfplayShardHeader hdr{};
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            EXPECT_EQ(hdr.version, 3u);
            EXPECT_EQ(hdr.num_tokens, 13u);
            EXPECT_EQ(hdr.record_bytes, 2804u);
            std::vector<SelfplayRecord> recs(hdr.num_records);
            ifs.read(reinterpret_cast<char*>(recs.data()), static_cast<std::streamsize>(recs.size() * sizeof(SelfplayRecord)));
            EXPECT_TRUE(ifs.good());
            for (const auto& r : recs) {
                for (int f = 0; f < kUafInputFloats; ++f) EXPECT_TRUE(std::isfinite(r.tokens[f]));
                for (int k = 0; k < kUafPolicySize; ++k) EXPECT_TRUE(std::isfinite(r.policy_target[k]));
                EXPECT_TRUE(std::isfinite(r.value_target));
                EXPECT_TRUE(std::isfinite(r.final_raw_score));
                EXPECT_TRUE(std::isfinite(r.final_pt));
                EXPECT_TRUE(std::isfinite(r.root_q_target));
                for (int k = 0; k < 5; ++k) EXPECT_TRUE(std::isfinite(r.final_stats[k]));
            }
        }
    }
#endif

    std::filesystem::remove_all(base_dir, ec);
}

// 56. V020M2AfterstateMaskEvaluatorAndMcts
UMA_TEST(V020M2AfterstateMaskEvaluatorAndMcts) {
    const auto& db = get_db();
    const std::array<int, 6> deck = {30161, 30186, 30183, 30187, 30172, 30188};
    const std::array<int, 6> lbs = {4, 4, 4, 4, 4, 4};

    // 1) step_to_afterstate + distribute_from_afterstate is bit-exact with step(),
    //    and post-afterstate encode(true) == post-step encode(false) + uaf_apply_afterstate_mask bit-for-bit!
    auto check_afterstate_parity = [&](const BaseState& s0, const UafExtraState& e0, Action act,
                                       const GoalConfig& goal, uint64_t seed) {
        BaseState s_full = s0;
        UafExtraState e_full = e0;
        Rng r_full(seed);
        UafScenario::step(s_full, e_full, act, db, r_full);

        BaseState s_split = s0;
        UafExtraState e_split = e0;
        Rng r_split(seed);
        Rng act_rng = r_split.split();
        Rng evt_rng = r_split.split();
        Rng dist_rng = r_split.split();
        UafScenario::step_to_afterstate(s_split, e_split, act, db, act_rng, evt_rng);

        // Encode afterstate BEFORE dealing, vs full step + encode(false) + mask
        std::array<float, kUafInputFloats> tok_after_pre{};
        std::array<float, kUafInputFloats> tok_full_dec{};
        EXPECT_TRUE(uaf_encode_tokens(s_split, e_split, goal, db, tok_after_pre, true));
        EXPECT_TRUE(uaf_encode_tokens(s_full, e_full, goal, db, tok_full_dec, false));
        std::array<float, kUafInputFloats> tok_full_masked = tok_full_dec;
        uaf_apply_afterstate_mask(tok_full_masked);

        EXPECT_EQ(std::memcmp(tok_after_pre.data(), tok_full_masked.data(),
                              sizeof(float) * kUafInputFloats), 0);

        // Verify exact §7.4 masked slots are 0.0f and Token12[0] == 1.0f
        EXPECT_EQ(tok_after_pre[kUafV1NumTokens * kUafTokenDim + 0], 1.0f);
        for (int i = 0; i < 6; ++i) {
            const float* t = tok_after_pre.data() + (1 + i) * kUafTokenDim;
            EXPECT_EQ(t[24], 0.0f);
            for (int k = 25; k <= 29; ++k) EXPECT_EQ(t[k], 0.0f);
            EXPECT_EQ(t[47], 0.0f);
        }
        for (int f = 0; f < 5; ++f) {
            const float* t = tok_after_pre.data() + (7 + f) * kUafTokenDim;
            for (int k = 0; k <= 2; ++k) EXPECT_EQ(t[k], 0.0f);
            for (int k = 6; k <= 17; ++k) EXPECT_EQ(t[k], 0.0f);
            EXPECT_EQ(t[24], 1.0f);  // Facility marker MUST stay 1.0f
            for (int k = 25; k <= 27; ++k) EXPECT_EQ(t[k], 0.0f);
            for (int k = 38; k <= 47; ++k) EXPECT_EQ(t[k], 0.0f);
        }

        // Complete distribution and verify bit-exact equality with step()
        UafScenario::distribute_from_afterstate(s_split, e_split, db, dist_rng);
        EXPECT_EQ(std::memcmp(&s_full, &s_split, sizeof(BaseState)), 0);
        EXPECT_EQ(std::memcmp(&e_full, &e_split, sizeof(UafExtraState)), 0);
    };

    {
        GoalConfig goal;
        Rng rng(20265601ULL);
        BaseState s;
        UafExtraState e;
        EXPECT_TRUE(init_uaf_game(s, e, db, rng, 100101, 3, deck, lbs));

        // Full career sweep covering consultations, optional races, competitions, terminal
        int opt_race_seen = 0;
        int comp_end_seen = 0;
        int yellow_heat_seen = 0;
        int ryoka_cross_seen = 0;
        int consult_seen = 0;
        for (int step_i = 0; step_i < 90 && !UafScenario::is_terminal(s, e); ++step_i) {
            UafScenario::ActionList legal;
            UafScenario::legal_actions(s, e, db, legal);
            EXPECT_TRUE(!legal.empty());
            Action chosen = HeuristicPolicy<UafScenario>::pick_action(s, e, goal, db, rng);
            if (s.turn == 23 || s.turn == 35 || s.turn == 47 || s.turn == 59 || s.turn == 71) {
                comp_end_seen++;
            }
            if (e.consultations_left > 0 && s.turn >= 12) {
                consult_seen++;
            }
            if (e.heat_buff_charges[UAF_YELLOW] > 0) {
                yellow_heat_seen++;
            }
            for (std::size_t li = 0; li < legal.size(); ++li) {
                if (legal[li].kind == ACT_RACE && opt_race_seen < 3) {
                    chosen = legal[li];
                    opt_race_seen++;
                    break;
                }
            }
            const bool ry_before = e.ryoka_unique_active;
            check_afterstate_parity(s, e, chosen, goal, 90000ULL + static_cast<uint64_t>(step_i));
            UafScenario::step(s, e, chosen, db, rng);
            if (!ry_before && e.ryoka_unique_active) {
                ryoka_cross_seen++;
            }
        }
        EXPECT_GT(comp_end_seen, 0);
        EXPECT_GT(consult_seen, 0);
        EXPECT_GT(opt_race_seen, 0);

        // Targeted edge cases:
        // (a) Ryoka unique crossing + Token0[47] preserved
        {
            BaseState sr;
            UafExtraState er;
            Rng rr(20265602ULL);
            EXPECT_TRUE(init_uaf_game(sr, er, db, rr, 100101, 3, deck, lbs));
            EXPECT_GE(er.ryoka_card_idx, 0);
            er.ryoka_unique_active = false;
            sr.persons[er.ryoka_card_idx].bond = static_cast<int8_t>(db.uaf.ryoka.high_bond_threshold);
            check_afterstate_parity(sr, er, Action{ACT_REST, 0}, goal, 7701ULL);
            BaseState sa = sr;
            UafExtraState ea = er;
            Rng r1(7701ULL);
            Rng a1 = r1.split();
            Rng e1 = r1.split();
            UafScenario::step_to_afterstate(sa, ea, Action{ACT_REST, 0}, db, a1, e1);
            EXPECT_TRUE(ea.ryoka_unique_active);
            std::array<float, kUafInputFloats> tok{};
            EXPECT_TRUE(uaf_encode_tokens(sa, ea, goal, db, tok, true));
            EXPECT_EQ(tok[47], 1.0f);
            EXPECT_GT(tok[6], 0.0f);  // Token0[6] skill_pt/4000 preserved (even if small/positive after step)
        }
        // (b) Competition end with mixed win/loss updating Token0[36..42] & Token12[44..46]
        {
            BaseState sc;
            UafExtraState ec;
            Rng rc(20265603ULL);
            EXPECT_TRUE(init_uaf_game(sc, ec, db, rc, 100101, 3, deck, lbs));
            sc.turn = 23;
            sc.is_mandatory_race_turn = false;
            ec.sport_levels[0] = {15, 15, 15, 15, 15};
            ec.sport_levels[1] = {15, 15, 15, 15, 5};  // 1 loss -> have_lose = true, 14 wins (all_12_alive = true)
            ec.sport_levels[2] = {15, 15, 15, 15, 15};
            check_afterstate_parity(sc, ec, Action{ACT_REST, 0}, goal, 7702ULL);
            BaseState sa = sc;
            UafExtraState ea = ec;
            Rng r2(7702ULL);
            Rng a2 = r2.split();
            Rng e2 = r2.split();
            UafScenario::step_to_afterstate(sa, ea, Action{ACT_REST, 0}, db, a2, e2);
            EXPECT_TRUE(ea.have_lose);
            EXPECT_EQ(ea.color_win_count[0], 5);
            EXPECT_EQ(ea.color_win_count[1], 4);
            EXPECT_EQ(ea.color_win_count[2], 5);
            std::array<float, kUafInputFloats> tok{};
            EXPECT_TRUE(uaf_encode_tokens(sa, ea, goal, db, tok, true));
            EXPECT_EQ(tok[12 * kUafTokenDim + 44], 0.0f);  // all_15_alive == false
            EXPECT_EQ(tok[12 * kUafTokenDim + 45], 1.0f);  // all_12_alive == true
            EXPECT_NEAR(tok[40], 4.0f / 25.0f, 1e-6);      // color_win_count[1]
            EXPECT_NEAR(tok[42], static_cast<float>(ea.scenario_training_bonus) / 60.0f, 1e-6);
            EXPECT_NEAR(tok[7 * kUafTokenDim + 28],
                        static_cast<float>(internal_to_raw_stat(sa.stats[0])) / 2000.0f, 1e-6);
        }
        // (c) Yellow heat active + G1 optional race tier preserved in Token12[47]
        {
            BaseState sy;
            UafExtraState ey;
            Rng ry(20265604ULL);
            EXPECT_TRUE(init_uaf_game(sy, ey, db, ry, 100101, 3, deck, lbs));
            ey.heat_buff_charges[UAF_YELLOW] = 2;
            sy.turn = 21;
            sy.fans = 50000;
            sy.energy = 80;
            sy.is_mandatory_race_turn = false;
            check_afterstate_parity(sy, ey, Action{ACT_REST, 0}, goal, 7703ULL);
            BaseState sa = sy;
            UafExtraState ea = ey;
            Rng r3(7703ULL);
            Rng a3 = r3.split();
            Rng e3 = r3.split();
            UafScenario::step_to_afterstate(sa, ea, Action{ACT_REST, 0}, db, a3, e3);
            std::array<float, kUafInputFloats> tok_a{}, tok_d{};
            EXPECT_TRUE(uaf_encode_tokens(sa, ea, goal, db, tok_a, true));
            Rng d3 = r3.split();
            UafScenario::distribute_from_afterstate(sa, ea, db, d3);
            EXPECT_TRUE(uaf_encode_tokens(sa, ea, goal, db, tok_d, false));
            EXPECT_EQ(tok_a[12 * kUafTokenDim + 47], tok_d[12 * kUafTokenDim + 47]);
            EXPECT_GT(tok_a[12 * kUafTokenDim + 47], 0.0f);  // optional race tier preserved
            uaf_apply_afterstate_mask(tok_d);
            EXPECT_EQ(std::memcmp(tok_a.data(), tok_d.data(), sizeof(float) * kUafInputFloats), 0);
        }
        (void)yellow_heat_seen;
        (void)ryoka_cross_seen;
    }

    // 2) Mixed dec/after batch decoding (§6.1 P0.2 isolation + residual aux)
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> tokens(static_cast<std::size_t>(4) * kUafInputFloats, 0.0f);
        for (int b = 0; b < 4; ++b) {
            float* row = tokens.data() + static_cast<std::size_t>(b) * kUafInputFloats;
            row[6] = (400.0f + 100.0f * b) / 4000.0f;
            for (int k = 0; k < 5; ++k) {
                row[(7 + k) * kUafTokenDim + 28] = (500.0f + 50.0f * b) / 2000.0f;
            }
            row[12 * kUafTokenDim + 0] = (b == 0) ? 0.0f : 1.0f;  // row 0=dec, rows 1..3=after
        }
        std::vector<float> logits(static_cast<std::size_t>(4) * kUafPolicySize, 0.0f);
        logits[3] = 2.5f;
        // Poison policy_logits and value_mu_logstd on row 1 (afterstate) with NaN/Inf
        for (int k = 0; k < kUafPolicySize; ++k) logits[1 * kUafPolicySize + k] = qnan;
        std::vector<float> val = {
            0.2f, 0.0f,                                        // row 0 dec -> mu=0.2, sigma=1.0
            qnan, std::numeric_limits<float>::infinity(),      // row 1 after (MUST be ignored!)
            0.9f, 0.0f,                                        // row 2 after (MUST be ignored!)
            0.1f, 0.0f                                         // row 3 after (unused)
        };
        std::vector<float> after_val = {
            qnan, qnan,   // row 0 dec (MUST be ignored!)
            0.75f, 0.0f,  // row 1 after -> mu=0.75, sigma=1.0
            qnan, 0.0f,   // row 2 after -> NaN MUST be caught!
            0.3f, 0.0f    // row 3 after (tested with nullptr below)
        };
        std::vector<float> aux(static_cast<std::size_t>(4) * 6, 0.5f);  // +500 stat, +1000 pt

        std::array<UafEvalOutput, 3> out3{};
        std::string cap_mixed;
        {
            ScopedCerrCapture cap;
            decode_uaf_eval_outputs(
                logits.data(), val.data(), after_val.data(), aux.data(),
                2, out3.data(), UafAuxMode::Residual, tokens.data(), kUafInputFloats, true);
            cap_mixed = cap.str();
        }
        // Zero [uma_onnx] warnings despite NaN/Inf in unused branches of BOTH rows 0 and 1!
        EXPECT_EQ(cap_mixed.find("[uma_onnx]"), std::string::npos);
        EXPECT_NEAR(out3[0].policy_logits[3], 2.5f, 1e-6);
        EXPECT_NEAR(out3[0].value_mu, 0.2f, 1e-6);
        EXPECT_NEAR(out3[0].aux_final_stats[0], 1000.0f, 1e-4);
        EXPECT_NEAR(out3[0].aux_final_pt, 1400.0f, 1e-4);

        for (int k = 0; k < kUafPolicySize; ++k) EXPECT_EQ(out3[1].policy_logits[k], 0.0f);
        EXPECT_NEAR(out3[1].value_mu, 0.75f, 1e-6);
        EXPECT_NEAR(out3[1].value_sigma, 1.0f, 1e-6);
        EXPECT_NEAR(out3[1].aux_final_stats[0], 1050.0f, 1e-4);
        EXPECT_NEAR(out3[1].aux_final_pt, 1500.0f, 1e-4);

        // Row 2: NaN in afterstate_value_mu MUST be caught & warned
        {
            UafEvalOutput out_bad{};
            std::string cap_bad;
            {
                ScopedCerrCapture cap;
                decode_uaf_eval_outputs(
                    logits.data() + 2 * kUafPolicySize, val.data() + 4, after_val.data() + 4, aux.data() + 12,
                    1, &out_bad, UafAuxMode::Residual, tokens.data() + 2 * kUafInputFloats, kUafInputFloats, true);
                cap_bad = cap.str();
            }
            EXPECT_TRUE(std::isnan(out_bad.value_mu));
            EXPECT_TRUE(cap_bad.find("[uma_onnx]") != std::string::npos);
        }
        // Row 3: nullptr after_val buffer fails safe to NaN & warns
        {
            UafEvalOutput out_null{};
            std::string cap_null;
            {
                ScopedCerrCapture cap;
                decode_uaf_eval_outputs(
                    logits.data() + 3 * kUafPolicySize, val.data() + 6, nullptr, aux.data() + 18,
                    1, &out_null, UafAuxMode::Residual, tokens.data() + 3 * kUafInputFloats, kUafInputFloats, true);
                cap_null = cap.str();
            }
            EXPECT_TRUE(std::isnan(out_null.value_mu));
            EXPECT_TRUE(std::isnan(out_null.value_sigma));
            EXPECT_TRUE(cap_null.find("[uma_onnx]") != std::string::npos);
        }
    }

    // 3) M2 2-step MCTS batch state machine + AsyncBatched mixed routing + use_afterstate=0 rollback
    class AfterstateMockEval final : public IUafEvaluator {
    public:
        bool after_supported = true;
        bool nan_dec_value = false;
        float dec_mu = 0.4f;
        float after_mu = 0.8f;
        int preferred_dec_policy = 4;  // ACT_TRAIN_WIT
        mutable std::mutex mu;
        mutable std::vector<std::vector<int>> batch_flags;

        int num_tokens() const noexcept override { return kUafNumTokens; }
        bool supports_afterstate() const noexcept override { return after_supported; }
        UafAuxMode aux_mode() const noexcept override { return UafAuxMode::Residual; }
        std::string_view backend_name() const noexcept override { return "m2_afterstate_mock"; }
        bool is_ready() const noexcept override { return true; }

        void reset_log() {
            std::lock_guard<std::mutex> lk(mu);
            batch_flags.clear();
        }

        bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const override {
            if (!tokens_batch || !out_batch || batch_size <= 0) return false;
            std::vector<int> flags(static_cast<std::size_t>(batch_size), 0);
            for (int b = 0; b < batch_size; ++b) {
                const float* row = tokens_batch + static_cast<std::size_t>(b) * kUafInputFloats;
                const bool is_after = after_supported && (row[12 * kUafTokenDim + 0] > 0.5f);
                flags[static_cast<std::size_t>(b)] = is_after ? 1 : 0;
                UafEvalOutput& o = out_batch[b];
                if (is_after) {
                    // Poison policy_logits with NaN to prove M2 NEVER caches them into ChanceNode!
                    o.policy_logits.fill(std::numeric_limits<float>::quiet_NaN());
                    o.value_mu = after_mu;
                    o.value_sigma = 0.1f;
                } else {
                    o.policy_logits.fill(0.0f);
                    o.policy_logits[preferred_dec_policy] = 8.0f;
                    o.value_mu = nan_dec_value ? std::numeric_limits<float>::quiet_NaN() : dec_mu;
                    o.value_sigma = 0.1f;
                }
                for (int k = 0; k < 5; ++k) {
                    o.aux_final_stats[k] = row[(7 + k) * kUafTokenDim + 28] * 2000.0f + 200.0f;
                }
                o.aux_final_pt = row[6] * 4000.0f + 500.0f;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                batch_flags.push_back(std::move(flags));
            }
            return true;
        }
    };

    // SearchConfig / SelfplayConfig POD + JSON parsing defaults
    {
        static_assert(std::is_trivially_copyable_v<SearchConfig>);
        const SearchConfig def_cfg{};
        EXPECT_EQ(def_cfg.use_afterstate, static_cast<uint8_t>(0));
        const SelfplayConfig def_sp{};
        EXPECT_EQ(def_sp.use_afterstate, static_cast<uint8_t>(0));
        const nlohmann::json req_def = {{"search_config", nlohmann::json::object()}};
        EXPECT_EQ(json_helpers::parse_search_config_from_json(req_def).use_afterstate, static_cast<uint8_t>(0));
        const nlohmann::json req_on = {{"search_config", {{"use_afterstate", 1}}}};
        EXPECT_EQ(json_helpers::parse_search_config_from_json(req_on).use_afterstate, static_cast<uint8_t>(1));
        const nlohmann::json req_on_bool = {{"search_config", {{"use_afterstate", true}}}};
        EXPECT_EQ(json_helpers::parse_search_config_from_json(req_on_bool).use_afterstate, static_cast<uint8_t>(1));
        const nlohmann::json req_off = {{"search_config", {{"use_afterstate", 0}}}};
        EXPECT_EQ(json_helpers::parse_search_config_from_json(req_off).use_afterstate, static_cast<uint8_t>(0));
        const nlohmann::json req_bool = {{"search_config", {{"use_afterstate", false}}}};
        EXPECT_EQ(json_helpers::parse_search_config_from_json(req_bool).use_afterstate, static_cast<uint8_t>(0));
    }

    GoalConfig goal;
    goal.mode = GoalMode::Rating;
    BaseState s0;
    UafExtraState e0;
    {
        Rng rng(20265610ULL);
        EXPECT_TRUE(init_uaf_game(s0, e0, db, rng, 100101, 3, deck, lbs));
        s0.turn = 10;
        s0.is_mandatory_race_turn = false;
    }

    // 3a) Step-by-step Visit 1 -> Visit 2 (coalesced x3) -> Visit 3 state machine verification
    {
        AfterstateMockEval mock;
        SearchConfig cfg;
        cfg.max_simulations = 32;
        cfg.num_threads = 1;
        cfg.max_depth = 3;
        cfg.nn_leaf_batch_size = 8;
        cfg.pw_c = 0.1;
        cfg.pw_alpha = 0.0;  // Force max_chance == 1 so repeated visits hit the same ChanceNode
        cfg.use_afterstate = 1;

        using Wctx = StochasticMcts<UafScenario>::WorkerContext;
        Wctx w(42ULL);
        w.create_decision_node(s0, e0, goal, db, &mock, nullptr, true);
        mock.reset_log();

        const double v_after_raw = uaf_denormalize_score(mock.after_mu, goal);
        const double v_dec_raw = uaf_denormalize_score(mock.dec_mu, goal);

        // Batch 1 (k=1): Visit 1 (was_new) -> MUST send [1] (after), NOT set has_cached_nn, backprop V_after
        w.simulate_root_batch_nn(1, s0, e0, goal, cfg, db, 0, &mock);
        EXPECT_EQ(mock.batch_flags.size(), static_cast<std::size_t>(1));
        EXPECT_EQ(mock.batch_flags[0], (std::vector<int>{1}));
        EXPECT_EQ(w.c_nodes.size(), static_cast<std::size_t>(1));
        EXPECT_TRUE(!w.c_nodes[0].has_cached_nn);
        EXPECT_EQ(w.c_nodes[0].decision_node_idx, -1);
        EXPECT_EQ(w.c_nodes[0].pending_after_slot, -1);
        EXPECT_EQ(w.c_nodes[0].pending_dec_slot, -1);
        EXPECT_EQ(w.c_nodes[0].visits, 1);
        EXPECT_EQ(w.c_nodes[0].virtual_loss, 0);
        const int a0 = w.d_nodes[0].first_chance_idx[0] >= 0 ? 0 : [&]() {
            for (std::size_t i = 0; i < w.d_nodes[0].actions.size(); ++i) {
                if (w.d_nodes[0].first_chance_idx[i] == 0) return static_cast<int>(i);
            }
            return -1;
        }();
        EXPECT_GE(a0, 0);
        EXPECT_NEAR(w.d_nodes[0].mean_score[a0], v_after_raw, 1e-2);

        // Batch 2: force Visit 2 x3 directly via collect/finish with min_warmup selecting a0, OR just use
        // a single-action root? Even cleaner: pick a root where policy prior overwhelmingly picks a0 (rest=50)!
        AfterstateMockEval mock2;
        mock2.preferred_dec_policy = 50;  // ACT_REST
        Wctx w2(42ULL);
        w2.create_decision_node(s0, e0, goal, db, &mock2, nullptr, true);
        mock2.reset_log();
        int rest_idx = -1;
        for (std::size_t i = 0; i < w2.d_nodes[0].actions.size(); ++i) {
            if (w2.d_nodes[0].actions[i].kind == ACT_REST) {
                rest_idx = static_cast<int>(i);
                break;
            }
        }
        EXPECT_GE(rest_idx, 0);

        // Visit 1
        w2.simulate_root_batch_nn(2, s0, e0, goal, cfg, db, 0, &mock2);
        // k=0 creates c_nodes[0] (after), k=1 hits c_nodes[0] (dec) in the same batch!
        EXPECT_EQ(mock2.batch_flags.size(), static_cast<std::size_t>(1));
        EXPECT_EQ(mock2.batch_flags[0], (std::vector<int>{1, 0}));
        EXPECT_EQ(w2.c_nodes.size(), static_cast<std::size_t>(1));
        EXPECT_TRUE(w2.c_nodes[0].has_cached_nn);
        EXPECT_NEAR(w2.c_nodes[0].cached_policy_logits[50], 8.0f, 1e-5);
        EXPECT_NEAR(w2.c_nodes[0].cached_value_mu, v_dec_raw, 1e-2);
        EXPECT_EQ(w2.c_nodes[0].pending_after_slot, -1);
        EXPECT_EQ(w2.c_nodes[0].pending_dec_slot, -1);
        EXPECT_EQ(w2.c_nodes[0].visits, 2);
        EXPECT_NEAR(w2.d_nodes[0].mean_score[rest_idx], 0.5 * (v_after_raw + v_dec_raw), 1e-2);

        // Step-by-step separated Visit 1 -> Visit 2 (coalesced x3) -> Visit 3 using collect/finish!
        mock2.reset_log();
        Wctx w3(42ULL);
        w3.create_decision_node(s0, e0, goal, db, &mock2, nullptr, true);
        mock2.reset_log();
        // Visit 1 (single item): after only
        w3.simulate_root_batch_nn(1, s0, e0, goal, cfg, db, 0, &mock2);
        EXPECT_EQ(mock2.batch_flags.size(), static_cast<std::size_t>(1));
        EXPECT_EQ(mock2.batch_flags[0], (std::vector<int>{1}));
        EXPECT_TRUE(!w3.c_nodes[0].has_cached_nn);

        // Visit 2 (batch_k=3 all hitting c_nodes[0]): MUST coalesce into EXACTLY 1 dec eval!
        mock2.reset_log();
        w3.simulate_root_batch_nn(3, s0, e0, goal, cfg, db, 0, &mock2);
        EXPECT_EQ(mock2.batch_flags.size(), static_cast<std::size_t>(1));
        EXPECT_EQ(mock2.batch_flags[0], (std::vector<int>{0}));
        EXPECT_TRUE(w3.c_nodes[0].has_cached_nn);
        EXPECT_EQ(w3.c_nodes[0].decision_node_idx, -1);
        EXPECT_EQ(w3.c_nodes[0].pending_after_slot, -1);
        EXPECT_EQ(w3.c_nodes[0].pending_dec_slot, -1);
        EXPECT_NEAR(w3.c_nodes[0].cached_policy_logits[50], 8.0f, 1e-5);
        EXPECT_EQ(w3.c_nodes[0].visits, 4);
        EXPECT_EQ(w3.c_nodes[0].virtual_loss, 0);
        EXPECT_NEAR(w3.d_nodes[0].mean_score[rest_idx], (v_after_raw + 3.0 * v_dec_raw) / 4.0, 1e-2);

        // Visit 3 (batch_k=2): expands c_nodes[0] from cached dec logits (ZERO sync dec eval!),
        // creates DecisionNode[1] and evaluates child at depth=1 (after + dec mixed in 1 batch!)
        mock2.reset_log();
        w3.simulate_root_batch_nn(2, s0, e0, goal, cfg, db, 0, &mock2);
        EXPECT_EQ(mock2.batch_flags.size(), static_cast<std::size_t>(1));
        EXPECT_EQ(mock2.batch_flags[0], (std::vector<int>{1, 0}));
        EXPECT_GE(w3.c_nodes[0].decision_node_idx, 1);
        EXPECT_EQ(w3.c_nodes[0].pending_after_slot, -1);
        EXPECT_EQ(w3.c_nodes[0].pending_dec_slot, -1);
        // Verify child DecisionNode priors came from dec logits (ACT_REST dominant), NOT NaN from after
        const auto& child_dn = w3.d_nodes[static_cast<std::size_t>(w3.c_nodes[0].decision_node_idx)];
        int child_rest = -1;
        for (std::size_t i = 0; i < child_dn.actions.size(); ++i) {
            EXPECT_TRUE(std::isfinite(child_dn.priors[i]));
            if (child_dn.actions[i].kind == ACT_REST) child_rest = static_cast<int>(i);
        }
        EXPECT_GE(child_rest, 0);
        EXPECT_GT(child_dn.priors[child_rest], 0.9);
    }

    // 3b) Non-finite dec on Visit 2 must NOT poison has_cached_nn
    {
        AfterstateMockEval bad_dec;
        bad_dec.preferred_dec_policy = 50;
        bad_dec.nan_dec_value = true;
        SearchConfig cfg;
        cfg.max_simulations = 8;
        cfg.num_threads = 1;
        cfg.max_depth = 3;
        cfg.nn_leaf_batch_size = 4;
        cfg.pw_c = 0.1;
        cfg.pw_alpha = 0.0;
        cfg.use_afterstate = 1;

        using Wctx = StochasticMcts<UafScenario>::WorkerContext;
        Wctx w(42ULL);
        bad_dec.nan_dec_value = false;
        w.create_decision_node(s0, e0, goal, db, &bad_dec, nullptr, true);
        bad_dec.nan_dec_value = true;
        std::string cap_3b;
        {
            ScopedCerrCapture cap;
            w.simulate_root_batch_nn(2, s0, e0, goal, cfg, db, 0, &bad_dec);
            cap_3b = cap.str();
        }
        (void)cap_3b;
        EXPECT_TRUE(!w.c_nodes[0].has_cached_nn);
        EXPECT_EQ(w.c_nodes[0].pending_after_slot, -1);
        EXPECT_EQ(w.c_nodes[0].pending_dec_slot, -1);
        EXPECT_EQ(w.c_nodes[0].visits, 2);
        EXPECT_EQ(w.c_nodes[0].virtual_loss, 0);
        // Retry dec once value is finite again -> must recover cleanly and populate cache
        bad_dec.nan_dec_value = false;
        w.simulate_root_batch_nn(1, s0, e0, goal, cfg, db, 0, &bad_dec);
        EXPECT_TRUE(w.c_nodes[0].has_cached_nn);
        EXPECT_NEAR(w.c_nodes[0].cached_policy_logits[50], 8.0f, 1e-5);
        EXPECT_EQ(w.c_nodes[0].visits, 3);
        EXPECT_EQ(w.c_nodes[0].virtual_loss, 0);
    }

    // 3c) Non-batched simulate_root path follows the same 2-step state machine
    {
        AfterstateMockEval mock;
        mock.preferred_dec_policy = 50;
        SearchConfig cfg;
        cfg.max_simulations = 16;
        cfg.num_threads = 1;
        cfg.max_depth = 3;
        cfg.nn_leaf_batch_size = 1;
        cfg.pw_c = 0.1;
        cfg.pw_alpha = 0.0;
        cfg.use_afterstate = 1;

        using Wctx = StochasticMcts<UafScenario>::WorkerContext;
        Wctx w(42ULL);
        w.create_decision_node(s0, e0, goal, db, &mock, nullptr, true);
        mock.reset_log();
        (void)w.simulate_root(s0, e0, goal, cfg, db, 0, &mock);
        EXPECT_EQ(mock.batch_flags.size(), static_cast<std::size_t>(1));
        EXPECT_EQ(mock.batch_flags[0], (std::vector<int>{1}));
        EXPECT_TRUE(!w.c_nodes[0].has_cached_nn);
        (void)w.simulate_root(s0, e0, goal, cfg, db, 0, &mock);
        EXPECT_EQ(mock.batch_flags.size(), static_cast<std::size_t>(2));
        EXPECT_EQ(mock.batch_flags[1], (std::vector<int>{0}));
        EXPECT_TRUE(w.c_nodes[0].has_cached_nn);
        (void)w.simulate_root(s0, e0, goal, cfg, db, 0, &mock);
        EXPECT_GE(w.c_nodes[0].decision_node_idx, 1);
    }

    // 3d) use_afterstate=0 rollback emits ZERO afterstate calls and matches single-stage V_dec bit-for-bit
    {
        AfterstateMockEval mock_after_off;
        mock_after_off.after_supported = true;
        mock_after_off.preferred_dec_policy = 4;

        AfterstateMockEval mock_single_stage;
        mock_single_stage.after_supported = false;
        mock_single_stage.preferred_dec_policy = 4;

        SearchConfig cfg;
        cfg.time_budget_ms = 0;
        cfg.max_simulations = 32;
        cfg.num_threads = 1;
        cfg.max_depth = 3;
        cfg.nn_leaf_batch_size = 8;
        cfg.seed = 20265699ULL;
        cfg.use_afterstate = 0;

        const SearchResult res_off = StochasticMcts<UafScenario>::search_with_nn(
            s0, e0, goal, cfg, db, &mock_after_off);
        const SearchResult res_v1 = StochasticMcts<UafScenario>::search_with_nn(
            s0, e0, goal, cfg, db, &mock_single_stage);

        for (const auto& bf : mock_after_off.batch_flags) {
            for (int f : bf) EXPECT_EQ(f, 0);
        }
        EXPECT_EQ(res_off.best_action, res_v1.best_action);
        EXPECT_EQ(res_off.candidates.size(), res_v1.candidates.size());
        for (std::size_t i = 0; i < res_off.candidates.size(); ++i) {
            EXPECT_EQ(res_off.candidates[i].action, res_v1.candidates[i].action);
            EXPECT_EQ(res_off.candidates[i].visits, res_v1.candidates[i].visits);
            EXPECT_EQ(res_off.candidates[i].score_mean, res_v1.candidates[i].score_mean);
            EXPECT_EQ(res_off.candidates[i].score_std, res_v1.candidates[i].score_std);
        }
    }

    // 3e) Mixed dec/after batch via AsyncBatchedUafEvaluator completes cleanly
    {
        auto mock_async = std::make_shared<AfterstateMockEval>();
        mock_async->preferred_dec_policy = 4;
        AsyncBatchedUafEvaluator batched(mock_async, BatchedEvalConfig{16, 1000});
        EXPECT_TRUE(batched.supports_afterstate());
        EXPECT_EQ(batched.aux_mode(), UafAuxMode::Residual);

        SearchConfig cfg;
        cfg.time_budget_ms = 0;
        cfg.max_simulations = 48;
        cfg.num_threads = 2;
        cfg.max_depth = 3;
        cfg.nn_leaf_batch_size = 8;
        cfg.seed = 20265688ULL;
        cfg.use_afterstate = 1;

        const SearchResult sr = StochasticMcts<UafScenario>::search_with_nn(
            s0, e0, goal, cfg, db, &batched);
        EXPECT_EQ(sr.simulations_run, 48);
        bool saw_after = false;
        bool saw_dec = false;
        for (const auto& bf : mock_async->batch_flags) {
            for (int f : bf) {
                if (f == 1) saw_after = true;
                else saw_dec = true;
            }
        }
        EXPECT_TRUE(saw_after);
        EXPECT_TRUE(saw_dec);
    }
}

// 57. V020M3EventPreDealRouting
UMA_TEST(V020M3EventPreDealRouting) {
    const auto& db = get_db();

    class EventRoutingMockEval final : public IUafEvaluator {
    public:
        bool ready = true;
        int tokens_n = kUafNumTokens;
        bool after_supported = true;
        bool poison_after_nan = false;
        bool poison_after_inf_logstd = false;
        bool poison_dec_nan = false;
        bool route_via_decode = false;
        mutable std::mutex mu;
        mutable int batch_calls = 0;
        mutable std::vector<float> seen_after_flags;
        mutable std::vector<float> seen_card_pos_sum;
        mutable std::vector<float> seen_card_hint_sum;
        mutable std::vector<float> seen_card_shining_sum;
        mutable std::vector<float> seen_fac_deal_sum;

        int num_tokens() const noexcept override { return tokens_n; }
        bool supports_afterstate() const noexcept override { return after_supported; }
        UafAuxMode aux_mode() const noexcept override { return UafAuxMode::Residual; }
        std::string_view backend_name() const noexcept override { return "m3_event_routing_mock"; }
        bool is_ready() const noexcept override { return ready; }

        void reset() {
            std::lock_guard<std::mutex> lk(mu);
            batch_calls = 0;
            seen_after_flags.clear();
            seen_card_pos_sum.clear();
            seen_card_hint_sum.clear();
            seen_card_shining_sum.clear();
            seen_fac_deal_sum.clear();
        }

        bool evaluate_batch(const float* tokens_batch, int batch_size, UafEvalOutput* out_batch) const override {
            if (!ready || !tokens_batch || !out_batch || batch_size <= 0) return false;
            const int stride = tokens_n * kUafTokenDim;
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const float pos_inf = std::numeric_limits<float>::infinity();

            std::vector<float> p_logits(static_cast<std::size_t>(batch_size) * kUafPolicySize, 0.0f);
            std::vector<float> p_val(static_cast<std::size_t>(batch_size) * 2, 0.0f);
            std::vector<float> p_after(static_cast<std::size_t>(batch_size) * 2, 0.0f);
            std::vector<float> p_aux(static_cast<std::size_t>(batch_size) * 6, 0.0f);

            std::lock_guard<std::mutex> lk(mu);
            batch_calls++;
            for (int b = 0; b < batch_size; ++b) {
                const float* row = tokens_batch + static_cast<std::size_t>(b) * static_cast<std::size_t>(stride);
                const float after_flag = (tokens_n >= kUafNumTokens) ? row[12 * kUafTokenDim + 0] : 0.0f;
                const bool is_after = after_supported && (after_flag > 0.5f);
                seen_after_flags.push_back(after_flag);

                float pos_sum = 0.0f;
                float hint_sum = 0.0f;
                float shine_sum = 0.0f;
                for (int i = 0; i < 6; ++i) {
                    const float* ct = row + (1 + i) * kUafTokenDim;
                    hint_sum += std::abs(ct[24]);
                    for (int k = 25; k <= 29; ++k) pos_sum += std::abs(ct[k]);
                    shine_sum += std::abs(ct[47]);
                }
                float fac_sum = 0.0f;
                for (int f = 0; f < 5; ++f) {
                    const float* ft = row + (7 + f) * kUafTokenDim;
                    for (int k = 0; k <= 2; ++k) fac_sum += std::abs(ft[k]);
                    for (int k = 6; k <= 17; ++k) fac_sum += std::abs(ft[k]);
                    for (int k = 25; k <= 27; ++k) fac_sum += std::abs(ft[k]);
                    for (int k = 38; k <= 47; ++k) fac_sum += std::abs(ft[k]);
                }
                seen_card_pos_sum.push_back(pos_sum);
                seen_card_hint_sum.push_back(hint_sum);
                seen_card_shining_sum.push_back(shine_sum);
                seen_fac_deal_sum.push_back(fac_sum);

                // Make V_dec and V_after clearly distinguishable AND flip option ranking!
                // Option 0 gives +100 energy-like / spd stat bump (row[7*48+28] higher), Option 1 gives 0.
                const float spd_norm = row[7 * kUafTokenDim + 28];
                const float dec_mu = -0.35f - 0.5f * spd_norm;     // V_dec favors lower speed (option 1)
                const float after_mu = 0.45f + 0.5f * spd_norm;    // V_after favors higher speed (option 0)

                if (route_via_decode) {
                    // Populate raw output buffers so decode_uaf_eval_outputs checks P0.2 isolation & NaN/Inf.
                    for (int k = 0; k < kUafPolicySize; ++k) {
                        p_logits[static_cast<std::size_t>(b) * kUafPolicySize + k] = is_after ? qnan : 0.0f;
                    }
                    p_val[static_cast<std::size_t>(b) * 2 + 0] = (is_after || poison_dec_nan) ? qnan : dec_mu;
                    p_val[static_cast<std::size_t>(b) * 2 + 1] = is_after ? pos_inf : 0.0f;
                    p_after[static_cast<std::size_t>(b) * 2 + 0] =
                        !is_after ? qnan : (poison_after_nan ? qnan : after_mu);
                    p_after[static_cast<std::size_t>(b) * 2 + 1] =
                        !is_after ? pos_inf : (poison_after_inf_logstd ? pos_inf : 0.0f);
                } else {
                    UafEvalOutput& o = out_batch[b];
                    if (is_after) {
                        o.policy_logits.fill(qnan);
                        o.value_mu = poison_after_nan ? qnan : after_mu;
                        o.value_sigma = poison_after_inf_logstd ? pos_inf : 0.1f;
                    } else {
                        o.policy_logits.fill(0.0f);
                        o.value_mu = poison_dec_nan ? qnan : dec_mu;
                        o.value_sigma = 0.1f;
                    }
                    for (int k = 0; k < 5; ++k) o.aux_final_stats[k] = 500.0f;
                    o.aux_final_pt = 500.0f;
                }
            }
            if (route_via_decode) {
                decode_uaf_eval_outputs(
                    p_logits.data(), p_val.data(), after_supported ? p_after.data() : nullptr, p_aux.data(),
                    batch_size, out_batch, UafAuxMode::Residual, tokens_batch, stride, after_supported);
            }
            return true;
        }
    };

    auto make_event_req = [](const std::string& phase, int max_sims, int use_after, bool stacked_board, uint64_t seed) {
        auto req = make_sample_uaf_turn_req();
        req["state"]["turn"] = 18;
        req["state"]["stats"] = {400, 400, 400, 400, 400};
        req["state"]["energy"] = 55;
        req["state"]["mood"] = 4;
        req["state"]["deck"] = {
            {{"card_id", 30161}, {"lb", 4}, {"bond", 95}},
            {{"card_id", 30186}, {"lb", 4}, {"bond", 95}},
            {{"card_id", 30183}, {"lb", 4}, {"bond", 95}},
            {{"card_id", 30187}, {"lb", 4}, {"bond", 95}},
            {{"card_id", 30172}, {"lb", 4}, {"bond", 95}},
            {{"card_id", 30188}, {"lb", 4}, {"bond", 95}}
        };
        if (stacked_board) {
            req["state"]["training_distribution"] = {
                {"speed", {{"cards", {0, 1, 2, 3, 4}}, {"npcs", nlohmann::json::array()}, {"hint_cards", {0, 1}}}},
                {"stamina", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                {"power", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                {"guts", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                {"wit", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}}
            };
            req["state"]["scenario_extra"]["turn_facility_colors"] = {"red", "red", "red", "red", "red"};
        } else {
            req["state"]["training_distribution"] = {
                {"speed", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                {"stamina", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                {"power", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                {"guts", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}},
                {"wit", {{"cards", nlohmann::json::array()}, {"npcs", nlohmann::json::array()}, {"hint_cards", nlohmann::json::array()}}}
            };
            req["state"]["scenario_extra"]["turn_facility_colors"] = {"blue", "yellow", "blue", "yellow", "blue"};
        }
        req["goal"] = {{"mode", "rating"}};
        req["search_config"] = {
            {"time_budget_ms", 250},
            {"max_simulations", max_sims},
            {"num_threads", 1},
            {"use_afterstate", use_after},
            {"seed", seed}
        };
        req["event_context"] = {
            {"event_id", "m3_pre_deal_test"},
            {"options", {
                {
                    {"index", 0},
                    {"label", "opt_spd_boost"},
                    {"outcomes", {{{"prob", 1.0}, {"stats", {80, 0, 0, 0, 0}}}}}
                },
                {
                    {"index", 1},
                    {"label", "opt_nothing"},
                    {"outcomes", {{{"prob", 1.0}, {"stats", {0, 0, 0, 0, 0}}}}}
                }
            }}
        };
        if (!phase.empty()) {
            req["event_context"]["event_phase"] = phase;
        }
        return req;
    };

    const GoalConfig goal;
    const double exp_after_0 = uaf_denormalize_score(0.45f + 0.5f * (480.0f / 2000.0f), goal);
    const double exp_after_1 = uaf_denormalize_score(0.45f + 0.5f * (400.0f / 2000.0f), goal);
    const double exp_dec_0 = uaf_denormalize_score(-0.35f - 0.5f * (480.0f / 2000.0f), goal);
    const double exp_dec_1 = uaf_denormalize_score(-0.35f - 0.5f * (400.0f / 2000.0f), goal);

    // 1) pre_deal non-0S + supports_afterstate()==true + cfg.use_afterstate==0 -> hits V_after (NOT V_dec)
    //    AND masks all §7.4 dealt slots AND ignores NaN/Inf in unused dec/policy heads!
    {
        auto mock = std::make_shared<EventRoutingMockEval>();
        mock->after_supported = true;
        mock->route_via_decode = true;
        auto eng = make_uaf_engine(mock);

        const auto req = make_event_req("pre_deal", 2048, 0, true, 20265701ULL);
        std::string cap_str;
        nlohmann::json resp;
        {
            ScopedCerrCapture cap;
            resp = eng->infer_event(req, db);
            cap_str = cap.str();
        }
        EXPECT_EQ(cap_str.find("[uma_onnx]"), std::string::npos);
        EXPECT_EQ(cap_str.find("[uma_mcts]"), std::string::npos);
        EXPECT_EQ(mock->batch_calls, 1);
        EXPECT_EQ(mock->seen_after_flags, (std::vector<float>{1.0f, 1.0f}));
        for (int b = 0; b < 2; ++b) {
            EXPECT_EQ(mock->seen_card_pos_sum[b], 0.0f);
            EXPECT_EQ(mock->seen_card_hint_sum[b], 0.0f);
            EXPECT_EQ(mock->seen_card_shining_sum[b], 0.0f);
            EXPECT_EQ(mock->seen_fac_deal_sum[b], 0.0f);
        }
        EXPECT_EQ(resp["best_option_index"].get<int>(), 0);
        EXPECT_NEAR(resp["options"][0]["score_mean"].get<double>(), exp_after_0, 1e-1);
        EXPECT_NEAR(resp["options"][1]["score_mean"].get<double>(), exp_after_1, 1e-1);
        EXPECT_GT(std::abs(exp_after_0 - exp_dec_0), 1000.0);

        // Also confirm via AsyncBatchedUafEvaluator (live server path)
        mock->reset();
        auto batched = std::make_shared<AsyncBatchedUafEvaluator>(mock, BatchedEvalConfig{8, 1000});
        auto eng_b = make_uaf_engine(batched);
        const auto resp_b = eng_b->infer_event(req, db);
        EXPECT_EQ(mock->seen_after_flags, (std::vector<float>{1.0f, 1.0f}));
        EXPECT_EQ(resp_b["best_option_index"].get<int>(), 0);
        EXPECT_NEAR(resp_b["options"][0]["score_mean"].get<double>(), exp_after_0, 1e-1);
    }

    // 2) pre_deal non-0S + supports_afterstate()==false -> hits V_dec (both 13-tok and 12-tok)
    {
        auto mock_13 = std::make_shared<EventRoutingMockEval>();
        mock_13->tokens_n = kUafNumTokens;
        mock_13->after_supported = false;
        mock_13->route_via_decode = true;
        auto eng_13 = make_uaf_engine(mock_13);

        const auto req = make_event_req("pre_deal", 2048, 0, true, 20265702ULL);
        const auto resp_13 = eng_13->infer_event(req, db);
        EXPECT_EQ(mock_13->batch_calls, 1);
        EXPECT_EQ(mock_13->seen_after_flags, (std::vector<float>{0.0f, 0.0f}));
        EXPECT_EQ(resp_13["best_option_index"].get<int>(), 1);
        EXPECT_NEAR(resp_13["options"][0]["score_mean"].get<double>(), exp_dec_0, 1e-1);
        EXPECT_NEAR(resp_13["options"][1]["score_mean"].get<double>(), exp_dec_1, 1e-1);

        auto mock_12 = std::make_shared<EventRoutingMockEval>();
        mock_12->tokens_n = kUafV1NumTokens;
        mock_12->after_supported = false;
        mock_12->route_via_decode = true;
        auto eng_12 = make_uaf_engine(mock_12);
        const auto resp_12 = eng_12->infer_event(req, db);
        EXPECT_EQ(mock_12->batch_calls, 1);
        EXPECT_EQ(resp_12["best_option_index"].get<int>(), 1);
        EXPECT_NEAR(resp_12["options"][0]["score_mean"].get<double>(), exp_dec_0, 1e-1);
        EXPECT_NEAR(resp_12["options"][1]["score_mean"].get<double>(), exp_dec_1, 1e-1);
    }

    // 3) pre_deal heuristic fallback (eval == nullptr and !eval->is_ready()) re-deals per eval_seeds[r]
    //    instead of reusing empty/stale training_distribution!
    const auto req_pre_stacked = make_event_req("pre_deal", 128, 0, true, 20265703ULL);
    const auto req_pre_empty = make_event_req("pre_deal", 128, 0, false, 20265703ULL);
    const auto req_pre_diff_seed = make_event_req("pre_deal", 128, 0, true, 20265799ULL);
    double ref_pre_mean0 = 0.0;
    double ref_pre_mean1 = 0.0;
    {
        auto eng_no_nn = make_uaf_engine(nullptr);
        const auto r_stacked = eng_no_nn->infer_event(req_pre_stacked, db);
        const auto r_empty = eng_no_nn->infer_event(req_pre_empty, db);
        ref_pre_mean0 = r_stacked["options"][0]["score_mean"].get<double>();
        ref_pre_mean1 = r_stacked["options"][1]["score_mean"].get<double>();

        // Bit-for-bit invariant to stale/stacked vs empty training_distribution & turn_colors
        EXPECT_EQ(ref_pre_mean0, r_empty["options"][0]["score_mean"].get<double>());
        EXPECT_EQ(ref_pre_mean1, r_empty["options"][1]["score_mean"].get<double>());
        EXPECT_EQ(r_stacked["options"][0]["score_std"].get<double>(),
                  r_empty["options"][0]["score_std"].get<double>());

        // Multi-threaded pre_deal re-deal matches single-threaded deterministically
        auto req_pre_mt = req_pre_stacked;
        req_pre_mt["search_config"]["num_threads"] = 4;
        const auto r_mt = eng_no_nn->infer_event(req_pre_mt, db);
        EXPECT_EQ(ref_pre_mean0, r_mt["options"][0]["score_mean"].get<double>());
        EXPECT_EQ(ref_pre_mean1, r_mt["options"][1]["score_mean"].get<double>());

        // Different seed produces different eval_seeds[r] re-deals
        const auto r_diff = eng_no_nn->infer_event(req_pre_diff_seed, db);
        EXPECT_NE(ref_pre_mean0, r_diff["options"][0]["score_mean"].get<double>());

        // Not-ready evaluator routes cleanly to heuristic pre_deal re-deal
        auto mock_unready = std::make_shared<EventRoutingMockEval>();
        mock_unready->ready = false;
        auto eng_unready = make_uaf_engine(mock_unready);
        const auto r_unready = eng_unready->infer_event(req_pre_stacked, db);
        EXPECT_EQ(mock_unready->batch_calls, 0);
        EXPECT_EQ(r_unready["options"][0]["score_mean"].get<double>(), ref_pre_mean0);

        // Must differ from post_deal using the stacked 5-rainbow board
        const auto req_post_stacked = make_event_req("post_deal", 128, 0, true, 20265703ULL);
        const auto req_post_empty = make_event_req("post_deal", 128, 0, false, 20265703ULL);
        const auto r_post_stacked = eng_no_nn->infer_event(req_post_stacked, db);
        const auto r_post_empty = eng_no_nn->infer_event(req_post_empty, db);
        EXPECT_NE(r_post_stacked["options"][0]["score_mean"].get<double>(), ref_pre_mean0);
        EXPECT_NE(r_post_stacked["options"][0]["score_mean"].get<double>(),
                  r_post_empty["options"][0]["score_mean"].get<double>());
    }

    // 4) Event V_after path NaN / Inf fallback protection (+ [uma_onnx] & [uma_mcts] warnings)
    {
        auto mock_nan = std::make_shared<EventRoutingMockEval>();
        mock_nan->after_supported = true;
        mock_nan->route_via_decode = true;
        mock_nan->poison_after_nan = true;
        auto eng_nan = make_uaf_engine(mock_nan);
        auto req_fb = make_event_req("pre_deal", 128, 0, true, 20265703ULL);
        std::string cap_nan;
        nlohmann::json resp_nan;
        {
            ScopedCerrCapture cap;
            resp_nan = eng_nan->infer_event(req_fb, db);
            cap_nan = cap.str();
        }
        EXPECT_TRUE(cap_nan.find("[uma_onnx]") != std::string::npos);
        EXPECT_TRUE(cap_nan.find("[uma_mcts]") != std::string::npos);
        EXPECT_EQ(mock_nan->batch_calls, 1);
        EXPECT_EQ(resp_nan["options"][0]["score_mean"].get<double>(), ref_pre_mean0);
        EXPECT_EQ(resp_nan["options"][1]["score_mean"].get<double>(), ref_pre_mean1);

        auto mock_inf = std::make_shared<EventRoutingMockEval>();
        mock_inf->after_supported = true;
        mock_inf->route_via_decode = true;
        mock_inf->poison_after_inf_logstd = true;
        auto eng_inf = make_uaf_engine(mock_inf);
        std::string cap_inf;
        nlohmann::json resp_inf;
        {
            ScopedCerrCapture cap;
            resp_inf = eng_inf->infer_event(req_fb, db);
            cap_inf = cap.str();
        }
        EXPECT_TRUE(cap_inf.find("[uma_onnx]") != std::string::npos);
        EXPECT_TRUE(cap_inf.find("[uma_mcts]") != std::string::npos);
        EXPECT_EQ(resp_inf["options"][0]["score_mean"].get<double>(), ref_pre_mean0);
    }

    // 5) post_deal and 0S boundary regressions
    {
        auto mock = std::make_shared<EventRoutingMockEval>();
        mock->after_supported = true;
        mock->route_via_decode = true;
        auto eng = make_uaf_engine(mock);

        // 5a) post_deal + non-0S -> stays on heuristic evaluate_event (0 NN calls)
        const auto r_post_ns = eng->infer_event(make_event_req("post_deal", 128, 0, true, 20265703ULL), db);
        EXPECT_EQ(mock->batch_calls, 0);
        EXPECT_NE(r_post_ns["options"][0]["score_mean"].get<double>(), ref_pre_mean0);

        // 5b) omitted event_phase (v2.1 compat) + non-0S -> defaults to post_deal (0 NN calls)
        mock->reset();
        const auto r_omit_ns = eng->infer_event(make_event_req("", 128, 0, true, 20265703ULL), db);
        EXPECT_EQ(mock->batch_calls, 0);
        EXPECT_EQ(r_omit_ns["options"][0]["score_mean"].get<double>(),
                  r_post_ns["options"][0]["score_mean"].get<double>());

        // 5c) post_deal + 0S -> NN V_dec (existing 0S semantics preserved)
        mock->reset();
        const auto r_post_0s = eng->infer_event(make_event_req("post_deal", 0, 0, true, 20265704ULL), db);
        EXPECT_EQ(mock->batch_calls, 1);
        EXPECT_EQ(mock->seen_after_flags, (std::vector<float>{0.0f, 0.0f}));
        EXPECT_EQ(r_post_0s["best_option_index"].get<int>(), 1);
        EXPECT_NEAR(r_post_0s["options"][0]["score_mean"].get<double>(), exp_dec_0, 1e-1);

        // 5d) pre_deal + 0S + use_afterstate==0 -> NN V_after
        mock->reset();
        const auto r_pre_0s = eng->infer_event(make_event_req("pre_deal", 0, 0, true, 20265704ULL), db);
        EXPECT_EQ(mock->batch_calls, 1);
        EXPECT_EQ(mock->seen_after_flags, (std::vector<float>{1.0f, 1.0f}));
        EXPECT_EQ(r_pre_0s["best_option_index"].get<int>(), 0);
        EXPECT_NEAR(r_pre_0s["options"][0]["score_mean"].get<double>(), exp_after_0, 1e-1);
    }
}

int main() {
    return uma::test::run_all();
}
