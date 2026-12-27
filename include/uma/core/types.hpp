#pragma once

// Core POD types, bitmasks, action definitions, and configuration structs.
// Game mechanics constants and rating structures align with hzyhhzy/UmaAi (MIT License);
// see THIRD_PARTY_NOTICES.md for full attribution.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace uma {

template <typename T, std::size_t Capacity>
struct StaticVec {
    std::array<T, Capacity> data{};
    uint16_t count = 0;

    constexpr void clear() noexcept { count = 0; }
    constexpr bool empty() const noexcept { return count == 0; }
    constexpr std::size_t size() const noexcept { return count; }
    static constexpr std::size_t capacity() noexcept { return Capacity; }

    constexpr bool push_back(const T& v) noexcept {
        if (count >= Capacity) return false;
        data[count++] = v;
        return true;
    }

    constexpr T& operator[](std::size_t i) noexcept { return data[i]; }
    constexpr const T& operator[](std::size_t i) const noexcept { return data[i]; }

    constexpr T* begin() noexcept { return data.data(); }
    constexpr T* end() noexcept { return data.data() + count; }
    constexpr const T* begin() const noexcept { return data.data(); }
    constexpr const T* end() const noexcept { return data.data() + count; }
};

enum StatIdx : int {
    STAT_SPD = 0,
    STAT_STA = 1,
    STAT_POW = 2,
    STAT_GUT = 3,
    STAT_WIT = 4,
    STAT_PT = 5
};

// Locked to UmaAi runtime convention: 5 = friend, 6 = group.
enum CardType : int {
    CARD_SPD = 0,
    CARD_STA = 1,
    CARD_POW = 2,
    CARD_GUT = 3,
    CARD_WIT = 4,
    CARD_FRIEND = 5,
    CARD_GROUP = 6
};

enum PersonKind : uint8_t {
    PERSON_NONE = 0,
    PERSON_SCENARIO_FRIEND = 1,
    PERSON_SUPPORT_CARD = 2,
    PERSON_OTHER_FRIEND = 3,
    PERSON_GROUP_CARD = 4,
    PERSON_DIRECTOR = 5,
    PERSON_REPORTER = 6,
    PERSON_NONCARD_FRIEND = 7
};

enum ActionKind : uint8_t {
    ACT_TRAIN_SPD = 0,
    ACT_TRAIN_STA = 1,
    ACT_TRAIN_POW = 2,
    ACT_TRAIN_GUT = 3,
    ACT_TRAIN_WIT = 4,
    ACT_REST = 5,
    ACT_OUTING = 6,
    ACT_INFIRMARY = 7,
    ACT_RACE = 8,
    ACT_SS_MATCH = 9
};

inline constexpr int16_t kLarcParamBase = 100;
enum LarcBuyBit : int16_t {
    LARC_BUY_NONE    = 0,
    LARC_BUY_50P     = 1 << 0,
    LARC_BUY_PT10    = 1 << 1,
    LARC_BUY_VITAL20 = 1 << 2
};

inline constexpr bool is_larc_buy_param(int16_t p) noexcept {
    return p >= kLarcParamBase && p <= kLarcParamBase + 7;
}
inline constexpr int larc_buy_mask_from_param(int16_t p) noexcept {
    return is_larc_buy_param(p) ? static_cast<int>(p - kLarcParamBase) : 0;
}
inline constexpr int16_t larc_param_from_buy_mask(int mask) noexcept {
    return (mask > 0 && mask <= 7) ? static_cast<int16_t>(kLarcParamBase + mask) : int16_t{0};
}

struct Action {
    ActionKind kind = ACT_REST;
    int16_t param = 0;

    constexpr bool operator==(const Action& o) const noexcept {
        return kind == o.kind && param == o.param;
    }
    constexpr bool operator!=(const Action& o) const noexcept {
        return !(*this == o);
    }
    constexpr bool is_training() const noexcept {
        return kind <= ACT_TRAIN_WIT;
    }
};

inline std::string action_to_string(Action a) {
    auto train_base_name = [](ActionKind k) -> const char* {
        switch (k) {
            case ACT_TRAIN_SPD: return "train_speed";
            case ACT_TRAIN_STA: return "train_stamina";
            case ACT_TRAIN_POW: return "train_power";
            case ACT_TRAIN_GUT: return "train_guts";
            case ACT_TRAIN_WIT: return "train_wit";
            default: return "unknown";
        }
    };
    static constexpr const char* kConsultNames[10] = {
        "",
        "blue_to_red",
        "blue_to_yellow",
        "red_to_blue",
        "red_to_yellow",
        "yellow_to_blue",
        "yellow_to_red",
        "all_blue",
        "all_red",
        "all_yellow"
    };
    if (a.is_training()) {
        if (a.param >= 1 && a.param <= 9) {
            return std::string("uaf_consult_") + kConsultNames[a.param] + "_" + train_base_name(a.kind);
        }
        if (is_larc_buy_param(a.param)) {
            const int mask = larc_buy_mask_from_param(a.param);
            std::string prefix = "larc";
            if ((mask & LARC_BUY_50P) != 0) prefix += "_buy50p";
            if ((mask & LARC_BUY_PT10) != 0) prefix += "_buypt10";
            if ((mask & LARC_BUY_VITAL20) != 0) prefix += "_buyvital20";
            return prefix + "_" + train_base_name(a.kind);
        }
        return train_base_name(a.kind);
    }
    switch (a.kind) {
        case ACT_REST:      return "rest";
        case ACT_OUTING:
            if (a.param == 1) return "outing_normal";
            return "outing";
        case ACT_INFIRMARY: return "infirmary";
        case ACT_RACE:
            if (a.param > 0) return "race_" + std::to_string(a.param);
            return "race";
        case ACT_SS_MATCH:  return "ss_match";
        default:
            break;
    }
    return "unknown";
}

inline bool string_to_action(std::string_view s, Action& out) {
    if (s == "train_speed")   { out = {ACT_TRAIN_SPD, 0}; return true; }
    if (s == "train_stamina") { out = {ACT_TRAIN_STA, 0}; return true; }
    if (s == "train_power")   { out = {ACT_TRAIN_POW, 0}; return true; }
    if (s == "train_guts")    { out = {ACT_TRAIN_GUT, 0}; return true; }
    if (s == "train_wit")     { out = {ACT_TRAIN_WIT, 0}; return true; }
    if (s.rfind("uaf_consult_", 0) == 0) {
        static constexpr std::string_view kConsultNames[10] = {
            "",
            "blue_to_red",
            "blue_to_yellow",
            "red_to_blue",
            "red_to_yellow",
            "yellow_to_blue",
            "yellow_to_red",
            "all_blue",
            "all_red",
            "all_yellow"
        };
        const std::string_view rest = s.substr(12);
        for (int16_t xt = 1; xt <= 9; ++xt) {
            const std::string_view cname = kConsultNames[xt];
            if (rest.rfind(cname, 0) == 0 && rest.size() > cname.size() && rest[cname.size()] == '_') {
                const std::string_view train_part = rest.substr(cname.size() + 1);
                Action base{};
                if (train_part == "train_speed")        { base = {ACT_TRAIN_SPD, xt}; out = base; return true; }
                if (train_part == "train_stamina")      { base = {ACT_TRAIN_STA, xt}; out = base; return true; }
                if (train_part == "train_power")        { base = {ACT_TRAIN_POW, xt}; out = base; return true; }
                if (train_part == "train_guts")         { base = {ACT_TRAIN_GUT, xt}; out = base; return true; }
                if (train_part == "train_wit")          { base = {ACT_TRAIN_WIT, xt}; out = base; return true; }
            }
        }
        return false;
    }
    if (s.rfind("larc_", 0) == 0) {
        std::string_view rest = s.substr(5);
        int mask = 0;
        while (true) {
            if (rest.rfind("buy50p_", 0) == 0) {
                mask |= LARC_BUY_50P;
                rest.remove_prefix(7);
            } else if (rest.rfind("buypt10_", 0) == 0) {
                mask |= LARC_BUY_PT10;
                rest.remove_prefix(8);
            } else if (rest.rfind("buyvital20_", 0) == 0) {
                mask |= LARC_BUY_VITAL20;
                rest.remove_prefix(11);
            } else {
                break;
            }
        }
        if (mask > 0) {
            const int16_t p = larc_param_from_buy_mask(mask);
            if (rest == "train_speed")   { out = {ACT_TRAIN_SPD, p}; return true; }
            if (rest == "train_stamina") { out = {ACT_TRAIN_STA, p}; return true; }
            if (rest == "train_power")   { out = {ACT_TRAIN_POW, p}; return true; }
            if (rest == "train_guts")    { out = {ACT_TRAIN_GUT, p}; return true; }
            if (rest == "train_wit")     { out = {ACT_TRAIN_WIT, p}; return true; }
        }
        return false;
    }
    if (s == "rest")          { out = {ACT_REST, 0}; return true; }
    if (s == "outing")        { out = {ACT_OUTING, 0}; return true; }
    if (s == "outing_normal") { out = {ACT_OUTING, 1}; return true; }
    if (s == "infirmary")     { out = {ACT_INFIRMARY, 0}; return true; }
    if (s == "ss_match")      { out = {ACT_SS_MATCH, 0}; return true; }
    if (s == "race")          { out = {ACT_RACE, 0}; return true; }
    if (s.rfind("race_", 0) == 0 && s.size() > 5) {
        int val = 0;
        for (std::size_t i = 5; i < s.size(); ++i) {
            if (s[i] < '0' || s[i] > '9') return false;
            val = val * 10 + (s[i] - '0');
        }
        out = {ACT_RACE, static_cast<int16_t>(val)};
        return true;
    }
    return false;
}

enum StatusBit : uint16_t {
    STATUS_NONE              = 0,
    // Positive statuses
    STATUS_CHARMING          = 1u << 0,
    STATUS_HOT_TOPIC         = 1u << 1,
    STATUS_PRACTICE_PERFECT  = 1u << 2,
    STATUS_FAST_LEARNER      = 1u << 3,
    STATUS_POSITIVE_THINKING = 1u << 4,
    // Negative statuses
    STATUS_NIGHT_OWL         = 1u << 8,
    STATUS_SLACKER           = 1u << 9,
    STATUS_PRACTICE_POOR     = 1u << 10,
    STATUS_MIGRAINE          = 1u << 11,
    STATUS_SLOW_METABOLISM   = 1u << 12,
    STATUS_SKIN_OUTBREAK     = 1u << 13
};

inline constexpr uint16_t STATUS_ALL_NEGATIVE_MASK =
    STATUS_NIGHT_OWL | STATUS_SLACKER | STATUS_PRACTICE_POOR |
    STATUS_MIGRAINE | STATUS_SLOW_METABOLISM | STATUS_SKIN_OUTBREAK;

constexpr bool has_negative_status(uint16_t mask) noexcept {
    return (mask & STATUS_ALL_NEGATIVE_MASK) != 0;
}

inline uint16_t status_from_name(std::string_view name) noexcept {
    if (name == "charming")          return STATUS_CHARMING;
    if (name == "hot_topic")         return STATUS_HOT_TOPIC;
    if (name == "practice_perfect")  return STATUS_PRACTICE_PERFECT;
    if (name == "fast_learner")      return STATUS_FAST_LEARNER;
    if (name == "positive_thinking") return STATUS_POSITIVE_THINKING;
    if (name == "night_owl")         return STATUS_NIGHT_OWL;
    if (name == "slacker")           return STATUS_SLACKER;
    if (name == "practice_poor")     return STATUS_PRACTICE_POOR;
    if (name == "migraine")          return STATUS_MIGRAINE;
    if (name == "slow_metabolism")   return STATUS_SLOW_METABOLISM;
    if (name == "skin_outbreak")     return STATUS_SKIN_OUTBREAK;
    return STATUS_NONE;
}

enum class GoalMode : uint8_t {
    Rating = 0,
    CustomWeights = 1
};

struct GoalConfig {
    GoalMode mode = GoalMode::Rating;
    std::array<int, 5> stat_targets = {1400, 1000, 1200, 1000, 1200};
    std::array<double, 5> weights_below_target = {1.0, 1.0, 1.0, 0.85, 0.9};
    std::array<double, 5> weights_above_target = {0.25, 0.15, 0.2, 0.15, 0.15};
    double skill_pt_weight = 0.45;
    bool allow_optional_race = true;
    double optional_race_bias = 0.0;
};

struct SearchConfig {
    int time_budget_ms = 250;
    int max_simulations = 4096;
    int num_threads = 4;
    int max_depth = 6;
    int nn_leaf_batch_size = 8;
    double risk_lambda = 0.0;
    double c_puct = 2.5;
    double fpu_reduction = 0.8;
    double pw_c = 0.8;
    double pw_alpha = 0.35;
    uint8_t root_select_by_visits = 1;
    uint64_t seed = 42;
};

struct EventSkillHint {
    int skill_id = 0;
    std::string name;
    int level = 1;
};

struct EventOutcome {
    double prob = 1.0;
    std::array<int, 5> stats = {0, 0, 0, 0, 0};
    int energy = 0;
    int max_energy = 0;
    int mood = 0;
    int skill_pt = 0;
    int bond = 0;
    int fans = 0;
    uint16_t add_statuses = 0;
    uint16_t remove_statuses = 0;
    bool remove_all_negative = false;
    bool chain_end = false;
    std::vector<EventSkillHint> skill_hints;
};

struct EventOption {
    int index = 0;
    std::string label;
    std::vector<EventOutcome> outcomes;
};

struct EventContext {
    std::string event_id;
    std::string cn_title;
    std::string category;
    int owner_id = 0;
    int chain_step = 0;
    std::vector<EventOption> options;
    std::unordered_map<std::string, double> skill_values_by_name;
    std::unordered_map<int, double> skill_values_by_id;
};

inline double compute_event_outcome_skill_bonus(
    const EventOutcome& outcome,
    const EventContext& ctx) noexcept {
    double bonus = 0.0;
    for (const auto& h : outcome.skill_hints) {
        double val = 0.0;
        bool matched = false;
        if (h.skill_id > 0) {
            auto it = ctx.skill_values_by_id.find(h.skill_id);
            if (it != ctx.skill_values_by_id.end()) {
                val = it->second;
                matched = true;
            }
        }
        if (!matched && !h.name.empty()) {
            auto it = ctx.skill_values_by_name.find(h.name);
            if (it != ctx.skill_values_by_name.end()) {
                val = it->second;
                matched = true;
            }
        }
        if (matched) {
            bonus += val;
        }
    }
    return bonus;
}

static_assert(std::is_trivially_copyable_v<Action>);
static_assert(std::is_trivially_copyable_v<GoalConfig>);
static_assert(std::is_trivially_copyable_v<SearchConfig>);

}  // namespace uma
