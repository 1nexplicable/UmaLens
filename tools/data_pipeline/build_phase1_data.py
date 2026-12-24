#!/usr/bin/env python3
"""
Phase 1 (+ Phase 2 UAF & Phase 4 Export) unified offline data build pipeline.

Data precedence (highest -> lowest):
  1. Local CN `master.mdb` extracted intermediate (`.gemini/mdb_extracted/master_cn.json`) if present
  2. Cached BWIKI CN Lua database modules (`.gemini/bwiki_cache/modules/`)
  3. Cloned `hzyhhzy/UmaAi` (`master` + `UAF` branches in `.gemini/umaai_master` / `.gemini/umaai_uaf`)

Strict project rules:
  - Support cards are SSR ONLY (`rarity == 3`) by default (`--include-all-rarities` optional).
  - Zero copyrighted assets, zero official dialogue/story prose, zero `master.mdb` tracked in repo.
  - Emits sanitized pure-numeric JSON datasets under `data/`.
"""

import argparse
import collections
import datetime
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from extract_master_mdb import (
    APTITUDE_MAP,
    CARD_TYPE_SHORT,
    RARITY_SSR,
    RUNNING_STYLE_TO_TACTIC,
    build_card_from_raw_tables,
    extract_training_table,
)
from lua_parser import load_lua_table
from parse_bwiki_events import (
    build_event_catalog,
    get_core_seeded_events,
    parse_cached_bwiki_pages,
)
from parse_pretty_derby_events import parse_pretty_derby_db

UAF_LINK_CHARAS = [9044, 1027, 1035, 1048, 1072, 1077]

# Grade mapping in master.mdb `race.grade`
RACE_GRADE_MAP = {
    100: "G1",
    200: "G2",
    300: "G3",
    400: "OP",
    700: "Pre-OP",
    800: "Maiden",
    900: "Debut",
    999: "EX",
}


def read_text_auto(path: pathlib.Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_cpp_int_array(cpp_text: str, symbol: str) -> List[int]:
    m = re.search(rf"{re.escape(symbol)}[^=]*=\s*\{{(.*?)\}};", cpp_text, re.S)
    if not m:
        raise ValueError(f"Could not find C++ array `{symbol}`")
    # Strip C++ single-line comments before extracting ints
    cleaned = re.sub(r"//[^\n]*", "", m.group(1))
    return [int(x) for x in re.findall(r"-?\d+", cleaned)]


def parse_uaf_training_table_from_cpp(cpp_text: str) -> List[List[List[List[int]]]]:
    nums = parse_cpp_int_array(cpp_text, "GameConstants::TrainingBasicValue")
    expected = 3 * 5 * 5 * 7
    if len(nums) != expected:
        raise ValueError(f"Expected {expected} ints in TrainingBasicValue, got {len(nums)}")
    out = []
    idx = 0
    for _c in range(3):
        color_tbl = []
        for _t in range(5):
            tr_tbl = []
            for _lv in range(5):
                tr_tbl.append(nums[idx : idx + 7])
                idx += 7
            color_tbl.append(tr_tbl)
        out.append(color_tbl)
    return out


def extract_lua_balanced_block(txt: str, var_name: str) -> str:
    m = re.search(rf"^{var_name}\s*=\s*\{{", txt, re.M)
    if not m:
        raise ValueError(f"Missing `{var_name}`")
    start = m.end() - 1
    depth = 0
    for i in range(start, len(txt)):
        ch = txt[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return txt[start : i + 1]
    raise ValueError(f"Unbalanced braces for `{var_name}`")


def verify_uaf_table_against_bwiki(uaf_tbl: List[List[List[List[int]]]], lua_path: pathlib.Path) -> bool:
    """Cross-verify all 3x5x5x6 cells of UmaAi UAF table against BWIKI `模块:UAF基础能力提升`."""
    if not lua_path.exists():
        return False
    txt = lua_path.read_text(encoding="utf-8")
    names = ["sphere", "fight", "free"]  # blue, red, yellow
    for c_idx, var_name in enumerate(names):
        block = extract_lua_balanced_block(txt, var_name)
        nums = [int(x) for x in re.findall(r"-?\d+", block)]
        assert len(nums) == 5 * 5 * 6, f"{var_name} length mismatch: {len(nums)}"
        k = 0
        for t in range(5):
            for lv in range(5):
                bwiki_6 = nums[k : k + 6]
                umaai_6 = uaf_tbl[c_idx][t][lv][:6]
                assert bwiki_6 == umaai_6, f"UAF mismatch color={c_idx} train={t} lv={lv}: {bwiki_6} vs {umaai_6}"
                k += 6
    return True


def build_core_constants(umaai_uaf_dir: pathlib.Path) -> Dict[str, Any]:
    gc_cpp = read_text_auto(umaai_uaf_dir / "UmaSimulator/GameDatabase/GameConstants.cpp")
    rating_table = parse_cpp_int_array(gc_cpp, "GameConstants::FiveStatusFinalScore")
    assert len(rating_table) == 2801, f"Expected 2801 rating entries, got {len(rating_table)}"

    return {
        "schema_version": "2.1",
        "attribution": "Core rating table & baseline constants referenced from hzyhhzy/UmaAi (MIT License).",
        "total_turns": 78,
        "career_turns": 72,
        "debut_turn": 11,
        "inheritance_turns": [29, 53],
        "summer_camp_turns": [36, 37, 38, 39, 60, 61, 62, 63],
        "ura_finale_race_turns": [73, 75, 77],
        "new_year_lottery_turn": 48,
        "unique_skill_upgrade_turns": [49, 53, 70],
        "initial_energy": 100,
        "initial_max_energy": 100,
        "hard_max_energy": 120,
        "initial_mood": 3,
        "initial_skill_pt": 120,
        "stat_softcap_threshold": 1200,
        "mood_training_multipliers": [0.8, 0.9, 1.0, 1.1, 1.2],
        "training_partner_bonus_per_card": 0.05,
        "training_single_gain_cap": 100,
        "pt_score_rate_default": 2.0,
        "pt_score_rate_fast_learner": 2.2,
        "unique_skill_level_score_3star_plus": 170,
        "unique_skill_level_score_1_2star": 120,
        "failure_curve": {
            "formula": "clamp(round((A*(x0 - energy)^2 + B*(x0 - energy)) * fail_rate_mult) + bias, 0, 100)",
            "A": 0.025,
            "B": 1.25,
            "max_base_fail_rate": 99,
            "practice_perfect_bias": -2,
            "practice_poor_bias": 2,
        },
        "bond_gains": {
            "support_card_training": 7,
            "support_card_hint": 5,
            "friend_card_training": 4,
            "director_training": 7,
            "reporter_training": 9,
            "charming_bonus": 2,
            "shining_threshold": 80,
            "max_bond": 100,
        },
        "card_distribution_weights": {
            "stat_card_base": [100, 100, 100, 100, 100, 50],  # [spd, sta, pow, gut, wit, absent]; specialty adds +specialty_priority
            "friend_or_group_card": [100, 100, 100, 100, 100, 100],
            "npc_director_or_reporter": [100, 100, 100, 100, 100, 200],
            "reporter_unlock_turn": 13,
            "max_heads_per_facility": 5,
        },
        "npc_training_bonuses": {
            "director": {
                "bond_thresholds": [0, 40, 60, 80],
                "skill_pt_gain": [2, 3, 4, 5],
                "bond_gain": 7,
            },
            "reporter": {
                "bond_thresholds": [0, 40, 60, 80],
                "primary_stat_gain": [2, 3, 4, 5],
                "bond_gain": 9,
                "finale_all_stats": [0, 0, 3, 5],
                "finale_skill_pt": [5, 10, 10, 20],
            },
        },
        "unique_skill_upgrade_rules": {
            "valentine_turn": 49,
            "valentine_fans_turf": 60000,
            "valentine_fans_dirt": 40000,
            "fan_fest_turn": 53,
            "fan_fest_fans_turf": 70000,
            "fan_fest_fans_dirt": 60000,
            "fan_fest_director_bond": 60,
            "christmas_turn": 70,
            "christmas_fans_turf": 120000,
            "christmas_fans_dirt": 80000,
        },
        "hint_base_prob": 0.06,
        "rest_outcomes": [
            {"label": "well_rested", "prob": 0.25, "energy": 70, "add_statuses": []},
            {"label": "normal", "prob": 0.57, "energy": 50, "add_statuses": []},
            {"label": "sleep_deprived", "prob": 0.18, "energy": 30, "night_owl_prob": 0.25},
        ],
        "summer_rest": {"energy": 40, "mood": 1},
        "normal_outing_outcomes": [
            {"prob": 0.5, "mood": 2, "energy": 0},
            {"prob": 0.5, "mood": 1, "energy": 10},
        ],
        "infirmary": {"energy": 20, "cure_all_negative_prob": 1.0},
        "training_fail_penalties": {
            "minor": {"primary_stat": -5, "mood": -1, "practice_poor_prob": 0.1},
            "major": {"primary_stat": -10, "all_stats": -4, "mood": -3, "energy": 10, "practice_poor_prob": 0.5},
        },
        "inheritance": {
            "initial_stat_per_blue_star": 7,
            "turn_stat_per_blue_star": 6,
            "initial_cap_per_blue_star_internal": 10.68,
            "turn_cap_per_blue_star_internal": 2,
            "turn_random_cap_max_internal": 7,
        },
        "generic_random_event_stats": {
            "support_event_prob": 0.25,
            "support_event_strength_default": 20,
            "support_event_bond_gain": 5,
            "uma_all_stat_3_prob": 0.10,
            "energy_plus_5_prob": 0.10,
            "energy_plus_10_prob": 0.02,
            "mood_up_prob": 0.02,
            "mood_down_prob": 0.04,
        },
        "status_effects": {
            "charming": {"type": "positive", "cn_name": "爱娇○", "bond_bonus": 2},
            "hot_topic": {"type": "positive", "cn_name": "备受瞩目", "npc_bond_bonus": 2},
            "practice_perfect": {"type": "positive", "cn_name": "擅长练习○", "fail_rate_bias": -2},
            "fast_learner": {"type": "positive", "cn_name": "聪颖", "skill_discount_pct": 10},
            "positive_thinking": {"type": "positive", "cn_name": "正向思考", "blocks_one_mood_drop": True},
            "night_owl": {"type": "negative", "cn_name": "熬夜", "turn_trigger_prob": 0.2, "energy": -10, "mood_drop_prob": 0.5},
            "slacker": {"type": "negative", "cn_name": "偷懒癖", "training_skip_prob": 0.25},
            "practice_poor": {"type": "negative", "cn_name": "不擅长练习", "fail_rate_bias": 2},
            "migraine": {"type": "negative", "cn_name": "偏头痛", "blocks_mood_up": True},
            "slow_metabolism": {"type": "negative", "cn_name": "发胖倾向", "blocks_speed_gain": True},
            "skin_outbreak": {"type": "negative", "cn_name": "皮肤粗糙", "turn_trigger_prob": 0.15, "mood": -1},
        },
        "card_type_enum": {
            "0": "speed",
            "1": "stamina",
            "2": "power",
            "3": "guts",
            "4": "wit",
            "5": "friend",
            "6": "group",
        },
        "unique_effect_types": {
            "0": "none_or_static_merged",
            "1": "bond_ge_80_apply",
            "2": "bond_ge_100_apply",
            "3": "bond_ge_threshold_off_specialty_training_up",
            "4": "fans_scale_training_up",
            "5": "deck_types_initial_stat_up",
            "6": "friendship_training_count_scale",
            "7": "lower_energy_higher_friendship",
            "8": "higher_max_energy_higher_training",
            "9": "total_deck_bond_scale_training",
            "10": "training_card_count_scale_training",
            "11": "facility_level_scale_training",
            "12": "random_zero_fail_rate",
            "13": "on_shining_training_apply",
            "14": "remaining_energy_scale_training",
            "15": "deck_card_effect_up",
            "16": "bought_skill_type_count_scale",
            "17": "total_facility_level_scale_training",
            "18": "bond_ge_threshold_appear_2_slots",
            "19": "bond_ge_threshold_deck_appear_rate_up",
            "20": "bond_ge_80_deck_types_stat_bonus",
            "21": "deck_distinct_types_ge_threshold_apply",
            "22": "director_special",
        },
        "stat_rating_table": rating_table,
    }


def build_ura_scenario(modules_dir: pathlib.Path, mdb_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    cn_te = load_lua_table(modules_dir / "模块_简中剧本数据库内容.lua", "single_mode_training_effect")
    jp_te = load_lua_table(modules_dir / "模块_日服剧本数据库内容.lua", "single_mode_training_effect")

    ura_cn_v1 = extract_training_table(cn_te, 1)
    ura_reworked = extract_training_table(jp_te, 1)
    assert ura_cn_v1 is not None and ura_reworked is not None

    mdb_ura = (mdb_data or {}).get("scenario_training_effects", {}).get("1")
    if mdb_ura:
        active_table = mdb_ura
        active_source = "master_mdb_cn"
    else:
        active_table = ura_reworked
        active_source = "bwiki_ura_reworked_3rd_anni"

    stat_caps_raw = (mdb_data or {}).get("scenario_stat_caps", {}).get("1") or [1400, 1400, 1400, 1400, 1400]
    stat_caps_internal = [c if c <= 1200 else 1200 + (c - 1200) * 2 for c in stat_caps_raw]

    fail_rate_basic = (mdb_data or {}).get("ura_fail_rates") or [
        [520, 524, 528, 532, 536],  # Speed
        [507, 511, 515, 519, 523],  # Stamina
        [516, 520, 524, 528, 532],  # Power
        [532, 536, 540, 544, 548],  # Guts
        [320, 321, 322, 323, 324],  # Wit
    ]

    return {
        "schema_version": "2.1",
        "scenario_id": 1,
        "scenario_key": "ura",
        "cn_name": "新设！URA总决赛",
        "total_turns": 78,
        "stat_caps_raw": stat_caps_raw,
        "stat_caps_legacy": [1200, 1200, 1200, 1200, 1200],
        "stat_caps_internal_doubled": stat_caps_internal,
        "facility_upgrade_thresholds": [0, 4, 8, 12, 16],
        "summer_camp_forces_lv5": True,
        "active_training_source": active_source,
        "training_basic_values": active_table,  # [5 trainings][5 levels][spd,sta,pow,gut,wit,pt,vital]
        "training_basic_values_reworked": ura_reworked,
        "training_basic_values_cn_v1_legacy": ura_cn_v1,
        "fail_rate_basic": fail_rate_basic,
        "career_race_base_reward": {"all_stats": 3, "skill_pt": 45, "director_bond": 4},
        "optional_race_base_rewards": {
            "G1": {"all_stats": 3, "skill_pt": 45, "energy": -15},
            "G2": {"all_stats": 2, "skill_pt": 35, "energy": -15},
            "G3": {"all_stats": 2, "skill_pt": 35, "energy": -15},
            "OP": {"all_stats": 1, "skill_pt": 30, "energy": -15},
            "Pre-OP": {"all_stats": 1, "skill_pt": 30, "energy": -15},
        },
        "ura_finale_races": [
            {"stage": "qualifier", "turn": 73, "all_stats": 10, "skill_pt": 40},
            {"stage": "semifinal", "turn": 75, "all_stats": 10, "skill_pt": 60},
            {"stage": "final", "turn": 77, "all_stats": 10, "skill_pt": 80},
        ],
        "ura_finale_completion_bonus": {"all_stats": 15, "skill_pt": 40},
        "friend_tazuna_ssr": {
            "card_id": 30021,
            "chara_id": 9001,
            "unlock_prob_low_bond": 0.10,
            "unlock_prob_high_bond": 0.18,
            "high_bond_threshold": 60,
            "click_event_prob": 0.40,
            "uses_card_event_multipliers": True,
            "cures_negative_status_on_stages": [2, 4],
        },
    }


def build_uaf_scenario(umaai_uaf_dir: pathlib.Path, modules_dir: pathlib.Path) -> Tuple[Dict[str, Any], bool]:
    gc_cpp = read_text_auto(umaai_uaf_dir / "UmaSimulator/GameDatabase/GameConstants.cpp")
    uaf_tbl = parse_uaf_training_table_from_cpp(gc_cpp)
    bwiki_verified = verify_uaf_table_against_bwiki(uaf_tbl, modules_dir / "模块_UAF基础能力提升.lua")

    win_bonus = parse_cpp_int_array(gc_cpp, "GameConstants::UAF_WinNumTrainingBonus")
    red_buff = parse_cpp_int_array(gc_cpp, "GameConstants::UAF_RedBuffBonus")
    link_bonus = parse_cpp_int_array(gc_cpp, "GameConstants::UAF_LinkNumBonus")
    link_bonus_summer = parse_cpp_int_array(gc_cpp, "GameConstants::UAF_LinkNumBonusXiahesu")

    uaf = {
        "schema_version": "2.1",
        "scenario_id": 7,
        "scenario_key": "uaf",
        "cn_name": "U.A.F. Ready GO! ～运动员们的闪耀时刻～",
        "attribution": "UAF static mechanics referenced from hzyhhzy/UmaAi (UAF branch, MIT License) & cross-verified against BWIKI 模块:UAF基础能力提升.",
        "bwiki_table_cross_verified": bwiki_verified,
        "total_turns": 78,
        "stat_caps_raw": [1700, 1500, 1500, 1500, 1300],
        "stat_caps_internal_doubled": [2200, 1800, 1800, 1800, 1400],
        "colors": ["blue", "red", "yellow"],
        "color_cn_names": ["球类(蓝)", "对抗(红)", "自由(黄)"],
        "fail_rate_basic": 504,
        "training_basic_values": uaf_tbl,  # [3 colors][5 trainings][5 levels][spd,sta,pow,gut,wit,pt,vital]
        "link_chara_ids": UAF_LINK_CHARAS,
        "max_sport_level": 100,
        "sport_level_to_facility_lv_thresholds": [0, 20, 30, 40, 50],
        "card_num_level_bonus": [0, 1, 2, 2, 3, 3],
        "base_level_gain": 3,
        "shining_level_gain_mult": 2,
        "non_train_prev_turn_level_bonus": 3,
        "heat_buff_level_step": 50,
        "heat_buff_charges_per_trigger": 2,
        "win_num_training_bonus": win_bonus,
        "red_buff_bonus": red_buff,
        "blue_buff_pt_bonus": 20,
        "link_num_bonus": link_bonus,
        "link_num_bonus_summer": link_bonus_summer,
        "consultations_per_period": 3,
        "consultation_reset_turns": [11, 23, 35, 47, 59, 71],
        "competitions": [
            {"index": 0, "turn": 23, "required_level": 10, "base_stat_under12": 3, "base_stat_12plus": 5, "pt_under12": 30, "pt_12plus": 40},
            {"index": 1, "turn": 35, "required_level": 20, "base_stat_under12": 5, "base_stat_12plus": 10, "pt_under12": 40, "pt_12plus": 50},
            {"index": 2, "turn": 47, "required_level": 30, "base_stat_under12": 10, "base_stat_12plus": 15, "pt_under12": 50, "pt_12plus": 60},
            {"index": 3, "turn": 59, "required_level": 40, "base_stat_under12": 15, "base_stat_12plus": 20, "pt_under12": 60, "pt_12plus": 70},
            {"index": 4, "turn": 71, "required_level": 50, "base_stat_under12": 20, "base_stat_12plus": 25, "pt_under12": 70, "pt_12plus": 80},
        ],
        "competition_link_uma_stat_bonus": 3,
        "competition_perfect_15_bonus": {"mood": 1, "energy": 15},
        "finale_rewards": {
            "all_15_wins": {"all_stats": 55, "skill_pt": 180},
            "all_12_plus_wins": {"all_stats": 30, "skill_pt": 130},
            "default": {"all_stats": 20, "skill_pt": 70},
            "total_level_1200_pt_bonus": 60,
            "total_level_under_1200_pt_bonus": 20,
        },
        "friend_ryoka_ssr": {
            "card_id": 30188,
            "chara_id": 9044,
            "unlock_prob_low_bond": 0.08,
            "unlock_prob_high_bond": 0.15,
            "high_bond_threshold": 60,
            "click_event_prob": 0.40,
            "vital_bonus_by_lb": [1.4, 1.45, 1.5, 1.55, 1.6],
            "status_bonus_by_lb": [1.2, 1.21, 1.23, 1.25, 1.25],
            "outing_all_sport_level_gain": 1,
        },
    }
    return uaf, bwiki_verified


def convert_umaai_card(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an UmaAi `cardDB.json` entry into our clean Phase 1 schema."""
    lb_values = []
    for lv in raw.get("cardValue", []):
        lb_values.append(
            {
                "friendship_bonus": lv.get("youQing", 0),
                "mood_bonus": lv.get("ganJing", 0),
                "training_bonus": lv.get("xunLian", 0),
                "stat_bonus": list(lv.get("bonus", [0, 0, 0, 0, 0, 0])),
                "initial_stat": list(lv.get("initialBonus", [0, 0, 0, 0, 0, 0])),
                "initial_bond": lv.get("initialJiBan", 0),
                "race_bonus": lv.get("saiHou", 0),
                "fan_bonus": lv.get("fanBonus", 0),
                "hint_level": lv.get("hintLevel", 0),
                "hint_rate": lv.get("hintProbIncrease", 0),
                "hint_bonus": list(lv.get("hintBonus", [0, 0, 0, 0, 0, 5])),
                "specialty_priority": lv.get("deYiLv", 0),
                "fail_rate_down": lv.get("failRateDrop", 0),
                "energy_cost_down": lv.get("vitalCostDrop", 0),
                "wit_energy_bonus": lv.get("wizVitalBonus", 0),
                "event_recovery_up": lv.get("eventRecoveryAmountUp", 0),
                "event_effect_up": lv.get("eventEffectUp", 0),
            }
        )

    cid = int(raw["cardId"])
    chara_id = int(raw["charaId"])
    return {
        "card_id": cid,
        "chara_id": chara_id,
        "cn_name": raw.get("cardName", ""),
        "cn_full_name": raw.get("fullName", ""),
        "rarity": int(raw.get("rarity", 0)),
        "card_type": int(raw.get("cardType", 0)),
        "is_cn_live": False,
        "is_uaf_link": chara_id in UAF_LINK_CHARAS,
        "unique_effect_type": int(raw.get("uniqueEffectType", 0)),
        "unique_effect_params": list(raw.get("uniqueEffectParam", [])),
        "unique_effect_extra_params": [],
        "lb_values": lb_values,
        "source": "umaai_master",
    }


def build_support_cards(
    umaai_master_dir: pathlib.Path,
    modules_dir: pathlib.Path,
    mdb_data: Optional[Dict[str, Any]],
    ssr_only: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Merge UmaAi baseline + BWIKI CN Lua tables + optional local master.mdb (SSR only by default)."""
    umaai_raw = json.loads((umaai_master_dir / "db/cardDB.json").read_text(encoding="utf-8"))
    cards: Dict[str, Any] = {}
    for k, v in umaai_raw.items():
        if ssr_only and int(v.get("rarity", 0)) != RARITY_SSR:
            continue
        cards[str(int(k))] = convert_umaai_card(v)

    # Parse BWIKI CN `support_card_data` + `support_card_effect_table` + `support_card_unique_effect`
    sc_lua = modules_dir / "模块_简中支援卡效果数据库内容.lua"
    cn_names_lua = modules_dir / "模块_简中数据库内容.lua"
    cn_sc_names = {int(r["index"]): r["text"] for r in load_lua_table(cn_names_lua, "text_data_75")}

    sc_rows = load_lua_table(sc_lua, "support_card_data")
    eff_rows = load_lua_table(sc_lua, "support_card_effect_table")
    uniq_rows = load_lua_table(sc_lua, "support_card_unique_effect")

    eff_by_id: Dict[int, List[Dict[str, int]]] = collections.defaultdict(list)
    for er in eff_rows:
        eff_by_id[int(er["id"])].append({k: int(v) for k, v in er.items() if v.lstrip("-").isdigit()})
    uniq_by_id: Dict[int, Dict[str, int]] = {}
    for ur in uniq_rows:
        uniq_by_id[int(ur["id"])] = {k: int(v) for k, v in ur.items() if v.lstrip("-").isdigit()}

    compare_fields = [
        "friendship_bonus",
        "mood_bonus",
        "training_bonus",
        "stat_bonus",
        "initial_stat",
        "initial_bond",
        "race_bonus",
        "specialty_priority",
        "fail_rate_down",
        "energy_cost_down",
        "wit_energy_bonus",
        "event_recovery_up",
        "event_effect_up",
    ]
    cross_diffs: List[Dict[str, Any]] = []
    cn_live_count = 0

    for sr in sc_rows:
        rarity = int(sr["rarity"])
        if ssr_only and rarity != RARITY_SSR:
            continue
        cid = int(sr["id"])
        cid_s = str(cid)
        cn_live_count += 1
        sr_int = {k: int(v) for k, v in sr.items() if v.lstrip("-").isdigit()}
        eff_id = sr_int.get("effect_table_id") or cid
        uniq_id = sr_int.get("unique_effect_id") or cid
        cn_full = cn_sc_names.get(cid, "")
        bwiki_card = build_card_from_raw_tables(
            sr_int,
            eff_by_id.get(eff_id, []),
            uniq_by_id.get(uniq_id),
            cn_full_name=cn_full,
            has_hint_skills=True,
        )

        if cid_s in cards:
            base = cards[cid_s]
            # Cross-check LB4 (max LB) numeric values between BWIKI CN and UmaAi
            b4 = bwiki_card["lb_values"][4]
            u4 = base["lb_values"][4]
            field_diffs = {}
            for f in compare_fields:
                if b4[f] != u4[f]:
                    field_diffs[f] = {"bwiki_cn": b4[f], "umaai": u4[f]}
            if field_diffs:
                cross_diffs.append({"card_id": cid, "cn_name": bwiki_card["cn_name"], "lb4_diffs": field_diffs})

            # Apply official CN names & CN live flag + CN fan_bonus + CN numeric values
            # Preserve UmaAi's tuned hint_bonus (accounts for skill-less cards)
            for lb in range(5):
                bwiki_card["lb_values"][lb]["hint_bonus"] = base["lb_values"][lb]["hint_bonus"]
            base["cn_name"] = bwiki_card["cn_name"] or base["cn_name"]
            base["cn_full_name"] = bwiki_card["cn_full_name"] or base["cn_full_name"]
            base["card_type"] = bwiki_card["card_type"]
            base["unique_effect_type"] = bwiki_card["unique_effect_type"]
            base["unique_effect_params"] = bwiki_card["unique_effect_params"]
            base["unique_effect_extra_params"] = bwiki_card.get("unique_effect_extra_params", [])
            base["is_cn_live"] = True
            base["lb_values"] = bwiki_card["lb_values"]
            base["source"] = "bwiki_cn+umaai"
        else:
            bwiki_card["is_cn_live"] = True
            bwiki_card["is_uaf_link"] = bwiki_card["chara_id"] in UAF_LINK_CHARAS
            bwiki_card["source"] = "bwiki_cn"
            cards[cid_s] = bwiki_card

    # Apply local CN master.mdb override (highest priority if provided)
    mdb_applied = 0
    if mdb_data and mdb_data.get("support_cards"):
        for cid_s, mc in mdb_data["support_cards"].items():
            if ssr_only and int(mc.get("rarity", 0)) != RARITY_SSR:
                continue
            mdb_applied += 1
            if cid_s in cards:
                for lb in range(5):
                    mc["lb_values"][lb]["hint_bonus"] = cards[cid_s]["lb_values"][lb]["hint_bonus"]
            mc["is_cn_live"] = True
            mc["is_uaf_link"] = int(mc["chara_id"]) in UAF_LINK_CHARAS
            cards[cid_s] = mc

    ordered = {k: cards[k] for k in sorted(cards.keys(), key=int)}
    stats = {
        "total_ssr_cards": len(ordered),
        "cn_live_ssr_cards": sum(1 for c in ordered.values() if c["is_cn_live"]),
        "upcoming_jp_ssr_cards": sum(1 for c in ordered.values() if not c["is_cn_live"]),
        "mdb_overridden_cards": mdb_applied,
        "bwiki_cn_vs_umaai_lb4_diff_count": len(cross_diffs),
        "bwiki_cn_vs_umaai_lb4_diffs_sample": cross_diffs[:15],
    }
    return ordered, stats


def build_umas(
    umaai_master_dir: pathlib.Path,
    modules_dir: pathlib.Path,
    mdb_data: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    umaai_raw = json.loads((umaai_master_dir / "db/umaDB.json").read_text(encoding="utf-8"))
    cn_db = modules_dir / "模块_简中数据库内容.lua"
    full_db = modules_dir / "模块_数据库内容.lua"

    cn_costumes = {int(r["index"]): r["text"] for r in load_lua_table(cn_db, "text_data_5")}
    cn_charas = {int(r["index"]): r["text"] for r in load_lua_table(cn_db, "text_data_6")}
    card_data_map = {int(r["id"]): r for r in load_lua_table(full_db, "card_data")}
    rarity_by_card: Dict[int, List[Dict[str, str]]] = collections.defaultdict(list)
    for rr in load_lua_table(full_db, "card_rarity_data"):
        rarity_by_card[int(rr["card_id"])].append(rr)

    umas: Dict[str, Any] = {}
    for uid_s, u in umaai_raw.items():
        uid = int(uid_s)
        chara_id = uid // 100
        cn_costume = cn_costumes.get(uid, "")
        cn_chara = cn_charas.get(chara_id, "")
        is_cn_live = bool(cn_costume and cn_chara)
        cn_name = f"{cn_costume}{cn_chara}" if is_cn_live else u.get("name", "")

        cd = card_data_map.get(uid, {})
        default_rarity = int(cd.get("default_rarity", 3) or 3)
        default_tactic = RUNNING_STYLE_TO_TACTIC.get(int(cd.get("running_style", 2) or 2), "senko")
        unique_skill_id = 100001 + (uid % 100 - 1) * 10000 + (chara_id - 1000) * 10

        stats_by_star: Dict[str, List[int]] = {}
        aptitudes: Dict[str, str] = {}
        for rr in sorted(rarity_by_card.get(uid, []), key=lambda x: int(x["rarity"])):
            st = str(int(rr["rarity"]))
            stats_by_star[st] = [
                int(rr["speed"]),
                int(rr["stamina"]),
                int(rr["pow"]),
                int(rr["guts"]),
                int(rr["wiz"]),
            ]
            aptitudes = {
                "turf": APTITUDE_MAP.get(int(rr["proper_ground_turf"]), "G"),
                "dirt": APTITUDE_MAP.get(int(rr["proper_ground_dirt"]), "G"),
                "short": APTITUDE_MAP.get(int(rr["proper_distance_short"]), "G"),
                "mile": APTITUDE_MAP.get(int(rr["proper_distance_mile"]), "G"),
                "medium": APTITUDE_MAP.get(int(rr["proper_distance_middle"]), "G"),
                "long": APTITUDE_MAP.get(int(rr["proper_distance_long"]), "G"),
                "runner": APTITUDE_MAP.get(int(rr["proper_running_style_nige"]), "G"),
                "leader": APTITUDE_MAP.get(int(rr["proper_running_style_senko"]), "G"),
                "betweener": APTITUDE_MAP.get(int(rr["proper_running_style_sashi"]), "G"),
                "chaser": APTITUDE_MAP.get(int(rr["proper_running_style_oikomi"]), "G"),
            }

        free_races = [
            {
                "start_turn": int(fr["startTurn"]),
                "end_turn": int(fr["endTurn"]),
                "count": int(fr["count"]),
            }
            for fr in u.get("freeRaces", [])
        ]

        umas[str(uid)] = {
            "uma_id": uid,
            "chara_id": chara_id,
            "cn_name": cn_name,
            "default_rarity": default_rarity,
            "default_tactic": default_tactic,
            "unique_skill_id": unique_skill_id,
            "unique_skill_cn_name": "",
            "is_cn_live": is_cn_live,
            "is_uaf_link": chara_id in UAF_LINK_CHARAS,
            "growth_rates": list(u.get("fiveStatusBonus", [0, 0, 0, 0, 0])),
            "initial_stats_5star": list(u.get("fiveStatusInitial", [100, 100, 100, 100, 100])),
            "initial_stats_by_star": stats_by_star,
            "aptitudes": aptitudes,
            "mandatory_race_turns": sorted(set(int(t) for t in u.get("races", []))),
            "free_races": free_races,
            "source": "bwiki_cn+umaai" if is_cn_live else "umaai_master",
        }

    # Override from local master.mdb if provided
    mdb_applied = 0
    if mdb_data and mdb_data.get("umas"):
        for uid_s, mu in mdb_data["umas"].items():
            mdb_applied += 1
            mu["is_cn_live"] = True
            mu["is_uaf_link"] = int(mu["chara_id"]) in UAF_LINK_CHARAS
            umas[uid_s] = mu

    ordered = {k: umas[k] for k in sorted(umas.keys(), key=int)}
    stats = {
        "total_umas": len(ordered),
        "cn_live_umas": sum(1 for u in ordered.values() if u["is_cn_live"]),
        "with_aptitudes": sum(1 for u in ordered.values() if u["aptitudes"]),
        "mdb_overridden_umas": mdb_applied,
    }
    return ordered, stats


def permission_to_valid_turns(race_permission: int, month: int, half: int) -> List[int]:
    """Convert master.mdb `(race_permission, month, half)` into 0-based career turn indices."""
    offset = (month - 1) * 2 + (half - 1)
    if race_permission == 1:  # Junior (Yr1)
        return [offset] if 0 <= offset < 24 else []
    if race_permission == 2:  # Classic (Yr2)
        return [24 + offset]
    if race_permission == 3:  # Classic + Senior (Yr2 & Yr3)
        return [24 + offset, 48 + offset]
    if race_permission == 4:  # Senior (Yr3)
        return [48 + offset]
    if race_permission == 5:  # All years (Junior Maiden/OP etc.)
        return [t for t in (offset, 24 + offset, 48 + offset) if 11 <= t < 72]
    return []


def build_races(modules_dir: pathlib.Path, mdb_data: Optional[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if mdb_data and mdb_data.get("races"):
        races_mdb: List[Dict[str, Any]] = []
        for r in mdb_data["races"]:
            vt = permission_to_valid_turns(int(r["race_permission"]), int(r["month"]), int(r["half"]))
            if not vt:
                continue
            item = dict(r)
            item["grade_name"] = RACE_GRADE_MAP.get(int(r["grade"]), str(r["grade"]))
            item["valid_turns"] = vt
            races_mdb.append(item)
        races_mdb.sort(key=lambda x: (x["valid_turns"][0], x["grade"], x["program_id"]))
        return races_mdb, {"total_races": len(races_mdb), "source": "master_mdb_cn"}

    race_lua = modules_dir / "模块_简中比赛数据库内容.lua"
    race_map = {int(r["id"]): r for r in load_lua_table(race_lua, "race")}
    course_map = {int(c["id"]): c for c in load_lua_table(race_lua, "race_course_set")}
    names_29 = {int(n["index"]): n["text"] for n in load_lua_table(race_lua, "text_data_29")}
    fan_1st: Dict[int, int] = {}
    for fr in load_lua_table(race_lua, "single_mode_fan_count"):
        if fr.get("order") == "1":
            fan_1st[int(fr["fan_set_id"])] = int(fr["fan_count"])

    # Known track ID -> CN track name fallback when building from BWIKI modules alone
    track_cn_fallback = {
        10001: "札幌", 10002: "函馆", 10003: "新潟", 10004: "福岛", 10005: "中山",
        10006: "东京", 10007: "中京", 10008: "京都", 10009: "阪神", 10010: "小仓",
        10101: "大井", 10103: "川崎", 10104: "船桥", 10105: "盛冈", 10201: "隆尚",
    }
    races: List[Dict[str, Any]] = []
    for pr in load_lua_table(race_lua, "single_mode_program"):
        inst_id = int(pr["race_instance_id"])
        race_id = inst_id // 100
        rinfo = race_map.get(race_id)
        if not rinfo:
            continue
        cinfo = course_map.get(int(rinfo["course_set"]), {})
        dist = int(cinfo.get("distance", "0") or 0)
        dist_cat = "short" if dist <= 1400 else "mile" if dist <= 1800 else "medium" if dist <= 2400 else "long"
        grade_id = int(rinfo["grade"])
        perm = int(pr["race_permission"])
        month = int(pr["month"])
        half = int(pr["half"])
        valid_turns = permission_to_valid_turns(perm, month, half)
        if not valid_turns:
            continue
        ground = "turf" if int(cinfo.get("ground", "1") or 1) == 1 else "dirt"
        track_id = int(cinfo.get("race_track_id", "0") or 0)
        track_cn = track_cn_fallback.get(track_id, "")
        ground_cn = "草" if ground == "turf" else "泥"
        opt_course = f"{track_cn} {ground_cn} {dist}m".strip() if track_cn else f"{ground_cn} {dist}m"
        races.append(
            {
                "program_id": int(pr["id"]),
                "race_instance_id": inst_id,
                "race_id": race_id,
                "cn_name": names_29.get(inst_id, ""),
                "grade": grade_id,
                "grade_name": RACE_GRADE_MAP.get(grade_id, str(grade_id)),
                "month": month,
                "half": half,
                "race_permission": perm,
                "valid_turns": valid_turns,
                "track_id": track_id,
                "track_cn_name": track_cn,
                "course_set_id": int(rinfo["course_set"]),
                "optimizer_course": opt_course,
                "ground": ground,
                "distance_m": dist,
                "distance_category": dist_cat,
                "need_fan_count": int(pr.get("need_fan_count", "0") or 0),
                "fans_1st": fan_1st.get(int(pr.get("fan_set_id", "0") or 0), 0),
            }
        )

    races.sort(key=lambda x: (x["valid_turns"][0], x["grade"], x["program_id"]))
    return races, {"total_races": len(races), "source": "bwiki_cn_module"}


def build_skills_cn(modules_dir: pathlib.Path, mdb_data: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    need_pt_map = {
        int(r["id"]): int(r["need_skill_point"])
        for r in load_lua_table(modules_dir / "模块_数据库内容.lua", "single_mode_skill_need_point")
    }

    if mdb_data and mdb_data.get("skills"):
        skills = dict(mdb_data["skills"])
        for sid_s, s in skills.items():
            if not s.get("base_pt"):
                s["base_pt"] = need_pt_map.get(int(sid_s), 0)
        return skills, {"total_skills": len(skills), "source": "master_mdb_cn"}

    sk_lua = modules_dir / "模块_技能简中数据库内容.lua"
    names_47 = {int(r["index"]): r["text"] for r in load_lua_table(sk_lua, "text_data_47")}
    skills: Dict[str, Any] = {}
    for sr in load_lua_table(sk_lua, "skill_data"):
        sid = int(sr["id"])
        cn_name = names_47.get(sid)
        if not cn_name:
            continue
        skills[str(sid)] = {
            "skill_id": sid,
            "cn_name": cn_name,
            "rarity": int(sr.get("rarity", "1") or 1),
            "group_id": int(sr.get("group_id", "0") or 0),
            "grade_value": int(sr.get("grade_value", "0") or 0),
            "base_pt": need_pt_map.get(sid, 0),
        }

    ordered = {k: skills[k] for k in sorted(skills.keys(), key=int)}
    return ordered, {"total_skills": len(ordered), "source": "bwiki_cn_module"}


def write_json(path: pathlib.Path, obj: Any, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(obj, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 1 sanitized pure-numeric JSON datasets.")
    parser.add_argument("--umaai-uaf", type=pathlib.Path, default=pathlib.Path(".gemini/umaai_uaf"))
    parser.add_argument("--umaai-master", type=pathlib.Path, default=pathlib.Path(".gemini/umaai_master"))
    parser.add_argument("--bwiki-cache", type=pathlib.Path, default=pathlib.Path(".gemini/bwiki_cache"))
    parser.add_argument("--bwiki-samples", type=pathlib.Path, default=pathlib.Path(".gemini/bwiki_samples"))
    parser.add_argument(
        "--pretty-derby-db",
        type=pathlib.Path,
        default=pathlib.Path(".gemini/gh_eval/pretty_derby_public_db.json"),
    )
    parser.add_argument(
        "--pretty-derby-zh",
        type=pathlib.Path,
        default=pathlib.Path(".gemini/gh_eval/pretty_derby_repo/public/locales/zh_CN.json"),
    )
    parser.add_argument("--mdb-extracted", type=pathlib.Path, default=pathlib.Path(".gemini/mdb_extracted/master_cn.json"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("data"))
    parser.add_argument("--include-all-rarities", action="store_true", help="Include R/SR cards (default: SSR only).")
    args = parser.parse_args()

    ssr_only = not args.include_all_rarities
    modules_dir = args.bwiki_cache / "modules"

    mdb_data = None
    if args.mdb_extracted.exists():
        mdb_data = json.loads(args.mdb_extracted.read_text(encoding="utf-8"))
        print(f"[build] Loaded local CN master.mdb extract: {args.mdb_extracted}")
    else:
        print(f"[build] No local master.mdb extract at {args.mdb_extracted}; using BWIKI CN modules + UmaAi baseline.")

    # 1. Core constants
    core = build_core_constants(args.umaai_uaf)
    write_json(args.out_dir / "core_constants.json", core)

    # 2. Scenarios: URA & UAF
    ura = build_ura_scenario(modules_dir, mdb_data)
    write_json(args.out_dir / "scenarios/ura.json", ura)

    uaf, uaf_verified = build_uaf_scenario(args.umaai_uaf, modules_dir)
    write_json(args.out_dir / "scenarios/uaf.json", uaf)

    # 3. Support cards (SSR only by default!)
    cards, card_stats = build_support_cards(args.umaai_master, modules_dir, mdb_data, ssr_only=ssr_only)
    write_json(args.out_dir / "support_cards.json", cards)

    # 4. Playable Umas
    umas, uma_stats = build_umas(args.umaai_master, modules_dir, mdb_data)
    write_json(args.out_dir / "umas.json", umas)

    # 5. CN Races
    races, race_stats = build_races(modules_dir, mdb_data)
    write_json(args.out_dir / "races.json", races)

    # 6. CN Skills (compact ID -> CN name / base_pt)
    skills, skill_stats = build_skills_cn(modules_dir, mdb_data)
    write_json(args.out_dir / "skills_cn.json", skills)

    # 7. Events catalog (SSR + Uma + Scenario) & pure-numeric event option deltas
    ssr_card_ids: Set[int] = {int(k) for k in cards.keys()}
    ssr_chara_ids: Set[int] = {int(c["chara_id"]) for c in cards.values()}
    catalog, _ = build_event_catalog(modules_dir, ssr_card_ids, ssr_chara_ids)
    write_json(args.out_dir / "events_catalog.json", catalog, compact=True)

    core_events = get_core_seeded_events()
    parsed_bwiki = parse_cached_bwiki_pages(
        args.bwiki_cache / "events/pages.jsonl",
        args.bwiki_samples,
        catalog,
    )
    parsed_pd: List[Dict[str, Any]] = []
    pd_stats: Dict[str, Any] = {}
    if args.pretty_derby_db.exists():
        parsed_pd, pd_stats = parse_pretty_derby_db(
            args.pretty_derby_db,
            args.pretty_derby_zh,
            cards,
            umas,
            skills,
            catalog,
        )

    # Merge priority (highest -> lowest): core_verified > bwiki_wikitext > pretty_derby_numeric
    events_by_id: Dict[str, Any] = {}
    for ev in parsed_pd:
        events_by_id[ev["event_id"]] = ev
    for ev in parsed_bwiki:
        # Preserve owner_card_ids / owner_uma_ids enrichment if already resolved from pretty-derby
        prev = events_by_id.get(ev["event_id"], {})
        for extra_k in ("owner_card_ids", "owner_uma_ids", "zh_alt_title"):
            if extra_k in prev and extra_k not in ev:
                ev[extra_k] = prev[extra_k]
        events_by_id[ev["event_id"]] = ev
    for ev in core_events:
        events_by_id[ev["event_id"]] = ev
    write_json(args.out_dir / "events.json", events_by_id, compact=True)

    # 8. Upstream mioX-9527/uma-skill-optimizer verified native export schema spec
    optimizer_spec = {
        "upstream_repo": "https://github.com/mioX-9527/uma-skill-optimizer",
        "verified_against": "examples/input.example.json",
        "tactic_enum": ["nige", "senko", "sashi", "oikomi"],
        "motivation_enum": {"1": "awful", "2": "bad", "3": "normal", "4": "good", "5": "great"},
        "ground_condition_enum": {"firm": 0, "good": 1, "soft": 2, "heavy": 3},
        "weather_enum": {"sunny": 1, "cloudy": 2, "rainy": 3, "snowy": 4},
        "season_enum": {"spring": 1, "summer": 2, "autumn": 3, "winter": 4},
        "example_payload": {
            "course": "东京 草 2400m",
            "budget": 1800,
            "runner": {
                "stats": {"speed": 1660, "stamina": 1120, "power": 1240, "guts": 1150, "wisdom": 1210},
                "tactic": "sashi",
                "distanceAptitude": "A",
                "surfaceAptitude": "A",
                "motivation": "great",
                "groundCondition": 0,
                "weather": 1,
                "season": 1,
            },
            "skills": [{"name": "弧线大师", "pt": 162}],
            "baseSkills": [{"id": "100011"}],
        },
    }
    write_json(args.out_dir / "skill_optimizer_schema.json", optimizer_spec)

    ev_cat_counts = collections.Counter(v["category"] for v in catalog.values())
    ev_cn_counts = collections.Counter(v["category"] for v in catalog.values() if v["is_cn_live"])

    manifest = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "schema_version": "2.1",
        "ssr_only_support_cards": ssr_only,
        "local_master_mdb_applied": mdb_data is not None,
        "uaf_bwiki_cross_verified": uaf_verified,
        "support_cards": card_stats,
        "umas": uma_stats,
        "races": race_stats,
        "skills_cn": skill_stats,
        "events_catalog": {
            "total": len(catalog),
            "by_category": dict(ev_cat_counts),
            "cn_live_by_category": dict(ev_cn_counts),
        },
        "events_option_deltas": {
            "total_parsed": len(events_by_id),
            "multi_choice_total": sum(1 for ev in events_by_id.values() if len(ev.get("options", [])) >= 2),
            "core_verified_seeded": len(core_events),
            "bwiki_wikitext_parsed": len(parsed_bwiki),
            "pretty_derby_parsed": pd_stats,
        },
        "files": [
            "data/core_constants.json",
            "data/scenarios/ura.json",
            "data/scenarios/uaf.json",
            "data/support_cards.json",
            "data/umas.json",
            "data/races.json",
            "data/skills_cn.json",
            "data/events_catalog.json",
            "data/events.json",
            "data/skill_optimizer_schema.json",
            "data/manifest.json",
        ],
    }
    write_json(args.out_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
