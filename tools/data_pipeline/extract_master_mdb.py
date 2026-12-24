#!/usr/bin/env python3
"""
Offline (0-network) SQLite extractor for local CN Umamusume `master.mdb`.

Reads official game tables locally and writes sanitized intermediate JSON files
to `.gemini/mdb_extracted/` (never commits `master.mdb` or raw story/flavor text).

Default scope: SSR support cards only (`rarity == 3`), unless `--include-all-rarities` is passed.

Credits:
  Table/effect-type mapping conventions reference `hzyhhzy/UmaAi` (MIT License).
"""

import argparse
import collections
import json
import math
import pathlib
import re
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Tuple

# Default SSR-only filter (per project requirement)
RARITY_SSR = 3

# Direct-merge unique-effect cards (matches hzyhhzy/UmaAi)
DIRECT_MERGE_CARDS = {30155, 30171, 30128}

# Aptitudes mapping in master.mdb (1=G .. 8=S)
APTITUDE_MAP = {1: "G", 2: "F", 3: "E", 4: "D", 5: "C", 6: "B", 7: "A", 8: "S"}

# Command ID -> card_type (0=spd, 1=sta, 2=pow, 3=gut, 4=wit, 5=friend, 6=group)
# Strictly matches UmaAi `cardDB.json` & `Person.cpp` (`5=友人`, `6=团队`).
COMMAND_TO_CARD_TYPE = {
    101: 0,  # Speed
    105: 1,  # Stamina
    102: 2,  # Power
    103: 3,  # Guts
    106: 4,  # Wit
}

CARD_TYPE_SHORT = {0: "速", 1: "耐", 2: "力", 3: "根", 4: "智", 5: "友", 6: "团"}

RUNNING_STYLE_TO_TACTIC = {1: "nige", 2: "senko", 3: "sashi", 4: "oikomi"}

# No-skill support card fallback hintBonus (matches UmaAi)
NO_SKILL_HINT_BONUS = [
    [6, 0, 2, 0, 0, 0],
    [0, 6, 0, 2, 0, 0],
    [0, 2, 6, 0, 0, 0],
    [1, 0, 1, 6, 0, 0],
    [2, 0, 0, 0, 6, 0],
]

# Known career branch special race overrides (matches UmaAi)
SPECIAL_CAREER_RACES = {
    1005: {"races": [32, 45]},
    1009: {"races": [33]},
    1016: {"races": [55, 67, 69, 71]},
    1022: {"free_races": [{"start_turn": 67, "end_turn": 71, "count": 1}]},
    1031: {"free_races": [{"start_turn": 69, "end_turn": 71, "count": 1}]},
    1032: {"races": [33]},
    1056: {"races": [29], "free_races": [{"start_turn": 60, "end_turn": 63, "count": 1}]},
    1062: {},
    1069: {"races": [58]},
    1071: {"races": [43]},
    1093: {"races": [41]},
    1109: {"races": [32]},
}

# Effect type IDs in support_card_effect_table (official master.mdb IDs)
EFFECT_KEYS = {
    1: "friendship_bonus",
    2: "mood_bonus",
    3: "bonus_0",  # Speed bonus
    4: "bonus_1",  # Stamina bonus
    5: "bonus_2",  # Power bonus
    6: "bonus_3",  # Guts bonus
    7: "bonus_4",  # Wit bonus
    8: "training_bonus",
    9: "init_0",
    10: "init_1",
    11: "init_2",
    12: "init_3",
    13: "init_4",
    14: "initial_bond",
    15: "race_bonus",
    16: "fan_bonus",
    17: "hint_level",
    18: "hint_rate",
    19: "specialty_priority",
    25: "event_recovery_up",
    26: "event_effect_up",
    27: "fail_rate_down",
    28: "energy_cost_down",
    30: "bonus_5",  # Skill Pt bonus
    31: "wit_energy_bonus",
    32: "init_5",  # Initial Skill Pt
}

# Unique effect ex-handler param lengths (matching master.mdb & UmaAi)
UNIQUE_EX_LENGTHS = {
    101: 2,  # bond >= P1
    102: 3,  # bond >= P1 & off-specialty -> training +P2
    103: 3,  # deck card types >= P1 -> training +P2
    104: 3,  # fans per P1 -> training +1% (max P2)
    105: 3,  # initial stat bonus by deck types
    106: 4,  # friendship training count up to P1 -> type P2 +P3
    107: 6,  # lower energy -> higher friendship bonus
    108: 6,  # higher max energy -> higher training bonus
    109: 3,  # total bond -> bonus
    110: 3,  # training card count -> bonus
    111: 2,  # facility level -> bonus
    112: 2,  # random 0% fail chance
    113: 1,  # on friendship training
    114: 4,  # remaining energy -> bonus
    115: 3,  # deck card effect up
    116: 5,  # bought skills of type P1 -> effect P2 (+P3 each, max P4)
    117: 4,  # total facility level -> bonus
    118: 3,  # bond >= P2 -> appears at 2 slots
    119: 4,  # bond >= P3 -> higher appearance rate
    120: 5,  # bond >= P2 -> stat bonus by deck card types
    121: 3,  # bond >= P1 -> ... (newer JP/CN)
    122: 3,  # chairman/friend newer unique
}


def interpolate_effect_row(raw_11: List[int]) -> List[int]:
    """
    Piecewise-linear interpolation for `support_card_effect_table` columns:
    [init(lv0), lv5, lv10, lv15, lv20, lv25, lv30, lv35, lv40, lv45, lv50].
    Matches UmaAi `support_card_helper.parseEffectRow`.
    """
    stack: List[Tuple[int, int]] = []
    for i, v in enumerate(raw_11):
        if v != -1:
            stack.append((i, int(v)))
    if not stack:
        return [0] * 11
    ret = [0] * 11
    prev_idx, prev_val = stack[-1]
    for i in range(10, -1, -1):
        if not stack:
            ret[i] = 0
            continue
        idx, val = stack[-1]
        if i > prev_idx:
            ret[i] = prev_val
        elif i == idx:
            ret[i] = val
            prev_idx, prev_val = stack.pop()
        else:
            ratio = (i - idx) / (prev_idx - idx)
            ret[i] = int(val + (prev_val - val) * ratio)
    return ret


def apply_static_effect_pairs(panel: Dict[str, Any], effect_pairs: List[int]) -> Dict[str, Any]:
    """Merge unconditional unique effect (key, value) pairs into a card LB panel."""
    out = dict(panel)
    out["stat_bonus"] = list(panel["stat_bonus"])
    out["initial_stat"] = list(panel["initial_stat"])
    out["hint_bonus"] = list(panel["hint_bonus"])

    for i in range(0, len(effect_pairs) // 2):
        key = effect_pairs[2 * i]
        val = effect_pairs[2 * i + 1]
        if key == 41:  # Speed El Condor Pasa special (+1 all 5 stats)
            for j in range(5):
                out["stat_bonus"][j] += val
        elif key == 1:
            out["friendship_bonus"] = round((100.0 + val) * (100.0 + out["friendship_bonus"]) / 100.0 - 100.0, 4)
        elif key == 2:
            out["mood_bonus"] += val
        elif 3 <= key <= 7:
            out["stat_bonus"][key - 3] += val
        elif key == 8:
            out["training_bonus"] += val
        elif 9 <= key <= 13:
            out["initial_stat"][key - 9] += val
        elif key == 14:
            out["initial_bond"] += val
        elif key == 15:
            out["race_bonus"] += val
        elif key == 16:
            out["fan_bonus"] += val
        elif key == 17:
            out["hint_level"] += val
            out["hint_bonus"][5] += val * 5
        elif key == 18:
            out["hint_rate"] += val
        elif key == 19:
            out["specialty_priority"] = round((100.0 + val) * (100.0 + out["specialty_priority"]) / 100.0 - 100.0, 4)
        elif key == 25:
            out["event_recovery_up"] += val
        elif key == 26:
            out["event_effect_up"] += val
        elif key == 27:
            out["fail_rate_down"] = round(100.0 - (100.0 - out["fail_rate_down"]) * (100.0 - val) / 100.0, 4)
        elif key == 28:
            out["energy_cost_down"] = round(100.0 - (100.0 - out["energy_cost_down"]) * (100.0 - val) / 100.0, 4)
        elif key == 30:
            out["stat_bonus"][5] += val
        elif key == 31:
            out["wit_energy_bonus"] += val
        elif key == 32:
            out["initial_stat"][5] += val
    return out


def parse_unique_effect_row(row_vals: Dict[str, int], card_id: int) -> Dict[str, Any]:
    """
    Parse `support_card_unique_effect` row into:
      - unlock_level
      - static_effects: flat [key, val, ...] to merge if unconditional
      - unique_effect_type: UmaAi-compatible dynamic unique type ID (0 if static/merged)
      - unique_effect_params: raw 6-int param vector for dynamic unique types
    """
    unlock_lv = int(row_vals.get("lv", 0))
    slot0 = [
        int(row_vals.get("type_0", 0)),
        int(row_vals.get("value_0", 0)),
        int(row_vals.get("value_0_1", 0)),
        int(row_vals.get("value_0_2", 0)),
        int(row_vals.get("value_0_3", 0)),
        int(row_vals.get("value_0_4", 0)),
    ]
    slot1 = [
        int(row_vals.get("type_1", 0)),
        int(row_vals.get("value_1", 0)),
        int(row_vals.get("value_1_1", 0)),
        int(row_vals.get("value_1_2", 0)),
        int(row_vals.get("value_1_3", 0)),
        int(row_vals.get("value_1_4", 0)),
    ]

    static_effects: List[int] = []
    dynamic_slots: List[List[int]] = []

    for params in (slot0, slot1):
        if params[0] == 0:
            continue
        if params[0] >= 100 and card_id not in DIRECT_MERGE_CARDS:
            dynamic_slots.append(list(params))
            continue
        idx = 0
        while idx < 6 and params[idx] != 0:
            start = idx
            t = params[idx]
            if t >= 100:
                length = UNIQUE_EX_LENGTHS.get(t, 0)
                if t in (102, 103, 104) and idx + 2 < 6:
                    static_effects.extend([8, params[idx + 2]])
                elif t == 116 and idx + 4 < 6:
                    static_effects.extend([params[idx + 2], params[idx + 3] * params[idx + 4]])
                idx += length
                if idx < 6 and params[idx] != 0:
                    t2 = params[idx]
                    if 0 < t2 <= 32 and idx + 1 < 6:
                        static_effects.extend([t2, params[idx + 1]])
                        idx += 2
                    elif t2 == 41 and idx + 1 < 6:
                        static_effects.extend([41, 1])
                        idx += 2
            elif 0 < t <= 32 and idx + 1 < 6:
                static_effects.extend([t, params[idx + 1]])
                idx += 2
            elif t == 41 and idx + 1 < 6:
                static_effects.extend([41, 1])
                idx += 2
            if idx == start:
                break

    # Map Cy unique type >= 100 to UmaAi uniqueEffectType
    utype = 0
    uparams: List[int] = []
    uextra_params: List[int] = []
    should_merge_static = bool(static_effects)

    if dynamic_slots and card_id not in DIRECT_MERGE_CARDS:
        raw_ex_params = list(dynamic_slots[0])
        raw_ex_type = raw_ex_params[0]
        if len(dynamic_slots) > 1:
            uextra_params = list(dynamic_slots[1])
        if raw_ex_type == 101:
            jiban = raw_ex_params[1]
            utype = 1 if jiban <= 80 else 2
            uparams = raw_ex_params
        elif raw_ex_type == 102:
            utype = 3
            uparams = raw_ex_params
        elif raw_ex_type == 103:
            utype = 21
            uparams = raw_ex_params
            if len(uparams) >= 4:
                uparams[3] = uparams[2]
                uparams[2] = 8
        else:
            utype = raw_ex_type - 100
            uparams = raw_ex_params

    return {
        "unlock_level": unlock_lv,
        "should_merge_static": should_merge_static,
        "static_effects": static_effects,
        "unique_effect_type": utype,
        "unique_effect_params": uparams,
        "unique_effect_extra_params": uextra_params,
    }


def make_empty_lb_panel() -> Dict[str, Any]:
    return {
        "friendship_bonus": 0,
        "mood_bonus": 0,
        "training_bonus": 0,
        "stat_bonus": [0, 0, 0, 0, 0, 0],
        "initial_stat": [0, 0, 0, 0, 0, 0],
        "initial_bond": 0,
        "race_bonus": 0,
        "fan_bonus": 0,
        "hint_level": 0,
        "hint_rate": 0,
        "hint_bonus": [0, 0, 0, 0, 0, 5],
        "specialty_priority": 0,
        "fail_rate_down": 0,
        "energy_cost_down": 0,
        "wit_energy_bonus": 0,
        "event_recovery_up": 0,
        "event_effect_up": 0,
    }


def build_card_from_raw_tables(
    card_row: Dict[str, int],
    effect_rows: List[Dict[str, int]],
    unique_row: Optional[Dict[str, int]],
    cn_full_name: str,
    has_hint_skills: bool = True,
) -> Dict[str, Any]:
    """Shared builder used by both SQLite `master.mdb` extractor and BWIKI CN Lua table parser."""
    card_id = int(card_row["id"])
    chara_id = int(card_row["chara_id"])
    rarity = int(card_row["rarity"])
    sc_type = int(card_row.get("support_card_type", 1))
    cmd_id = int(card_row.get("command_id", 101))

    if sc_type == 2:
        card_type = 5  # Friend (友人)
    elif sc_type == 3:
        card_type = 6  # Group/Team (团队)
    else:
        card_type = COMMAND_TO_CARD_TYPE.get(cmd_id, 0)

    # LB0..LB4 slice in 11-point array [lv0,5,10,15,20,25,30,35,40,45,50]
    # R(1)->lv20..40 (4..8), SR(2)->lv25..45 (5..9), SSR(3)->lv30..50 (6..10)
    lb_start = 3 + rarity
    lb_panels = [make_empty_lb_panel() for _ in range(5)]

    for er in effect_rows:
        etype = int(er["type"])
        raw_11 = [
            int(er["init"]),
            int(er["limit_lv5"]),
            int(er["limit_lv10"]),
            int(er["limit_lv15"]),
            int(er["limit_lv20"]),
            int(er["limit_lv25"]),
            int(er["limit_lv30"]),
            int(er["limit_lv35"]),
            int(er["limit_lv40"]),
            int(er["limit_lv45"]),
            int(er["limit_lv50"]),
        ]
        vals = interpolate_effect_row(raw_11)[lb_start : lb_start + 5]
        key_name = EFFECT_KEYS.get(etype)
        if not key_name:
            continue
        for lb in range(5):
            v = vals[lb]
            if v == 0:
                continue
            if key_name.startswith("bonus_"):
                lb_panels[lb]["stat_bonus"][int(key_name[-1])] = v
            elif key_name.startswith("init_"):
                lb_panels[lb]["initial_stat"][int(key_name[-1])] = v
            elif key_name == "hint_level":
                lb_panels[lb]["hint_level"] = v
                lb_panels[lb]["hint_bonus"][5] += 5 * v
            else:
                lb_panels[lb][key_name] = v

    unique_effect_type = 0
    unique_effect_params: List[int] = []
    unique_effect_extra_params: List[int] = []
    unique_unlock_lv = 0
    if unique_row:
        parsed_u = parse_unique_effect_row(unique_row, card_id)
        unique_effect_type = parsed_u["unique_effect_type"]
        unique_effect_params = parsed_u["unique_effect_params"]
        unique_effect_extra_params = parsed_u["unique_effect_extra_params"]
        unique_unlock_lv = parsed_u["unlock_level"]
        if parsed_u["should_merge_static"] and parsed_u["static_effects"]:
            for lb in range(5):
                lb_lv = (lb_start + lb) * 5
                if lb_lv >= unique_unlock_lv:
                    lb_panels[lb] = apply_static_effect_pairs(lb_panels[lb], parsed_u["static_effects"])

    if not has_hint_skills and card_type < 5:
        for lb in range(5):
            lb_panels[lb]["hint_bonus"] = list(NO_SKILL_HINT_BONUS[card_type])

    short_prefix = CARD_TYPE_SHORT.get(card_type, "?")
    cn_short = re.sub(r"^[\[【][^\]】]*[\]】]", f"[{short_prefix}]", cn_full_name) if cn_full_name else f"[{short_prefix}]{card_id}"

    return {
        "card_id": card_id,
        "chara_id": chara_id,
        "cn_name": cn_short,
        "cn_full_name": cn_full_name,
        "rarity": rarity,
        "card_type": card_type,
        "unique_effect_type": unique_effect_type,
        "unique_effect_params": unique_effect_params,
        "unique_effect_extra_params": unique_effect_extra_params,
        "unique_unlock_level": unique_unlock_lv,
        "lb_values": lb_panels,
    }


def interpolate_training_levels(lv1_to_lv5: Dict[int, List[int]]) -> List[List[int]]:
    """Interpolate Lv2..Lv4 linearly with floor() between Lv1 and Lv5 (matching game & BWIKI)."""
    lv1 = lv1_to_lv5.get(1, [0] * 7)
    lv5 = lv1_to_lv5.get(5, list(lv1))
    out = [list(lv1)]
    for lv in (2, 3, 4):
        if lv in lv1_to_lv5:
            out.append(list(lv1_to_lv5[lv]))
        else:
            row = []
            ratio = (lv - 1) / 4.0
            for k in range(7):
                if lv1[k] == 0 and lv5[k] == 0:
                    row.append(0)
                else:
                    row.append(math.floor(lv1[k] + (lv5[k] - lv1[k]) * ratio))
            out.append(row)
    out.append(list(lv5))
    return out


def extract_training_table(rows: List[Dict[str, Any]], scenario_id: int) -> Optional[List[List[List[int]]]]:
    """
    Extract [5 training types][5 levels][7: spd,sta,pow,gut,wit,pt,vital] for a standard scenario
    from `single_mode_training_effect` rows.
    """
    cmd_map = {
        101: (1, 0), 105: (1, 1), 102: (1, 2), 103: (1, 3), 106: (1, 4),
        601: (5, 0), 602: (5, 1), 603: (5, 2), 604: (5, 3), 605: (5, 4),
        1101: (5, 0), 1102: (5, 1), 1103: (5, 2), 1104: (5, 3), 1105: (5, 4),
    }
    target_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 30: 5, 10: 6}

    per_type: Dict[int, Dict[int, List[int]]] = {t: {} for t in range(5)}
    found = False
    for r in rows:
        if int(r["scenario_id"]) != scenario_id:
            continue
        if int(r.get("result_state", 2)) != 2:
            continue
        cmd = int(r["command_id"])
        if cmd not in cmd_map:
            continue
        t_idx = target_map.get(int(r["target_type"]))
        if t_idx is None:
            continue
        lv, tr_type = cmd_map[cmd]
        if lv not in per_type[tr_type]:
            per_type[tr_type][lv] = [0] * 7
        per_type[tr_type][lv][t_idx] = int(r["effect_value"])
        found = True

    if not found:
        return None
    return [interpolate_training_levels(per_type[t]) for t in range(5)]


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    cur = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,))
    return cur.fetchone() is not None


def fetch_dicts(conn: sqlite3.Connection, query: str, params: tuple = ()) -> List[Dict[str, Any]]:
    conn.row_factory = sqlite3.Row
    cur = conn.execute(query, params)
    return [dict(r) for r in cur.fetchall()]


def extract_from_sqlite(mdb_path: pathlib.Path, ssr_only: bool = True) -> Dict[str, Any]:
    conn = sqlite3.connect(str(mdb_path))
    try:
        # 1. Load minimal text_data categories ONLY (names, NEVER story scripts)
        texts: Dict[int, Dict[int, str]] = collections.defaultdict(dict)
        if table_exists(conn, "text_data"):
            for row in conn.execute(
                "SELECT category, [index], text FROM text_data WHERE category IN (4,5,6,29,35,47,75)"
            ):
                texts[int(row[0])][int(row[1])] = str(row[2])

        # 2. Support cards
        support_cards: Dict[str, Any] = {}
        if table_exists(conn, "support_card_data"):
            sc_rows = fetch_dicts(conn, "SELECT * FROM support_card_data")
            eff_by_id: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
            if table_exists(conn, "support_card_effect_table"):
                for er in fetch_dicts(conn, "SELECT * FROM support_card_effect_table"):
                    eff_by_id[int(er["id"])].append(er)
            uniq_by_id: Dict[int, Dict[str, Any]] = {}
            if table_exists(conn, "support_card_unique_effect"):
                for ur in fetch_dicts(conn, "SELECT * FROM support_card_unique_effect"):
                    uniq_by_id[int(ur["id"])] = ur
            hint_cards = set()
            if table_exists(conn, "single_mode_hint_gain"):
                for hr in conn.execute("SELECT DISTINCT support_card_id FROM single_mode_hint_gain WHERE hint_gain_type = 0"):
                    hint_cards.add(int(hr[0]))

            for sc in sc_rows:
                rarity = int(sc["rarity"])
                if ssr_only and rarity != RARITY_SSR:
                    continue
                cid = int(sc["id"])
                eff_id = int(sc.get("effect_table_id") or cid)
                uniq_id = int(sc.get("unique_effect_id") or cid)
                cn_name = texts[75].get(cid, "")
                built = build_card_from_raw_tables(
                    sc,
                    eff_by_id.get(eff_id, []),
                    uniq_by_id.get(uniq_id),
                    cn_full_name=cn_name,
                    has_hint_skills=(cid in hint_cards) if hint_cards else True,
                )
                built["source"] = "master_mdb_cn"
                support_cards[str(cid)] = built

        # 3. Playable Umas
        umas: Dict[str, Any] = {}
        if table_exists(conn, "card_data") and table_exists(conn, "card_rarity_data"):
            rarity_by_card: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
            for rr in fetch_dicts(conn, "SELECT * FROM card_rarity_data"):
                rarity_by_card[int(rr["card_id"])].append(rr)
            skill_set_first: Dict[int, int] = {}
            if table_exists(conn, "skill_set"):
                for sr in conn.execute("SELECT id, skill_id1 FROM skill_set"):
                    skill_set_first[int(sr[0])] = int(sr[1])
            route_by_chara: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
            if table_exists(conn, "single_mode_route_race"):
                for rt in fetch_dicts(
                    conn, "SELECT * FROM single_mode_route_race WHERE scenario_group_id = 100 ORDER BY sort_id"
                ):
                    route_by_chara[int(rt["race_set_id"])].append(rt)

            for cd in fetch_dicts(conn, "SELECT * FROM card_data WHERE default_rarity != 0"):
                uid = int(cd["id"])
                chara_id = int(cd["chara_id"])
                costume = texts[5].get(uid, "")
                ch_name = texts[6].get(chara_id, "")
                full_name = texts[4].get(uid) or f"{costume}{ch_name}"
                default_tactic = RUNNING_STYLE_TO_TACTIC.get(int(cd.get("running_style", 2) or 2), "senko")

                stats_by_star: Dict[str, List[int]] = {}
                aptitudes: Dict[str, str] = {}
                unique_skill_id = 100001 + (uid % 100 - 1) * 10000 + (chara_id - 1000) * 10
                for rr in sorted(rarity_by_card.get(uid, []), key=lambda x: int(x["rarity"])):
                    star_int = int(rr["rarity"])
                    star = str(star_int)
                    if star_int == 3:
                        ss_key = int(rr.get("skill_set", rr.get("skill_set_id", 0)) or 0)
                        if ss_key in skill_set_first and skill_set_first[ss_key] > 0:
                            unique_skill_id = skill_set_first[ss_key]
                    stats_by_star[star] = [
                        int(rr["speed"]),
                        int(rr["stamina"]),
                        int(rr["pow"] if "pow" in rr else rr["power"]),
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

                races: List[int] = []
                free_races: List[Dict[str, int]] = []
                last_race = -1
                for rt in route_by_chara.get(chara_id, []):
                    ctype = int(rt["condition_type"])
                    turn = int(rt["turn"])
                    if ctype == 1:
                        if int(rt.get("determine_race", 0)) == 0 and (turn - 1) not in races:
                            races.append(turn - 1)
                    elif ctype == 2:
                        free_races.append(
                            {"start_turn": last_race, "end_turn": turn - 1, "count": int(rt["condition_value_2"])}
                        )
                    elif ctype == 3:
                        free_races.append({"start_turn": last_race, "end_turn": turn - 1, "count": 1})
                    last_race = turn

                spec = SPECIAL_CAREER_RACES.get(chara_id)
                if spec:
                    races.extend(spec.get("races", []))
                    free_races.extend(spec.get("free_races", []))
                races = sorted(set(races))
                free_races.sort(key=lambda x: x["start_turn"])

                umas[str(uid)] = {
                    "uma_id": uid,
                    "chara_id": chara_id,
                    "cn_name": full_name,
                    "default_rarity": int(cd["default_rarity"]),
                    "default_tactic": default_tactic,
                    "unique_skill_id": unique_skill_id,
                    "unique_skill_cn_name": texts[47].get(unique_skill_id, ""),
                    "growth_rates": [
                        int(cd["talent_speed"]),
                        int(cd["talent_stamina"]),
                        int(cd["talent_pow"] if "talent_pow" in cd else cd["talent_power"]),
                        int(cd["talent_guts"]),
                        int(cd["talent_wiz"]),
                    ],
                    "initial_stats_by_star": stats_by_star,
                    "initial_stats_5star": stats_by_star.get("5", [100, 100, 100, 100, 100]),
                    "aptitudes": aptitudes,
                    "mandatory_race_turns": races,
                    "free_races": free_races,
                    "source": "master_mdb_cn",
                }

        # 4. Scenario training base values, official failure rates, and stat caps
        scenarios: Dict[str, Any] = {}
        if table_exists(conn, "single_mode_training_effect"):
            te_rows = fetch_dicts(conn, "SELECT * FROM single_mode_training_effect")
            for sid in sorted({int(r["scenario_id"]) for r in te_rows}):
                tbl = extract_training_table(te_rows, sid)
                if tbl:
                    scenarios[str(sid)] = tbl

        ura_fail_rates: Optional[List[List[int]]] = None
        if table_exists(conn, "single_mode_training"):
            cmd_to_idx = {101: 0, 105: 1, 102: 2, 103: 3, 106: 4}
            fr_grid: Dict[int, Dict[int, int]] = {i: {} for i in range(5)}
            for r in fetch_dicts(
                conn,
                "SELECT command_id, command_level, failure_rate FROM single_mode_training "
                "WHERE command_id IN (101, 102, 103, 105, 106)",
            ):
                t_idx = cmd_to_idx.get(int(r["command_id"]))
                lv = int(r["command_level"])
                if t_idx is not None and 1 <= lv <= 5:
                    fr_grid[t_idx][lv] = int(r["failure_rate"])
            if all(len(fr_grid[i]) == 5 for i in range(5)):
                ura_fail_rates = [[fr_grid[i][lv] for lv in range(1, 6)] for i in range(5)]

        scenario_caps: Dict[str, List[int]] = {}
        if table_exists(conn, "single_mode_scenario"):
            for r in fetch_dicts(conn, "SELECT id, max_speed, max_stamina, max_pow, max_guts, max_wiz FROM single_mode_scenario"):
                scenario_caps[str(int(r["id"]))] = [
                    1200 + int(r["max_speed"]),
                    1200 + int(r["max_stamina"]),
                    1200 + int(r["max_pow"]),
                    1200 + int(r["max_guts"]),
                    1200 + int(r["max_wiz"]),
                ]

        # 5. Skills (compact ID -> CN name / base_pt only, no flavor text)
        need_pt_map: Dict[int, int] = {}
        if table_exists(conn, "single_mode_skill_need_point"):
            for r in conn.execute("SELECT id, need_skill_point FROM single_mode_skill_need_point"):
                need_pt_map[int(r[0])] = int(r[1])

        skills: Dict[str, Any] = {}
        if table_exists(conn, "skill_data"):
            for sr in fetch_dicts(conn, "SELECT id, rarity, group_id, grade_value, skill_category FROM skill_data"):
                sid = int(sr["id"])
                cname = texts[47].get(sid)
                if not cname:
                    continue
                skills[str(sid)] = {
                    "skill_id": sid,
                    "cn_name": cname,
                    "rarity": int(sr["rarity"]),
                    "group_id": int(sr["group_id"]),
                    "grade_value": int(sr["grade_value"]),
                    "base_pt": need_pt_map.get(sid, 0),
                }

        # 6. Races
        races_out: List[Dict[str, Any]] = []
        if table_exists(conn, "single_mode_program") and table_exists(conn, "race") and table_exists(conn, "race_course_set"):
            race_map = {int(r["id"]): r for r in fetch_dicts(conn, "SELECT id, grade, course_set FROM race")}
            course_map = {
                int(c["id"]): c for c in fetch_dicts(conn, "SELECT id, race_track_id, distance, ground FROM race_course_set")
            }
            fan_1st: Dict[int, int] = {}
            if table_exists(conn, "single_mode_fan_count"):
                for fr in fetch_dicts(conn, "SELECT fan_set_id, fan_count FROM single_mode_fan_count WHERE [order] = 1"):
                    fan_1st[int(fr["fan_set_id"])] = int(fr["fan_count"])

            for pr in fetch_dicts(conn, "SELECT * FROM single_mode_program"):
                inst_id = int(pr["race_instance_id"])
                race_id = inst_id // 100
                rinfo = race_map.get(race_id)
                if not rinfo:
                    continue
                cinfo = course_map.get(int(rinfo["course_set"]), {})
                dist = int(cinfo.get("distance", 0))
                dist_cat = "short" if dist <= 1400 else "mile" if dist <= 1800 else "medium" if dist <= 2400 else "long"
                ground = "turf" if int(cinfo.get("ground", 1)) == 1 else "dirt"
                track_id = int(cinfo.get("race_track_id", 0))
                track_cn = texts[35].get(track_id, "")
                ground_cn = "草" if ground == "turf" else "泥"
                opt_course = f"{track_cn} {ground_cn} {dist}m".strip() if track_cn else f"{ground_cn} {dist}m"
                races_out.append(
                    {
                        "program_id": int(pr["id"]),
                        "race_instance_id": inst_id,
                        "race_id": race_id,
                        "cn_name": texts[29].get(inst_id, ""),
                        "grade": int(rinfo["grade"]),
                        "month": int(pr["month"]),
                        "half": int(pr["half"]),
                        "race_permission": int(pr["race_permission"]),
                        "track_id": track_id,
                        "track_cn_name": track_cn,
                        "course_set_id": int(rinfo["course_set"]),
                        "optimizer_course": opt_course,
                        "ground": ground,
                        "distance_m": dist,
                        "distance_category": dist_cat,
                        "need_fan_count": int(pr.get("need_fan_count", 0)),
                        "fans_1st": fan_1st.get(int(pr.get("fan_set_id", 0)), 0),
                    }
                )

        return {
            "source_mdb": str(mdb_path),
            "ssr_only": ssr_only,
            "support_cards": support_cards,
            "umas": umas,
            "scenario_training_effects": scenarios,
            "ura_fail_rates": ura_fail_rates,
            "scenario_stat_caps": scenario_caps,
            "skills": skills,
            "races": races_out,
        }
    finally:
        conn.close()


def run_self_test() -> None:
    """Verify SQLite extraction, interpolation, and SSR filtering on a synthetic in-memory DB."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "synthetic_master.mdb"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE text_data (id INT, category INT, [index] INT, text TEXT);
            CREATE TABLE support_card_data (
                id INT, chara_id INT, rarity INT, effect_table_id INT, unique_effect_id INT,
                command_type INT, command_id INT, support_card_type INT
            );
            CREATE TABLE support_card_effect_table (
                id INT, type INT, init INT, limit_lv5 INT, limit_lv10 INT, limit_lv15 INT,
                limit_lv20 INT, limit_lv25 INT, limit_lv30 INT, limit_lv35 INT,
                limit_lv40 INT, limit_lv45 INT, limit_lv50 INT
            );
            CREATE TABLE support_card_unique_effect (
                id INT, lv INT,
                type_0 INT, value_0 INT, value_0_1 INT, value_0_2 INT, value_0_3 INT, value_0_4 INT,
                type_1 INT, value_1 INT, value_1_1 INT, value_1_2 INT, value_1_3 INT, value_1_4 INT
            );
            CREATE TABLE single_mode_training_effect (
                id INT, command_id INT, sub_id INT, result_state INT, target_type INT, effect_value INT, scenario_id INT
            );
            INSERT INTO text_data VALUES (75, 75, 10001, '[特雷森学园]特别周');
            INSERT INTO text_data VALUES (75, 75, 30028, '[迫近热浪]北部玄驹');
            INSERT INTO support_card_data VALUES (10001, 1001, 1, 10001, 0, 1, 103, 1);
            INSERT INTO support_card_data VALUES (30028, 1068, 3, 30028, 30028, 1, 101, 1);
            INSERT INTO support_card_effect_table VALUES (30028, 1, 10, -1, -1, -1, -1, -1, 20, -1, -1, -1, 25);
            INSERT INTO support_card_effect_table VALUES (30028, 19, -1, -1, -1, -1, -1, -1, 20, 40, 40, 60, 80);
            INSERT INTO support_card_unique_effect VALUES (30028, 30, 8, 5, 0, 0, 0, 0, 14, 15, 0, 0, 0, 0);
            INSERT INTO single_mode_training_effect VALUES (1, 101, 1, 2, 1, 10, 1);
            INSERT INTO single_mode_training_effect VALUES (2, 601, 1, 2, 1, 14, 1);
            INSERT INTO single_mode_training_effect VALUES (3, 101, 1, 2, 10, -21, 1);
            INSERT INTO single_mode_training_effect VALUES (4, 601, 1, 2, 10, -27, 1);
            """
        )
        conn.commit()
        conn.close()

        res = extract_from_sqlite(db_path, ssr_only=True)
        assert list(res["support_cards"].keys()) == ["30028"], f"SSR filter failed: {res['support_cards'].keys()}"
        c = res["support_cards"]["30028"]
        assert c["cn_name"] == "[速]北部玄驹", c["cn_name"]
        assert c["lb_values"][0]["friendship_bonus"] == 20
        assert c["lb_values"][4]["friendship_bonus"] == 25
        assert c["lb_values"][4]["specialty_priority"] == 80
        assert c["lb_values"][4]["training_bonus"] == 5  # static unique merged
        assert c["lb_values"][4]["initial_bond"] == 15   # static unique merged
        ura_spd = res["scenario_training_effects"]["1"][0]
        assert [row[0] for row in ura_spd] == [10, 11, 12, 13, 14], ura_spd
        assert [row[6] for row in ura_spd] == [-21, -23, -24, -26, -27], ura_spd
        print("[self-test] extract_master_mdb.py PASSED all assertions!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline SQLite extractor for local CN master.mdb.")
    parser.add_argument("--mdb", type=pathlib.Path, default=pathlib.Path(".gemini/master.mdb"), help="Path to local master.mdb")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(".gemini/mdb_extracted/master_cn.json"),
        help="Output JSON path (gitignored intermediate).",
    )
    parser.add_argument("--include-all-rarities", action="store_true", help="Include R/SR support cards (default: SSR only).")
    parser.add_argument("--self-test", action="store_true", help="Run built-in synthetic SQLite self-test.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.mdb.exists():
        print(f"[error] master.mdb not found at: {args.mdb}", file=sys.stderr)
        sys.exit(2)

    data = extract_from_sqlite(args.mdb, ssr_only=not args.include_all_rarities)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[mdb] Extracted from {args.mdb} -> {args.out}: "
        f"cards={len(data['support_cards'])}, umas={len(data['umas'])}, "
        f"scenarios={list(data['scenario_training_effects'].keys())}, "
        f"skills={len(data['skills'])}, races={len(data['races'])}"
    )


if __name__ == "__main__":
    main()
