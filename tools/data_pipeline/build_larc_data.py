"""Build data/scenarios/larc.json from CN master.mdb cross-verified against UmaAi (LArc branch, MIT)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MDB_PATH = ROOT / ".gemini" / "master.mdb"
OUT_PATH = ROOT / "data" / "scenarios" / "larc.json"

# Standard domestic training basic values Lv1..Lv5 + Overseas Lv6
# Verified against CN master.mdb (single_mode_training_effect, scenario_id=6, result_state=2)
# and hzyhhzy/UmaAi (LArc branch, MIT License).
TRAINING_BASIC_VALUES = [
    # Speed (cmd 101 Lv1..5, cmd 1101 overseas)
    [
        [10, 0, 3, 0, 0, 6, -21],
        [11, 0, 3, 0, 0, 6, -22],
        [12, 0, 3, 0, 0, 6, -23],
        [13, 0, 4, 0, 0, 6, -25],
        [14, 0, 5, 0, 0, 6, -27],
        [16, 0, 5, 0, 0, 6, -21],
    ],
    # Stamina (cmd 105 Lv1..5, cmd 1102 overseas)
    [
        [0, 9, 0, 4, 0, 6, -19],
        [0, 10, 0, 4, 0, 6, -20],
        [0, 11, 0, 4, 0, 6, -21],
        [0, 12, 0, 5, 0, 6, -23],
        [0, 13, 0, 6, 0, 6, -25],
        [0, 15, 0, 7, 0, 6, -19],
    ],
    # Power (cmd 102 Lv1..5, cmd 1103 overseas)
    [
        [0, 5, 11, 0, 0, 6, -20],
        [0, 5, 12, 0, 0, 6, -21],
        [0, 5, 13, 0, 0, 6, -22],
        [0, 6, 14, 0, 0, 6, -24],
        [0, 7, 15, 0, 0, 6, -26],
        [0, 9, 17, 0, 0, 6, -20],
    ],
    # Guts (cmd 103 Lv1..5, cmd 1104 overseas)
    [
        [3, 0, 2, 10, 0, 6, -21],
        [3, 0, 2, 11, 0, 6, -22],
        [3, 0, 2, 12, 0, 6, -23],
        [4, 0, 2, 13, 0, 6, -25],
        [4, 0, 3, 14, 0, 6, -27],
        [6, 0, 5, 16, 0, 6, -21],
    ],
    # Wit (cmd 106 Lv1..5, cmd 1105 overseas)
    [
        [2, 0, 0, 0, 9, 6, 5],
        [2, 0, 0, 0, 10, 6, 5],
        [2, 0, 0, 0, 11, 6, 5],
        [3, 0, 0, 0, 12, 6, 5],
        [4, 0, 0, 0, 13, 6, 5],
        [5, 0, 0, 0, 14, 6, 6],
    ],
]

# Fixed race turns (0-indexed, total_turns = 67: 0..66)
# 11: Debut, 33: Japanese Derby, 40: Prix Niel, 42: Classic L'Arc,
# 59: Takarazuka Kinen, 64: Prix Foy, 66: Senior L'Arc
FIXED_RACE_TURNS = [11, 33, 40, 42, 59, 64, 66]

# Per-turn fixed support_pt_all gains (from UmaAi LArc branch)
SUPPORT_PT_GAIN_BY_TURN = [
    0, 12400, 800, 800, 800, 800, 800, 800, 800, 800, 800, 800,
    800, 800, 800, 800, 800, 800, 800, 800, 800, 800, 800, 5600,
    2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 4750, 2000, 2700,
    0, 0, 0, 0, 2700, 0, 5000, 2000, 2000, 2000, 2000, 2000,
    2400, 2400, 2400, 2400, 2400, 4000, 2400, 2400, 2400, 2400, 2400, 4500,
    0, 0, 0, 0, 2400, 0, 0,
]

# Link charas -> fixed SS special buff (CN master.mdb single_mode_special_chara scenario_id=6)
# 1007 Gold Ship -> 8 (Charming), 1014 El Condor Pasa -> 9 (Practice Perfect),
# 1025 Manhattan Cafe -> 4 (Vital+MaxVital), 1049 Nakayama Festa -> 12 (Skill Pt),
# 1067 Satono Diamond -> 5 (Vital+Mood), 1070 Sirius Symboli -> 6 (Recharge),
# 1107 Tap Dance City -> 5 (Vital+Mood)
LINK_CHARA_IDS = [1007, 1014, 1025, 1049, 1067, 1070, 1107]
LINK_CHARA_EFFECTS = [8, 9, 4, 12, 5, 6, 5]

# CN pre-Orfevre special buff pool across 15 chargeable heads (sum = 15)
SPECIAL_BUFF_POOL_COUNTS = [0, 0, 0, 1, 1, 2, 2, 4, 1, 1, 0, 0, 3]


def build_larc_json() -> dict:
    assert len(SUPPORT_PT_GAIN_BY_TURN) == 67

    stat_caps_raw = [1600, 1600, 1500, 1500, 1300]
    lv2_costs = [50, 50, 100, 100, 100, 100, 200, 200, 200, 150]
    lv3_costs = [200, 200, 200, 200, 200, 200, 300, 300]
    train_bonus_every_5pct = [
        0, 5, 8, 10, 13, 15, 16, 17, 18, 19,
        20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
        30, 30, 31, 31, 32, 32, 33, 33, 34, 34,
        35, 35, 36, 36, 37, 37, 38, 38, 39, 39,
        40,
    ]

    mdb_verified = False
    if MDB_PATH.exists():
        conn = sqlite3.connect(str(MDB_PATH))
        cur = conn.cursor()

        # Verify total turns
        turns = cur.execute("SELECT COUNT(*) FROM single_mode_turn WHERE turn_set_id=6").fetchone()[0]
        assert turns == 67, f"Expected 67 turns for L'Arc, got {turns}"

        # Verify stat cap bonuses over 1200
        row = cur.execute(
            "SELECT max_speed, max_stamina, max_pow, max_guts, max_wiz FROM single_mode_scenario WHERE id=6"
        ).fetchone()
        assert row is not None and [1200 + v for v in row] == stat_caps_raw, (
            f"stat_caps mismatch: {row} vs {stat_caps_raw}"
        )

        # Verify arc_potential Lv2 & Lv3 costs in UI order (row, queue)
        pots = cur.execute("SELECT id FROM single_mode_arc_potential ORDER BY row, queue").fetchall()
        assert len(pots) == 10
        mdb_lv2 = []
        mdb_lv3 = []
        for (pid,) in pots:
            lvs = dict(
                cur.execute(
                    "SELECT potential_lv, global_exp FROM single_mode_arc_potential_level WHERE potential_id=?",
                    (pid,),
                ).fetchall()
            )
            mdb_lv2.append(lvs[2])
            if 3 in lvs:
                mdb_lv3.append(lvs[3])
        assert mdb_lv2 == lv2_costs, f"lv2 mismatch: {mdb_lv2} != {lv2_costs}"
        assert mdb_lv3 == lv3_costs, f"lv3 mismatch: {mdb_lv3} != {lv3_costs}"

        # Verify expectation -> training_eff table (0..200% in 5% steps)
        eff_rows = cur.execute(
            "SELECT require_pt_min, require_pt_max, training_eff FROM single_mode_arc_training_eff ORDER BY require_pt_min"
        ).fetchall()
        for step_idx in range(41):
            pct = step_idx * 5
            matched = [eff for lo, hi, eff in eff_rows if lo <= pct <= hi]
            assert len(matched) == 1 and matched[0] == train_bonus_every_5pct[step_idx], (
                f"training_eff mismatch at {pct}%: {matched} vs {train_bonus_every_5pct[step_idx]}"
            )

        # Verify overseas training 1101..1105 Lv6 values
        cmd_to_train = [(1101, 0), (1102, 1), (1103, 2), (1104, 3), (1105, 4)]
        tt_to_idx = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 30: 5, 10: 6}
        for cid, t_idx in cmd_to_train:
            vals = [0] * 7
            for tt, ev in cur.execute(
                "SELECT target_type, effect_value FROM single_mode_training_effect "
                "WHERE scenario_id=6 AND command_id=? AND result_state=2",
                (cid,),
            ).fetchall():
                if tt in tt_to_idx:
                    vals[tt_to_idx[tt]] = ev
            assert vals == TRAINING_BASIC_VALUES[t_idx][5], f"cmd {cid} mismatch: {vals}"

        # Verify CN link charas
        sp_charas = [
            r[0]
            for r in cur.execute(
                "SELECT chara_id FROM single_mode_special_chara WHERE scenario_id=6 ORDER BY chara_id"
            ).fetchall()
        ]
        assert sp_charas == sorted(LINK_CHARA_IDS + [9043]), f"special charas mismatch: {sp_charas}"

        conn.close()
        mdb_verified = True

    stat_caps_internal = [1200 + (c - 1200) * 2 for c in stat_caps_raw]

    return {
        "schema_version": "2.1",
        "scenario_id": 6,
        "scenario_key": "larc",
        "cn_name": "达到顶点 Project L'Arc（凯旋门）",
        "attribution": "Project L'Arc static parameters extracted & cross-verified from CN master.mdb and hzyhhzy/UmaAi (LArc branch, MIT License).",
        "master_mdb_verified": mdb_verified,
        "total_turns": 67,
        "stat_caps_raw": stat_caps_raw,
        "stat_caps_internal_doubled": stat_caps_internal,
        "abroad_turn_ranges": [[36, 42], [60, 66]],
        "fixed_race_turns": FIXED_RACE_TURNS,
        "training_basic_values": TRAINING_BASIC_VALUES,
        "upgrade_id_50p_each_train": [3, 1, 2, 0, 4],
        "potential_lv2_costs": lv2_costs,
        "potential_lv3_costs": lv3_costs,
        "train_bonus_every_5pct": train_bonus_every_5pct,
        "support_pt_per_percent": 1700,
        "support_pt_gain_by_turn": SUPPORT_PT_GAIN_BY_TURN,
        "link_chara_ids": LINK_CHARA_IDS,
        "link_chara_effects": LINK_CHARA_EFFECTS,
        "special_buff_pool_counts": SPECIAL_BUFF_POOL_COUNTS,
        "mei_friend": {
            "ssr_card_id": 30160,
            "r_card_id": 10094,
            "chara_id": 9043,
            "unlock_prob_low_bond": 0.07,
            "unlock_prob_high_bond": 0.14,
            "high_bond_threshold": 60,
            "click_event_prob": 0.40,
            "vital_bonus_ssr_by_lb": [1.4, 1.5, 1.6, 1.7, 1.8],
            "status_bonus_ssr_by_lb": [1.15, 1.16, 1.18, 1.2, 1.2],
            "vital_bonus_r_by_lb": [1.3, 1.32, 1.35, 1.37, 1.4],
            "status_bonus_r_by_lb": [1.05, 1.06, 1.08, 1.1, 1.1],
        },
        "pt_score_rate_default": 1.9,
        "pt_score_rate_fast_learner": 2.1,
    }


def main() -> None:
    data = build_larc_json()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Wrote {OUT_PATH} (master_mdb_verified={data['master_mdb_verified']})")


if __name__ == "__main__":
    main()
