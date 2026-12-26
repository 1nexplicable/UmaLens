"""Unit and regression tests for v0.1.2 client hotfixes."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from client.core.presets import PresetStore
from client.core.state_tracker import StateTracker
from client.vision.common_parser import _has_uaf_bonus_pill, load_layout_for_scenario
from client.vision.formation_parser import (
    FormationCardSlot,
    FormationParseResult,
    _anchor_formation_cfg,
)
from client.vision.portrait_matcher import PortraitMatcher
from client.vision.scenarios.uaf_plugin import UafVisionPlugin
from client.vision.uaf_parser import UafTrainingState


def _make_friend_tracker() -> StateTracker:
    return StateTracker(
        scenario="uaf",
        uma_id=100601,
        uma_stars=3,
        deck_cards=[(30161, 4), (30043, 4), (30101, 4), (30188, 4), (30145, 4), (30141, 4)],
    )


def test_friend_stage_protocol_inference_and_manual_override() -> None:
    tr = _make_friend_tracker()
    p0 = tr.build_turn_request(goal={"mode": "rating"})["state"]
    assert p0["friend_stage"] == 0
    assert p0["friend_outing_unlocked"] is False
    assert p0["friend_outing_step"] == 0
    assert p0["consecutive_races"] == 0

    # Observed Ryoka bond >= initial_bond (25) + 10 auto-promotes stage 0 -> 1.
    tr._map_portraits_to_tab(
        "stamina",
        [{"is_npc": False, "card_type": "friend", "bond_bars": 4, "bond_est": 85}],
    )
    p1 = tr.build_turn_request(goal={"mode": "rating"})["state"]
    assert p1["friend_stage"] == 1
    assert p1["friend_outing_unlocked"] is False

    # Manual stage=2 is never downgraded by subsequent bond observations.
    tr.override_friend_state(friend_stage=2, friend_outing_step=1)
    tr._map_portraits_to_tab(
        "stamina",
        [{"is_npc": False, "card_type": "friend", "bond_bars": 4, "bond_est": 85}],
    )
    p2 = tr.build_turn_request(goal={"mode": "rating"})["state"]
    assert p2["friend_stage"] == 2
    assert p2["friend_outing_unlocked"] is True
    assert p2["friend_outing_step"] == 1

    # step > 0 automatically guarantees stage >= 2.
    tr.override_friend_state(friend_stage=0, friend_outing_step=2)
    p3 = tr.build_turn_request(goal={"mode": "rating"})["state"]
    assert p3["friend_stage"] == 2
    assert p3["friend_outing_unlocked"] is True
    assert p3["friend_outing_step"] == 2

    # consecutive_races clamped [0, 10] and reset on new career.
    tr.override_consecutive_races(15)
    assert tr.build_turn_request(goal={"mode": "rating"})["state"]["consecutive_races"] == 10
    tr.override_turn(10)
    tr.override_turn(0)
    assert tr.state.friend_stage == 0
    assert tr.state.friend_outing_unlocked is False
    assert tr.state.friend_outing_step == 0
    assert tr.state.consecutive_races == 0


def test_set_deck_ids_preserves_bond_remaps_and_invalidates_removed() -> None:
    tr = StateTracker(
        scenario="uaf",
        uma_id=100601,
        uma_stars=3,
        deck_cards=[(30161, 4), (30043, 4), (30101, 4), (30145, 4), (30188, 4), (30141, 4)],
    )
    tr.state.deck[0].bond = 80
    tr.state.deck[4].bond = 90
    proto = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    tr.set_slot_prototype(4, proto)
    tr.override_friend_state(friend_stage=2, friend_outing_step=1)
    tr.state.training_distribution["stamina"] = {"cards": [4], "npcs": [], "hint_cards": [4]}
    tr.state.training_distribution["speed"] = {"cards": [0], "npcs": ["reporter"], "hint_cards": [0]}
    tr.state.observed_train_deltas["stamina"] = [8, 24, 4, 7, 4, 30]
    tr.state.scanned_tabs = ["speed", "stamina"]
    tr.state.sync_status = "synced"

    # Reorder: 30188 moves idx 4 -> idx 3, 30145 moves idx 3 -> idx 4.
    tr.set_deck_ids(
        [(30161, 4), (30043, 4), (30101, 4), (30188, 4), (30145, 4), (30141, 4)],
        preserve_prototypes=True,
    )
    assert tr.state.deck[0].bond == 80
    assert tr.state.deck[3].card_id == 30188 and tr.state.deck[3].bond == 90
    assert tr.get_slot_prototype(3) is not None
    assert tr.state.training_distribution["stamina"]["cards"] == [3]
    assert tr.state.training_distribution["stamina"]["hint_cards"] == [3]
    assert tr.state.friend_stage == 2 and tr.state.friend_outing_step == 1

    # Remove 30188 entirely -> stamina tab invalidated, friend state reset, sync_status -> partial.
    tr.set_deck_ids(
        [(30161, 4), (30043, 4), (30101, 4), (30145, 4), (30186, 4), (30141, 4)],
        preserve_prototypes=True,
    )
    assert tr.state.training_distribution["stamina"]["cards"] == []
    assert "stamina" not in tr.state.observed_train_deltas
    assert "stamina" not in tr.state.scanned_tabs
    assert tr.state.sync_status == "partial"
    assert tr.state.friend_stage == 0 and tr.state.friend_outing_step == 0
    assert tr.state.deck[0].bond == 80  # retained speed card keeps its bond!


def test_uaf_plugin_last_turn_not_train_and_win_history_mask() -> None:
    plugin = UafVisionPlugin()
    tr = _make_friend_tracker()
    tr.state.mandatory_race_turns = [11, 28]
    tr.state.turn = 23
    tr.state.energy = 70
    tr.state.mood = 4
    tr.state.fans = 5000

    # Turn 23 snapshot: blue/red/yellow all >= 10 except yellow[4]=9.
    ov23 = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["blue", "blue", "red", "red", "red"],
        tab_sport_levels=[12, 12, 12, 12, 12],
        color_level_totals={"blue": 60, "red": 60, "yellow": 55},
        parsed_heat_colors=["blue", "red", "yellow"],
        heat_counters={"blue": 0, "red": 0, "yellow": 0},
        consultations_left=1,
    )
    plugin.apply_to_tracker(tr, ov23)
    assert "win_history_mask" not in tr.state.uaf_extra  # not yet past T23 comp

    # Advance across T23 competition to T24 with level delta = 0 and energy +40 (rest/comp)
    tr.state.turn = 24
    tr.state.energy = 90
    ov24 = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["yellow"] * 5,
        tab_sport_levels=[12, 12, 12, 12, 12],
        color_level_totals={"blue": 60, "red": 60, "yellow": 55},
        parsed_heat_colors=["blue", "red", "yellow"],
        heat_counters={"blue": 0, "red": 0, "yellow": 0},
        consultations_left=3,
    )
    plugin.apply_to_tracker(tr, ov24)
    assert tr.state.uaf_extra["last_turn_not_train"] is True
    assert "win_history_mask" in tr.state.uaf_extra
    assert tr.state.uaf_extra["win_history_mask"][0] == (1 << 15) - 1

    # Mandatory race turn 28 -> turn 29 sets last_turn_not_train = True even if prev_turn jumped from 27.
    tr.state.turn = 29
    tr.state.uaf_extra["_last_uaf_turn"] = 27
    ov29 = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["blue"] * 5,
        tab_sport_levels=[15, 15, 15, 15, 15],
        color_level_totals={"blue": 75, "red": 60, "yellow": 55},
        parsed_heat_colors=["blue", "red", "yellow"],
        heat_counters={"blue": 0, "red": 0, "yellow": 0},
        consultations_left=2,
    )
    plugin.apply_to_tracker(tr, ov29)
    assert tr.state.uaf_extra["last_turn_not_train"] is True

    # Mid-run scan starting at T40 must NOT publish partial-zero win_history_mask.
    tr_mid = _make_friend_tracker()
    tr_mid.state.turn = 40
    ov40 = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["blue"] * 5,
        tab_sport_levels=[30, 30, 30, 30, 30],
        color_level_totals={"blue": 150, "red": 150, "yellow": 150},
        parsed_heat_colors=["blue", "red", "yellow"],
        heat_counters={"blue": 0, "red": 0, "yellow": 0},
        consultations_left=0,
    )
    plugin.apply_to_tracker(tr_mid, ov40)
    assert "win_history_mask" not in tr_mid.state.uaf_extra


def test_uaf_plugin_optional_race_fail_postcomp_and_capped_ryoka() -> None:
    plugin = UafVisionPlugin()

    # 1) Optional race: deltas=[0,0,0], energy -15, mood unchanged, fans unchanged, Pt +45 -> last_turn_not_train=True.
    tr = _make_friend_tracker()
    tr.state.mandatory_race_turns = []
    tr.state.turn = 30
    tr.state.energy = 70
    tr.state.mood = 4
    tr.state.fans = 5000
    tr.state.skill_pt = 200
    plugin.apply_to_tracker(
        tr,
        UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue"] * 5,
            tab_sport_levels=[20, 20, 20, 20, 20],
            color_level_totals={"blue": 100, "red": 100, "yellow": 100},
            parsed_heat_colors=["blue", "red", "yellow"],
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            consultations_left=1,
        ),
    )
    tr.state.turn = 31
    tr.state.energy = 55
    tr.state.skill_pt = 245  # +45 Pt from optional race, fans untouched on training screen
    plugin.apply_to_tracker(
        tr,
        UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue"] * 5,
            tab_sport_levels=[20, 20, 20, 20, 20],
            color_level_totals={"blue": 100, "red": 100, "yellow": 100},
            parsed_heat_colors=["blue", "red", "yellow"],
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            consultations_left=1,
        ),
    )
    assert tr.state.uaf_extra["last_turn_not_train"] is True

    # 2) Big training failure: deltas=[0,0,0], energy -10, mood -3, Pt unchanged -> last_turn_not_train=False.
    tr.state.turn = 32
    tr.state.energy = 45
    tr.state.mood = 1
    tr.state.skill_pt = 245
    plugin.apply_to_tracker(
        tr,
        UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue"] * 5,
            tab_sport_levels=[20, 20, 20, 20, 20],
            color_level_totals={"blue": 100, "red": 100, "yellow": 100},
            parsed_heat_colors=["blue", "red", "yellow"],
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            consultations_left=1,
        ),
    )
    assert tr.state.uaf_extra["last_turn_not_train"] is False

    # 3) T23 pre-action Lv8 -> T24 post-comp Lv14 -> win_history_mask[0] marks blue[0] as won.
    tr_c = _make_friend_tracker()
    tr_c.state.mandatory_race_turns = []
    tr_c.state.turn = 23
    plugin.apply_to_tracker(
        tr_c,
        UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue", "blue", "blue", "blue", "blue"],
            tab_sport_levels=[8, 12, 12, 12, 12],
            color_level_totals={"blue": 56, "red": 60, "yellow": 60},
            parsed_heat_colors=["blue", "red", "yellow"],
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            consultations_left=0,
        ),
    )
    tr_c.state.turn = 24
    plugin.apply_to_tracker(
        tr_c,
        UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue", "blue", "blue", "blue", "blue"],
            tab_sport_levels=[14, 12, 12, 12, 12],
            color_level_totals={"blue": 62, "red": 60, "yellow": 60},
            parsed_heat_colors=["blue", "red", "yellow"],
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            consultations_left=3,
        ),
    )
    assert (tr_c.state.uaf_extra["win_history_mask"][0] & 1) == 1

    # 4) Blue >= 496, red=300, yellow=300, normal red training [0,4,0] -> NOT Ryoka outing (False).
    tr_r = _make_friend_tracker()
    tr_r.state.mandatory_race_turns = []
    tr_r.state.turn = 60
    plugin.apply_to_tracker(
        tr_r,
        UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue"] * 5,
            tab_sport_levels=[100, 100, 100, 100, 96],
            color_level_totals={"blue": 496, "red": 300, "yellow": 300},
            parsed_heat_colors=["blue", "red", "yellow"],
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            consultations_left=1,
        ),
    )
    tr_r.state.turn = 61
    plugin.apply_to_tracker(
        tr_r,
        UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue"] * 5,
            tab_sport_levels=[100, 100, 100, 100, 96],
            color_level_totals={"blue": 496, "red": 304, "yellow": 300},
            parsed_heat_colors=["blue", "red", "yellow"],
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            consultations_left=1,
        ),
    )
    assert tr_r.state.uaf_extra["last_turn_not_train"] is False

    # 5) Blue has single sport at 100 (total=300 < 496), Ryoka outing [4,5,5] -> True.
    tr_ry = _make_friend_tracker()
    tr_ry.state.mandatory_race_turns = []
    tr_ry.state.turn = 50
    plugin.apply_to_tracker(
        tr_ry,
        UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue"] * 5,
            tab_sport_levels=[100, 50, 50, 50, 50],
            color_level_totals={"blue": 300, "red": 300, "yellow": 300},
            parsed_heat_colors=["blue", "red", "yellow"],
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            consultations_left=1,
        ),
    )
    tr_ry.state.turn = 51
    plugin.apply_to_tracker(
        tr_ry,
        UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue"] * 5,
            tab_sport_levels=[100, 51, 51, 51, 51],
            color_level_totals={"blue": 304, "red": 305, "yellow": 305},
            parsed_heat_colors=["blue", "red", "yellow"],
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            consultations_left=1,
        ),
    )
    assert tr_ry.state.uaf_extra["last_turn_not_train"] is True


def test_uaf_bonus_pill_gold_pulse_and_bond_partial_fifth_bar() -> None:
    # Pulsing golden Blue Heat pill with lower white count (300..400) must pass, empty must fail.
    empty = np.full((49, 118, 3), (200, 190, 175), dtype=np.uint8)
    assert _has_uaf_bonus_pill(empty) is False

    # Construct synthetic golden-pulsing pill: gold fill, orange text core, ~320 white pixels adjacent to orange.
    pill = np.full((49, 118, 3), (255, 220, 60), dtype=np.uint8)  # gold in RGB
    pill[14:35, 36:80] = (235, 85, 20)  # orange text block
    pill[16:20, 26:106] = (252, 252, 252)  # 320 white highlight pixels touching orange
    assert _has_uaf_bonus_pill(pill) is True

    # Bond bar: 4 full bars + ~55% 5th bar -> 4 bars (85), not 5 (100).
    pcfg = load_layout_for_scenario("uaf")["training"]["portraits"]
    canvas = np.full((1280, 720, 3), 240, dtype=np.uint8)
    cy = int(pcfg["cy_start"])
    y0, y1 = cy + pcfg["bond_bar_mid_dy"][0], cy + pcfg["bond_bar_mid_dy"][1]
    for i, (sx0, sx1) in enumerate(pcfg["bond_segments_x"]):
        if i < 4:
            canvas[y0:y1, sx0:sx1] = (250, 172, 38)
        else:
            canvas[y0:y1, sx0 : sx0 + 6] = (250, 172, 38)
            canvas[y0:y1, sx0 + 6 : sx1] = (120, 115, 110)
    bars, color, est = PortraitMatcher._parse_bond(canvas, cy, pcfg)
    assert (bars, color, est) == (4, "orange", 85)

    # Full 5th bar -> 5 bars (100).
    sx0, sx1 = pcfg["bond_segments_x"][4]
    canvas[y0:y1, sx0:sx1] = (250, 172, 38)
    bars_full, _, est_full = PortraitMatcher._parse_bond(canvas, cy, pcfg)
    assert (bars_full, est_full) == (5, 100)


def test_anchor_formation_cfg_adjusts_for_green_section_bars() -> None:
    layout = load_layout_for_scenario("uaf")
    fcfg = layout["formation"]
    canvas = np.full((1280, 720, 3), 245, dtype=np.uint8)
    # Paint UAF green section bars: 养成优俊少女 at y=[220,244], 协助卡 at y=[704,729]
    canvas[220:244, 30:680] = (110, 200, 40)
    canvas[704:729, 30:540] = (110, 200, 40)
    out = _anchor_formation_cfg(canvas, fcfg)
    assert out["cards"]["y0"] == 744
    assert out["cards"]["y1"] == 875
    assert out["uma_name"][1] == 284
    assert out["uma_stars_y"] == [375, 396]

    # Shift bars up by 100px (non-UAF modal without scenario banner) -> ROIs follow cleanly.
    canvas2 = np.full((1280, 720, 3), 245, dtype=np.uint8)
    canvas2[120:144, 30:680] = (110, 200, 40)
    canvas2[604:629, 30:540] = (110, 200, 40)
    out2 = _anchor_formation_cfg(canvas2, fcfg)
    assert out2["cards"]["y0"] == 644
    assert out2["cards"]["y1"] == 775
    assert out2["uma_name"][1] == 184
    assert out2["uma_stars_y"] == [275, 296]


def test_apply_formation_non_destructive_and_deck_apply_persists(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from client.ui.main_window import UmaOverlayWindow

    app = QApplication.instance() or QApplication([])
    store = PresetStore(presets_path=tmp_path / "presets.json", session_path=tmp_path / "session_config.json")
    win = UmaOverlayWindow(config_store=store, auto_start_engine=False, auto_discover_devices=False)
    try:
        dt = win.drawer.deck_tab
        dt.uma_stars_spin.setValue(3)
        for cb in dt.lb_combos:
            cb.setCurrentIndex(cb.findData(4))
        win.session_cfg.uma_stars = 3
        store.save_session_config(win.session_cfg)

        # Simulate the exact broken UAF formation result (unmatched Uma, 1★, 0/6 cards, level=None)
        bad_slots = [
            FormationCardSlot(
                slot_index=i,
                card_type_key="friend",
                card_type_id=5,
                lb=2,
                lb_diamonds=2,
                level=None,
                is_friend_borrow=False,
            )
            for i in range(6)
        ]
        bad_res = FormationParseResult(
            is_formation_page=True,
            uma_name_raw="",
            uma_id=None,
            uma_cn_name="",
            uma_stars=1,
            cards=bad_slots,
        )
        win.apply_formation_result(bad_res)
        app.processEvents()

        assert dt.uma_stars_spin.value() == 3
        assert all(cb.currentData() == 4 for cb in dt.lb_combos)
        assert store.load_session_config().uma_stars == 3

        # Deck apply persists session_config.json to disk.
        dt.uma_stars_spin.setValue(4)
        win._on_deck_apply(dt.collect_deck_and_uma())
        app.processEvents()
        assert store.load_session_config().uma_stars == 4
    finally:
        win.close()
