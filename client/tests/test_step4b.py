"""Step 4B tests: engine lifecycle/IPC, presets, StateTracker, TurnScanner safety, and skill-optimizer export."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from client.core import (
    BUILTIN_GOAL_TEMPLATES,
    CourseCatalog,
    DeckPreset,
    DeckSlotPreset,
    EngineClient,
    EngineError,
    EngineProcessManager,
    PresetStore,
    SessionConfig,
    SkillCatalog,
    StateTracker,
    SupportCardCatalog,
    TurnScanner,
    UmaCatalog,
    export_skill_optimizer_json,
    to_skill_optimizer_dict,
)
from client.vision import (
    CommonFrameParse,
    EventIndex,
    OcrEngine,
    load_layout,
    parse_frame,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLES_DIR = REPO_ROOT / ".gemini" / "calibration_samples" / "cn_ura_ui"


def _make_training_parse(
    tab: str,
    turn: int = 12,
    stats: list[int] | None = None,
    pt: int = 284,
    mood: int = 5,
    energy_pct: float = 72.0,
    portraits: list[dict[str, Any]] | None = None,
    level: int = 2,
) -> CommonFrameParse:
    tabs = ("speed", "stamina", "power", "guts", "wit")
    if tab == "speed" or tab not in tabs:
        deltas = [20, 0, 10, 0, 0, 5]
    else:
        deltas = [0, 0, 0, 0, 0, 5]
        deltas[tabs.index(tab)] = 20
    return CommonFrameParse(
        page_type="training",
        header={
            "date_text": "初级 7月上半月",
            "turn": turn,
            "turns_left": 12,
            "energy_pct": energy_pct,
            "mood": mood,
            "fans_remaining": 1871,
        },
        training={
            "selected_training": tab,
            "facility_level": level,
            "stats": stats or [238, 176, 305, 192, 163],
            "stat_caps": [1432, 1409, 1425, 1400, 1409],
            "skill_pt": pt,
            "deltas": deltas,
            "fail_rate_pct": 0,
            "portraits": portraits or [],
        },
    )


# ── Presets & Catalogs ─────────────────────────────────────────────────────────────────────────────


def test_presets_catalogs_and_persistence(tmp_path: Path) -> None:
    cards = SupportCardCatalog.load()
    umas = UmaCatalog.load()
    skills = SkillCatalog.load()
    courses = CourseCatalog.load()

    assert cards.get(30188) is not None
    assert len(cards.search("北部玄驹")) >= 1
    oguri = umas.get(100601)
    assert oguri is not None and "小栗帽" in oguri["cn_name"]
    assert skills.find_by_name("弧线大师") is not None
    assert "东京 草 2400m" in courses.courses

    assert set(BUILTIN_GOAL_TEMPLATES.keys()) == {"rating", "cm_short", "cm_mile", "cm_medium", "cm_long"}
    assert BUILTIN_GOAL_TEMPLATES["rating"].mode == "rating"
    assert BUILTIN_GOAL_TEMPLATES["cm_medium"].mode == "custom_weights"

    store = PresetStore(
        presets_path=tmp_path / "presets.json",
        session_path=tmp_path / "session_config.json",
    )
    preset = DeckPreset(
        name="UAF速智",
        scenario="uaf",
        cards=[DeckSlotPreset(30161, 4), DeckSlotPreset(30188, 3)],
        goal_key="cm_mile",
        course="东京 草 1600m",
        uma_id=100601,
        uma_stars=4,
    )
    store.save_preset(preset)
    loaded = store.load_presets()
    assert "UAF速智" in loaded
    assert loaded["UAF速智"].cards[1].card_id == 30188
    assert loaded["UAF速智"].cards[1].lb == 3

    cfg = SessionConfig(
        scenario="ura",
        goal_key="rating",
        course="中山 草 2500m",
        uma_id=100601,
        uma_stars=3,
        risk_lambda=-0.25,
        performance_profile="balanced",
        zero_search=True,
        capture_backend="adb",
        active_preset_name="UAF速智",
    )
    store.save_session_config(cfg)
    cfg2 = store.load_session_config()
    assert cfg2.scenario == "ura"
    assert cfg2.risk_lambda == pytest.approx(-0.25)
    assert cfg2.zero_search is True
    assert cfg2.capture_backend == "adb"
    assert cfg2.inheritance_blue == [0, 0, 18, 0, 0]
    assert store.delete_preset("UAF速智") is True


def test_v020_blue_factor_presets_validation_and_legacy_compat(tmp_path: Path) -> None:
    from client.core.presets import (
        DEFAULT_INHERITANCE_BLUE,
        normalize_inheritance_blue,
        validate_inheritance_blue,
    )

    assert list(DEFAULT_INHERITANCE_BLUE) == [0, 0, 18, 0, 0]
    assert validate_inheritance_blue([9, 0, 9, 0, 0]) == [9, 0, 9, 0, 0]
    assert validate_inheritance_blue([0, 0, 0, 0, 0]) == [0, 0, 0, 0, 0]
    for bad in ([9, 9, 1, 0, 0], [-1, 0, 0, 0, 0], [19, 0, 0, 0, 0], [9, 0, 9], [True, 0, 0, 0, 0]):
        with pytest.raises(ValueError):
            validate_inheritance_blue(bad)

    assert normalize_inheritance_blue(None) == [0, 0, 18, 0, 0]
    assert normalize_inheritance_blue([12, 12, 6, 0, 0]) == [12, 6, 0, 0, 0]

    # Legacy saved session/preset missing inheritance_blue loads default [0,0,18,0,0]
    store = PresetStore(
        presets_path=tmp_path / "presets.json",
        session_path=tmp_path / "session_config.json",
    )
    store.session_path.write_text(json.dumps({"scenario": "uaf", "uma_id": 100601}), encoding="utf-8")
    store.presets_path.write_text(
        json.dumps({"presets": {"legacy": {"name": "legacy", "scenario": "uaf", "cards": [{"card_id": 30161, "lb": 4}]}}}),
        encoding="utf-8",
    )
    assert store.load_session_config().inheritance_blue == [0, 0, 18, 0, 0]
    assert store.load_presets()["legacy"].inheritance_blue == [0, 0, 18, 0, 0]

    # Round-trip custom blue factor
    p = DeckPreset(
        name="9速9力",
        scenario="uaf",
        cards=[DeckSlotPreset(30161, 4)],
        inheritance_blue=[9, 0, 9, 0, 0],
    )
    store.save_preset(p)
    assert store.load_presets()["9速9力"].inheritance_blue == [9, 0, 9, 0, 0]
    cfg = SessionConfig(inheritance_blue=[0, 9, 9, 0, 0])
    store.save_session_config(cfg)
    assert store.load_session_config().inheritance_blue == [0, 9, 9, 0, 0]

    tracker = StateTracker(scenario="uaf", inheritance_blue=[9, 0, 9, 0, 0])
    req = tracker.build_turn_request({"mode": "rating"})
    assert req["protocol_version"] == "2.2"
    assert req["uma"]["inheritance_blue"] == [9, 0, 9, 0, 0]
    assert req["search_config"]["time_budget_ms"] == 250
    assert req["search_config"]["max_simulations"] == 2048


def test_v020_npc_bond_tracking_reset_and_anti_stale_decay() -> None:
    tracker = StateTracker(scenario="uaf", uma_id=100601, uma_stars=3)
    tracker.state.mandatory_race_turns = [11]
    goal = BUILTIN_GOAL_TEMPLATES["rating"].to_goal_dict()

    # Initially unknown
    st0 = tracker.build_turn_request(goal)["state"]
    assert st0["director_bond_known"] is False
    assert "director_bond" not in st0
    assert st0["reporter_bond_known"] is False
    assert "reporter_bond" not in st0

    # Valid 0-bar observation is known=True (bond=0), distinct from unknown; rival_npc ignored
    tracker.ingest_frame(
        _make_training_parse(
            "speed",
            turn=5,
            portraits=[
                {"slot_index": 0, "is_npc": True, "npc_role": "director", "bond_bars": 0, "bond_est": 0},
                {"slot_index": 1, "is_npc": True, "npc_role": "reporter", "bond_bars": 1, "bond_est": 25},
                {"slot_index": 2, "is_npc": True, "npc_role": "rival_npc", "bond_bars": 5, "bond_est": 100},
            ],
        )
    )
    assert tracker.state.director_bond == 0
    assert tracker.state.director_bond_turn == 5
    assert tracker.state.reporter_bond == 25
    assert tracker.state.reporter_bond_turn == 5
    st5 = tracker.build_turn_request(goal)["state"]
    assert st5["director_bond_known"] is True and st5["director_bond"] == 0
    assert st5["reporter_bond_known"] is True and st5["reporter_bond"] == 25

    # Monotonic max within career + refreshes timestamp even when raw observation is lower
    tracker.ingest_frame(
        _make_training_parse(
            "power",
            turn=10,
            portraits=[
                {"slot_index": 0, "is_npc": True, "npc_role": "director", "bond_bars": 3, "bond_est": 65},
                {"slot_index": 1, "is_npc": True, "npc_role": "reporter", "bond_bars": 0, "bond_est": 0},
            ],
        )
    )
    assert tracker.state.director_bond == 65
    assert tracker.state.director_bond_turn == 10
    assert tracker.state.reporter_bond == 25
    assert tracker.state.reporter_bond_turn == 10

    # Crossing mandatory race turn 11 decays low (<80) bonds to known=False
    tracker.state.turn = 11
    st11 = tracker.build_turn_request(goal)["state"]
    assert st11["director_bond_known"] is True and st11["director_bond"] == 65
    tracker.state.turn = 12
    st12 = tracker.build_turn_request(goal)["state"]
    assert st12["director_bond_known"] is False and "director_bond" not in st12
    assert st12["reporter_bond_known"] is False and "reporter_bond" not in st12

    # Stale >12 turns without re-scan decays low bond; ==12 stays known
    tracker.state.mandatory_race_turns = []
    tracker.override_npc_bond(director_bond=45, reporter_bond=85, turn=24)
    tracker.state.turn = 34  # within 12 turns, no comp crossed (35 not yet crossed)
    st34 = tracker.build_turn_request(goal)["state"]
    assert st34["director_bond_known"] is True and st34["director_bond"] == 45
    assert st34["reporter_bond_known"] is True and st34["reporter_bond"] == 85

    # Crossing UAF competition turn 35 decays director (45 < 80), keeps reporter (85 >= 80)
    tracker.state.turn = 36
    st36 = tracker.build_turn_request(goal)["state"]
    assert st36["director_bond_known"] is False
    assert st36["reporter_bond_known"] is True and st36["reporter_bond"] == 85

    # Pure >12 turns decay (obs at T36, turn 48 stays known, turn 49 decays; skip comp by testing T1..T14)
    tracker.override_npc_bond(director_bond=45, reporter_bond=80, turn=1)
    tracker.state.turn = 13
    assert tracker.build_turn_request(goal)["state"]["director_bond_known"] is True
    tracker.state.turn = 14
    st14 = tracker.build_turn_request(goal)["state"]
    assert st14["director_bond_known"] is False
    assert st14["reporter_bond_known"] is True and st14["reporter_bond"] == 80

    # Timestamp in the future relative to current turn (cur_turn < obs_turn) fails closed for low bond
    tracker.override_npc_bond(director_bond=45, reporter_bond=80, turn=20)
    tracker.state.turn = 15
    st_rev = tracker.build_turn_request(goal)["state"]
    assert st_rev["director_bond_known"] is False and "director_bond" not in st_rev
    assert st_rev["reporter_bond_known"] is True and st_rev["reporter_bond"] == 80

    # Cross-career reset clears NPC bonds, observed flags, and timestamps (never leaks 100 bond to T0!)
    tracker.override_npc_bond(director_bond=100, reporter_bond=100, turn=70)
    tracker.state.unique_skill_level = 4
    tracker.state.unique_skill_observed = True
    tracker.state.skill_score = 510
    tracker.state.skill_score_observed = True
    tracker.state.turn = 72
    st72 = tracker.build_turn_request(goal)["state"]
    assert st72["unique_skill_observed"] is True and st72["unique_skill_level"] == 4
    assert st72["skill_score_observed"] is True and st72["skill_score"] == 510

    tracker.ingest_frame(_make_training_parse("speed", turn=0))
    assert tracker.state.director_bond is None
    assert tracker.state.reporter_bond is None
    assert tracker.state.director_bond_turn is None
    assert tracker.state.reporter_bond_turn is None
    assert tracker.state.unique_skill_observed is False and tracker.state.unique_skill_level is None
    assert tracker.state.skill_score_observed is False and tracker.state.skill_score is None
    st_new = tracker.build_turn_request(goal)["state"]
    assert st_new["director_bond_known"] is False and "director_bond" not in st_new
    assert st_new["reporter_bond_known"] is False and "reporter_bond" not in st_new


def test_v020_event_phase_pre_deal_vs_post_deal() -> None:
    goal = BUILTIN_GOAL_TEMPLATES["cm_medium"].to_goal_dict()
    ev_payload = {
        "event_title": "测试事件",
        "options": ["A", "B"],
        "matched_event": {"event_id": "evt_test", "cn_title": "测试事件", "category": "support", "owner_id": 1},
    }

    # 1) Empty scanned_tabs -> pre_deal
    tr = StateTracker(scenario="uaf")
    tr.ingest_frame(CommonFrameParse(page_type="event", header={"turn": 5}, event=ev_payload))
    assert tr.build_event_request(goal)["event_context"]["event_phase"] == "pre_deal"

    # 2) Same turn after scanning tabs WITHOUT explicit before_action confirmation -> pre_deal
    # (guards against post-training/post-action events where header turn is None or still T)
    tr.ingest_frame(_make_training_parse("speed", turn=5))
    tr.ingest_frame(CommonFrameParse(page_type="event", header={"turn": 5}, event=ev_payload))
    assert tr.build_event_request(goal)["event_context"]["event_phase"] == "pre_deal"
    tr.ingest_frame(CommonFrameParse(page_type="event", header={}, event=ev_payload))
    assert tr.build_event_request(goal)["event_context"]["event_phase"] == "pre_deal"

    # 3) Explicitly confirmed pre-action event after scanning tabs on same turn -> post_deal
    ev_pre_action = {**ev_payload, "before_action": True}
    tr.ingest_frame(_make_training_parse("speed", turn=5))
    tr.ingest_frame(CommonFrameParse(page_type="event", header={"turn": 5}, event=ev_pre_action))
    assert tr.build_event_request(goal)["event_context"]["event_phase"] == "post_deal"

    # 4) Event triggered after home or detail transition stays pre_deal even if before_action=True
    tr.ingest_frame(CommonFrameParse(page_type="home", header={"turn": 5}, home={"stats": [100] * 5, "skill_pt": 100}))
    tr.ingest_frame(CommonFrameParse(page_type="event", header={"turn": 5}, event=ev_pre_action))
    assert tr.build_event_request(goal)["event_context"]["event_phase"] == "pre_deal"
    # Second frame of same event stays pre_deal
    tr.ingest_frame(CommonFrameParse(page_type="event", header={"turn": 5}, event=ev_pre_action))
    assert tr.build_event_request(goal)["event_context"]["event_phase"] == "pre_deal"

    tr.ingest_frame(_make_training_parse("wit", turn=5))
    tr.ingest_frame(CommonFrameParse(page_type="detail", detail={"stats": [100] * 5}))
    tr.ingest_frame(CommonFrameParse(page_type="event", header={"turn": 5}, event=ev_pre_action))
    assert tr.build_event_request(goal)["event_context"]["event_phase"] == "pre_deal"

    # 5) Post-action turn advance clears scanned_tabs -> pre_deal
    tr.ingest_frame(_make_training_parse("power", turn=5))
    tr.ingest_frame(CommonFrameParse(page_type="event", header={"turn": 6}, event=ev_pre_action))
    assert tr.build_event_request(goal)["event_context"]["event_phase"] == "pre_deal"

    # 6) Explicit event_context keeps caller's event_phase, or defaults when omitted
    custom = {"event_id": "evt_x", "event_phase": "post_deal"}
    assert tr.build_event_request(goal, event_context=custom)["event_context"]["event_phase"] == "post_deal"
    omitted = {"event_id": "evt_y"}
    assert tr.build_event_request(goal, event_context=omitted)["event_context"]["event_phase"] == "pre_deal"
    assert "event_phase" not in omitted


# ── StateTracker Anchor, Portrait Mapping & Payload Builder ────────────────────────────────────────


def test_state_tracker_anchor_disambiguation_and_overrides() -> None:
    tracker = StateTracker(
        scenario="uaf",
        uma_id=100601,
        uma_stars=3,
        deck_cards=[
            (30028, 4),  # Speed card A (idx 0)
            (30107, 4),  # Speed card B (idx 1)
            (30016, 4),  # Power (idx 2)
            (30010, 4),  # Guts (idx 3)
            (30037, 4),  # Wit (idx 4)
            (30188, 4),  # Ryoka Friend (idx 5)
        ],
    )

    # Detail anchor overwrites uma, aptitudes, growth rates, and preserves statuses
    detail_parse = CommonFrameParse(
        page_type="detail",
        detail={
            "matched_uma_id": 100601,
            "uma_name": "[星光跃动] 小栗帽",
            "uma_stars": 3,
            "stats": [238, 176, 305, 192, 163],
            "stat_caps": [1432, 1409, 1425, 1400, 1409],
            "growth_rates": [20, 0, 10, 0, 0],
            "aptitudes": {
                "turf": "A",
                "dirt": "A",
                "short": "E",
                "mile": "A",
                "medium": "A",
                "long": "B",
                "runner": "F",
                "leader": "A",
                "betweener": "A",
                "chaser": "D",
            },
            "statuses": [
                {"cn_name": "幸运体质", "canonical_key": "lucky_constitution"},
                {"cn_name": "爱娇○", "canonical_key": "charming"},
            ],
        },
    )
    tracker.ingest_frame(detail_parse)
    assert tracker.state.aptitudes["dirt"] == "A"
    assert tracker.state.growth_rates == [20, 0, 10, 0, 0]
    assert "charming" in tracker.state.statuses

    # Speed training with Director + 2 Speed cards disambiguates into deck indices 0 and 1
    tr_speed = _make_training_parse(
        "speed",
        turn=12,
        portraits=[
            {"slot_index": 0, "is_npc": True, "npc_role": "director", "bond_bars": 1, "bond_est": 25, "has_hint": False},
            {"slot_index": 1, "is_npc": False, "card_type": "speed", "portrait_id": "spd_a", "bond_bars": 5, "bond_est": 100, "has_hint": True},
            {"slot_index": 2, "is_npc": False, "card_type": "speed", "portrait_id": "spd_b", "bond_bars": 4, "bond_est": 85, "has_hint": False},
        ],
    )
    tracker.ingest_frame(tr_speed)
    spd_dist = tracker.state.training_distribution["speed"]
    assert spd_dist["cards"] == [0, 1]
    assert spd_dist["npcs"] == ["director"]
    assert spd_dist["hint_cards"] == [0]
    assert tracker.state.deck[0].bond == 100
    assert tracker.state.deck[1].bond >= 80
    assert tracker.state.sync_status == "partial"

    # Manual overrides work cleanly
    tracker.override_fans(42000)
    tracker.override_mood(4)
    tracker.override_energy(60, 104)
    req = tracker.build_turn_request(BUILTIN_GOAL_TEMPLATES["cm_medium"].to_goal_dict())
    assert req["protocol_version"] == "2.2"
    assert req["scenario"] == "uaf"
    assert req["uma"]["inheritance_blue"] == [0, 0, 18, 0, 0]
    assert req["state"]["turn"] == 12
    assert req["state"]["fans"] == 42000
    assert req["state"]["mood"] == 4
    assert req["state"]["energy"] == 60
    assert req["state"]["stat_caps"] == [1432, 1409, 1425, 1400, 1409]
    assert req["state"]["statuses"] == ["charming"]  # lucky_constitution filtered cleanly from C++ status_from_name
    assert req["state"]["director_bond_known"] is True
    assert req["state"]["director_bond"] == 25
    assert req["state"]["reporter_bond_known"] is False
    assert "reporter_bond" not in req["state"]
    assert req["state"]["unique_skill_observed"] is False
    assert req["state"]["skill_score_observed"] is False
    assert "scenario_extra" in req["state"]

    # Turn advance resets per-turn scanned tabs and distribution
    tracker.ingest_frame(_make_training_parse("wit", turn=13))
    assert tracker.state.turn == 13
    assert tracker.state.scanned_tabs == ["wit"]
    assert tracker.state.training_distribution["speed"]["cards"] == []


# ── Safe 5-Tab Scanner Tests (Zero Double-Tap Confirm Risk) ────────────────────────────────────────


def test_turn_scanner_safety_never_taps_selected_tab(monkeypatch: pytest.MonkeyPatch) -> None:
    layout = load_layout("720x1280_common.json")
    centers_x = [int(v) for v in layout["training"]["button_centers_x"]]
    tap_y = int(layout["training"]["button_tap_y"])
    home_train_xy = tuple(int(v) for v in layout["home"]["buttons"]["training"])

    # Map tap coords -> tab index
    tab_by_x = {centers_x[i]: name for i, name in enumerate(("speed", "stamina", "power", "guts", "wit"))}

    # Test 1: Start on home -> single tap on home training -> starts on speed -> taps other 4 tabs once each
    current_state = {"page": "home", "tab": "speed"}
    taps_called: list[tuple[int, int]] = []
    dummy_img = Image.new("RGB", (720, 1280), (100, 100, 100))

    def fake_tap(x: int, y: int) -> None:
        taps_called.append((x, y))
        if (x, y) == home_train_xy:
            current_state["page"] = "training"
        elif y == tap_y and x in tab_by_x:
            current_state["tab"] = tab_by_x[x]

    def fake_parse_frame(_img, **_kw) -> CommonFrameParse:
        if current_state["page"] == "home":
            return CommonFrameParse(
                page_type="home",
                header={"date_text": "初级 7月上半月", "turn": 12, "turns_left": 12, "energy_pct": 80.0, "mood": 5},
                home={"stats": [238, 176, 305, 192, 163], "stat_caps": [1432, 1409, 1425, 1400, 1409], "skill_pt": 284},
            )
        return _make_training_parse(current_state["tab"], turn=12)

    monkeypatch.setattr("client.core.state_tracker.parse_frame", fake_parse_frame)
    tracker = StateTracker(scenario="uaf")
    scanner = TurnScanner(
        grab_fn=lambda: dummy_img,
        tap_fn=fake_tap,
        ocr=OcrEngine(),
        tracker=tracker,
        layout=layout,
        settle_s=0.0,
    )
    res = scanner.scan_turn(allow_home_enter=True, update_portrait_cache=False, sleep_fn=lambda _s: None)
    assert res.status == "ok"
    assert set(res.scanned_tabs) == {"speed", "stamina", "power", "guts", "wit"}
    assert res.state.sync_status == "synced"
    # 1 tap on home->training + 4 taps on stamina, power, guts, wit (NEVER tapped speed!)
    assert len(taps_called) == 5
    assert taps_called[0] == home_train_xy
    speed_xy = (centers_x[0], tap_y)
    assert speed_xy not in taps_called
    assert len(set(taps_called[1:])) == 4

    # Test 2: Start directly on training with "power" selected -> "power" is NEVER tapped
    current_state = {"page": "training", "tab": "power"}
    taps_called.clear()
    tracker2 = StateTracker(scenario="uaf")
    scanner2 = TurnScanner(
        grab_fn=lambda: dummy_img,
        tap_fn=fake_tap,
        ocr=OcrEngine(),
        tracker=tracker2,
        layout=layout,
        settle_s=0.0,
    )
    res2 = scanner2.scan_turn(allow_home_enter=True, update_portrait_cache=False, sleep_fn=lambda _s: None)
    assert res2.status == "ok"
    assert len(taps_called) == 4
    assert (centers_x[2], tap_y) not in taps_called

    # Test 3: Event popup aborts tab scanning immediately with 0 taps and builds /infer/event payload
    event_idx = EventIndex.load()
    ev_match = event_idx.match("有时也要忘记工作", option_count=3)
    assert ev_match is not None

    def fake_parse_event(_img, **_kw) -> CommonFrameParse:
        return CommonFrameParse(
            page_type="event",
            header={"date_text": "初级 出道前", "turn": 3, "turns_left": 8, "energy_pct": 67.0, "mood": 5},
            event={
                "event_category": "协助卡事件",
                "event_title": "有时也要忘记工作",
                "options": ["opt0", "opt1", "opt2"],
                "matched_event": ev_match.to_dict(),
            },
        )

    monkeypatch.setattr("client.core.state_tracker.parse_frame", fake_parse_event)
    taps_called.clear()
    tracker3 = StateTracker(scenario="uaf")
    scanner3 = TurnScanner(
        grab_fn=lambda: dummy_img,
        tap_fn=fake_tap,
        ocr=OcrEngine(),
        tracker=tracker3,
        layout=layout,
        settle_s=0.0,
    )
    res3 = scanner3.scan_turn(allow_home_enter=True, update_portrait_cache=False, sleep_fn=lambda _s: None)
    assert res3.status == "aborted_on_event"
    assert taps_called == []
    ev_req = tracker3.build_event_request(BUILTIN_GOAL_TEMPLATES["cm_medium"].to_goal_dict())
    assert ev_req["event_context"]["event_id"] == "evt_809043004"
    assert len(ev_req["event_context"]["options"]) == 3


def test_turn_scanner_unknown_tab_and_lagging_frame_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    layout = load_layout("720x1280_common.json")
    centers_x = [int(v) for v in layout["training"]["button_centers_x"]]
    tap_y = int(layout["training"]["button_tap_y"])
    tab_by_x = {centers_x[i]: name for i, name in enumerate(("speed", "stamina", "power", "guts", "wit"))}
    dummy_img = Image.new("RGB", (720, 1280), (100, 100, 100))

    # (a1) selected_training=None -> abort immediately with 0 taps (never guess "speed"!)
    taps_called: list[tuple[int, int]] = []
    monkeypatch.setattr(
        "client.core.state_tracker.parse_frame",
        lambda _img, **_kw: _make_training_parse("speed", turn=12).__class__(
            page_type="training",
            header={"date_text": "初级 7月上半月", "turn": 12, "turns_left": 12, "energy_pct": 80.0, "mood": 5},
            training={
                "selected_training": None,
                "facility_level": 1,
                "stats": [238, 176, 305, 192, 163],
                "stat_caps": [1432, 1409, 1425, 1400, 1409],
                "skill_pt": 284,
                "fail_rate_pct": 0,
                "deltas": [0, 0, 0, 0, 0, 0],
                "portraits": [],
                "button_hints": [False] * 5,
            },
        ),
    )
    scanner_none = TurnScanner(
        grab_fn=lambda: dummy_img,
        tap_fn=lambda x, y: taps_called.append((x, y)),
        ocr=OcrEngine(),
        tracker=StateTracker(scenario="uaf"),
        layout=layout,
        settle_s=0.0,
    )
    res_none = scanner_none.scan_turn(allow_home_enter=True, update_portrait_cache=False, sleep_fn=lambda _s: None)
    assert res_none.status == "aborted_unknown_tab"
    assert res_none.taps_performed == 0
    assert taps_called == []

    # (a2) unexpected unknown page -> abort immediately with 0 taps
    monkeypatch.setattr(
        "client.core.state_tracker.parse_frame",
        lambda _img, **_kw: CommonFrameParse(page_type="unknown", header={}),
    )
    scanner_unk = TurnScanner(
        grab_fn=lambda: dummy_img,
        tap_fn=lambda x, y: taps_called.append((x, y)),
        ocr=OcrEngine(),
        tracker=StateTracker(scenario="uaf"),
        layout=layout,
        settle_s=0.0,
    )
    res_unk = scanner_unk.scan_turn(allow_home_enter=True, update_portrait_cache=False, sleep_fn=lambda _s: None)
    assert res_unk.status == "aborted_unexpected_page"
    assert res_unk.taps_performed == 0
    assert taps_called == []

    # (b) Lagging frame after tapping stamina: 1st re-grab still returns speed, 2nd returns stamina -> read-only retry, never taps stamina twice!
    state_lag = {"tab": "speed", "pending_tab": None, "lag_grabs": 0}
    taps_called.clear()

    def tap_with_lag(x: int, y: int) -> None:
        taps_called.append((x, y))
        target = tab_by_x[x]
        if target == "stamina":
            state_lag["pending_tab"] = "stamina"
            state_lag["lag_grabs"] = 1
        else:
            state_lag["tab"] = target
            state_lag["pending_tab"] = None

    def parse_with_lag(_img, **_kw) -> CommonFrameParse:
        if state_lag["pending_tab"] is not None:
            if state_lag["lag_grabs"] > 0:
                state_lag["lag_grabs"] -= 1
                return _make_training_parse(state_lag["tab"], turn=12)
            state_lag["tab"] = state_lag["pending_tab"]
            state_lag["pending_tab"] = None
        return _make_training_parse(state_lag["tab"], turn=12)

    monkeypatch.setattr("client.core.state_tracker.parse_frame", parse_with_lag)
    scanner_lag = TurnScanner(
        grab_fn=lambda: dummy_img,
        tap_fn=tap_with_lag,
        ocr=OcrEngine(),
        tracker=StateTracker(scenario="uaf"),
        layout=layout,
        settle_s=0.0,
    )
    res_lag = scanner_lag.scan_turn(allow_home_enter=True, update_portrait_cache=False, sleep_fn=lambda _s: None)
    assert res_lag.status == "ok"
    assert set(res_lag.scanned_tabs) == {"speed", "stamina", "power", "guts", "wit"}
    assert res_lag.taps_performed == 4
    assert len(taps_called) == 4
    assert len(set(taps_called)) == 4
    assert (centers_x[0], tap_y) not in taps_called

    # (c) Persistent mismatch after read-only retries -> aborts with aborted_tab_mismatch and NEVER re-taps stamina
    taps_called.clear()
    monkeypatch.setattr("client.core.state_tracker.parse_frame", lambda _img, **_kw: _make_training_parse("speed", turn=12))
    scanner_stuck = TurnScanner(
        grab_fn=lambda: dummy_img,
        tap_fn=lambda x, y: taps_called.append((x, y)),
        ocr=OcrEngine(),
        tracker=StateTracker(scenario="uaf"),
        layout=layout,
        settle_s=0.0,
    )
    res_stuck = scanner_stuck.scan_turn(allow_home_enter=True, update_portrait_cache=False, sleep_fn=lambda _s: None)
    assert res_stuck.status == "aborted_tab_mismatch"
    assert res_stuck.taps_performed == 1
    assert taps_called == [(centers_x[1], tap_y)]


def test_engine_client_disables_trust_env_for_localhost() -> None:
    for url in ("http://127.0.0.1:18765", "http://localhost:18765/", "http://[::1]:18765"):
        c = EngineClient(url)
        try:
            assert c._session.trust_env is False, url
        finally:
            c.close()

    remote = EngineClient("http://192.168.1.50:18765")
    try:
        assert remote._session.trust_env is True
    finally:
        remote.close()


# ── Skill Optimizer Exporter Tests ─────────────────────────────────────────────────────────────────


def test_skill_optimizer_export_schema(tmp_path: Path) -> None:
    tracker = StateTracker(scenario="uaf", uma_id=100601, uma_stars=3)
    tracker.override_stats([1660, 1120, 1240, 1150, 1210], skill_pt=2450)
    tracker.override_mood(5)
    tracker.state.aptitudes.update({"turf": "A", "dirt": "A", "medium": "A", "long": "B"})

    out_file = export_skill_optimizer_json(
        tmp_path / "optimizer_input.json",
        tracker.state,
        course="东京 草 2400m",
        use_expected_final=False,
    )
    exported = json.loads(out_file.read_text(encoding="utf-8"))
    assert exported["course"] == "东京 草 2400m"
    assert exported["budget"] == 2450
    assert exported["runner"]["stats"] == {
        "speed": 1660,
        "stamina": 1120,
        "power": 1240,
        "guts": 1150,
        "wisdom": 1210,
    }
    assert exported["runner"]["tactic"] in ("nige", "senko", "sashi", "oikomi")
    assert exported["runner"]["distanceAptitude"] == "A"
    assert exported["runner"]["surfaceAptitude"] == "A"
    assert exported["runner"]["motivation"] == "best"
    assert exported["runner"]["groundCondition"] == 0
    assert exported["runner"]["weather"] == 1
    assert exported["runner"]["season"] == 1
    assert exported["skills"] == []
    assert exported["baseSkills"] == [{"id": "100061"}]

    # Predicted final stats/pt take precedence when inference response is recorded
    tracker.record_inference_result(
        {
            "candidates": [
                {"expected_final_stats": [1695, 1180, 1290, 1160, 1220], "expected_final_pt": 3680}
            ]
        }
    )
    pred_dict = to_skill_optimizer_dict(tracker.state, course="中山 草 2500m", use_expected_final=True)
    assert pred_dict["budget"] == 3680
    assert pred_dict["runner"]["stats"]["speed"] == 1695
    assert pred_dict["runner"]["distanceAptitude"] == "B"


# ── Live Engine Subprocess Integration Tests ───────────────────────────────────────────────────────


def _resolve_test_engine() -> Path | None:
    env_p = os.environ.get("UMA_ENGINE_PATH", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    from client.paths import get_engine_executable

    return get_engine_executable()


def test_live_engine_lifecycle_and_infer_endpoints() -> None:
    exe = _resolve_test_engine()
    if exe is None:
        pytest.skip("uma_engine.exe not available (set UMA_ENGINE_PATH to run live integration test).")

    smoke_models_dir = REPO_ROOT / ".gemini" / "phase3b_smoke" / "models_1m"
    fp16 = smoke_models_dir / "uaf_standard_fp16.onnx"
    int8 = smoke_models_dir / "uaf_standard_int8.onnx"

    mgr = EngineProcessManager(
        executable=exe,
        host="127.0.0.1",
        port=0,
        profile="auto",
        model_high=fp16 if fp16.is_file() else None,
        model_balanced=int8 if int8.is_file() else None,
        startup_timeout_s=20.0,
    )
    with mgr as started_mgr:
        client = started_mgr.client()
        assert started_mgr.is_running() is True
        pid = started_mgr._proc.pid if started_mgr._proc else None

        health = client.health()
        assert health["status"] == "ok"
        assert "uaf" in health["scenarios"] and "ura" in health["scenarios"]

        # 1) UAF turn inference (real parsed/tracked state)
        tracker = StateTracker(scenario="uaf", uma_id=100601, uma_stars=3)
        if (SAMPLES_DIR / "train_post_debut_3cards_rainbow.jpg").is_file():
            ocr = OcrEngine()
            ocr.warmup()
            layout = load_layout("720x1280_common.json")
            parsed = parse_frame(
                Image.open(SAMPLES_DIR / "train_post_debut_3cards_rainbow.jpg"),
                ocr=ocr,
                layout=layout,
                update_portrait_cache=False,
            )
            tracker.ingest_frame(parsed)
        turn_req_uaf = tracker.build_turn_request(
            BUILTIN_GOAL_TEMPLATES["cm_medium"].to_goal_dict(),
            search_config={"performance_profile": "balanced", "time_budget_ms": 150, "max_simulations": 64},
        )
        uaf_resp = client.infer_turn(turn_req_uaf)
        assert uaf_resp["scenario"] == "uaf"
        assert uaf_resp["best_action"]
        assert len(uaf_resp["candidates"]) >= 1
        tracker.record_inference_result(uaf_resp)
        assert tracker.state.expected_final_stats is not None

        # 2) URA turn inference with double-rainbow speed distribution vs empty power
        tracker_ura = StateTracker(
            scenario="ura",
            uma_id=100601,
            uma_stars=3,
            deck_cards=[(30028, 4), (30107, 4), (30021, 4), (30016, 4), (30024, 4), (30010, 4)],
        )
        tracker_ura.override_turn(25)
        tracker_ura.override_stats([320, 220, 310, 200, 210], skill_pt=260)
        tracker_ura.state.stat_caps = [1432, 1409, 1425, 1400, 1409]
        tracker_ura.override_energy(85, 100)
        tracker_ura.override_mood(5)
        tracker_ura.state.deck[0].bond = 100
        tracker_ura.state.deck[1].bond = 100
        tracker_ura.state.training_distribution = {
            "speed": {"cards": [0, 1], "npcs": ["director"], "hint_cards": [0]},
            "stamina": {"cards": [], "npcs": [], "hint_cards": []},
            "power": {"cards": [], "npcs": [], "hint_cards": []},
            "guts": {"cards": [], "npcs": [], "hint_cards": []},
            "wit": {"cards": [], "npcs": [], "hint_cards": []},
        }
        turn_req_ura = tracker_ura.build_turn_request(
            BUILTIN_GOAL_TEMPLATES["rating"].to_goal_dict(),
            search_config={"time_budget_ms": 0, "max_simulations": 256},
        )
        assert turn_req_ura["state"]["stat_caps"] == [1432, 1409, 1425, 1400, 1409]
        ura_resp = client.infer_turn(turn_req_ura)
        assert ura_resp["scenario"] == "ura"
        assert ura_resp["best_action"] == "train_speed"

        # 3) Event branch inference (real matched event evt_809043004 from data/events.json)
        event_idx = EventIndex.load()
        ev_match = event_idx.match("有时也要忘记工作", option_count=3)
        assert ev_match is not None
        tracker.state.last_event = {
            "event_title": "有时也要忘记工作",
            "options": ["我也觉得身体状态确实很重要！", "既然要吃，就得好好补充一下营养", "我现在还是想以工作为先……"],
            "matched_event": ev_match.to_dict(),
        }
        tracker.set_scenario("uaf")
        ev_req = tracker.build_event_request(
            BUILTIN_GOAL_TEMPLATES["cm_medium"].to_goal_dict(),
            search_config={"performance_profile": "balanced", "max_simulations": 0},
        )
        ev_resp = client.infer_event(ev_req)
        assert ev_resp["scenario"] == "uaf"
        assert ev_resp["best_option_index"] in (0, 1, 2)
        assert len(ev_resp["options"]) == 3

        # 4) Reject invalid profile gracefully via EngineError
        with pytest.raises(EngineError):
            client.infer_turn({**turn_req_uaf, "search_config": {"performance_profile": "lite"}})

    # Verify clean subprocess teardown (no orphan process)
    assert mgr.is_running() is False
    if pid is not None and os.name == "nt":
        probe = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert str(pid) not in probe.stdout


def test_engine_manager_avoids_occupied_port_hijack(tmp_path: Path) -> None:
    """When requested_port is already occupied by a stale listener, switch to a free port."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    from client.core.engine_client import _is_port_available

    class _StaleHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = b'{"status":"ok","onnx_backend":"none (pure_mcts)","stale":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    stale_srv = HTTPServer(("127.0.0.1", 0), _StaleHandler)
    busy_port = int(stale_srv.server_address[1])
    t = threading.Thread(target=stale_srv.serve_forever, daemon=True)
    t.start()
    try:
        assert _is_port_available("127.0.0.1", busy_port) is False

        exe = _resolve_test_engine()
        if exe is not None:
            mgr = EngineProcessManager(
                executable=exe,
                host="127.0.0.1",
                port=busy_port,
                profile="balanced",
                startup_timeout_s=20.0,
            )
            with mgr as started:
                assert started.port != busy_port
                health = started.client().health()
                assert health.get("stale") is not True
                assert health["status"] == "ok"
    finally:
        stale_srv.shutdown()
        stale_srv.server_close()
        t.join(timeout=2.0)
