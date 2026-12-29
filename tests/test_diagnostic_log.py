"""Tests for silent JSONL turn diagnostic logging, retention, zip bundling, and UI/worker wiring."""

from __future__ import annotations

import json
import os
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from client.core.diagnostic_logger import (
    SCHEMA_VERSION,
    DiagnosticLogger,
    sanitize_session_snapshot,
)
from client.core.presets import DeckSlotPreset, PresetStore, SessionConfig
from client.core.state_tracker import StateTracker
from client.ui.workers import _safe_log_infer, reinfer_task
from client.vision.formation_parser import FormationCardSlot, FormationParseResult


def _make_dummy_image(w: int = 720, h: int = 1280, color: tuple[int, int, int] = (40, 120, 200)) -> Image.Image:
    arr = np.full((h, w, 3), color, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _sample_engine_request() -> dict:
    return {
        "protocol_version": "2.1",
        "scenario": "uaf",
        "search_config": {"performance_profile": "high", "max_simulations": 576},
        "goal": {"mode": "rating"},
        "uma": {"uma_id": 100601, "uma_stars": 3},
        "state": {
            "turn": 23,
            "stats": [467, 184, 343, 213, 229],
            "fans": 7001,
            "friend_stage": 1,
            "scenario_extra": {
                "turn_facility_colors": ["blue", "blue", "red", "red", "red"],
                "consultations_left": 0,
                "heat_counters": {"blue": 2, "red": 0, "yellow": 0},
                "last_turn_not_train": True,
            },
        },
    }


def _sample_engine_response() -> dict:
    return {
        "candidates": [
            {
                "action": "train_speed",
                "risk_adjusted_score": 33764.6,
                "score_mean": 33200.0,
                "visit_ratio": 0.62,
                "policy_prior": 0.486,
            }
        ],
        "simulations_run": 576,
        "elapsed_ms": 142.5,
        "onnx_backend": "onnxruntime (DirectML) [batched]",
    }


def test_log_infer_schema_and_zero_image_writes(tmp_path: Path) -> None:
    logger = DiagnosticLogger(logs_dir=tmp_path)
    req = _sample_engine_request()
    resp = _sample_engine_response()

    # Cache 6 training frames -> capped to 5, zero image files written to disk.
    frames = {f"tab{i}": _make_dummy_image(64, 64, (i * 30, 80, 120)) for i in range(6)}
    logger.store_training_frames(frames, replace=True)
    logger.store_formation_frame(_make_dummy_image(64, 64, (10, 200, 10)))
    assert len(logger.buffered_frame_names()) == 6  # 5 train + 1 formation

    log_path = logger.log_infer(
        scenario="uaf",
        uma_id=100601,
        turn=23,
        meta={
            "trigger": "f6_scan",
            "capture_backend": "ldopengl",
            "scan_mode": "auto_5tab",
            "use_core_vision": True,
            "mode": "turn",
        },
        scan_diag={
            "scanned_tabs": ["speed", "stamina", "power", "guts", "wit"],
            "sweep_abort": None,
            "scan_status": "ok",
            "taps_performed": 4,
            "last_timeout_diag": "",
            "sync_status": "synced",
            "turn_vision_summary": {"tabs": {}, "uaf_summary": {"last_turn_not_train": True}},
        },
        engine_request=req,
        engine_response=resp,
        error="",
    )
    assert log_path is not None and log_path.is_file()
    assert list(tmp_path.glob("*.jpg")) == []
    assert list(tmp_path.glob("*.png")) == []

    lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    rec = lines[0]
    assert rec["schema_version"] == SCHEMA_VERSION
    assert rec["event"] == "infer"
    assert rec["scenario"] == "uaf"
    assert rec["meta"]["trigger"] == "f6_scan"
    assert rec["engine_request"] == req
    assert rec["engine_response"] == resp
    assert rec["error"] is None
    assert rec["scan_diag"]["turn_vision_summary"]["uaf_summary"]["last_turn_not_train"] is True


def test_rotation_on_new_run_signals(tmp_path: Path) -> None:
    logger = DiagnosticLogger(logs_dir=tmp_path)
    p1 = logger.log_infer(
        scenario="uaf", uma_id=100601, turn=10,
        meta={"trigger": "f6_scan"}, scan_diag={}, engine_request=None, engine_response=None,
    )
    # Advancing turn stays in same file.
    p1b = logger.log_infer(
        scenario="uaf", uma_id=100601, turn=11,
        meta={"trigger": "f6_scan"}, scan_diag={}, engine_request=None, engine_response=None,
    )
    assert p1 == p1b

    # Turn decreased -> new file.
    p2 = logger.log_infer(
        scenario="uaf", uma_id=100601, turn=2,
        meta={"trigger": "f6_scan"}, scan_diag={}, engine_request=None, engine_response=None,
    )
    assert p2 != p1

    # Scenario change -> new file.
    p3 = logger.log_infer(
        scenario="larc", uma_id=100601, turn=3,
        meta={"trigger": "f6_scan"}, scan_diag={}, engine_request=None, engine_response=None,
    )
    assert p3 not in (p1, p2)

    # Uma change -> new file.
    p4 = logger.log_infer(
        scenario="larc", uma_id=105201, turn=4,
        meta={"trigger": "f6_scan"}, scan_diag={}, engine_request=None, engine_response=None,
    )
    assert p4 not in (p1, p2, p3)

    # Explicit reset -> new file.
    logger.reset()
    p5 = logger.log_infer(
        scenario="larc", uma_id=105201, turn=4,
        meta={"trigger": "f6_scan"}, scan_diag={}, engine_request=None, engine_response=None,
    )
    assert len({p1, p2, p3, p4, p5}) == 5


def test_retention_limits_and_size_cap(tmp_path: Path) -> None:
    logger = DiagnosticLogger(logs_dir=tmp_path, max_run_logs=20, max_diag_zips=10, max_total_bytes=50 * 1024 * 1024)
    for i in range(25):
        p = tmp_path / f"run_20261201_{i:06d}_uaf_100601.jsonl"
        p.write_text('{"x":1}\n', encoding="utf-8")
        os.utime(p, (1000 + i, 1000 + i))
    for i in range(13):
        z = tmp_path / f"diag_20261201_{i:06d}_uaf_T10.zip"
        z.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        os.utime(z, (2000 + i, 2000 + i))

    logger.log_infer(
        scenario="uaf", uma_id=100601, turn=1,
        meta={"trigger": "f6_scan"}, scan_diag={}, engine_request=None, engine_response=None,
    )
    cfg = SessionConfig(scenario="uaf", uma_id=100601)
    logger.export_diagnostic_bundle(cfg)

    assert len(list(tmp_path.glob("run_*.jsonl"))) <= 20
    assert len(list(tmp_path.glob("diag_*.zip"))) <= 10
    assert logger.active_log_path is not None and logger.active_log_path.is_file()

    # Enforce tight total size cap (never deleting active log).
    logger_cap = DiagnosticLogger(logs_dir=tmp_path, max_run_logs=20, max_diag_zips=10, max_total_bytes=1200)
    big_old = tmp_path / "run_20260101_000000_uaf_100601.jsonl"
    big_old.write_bytes(b"a" * 5000)
    os.utime(big_old, (10, 10))
    logger_cap.log_infer(
        scenario="uaf", uma_id=100601, turn=1,
        meta={"trigger": "f6_scan"}, scan_diag={}, engine_request=None, engine_response=None,
    )
    assert not big_old.exists()
    assert logger_cap.active_log_path is not None and logger_cap.active_log_path.is_file()


def test_diagnostic_bundle_contents_and_path_sanitization(tmp_path: Path) -> None:
    logger = DiagnosticLogger(logs_dir=tmp_path)
    logger.store_training_frames(
        {"speed": _make_dummy_image(64, 64, (50, 100, 220)), "stamina": _make_dummy_image(64, 64, (220, 80, 60))},
        replace=True,
    )
    logger.store_formation_frame(_make_dummy_image(64, 64, (80, 200, 80)))
    logger.log_infer(
        scenario="uaf",
        uma_id=100601,
        turn=23,
        meta={"trigger": "f6_scan", "capture_backend": "ldopengl", "scan_mode": "auto_5tab", "use_core_vision": True, "mode": "turn"},
        scan_diag={"scanned_tabs": ["speed", "stamina"], "sweep_abort": None, "scan_status": "ok", "taps_performed": 1, "last_timeout_diag": "", "sync_status": "partial", "turn_vision_summary": {"tabs": {}, "uaf_summary": None}},
        engine_request=_sample_engine_request(),
        engine_response=_sample_engine_response(),
    )

    cfg = SessionConfig(
        scenario="uaf",
        uma_id=100601,
        engine_executable=r"C:\Users\secret_user\Desktop\uma\uma_engine.exe",
        model_high=r"\\fileserver\secret_share\uaf_standard_fp16.onnx",
        model_balanced="/home/secret_user/models/uaf_standard_int8.onnx",
        deck=[DeckSlotPreset(30161, 4)],
    )
    snap = SimpleNamespace(scenario="uaf", uma_id=100601, uma_name="小栗帽", turn=23)
    zip_path = logger.export_diagnostic_bundle(cfg, state_snapshot=snap)
    assert zip_path.is_file() and zip_path.name.startswith("diag_") and zip_path.suffix == ".zip"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert logger.active_log_path is not None and logger.active_log_path.name in names
        assert "session_snapshot.json" in names
        assert "README.txt" in names
        assert "frames/train_speed.jpg" in names
        assert "frames/train_stamina.jpg" in names
        assert "frames/formation.jpg" in names

        assert zf.read("frames/train_speed.jpg")[:2] == b"\xff\xd8"
        assert zf.read("frames/formation.jpg")[:2] == b"\xff\xd8"

        snap_txt = zf.read("session_snapshot.json").decode("utf-8")
        assert "secret_user" not in snap_txt
        assert "secret_share" not in snap_txt
        snap_j = json.loads(snap_txt)
        assert snap_j["engine_executable"] == "uma_engine.exe"
        assert snap_j["model_high"] == "uaf_standard_fp16.onnx"
        assert snap_j["model_balanced"] == "uaf_standard_int8.onnx"

        readme_txt = zf.read("README.txt").decode("utf-8")
        assert "小栗帽" in readme_txt
        assert "frame_count: 3" in readme_txt
        assert "log_lines: 1" in readme_txt


def test_fail_silent_on_unwritable_dir(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    logger = DiagnosticLogger(logs_dir=blocker)

    assert logger.log_infer(
        scenario="uaf", uma_id=100601, turn=1,
        meta={}, scan_diag={}, engine_request=None, engine_response=None,
    ) is None
    assert logger.log_formation_scan(
        scenario="uaf",
        result=FormationParseResult(is_formation_page=False, message="err"),
    ) is None
    assert logger.log_deck_apply(
        scenario="uaf", uma_id=100601, uma_stars=3, goal_key="rating", course="test",
        active_preset_name="", old_card_ids=[], new_cards=[],
    ) is None
    assert logger.log_manual_override(
        scenario="uaf", source="manual_apply", overrides={"fans": 12000}, uma_id=100601, turn=12,
    ) is None
    logger.store_training_frames({"speed": object()}, replace=True)
    logger.store_formation_frame(object())


def test_formation_deck_override_and_reinfer_worker_logging(tmp_path: Path) -> None:
    logger = DiagnosticLogger(logs_dir=tmp_path)
    tracker = StateTracker(scenario="uaf", uma_id=100601, uma_stars=3)
    lock = threading.RLock()

    # Worker reinfer_task with engine offline logs request=None & error text.
    outcome = reinfer_task(
        tracker=tracker,
        tracker_lock=lock,
        goal={"mode": "rating"},
        search_config={"max_simulations": 64},
        engine_url=None,
        diag_logger=logger,
        trigger="manual_reinfer",
        capture_backend="ldopengl",
        scan_mode="auto_5tab",
        use_core_vision=True,
    )
    assert outcome.mode == "turn" and outcome.engine_error

    # Formation scan event.
    fmt = FormationParseResult(
        is_formation_page=True,
        uma_name_raw="小栗帽",
        uma_id=100601,
        uma_cn_name="小栗帽",
        uma_stars=3,
        cards=[
            FormationCardSlot(
                slot_index=i,
                card_type_key="speed",
                card_type_id=0,
                lb=4,
                lb_diamonds=4,
                level=50,
                is_friend_borrow=(i == 5),
                matched_card_id=(30161 if i < 5 else None),
                matched_card_name=("测试卡" if i < 5 else ""),
                match_score=(0.98 if i < 5 else 0.0),
                match_source=("thumb_cache" if i < 5 else "unmatched"),
            )
            for i in range(6)
        ],
    )
    logger.log_formation_scan(scenario="uaf", result=fmt, applied_to_config=False)
    logger.log_deck_apply(
        scenario="uaf", uma_id=100601, uma_stars=3, goal_key="rating", course="东京 草 2400m",
        active_preset_name="默认", old_card_ids=[30161], new_cards=[{"card_id": 30188, "lb": 4}], turn=12,
    )
    logger.log_manual_override(
        scenario="uaf", source="manual_apply", overrides={"fans": 15000}, uma_id=100601, turn=12,
    )

    assert logger.active_log_path is not None
    recs = [json.loads(ln) for ln in logger.active_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    events = [r["event"] for r in recs]
    assert events == ["infer", "formation_scan", "deck_apply", "manual_override"]
    assert recs[0]["error"]
    assert recs[1]["matched_card_count"] == 5
    assert recs[1]["applied_to_config"] is False
    assert recs[1]["slots"][5]["is_borrowed"] is True
    assert any("unmatched_slots:[5]" in w for w in recs[1]["warnings"])
    assert recs[2]["new_cards"] == [{"card_id": 30188, "lb": 4}]
    assert recs[3]["overrides"] == {"fans": 15000}


def test_main_window_export_diag_button_and_wiring(tmp_path: Path, monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from client.ui.main_window import UmaOverlayWindow

    app = QApplication.instance() or QApplication([])
    store = PresetStore(
        presets_path=tmp_path / "presets.json",
        session_path=tmp_path / "session_config.json",
    )
    logger = DiagnosticLogger(logs_dir=tmp_path / "logs")
    win = UmaOverlayWindow(
        config_store=store,
        external_engine_url=None,
        auto_start_engine=False,
        auto_discover_devices=False,
        diag_logger=logger,
    )
    try:
        win.show()
        app.processEvents()
        assert hasattr(win, "export_diag_btn")
        assert win.export_diag_btn.text() == "导出诊断包"
        assert win.minimumWidth() >= 428
        # Export buttons live side by side without overlapping.
        assert not win.export_btn.geometry().intersects(win.export_diag_btn.geometry())

        # Avoid launching background worker threads during unit check.
        monkeypatch.setattr(win, "trigger_reinfer", lambda **kwargs: None)
        win._on_manual_apply({"fans": 20000})
        win._on_friend_state_changed(2, 1)
        win._on_deck_apply(
            {
                "goal_key": "rating",
                "custom_goal": None,
                "course": "东京 草 2400m",
                "uma_id": 100601,
                "uma_stars": 3,
                "cards": [{"card_id": 30161, "lb": 4}],
                "deck_slots": [DeckSlotPreset(30161, 4)],
            }
        )
        zip_path = win.export_diagnostic_bundle(open_folder=False)
        assert zip_path is not None and zip_path.is_file()
        assert logger.active_log_path is not None
        recs = [json.loads(ln) for ln in logger.active_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert [r["event"] for r in recs] == ["manual_override", "manual_override", "deck_apply"]
        assert "已导出诊断包" in win.notice_banner.text()
    finally:
        win.close()
        app.processEvents()


def test_main_window_isolates_logs_dir_from_custom_config_store(tmp_path: Path, monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from client.ui.main_window import UmaOverlayWindow

    app = QApplication.instance() or QApplication([])
    store = PresetStore(
        presets_path=tmp_path / "presets.json",
        session_path=tmp_path / "session_config.json",
    )
    win = UmaOverlayWindow(
        config_store=store,
        external_engine_url=None,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    try:
        assert win.diag_logger.logs_dir == tmp_path / "logs"
        monkeypatch.setattr(win, "trigger_reinfer", lambda **kwargs: None)
        win._on_manual_apply({"fans": 12345})
        assert win.diag_logger.active_log_path is not None
        assert win.diag_logger.active_log_path.parent == tmp_path / "logs"
        # Also verify relative out_path resolves cleanly for Explorer /select.
        rel_zip = tmp_path / "rel_diag.zip"
        with patch("client.ui.main_window.subprocess.Popen") as popen_mock:
            out = win.export_diagnostic_bundle(out_path=os.path.relpath(rel_zip), open_folder=True)
        assert out is not None and out.is_file()
        if os.name == "nt":
            popen_mock.assert_called_once()
            arg = popen_mock.call_args.args[0][1]
            assert arg == f"/select,{out.resolve()}"
    finally:
        win.close()
        app.processEvents()


def test_v020_compact_portraits_reads_actual_portrait_slot_fields() -> None:
    from client.core.diagnostic_logger import _compact_portraits

    raw = [
        {
            "slot_index": 0,
            "occupied": True,
            "is_npc": True,
            "npc_role": "director",
            "card_type": None,
            "has_rainbow": False,
            "has_hint": False,
            "bond_bars": 4,
            "bond_color": "orange",
            "bond_est": 85,
            "portrait_id": None,
            "match_score": 0.98765,
            "raw_bond_bars": 5,
            "raw_bond_est": 100,
            "adopted_bond_bars": 4,
            "adopted_bond_est": 85,
            "max_guard_checked": True,
            "max_guard_is_pill": False,
            "max_guard_downgraded": True,
            "max_guard_fill_frac": 0.56123,
            "max_guard_tail_frac": 0.12345,
            "occupied_conf": 0.99991,
            "entity_conf": 0.98765,
            "bond_conf": 0.61234,
        },
        {
            "slot_index": 1,
            "occupied": True,
            "is_npc": True,
            "npc_role": "reporter",
            "bond_bars": 5,
            "bond_color": "max",
            "bond_est": 100,
            "match_score": 0.95,
        },
    ]
    out = _compact_portraits(raw)
    assert len(out) == 2

    d = out[0]
    assert d["npc_role"] == "director"
    assert d["is_npc"] is True
    assert d["bond_bars"] == 4
    assert d["bond_color"] == "orange"
    assert d["bond_est"] == 85
    assert d["is_max_bond"] is False
    assert d["raw_bond_bars"] == 5 and d["raw_bond_est"] == 100
    assert d["adopted_bond_bars"] == 4 and d["adopted_bond_est"] == 85
    assert d["max_guard_checked"] is True and d["max_guard_downgraded"] is True
    assert d["max_guard_is_pill"] is False
    assert d["max_guard_fill_frac"] == 0.5612
    assert d["max_guard_tail_frac"] == 0.1235
    assert d["entity_conf"] == 0.9877 and d["bond_conf"] == 0.6123

    r = out[1]
    assert r["npc_role"] == "reporter"
    assert r["bond_bars"] == 5 and r["bond_color"] == "max" and r["bond_est"] == 100
    assert r["is_max_bond"] is True
    assert r["raw_bond_bars"] == 5 and r["adopted_bond_bars"] == 5
    assert r["max_guard_checked"] is False
