"""Step 4C tests: PySide6 side overlay UI, drawers, lifecycle, entry point, and visual renders."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from client.core.engine_client import EngineProcessManager
from client.core.presets import PresetStore
from client.core.state_tracker import RunState, StateTracker
from client.device.emulators import EmulatorDevice
from client.main import build_arg_parser, create_overlay_window
from client.ui.main_window import UmaOverlayWindow, build_search_config, format_action_cn
from client.ui.workers import (
    DeviceRefreshResult,
    EngineStatusResult,
    FunctionWorker,
    InferOutcome,
    reinfer_task,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLES_DIR = REPO_ROOT / ".gemini" / "calibration_samples" / "cn_ura_ui"
DEBUG_OUT_DIR = SAMPLES_DIR / "debug_out"


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["pytest", "-platform", "offscreen"])
    return app


def _make_store(tmp_path: Path) -> PresetStore:
    return PresetStore(
        presets_path=tmp_path / "presets.json",
        session_path=tmp_path / "session_config.json",
    )


def _sample_devices() -> list[EmulatorDevice]:
    return [
        EmulatorDevice(
            device_id="mumu:0",
            kind="mumu",
            title="MuMu桌面",
            index=0,
            adb_serial="127.0.0.1:16384",
            android_id="aa11",
            size="720x1280",
            foreground_pkg="com.android.launcher3",
            foreground_app="桌面",
            is_uma=False,
            state="device",
            recommended_backend="mumu_ipc",
        ),
        EmulatorDevice(
            device_id="ldplayer:0",
            kind="ldplayer",
            title="雷电模拟器-国服",
            index=0,
            adb_serial="emulator-5554",
            android_id="bb22",
            size="720x1280",
            foreground_pkg="com.bilibili.umamusu",
            foreground_app="闪耀！优俊少女",
            is_uma=True,
            state="device",
            top_hwnd=111,
            render_hwnd=222,
            recommended_backend="ldplayer",
        ),
    ]


def test_overlay_window_creation_and_device_auto_selection(qt_app: QApplication, tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    win = UmaOverlayWindow(
        config_store=store,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    try:
        win.show()
        qt_app.processEvents()

        # Device auto-selects ★ Uma emulator
        win.apply_device_list(_sample_devices())
        sel = win.selected_device()
        assert sel is not None
        assert sel.device_id == "ldplayer:0"
        assert "★" in win.device_combo.currentText()
        assert "快捕" in win.device_combo.currentText()

        # Engine status badges & warning banners
        win.apply_engine_status(
            EngineStatusResult(
                status="ok",
                base_url="http://127.0.0.1:18765",
                health={
                    "active_profile": "high",
                    "protocol_version": "2.1",
                    "onnx_backend": "onnxruntime (DirectML) [batched]",
                    "worker_threads": 14,
                    "hardware_threads": 16,
                    "hardware": {"gpu_name": "RTX 5080", "dedicated_vram_mb": 15977},
                    "models": {"high_ready": True, "balanced_ready": True},
                },
            )
        )
        assert win.engine_badge.text() == "High DirectML"
        assert win.notice_banner.isVisible() is False

        win.apply_engine_status(EngineStatusResult(status="missing_exe", error="not found"))
        assert win.engine_badge.text() == "未配置引擎"
        assert win.notice_banner.isVisible() is True

        win.apply_engine_status(EngineStatusResult(status="offline", error="connection refused"))
        assert win.engine_badge.text() == "引擎离线"
        assert win.notice_banner.isVisible() is True
    finally:
        win.close()
        qt_app.processEvents()


def test_turn_and_event_rendering_and_visual_screenshots(qt_app: QApplication, tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    win = UmaOverlayWindow(
        config_store=store,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    try:
        win.apply_device_list(_sample_devices())
        win.apply_engine_status(
            EngineStatusResult(
                status="ok",
                base_url="http://127.0.0.1:18765",
                health={
                    "active_profile": "high",
                    "protocol_version": "2.1",
                    "onnx_backend": "onnxruntime (DirectML) [batched]",
                    "worker_threads": 14,
                    "hardware_threads": 16,
                    "hardware": {"gpu_name": "NVIDIA GeForce RTX 5080", "dedicated_vram_mb": 15977},
                    "models": {"high_ready": True, "balanced_ready": True},
                },
            )
        )
        win.show()
        qt_app.processEvents()

        # 1) Turn mode rendering
        turn_state = RunState(
            scenario="uaf",
            uma_id=100601,
            uma_name="[星光跃动] 小栗帽",
            turn=12,
            date_text="初级 7月上半月",
            stats=[238, 176, 305, 192, 163],
            skill_pt=284,
            energy=72,
            max_energy=100,
            mood=5,
            sync_status="synced",
            last_page="training",
            scanned_tabs=["speed", "stamina", "power", "guts", "wit"],
        )
        turn_resp = {
            "scenario": "uaf",
            "active_profile": "high",
            "best_action": "uaf_consult_red_to_blue_train_speed",
            "latency_ms": 142,
            "simulations_run": 1024,
            "candidates": [
                {
                    "action": "uaf_consult_red_to_blue_train_speed",
                    "visit_ratio": 0.68,
                    "score_mean": 34210.5,
                    "score_std": 780.2,
                    "risk_adjusted_score": 34210.5,
                    "expected_final_stats": [1680, 1140, 1260, 1120, 1215],
                    "expected_final_pt": 3740,
                },
                {
                    "action": "train_power",
                    "visit_ratio": 0.21,
                    "score_mean": 33995.0,
                    "score_std": 910.0,
                    "risk_adjusted_score": 33995.0,
                    "expected_final_stats": [1620, 1110, 1300, 1100, 1180],
                    "expected_final_pt": 3620,
                },
                {
                    "action": "rest",
                    "visit_ratio": 0.08,
                    "score_mean": 33540.0,
                    "score_std": 620.0,
                    "risk_adjusted_score": 33540.0,
                    "expected_final_stats": [1610, 1090, 1220, 1080, 1170],
                    "expected_final_pt": 3510,
                },
            ],
        }
        win.apply_infer_outcome(InferOutcome(mode="turn", state_snapshot=turn_state, infer_response=turn_resp))
        qt_app.processEvents()

        assert format_action_cn("uaf_consult_red_to_blue_train_speed") == "红→蓝 相谈 · 速度训练"
        assert win.mode_stack.currentWidget() is win.turn_page
        assert "红→蓝 相谈 · 速度训练" in win.top1_action_lbl.text()
        assert "1680" in win.top1_final_lbl.text() and "3740" in win.top1_final_lbl.text()
        assert win.sync_label.text() == "已同步"
        assert win.alt_cards[0][0].isVisible() and "力量训练" in win.alt_cards[0][1].text()
        assert "Δ -215.5" in win.alt_cards[0][2].text()
        assert win.alt_cards[1][0].isVisible() and "休息" in win.alt_cards[1][1].text()

        DEBUG_OUT_DIR.mkdir(parents=True, exist_ok=True)
        turn_png = DEBUG_OUT_DIR / "ui_turn_view.png"
        assert win.grab().save(str(turn_png))
        assert turn_png.is_file() and turn_png.stat().st_size > 1024

        # 2) Event mode rendering
        event_state = RunState(
            scenario="uaf",
            turn=3,
            date_text="初级 出道前",
            stats=[163, 78, 194, 119, 105],
            skill_pt=120,
            energy=67,
            mood=5,
            sync_status="partial",
            last_page="event",
            last_event={
                "event_category": "协助卡事件",
                "event_title": "有时也要忘记工作",
                "options": [
                    "我也觉得身体状态确实很重要！",
                    "既然要吃，就得好好补充一下营养",
                    "我现在还是想以工作为先……",
                ],
                "matched_event": {
                    "event_id": "evt_809043004",
                    "options": [
                        {"index": 0, "outcomes": [{"stats": [0, 0, 0, 0, 0], "energy": 10, "mood": 1, "bond": 5}]},
                        {"index": 1, "outcomes": [{"stats": [15, 0, 10, 0, 0], "energy": 15, "skill_pt": 20, "bond": 5}]},
                        {"index": 2, "outcomes": [{"stats": [0, 0, 0, 0, 15], "energy": -10, "skill_hints": [{"name": "弯道灵巧", "level": 1}]}]},
                    ],
                },
            },
        )
        event_resp = {
            "scenario": "uaf",
            "best_option_index": 1,
            "latency_ms": 2,
            "options": [
                {"index": 0, "label": "我也觉得身体状态确实很重要！", "score_mean": 34050.0, "score_std": 520.0, "risk_adjusted_score": 34050.0, "skill_bonus": 0.0},
                {"index": 1, "label": "既然要吃，就得好好补充一下营养", "score_mean": 34320.0, "score_std": 510.0, "risk_adjusted_score": 34320.0, "skill_bonus": 0.0},
                {"index": 2, "label": "我现在还是想以工作为先……", "score_mean": 34110.0, "score_std": 580.0, "risk_adjusted_score": 34110.0, "skill_bonus": 35.0},
            ],
        }
        win.apply_infer_outcome(InferOutcome(mode="event", state_snapshot=event_state, infer_response=event_resp))
        qt_app.processEvents()

        assert win.mode_stack.currentWidget() is win.event_page
        assert "有时也要忘记工作" in win.event_title_lbl.text()
        assert win.event_option_widgets[1][0].objectName() == "eventBestCard"
        assert "★ 推荐" in win.event_option_widgets[1][2].text()
        assert "速+15" in win.event_option_widgets[1][3].text()
        assert win.event_option_widgets[3][0].isVisible() is False

        event_png = DEBUG_OUT_DIR / "ui_event_view.png"
        assert win.grab().save(str(event_png))
        assert event_png.is_file() and event_png.stat().st_size > 1024

        # 3) Drawer expanded views (Turn mode + Drawer tabs)
        win.apply_infer_outcome(InferOutcome(mode="turn", state_snapshot=turn_state, infer_response=turn_resp))
        win.drawer_toggle_btn.setChecked(True)
        win.drawer.setCurrentIndex(0)
        qt_app.processEvents()
        drawer_manual_png = DEBUG_OUT_DIR / "ui_drawer_manual.png"
        assert win.grab().save(str(drawer_manual_png))

        win.drawer.setCurrentIndex(1)
        qt_app.processEvents()
        drawer_deck_png = DEBUG_OUT_DIR / "ui_drawer_deck.png"
        assert win.grab().save(str(drawer_deck_png))

        win.drawer.setCurrentIndex(2)
        qt_app.processEvents()
        drawer_settings_png = DEBUG_OUT_DIR / "ui_drawer_settings.png"
        assert win.grab().save(str(drawer_settings_png))
    finally:
        win.close()
        qt_app.processEvents()


def test_controls_manual_override_presets_and_skill_export(qt_app: QApplication, tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    win = UmaOverlayWindow(
        config_store=store,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    try:
        win.show()
        qt_app.processEvents()

        # Risk slider & quick controls
        win.risk_slider.setValue(-6)
        assert "-0.6 · 稳健" in win.risk_value_lbl.text()
        win.risk_slider.setValue(7)
        assert "+0.7 · 凹上限" in win.risk_value_lbl.text()

        p_idx = win.profile_combo.findData("balanced")
        win.profile_combo.setCurrentIndex(p_idx)
        win.zero_search_cb.setChecked(True)
        sc_default = build_search_config("high", 0.0, False)
        assert sc_default["time_budget_ms"] == 600
        assert sc_default["max_simulations"] == 3072
        sc_bal = build_search_config("balanced", 0.0, False)
        assert sc_bal["time_budget_ms"] == 600
        assert sc_bal["max_simulations"] == 3072
        sc = build_search_config("balanced", 0.7, True)
        assert sc["max_simulations"] == 0
        assert sc["performance_profile"] == "balanced"
        assert sc["risk_lambda"] == pytest.approx(0.7)

        # Manual override tab applies cleanly via reinfer_task without emulator I/O
        mt = win.drawer.manual_tab
        mt.turn_spin.setValue(24)
        for idx, val in enumerate([610, 420, 550, 380, 460]):
            mt.stat_spins[idx].setValue(val)
        mt.pt_spin.setValue(540)
        mt.energy_spin.setValue(58)
        mt.fans_spin.setValue(32000)
        mt.mood_combo.setCurrentIndex(0)  # 5 极佳
        mt.status_checks["charming"].setChecked(True)
        mt.custom_status_edit.setText("lucky_constitution")
        for idx, lv in enumerate([3, 2, 2, 1, 2]):
            mt.facility_spins[idx].setValue(lv)

        overrides = mt.collect_overrides()
        outcome = reinfer_task(
            win.tracker,
            threading.RLock(),
            win.drawer.deck_tab.collect_goal_config(),
            sc,
            engine_url=None,
            prefer_event=False,
            state_overrides=overrides,
        )
        assert outcome.state_snapshot.turn == 24
        assert outcome.state_snapshot.stats == [610, 420, 550, 380, 460]
        assert outcome.state_snapshot.skill_pt == 540
        assert outcome.state_snapshot.mood == 5
        assert outcome.state_snapshot.facility_levels == [3, 2, 2, 1, 2]
        assert set(outcome.state_snapshot.statuses) == {"charming", "lucky_constitution"}

        # Deck & goal presets save/load/delete (including non-default course preservation)
        dt = win.drawer.deck_tab
        long_idx = dt.goal_combo.findData("cm_long")
        dt.goal_combo.setCurrentIndex(long_idx)
        assert dt.target_spins[1].value() == 1400  # cm_long stamina target
        kyoto_idx = dt.course_combo.findText("京都 草 3200m")
        assert kyoto_idx >= 0
        dt.course_combo.setCurrentIndex(kyoto_idx)
        saved = dt.save_named_preset("测试长距离", scenario="uaf")
        assert saved.name == "测试长距离"
        assert saved.course == "京都 草 3200m"
        assert "测试长距离" in store.load_presets()
        # Switch away and verify load_named_preset restores non-default course!
        dt.goal_combo.setCurrentIndex(dt.goal_combo.findData("cm_short"))
        assert dt.course_combo.currentText() == "阪神 草 1200m"
        loaded_preset = dt.load_named_preset("测试长距离")
        assert loaded_preset is not None
        assert dt.course_combo.currentText() == "京都 草 3200m"
        assert dt.target_spins[1].value() == 1400
        assert dt.delete_named_preset("测试长距离") is True

        # Skill optimizer JSON export (file + clipboard)
        win.tracker.state.expected_final_stats = [1650, 1380, 1210, 1140, 1190]
        win.tracker.state.expected_final_pt = 3250
        out_json = tmp_path / "exported_skills.json"
        written = win.export_skill_json(out_path=out_json, show_dialog=False)
        assert written == out_json and out_json.is_file()
        exported = json.loads(out_json.read_text(encoding="utf-8"))
        assert exported["budget"] == 3250
        assert exported["runner"]["stats"]["speed"] == 1650
        assert exported["runner"]["motivation"] == "best"
        cb_text = QApplication.clipboard().text()
        assert json.loads(cb_text) == exported
    finally:
        win.close()
        qt_app.processEvents()


def test_entry_point_missing_engine_and_clean_close_lifecycle(qt_app: QApplication, tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    parser = build_arg_parser()

    # 1) Missing uma_engine.exe starts gracefully without crashing
    args_missing = parser.parse_args(["--engine", str(tmp_path / "missing_engine.exe"), "--no-device-scan"])
    win_missing = create_overlay_window(args_missing, config_store=store)
    try:
        win_missing.show()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            qt_app.processEvents()
            if win_missing.engine_badge.text() == "未配置引擎":
                break
            time.sleep(0.02)
        assert win_missing.engine_badge.text() == "未配置引擎"
        assert win_missing.notice_banner.isVisible() is True
    finally:
        win_missing.close()
        qt_app.processEvents()

    # 2) closeEvent stops EngineProcessManager and persists SessionConfig
    class _SpyManager(EngineProcessManager):
        def __init__(self) -> None:
            super().__init__(executable=tmp_path / "dummy.exe", port=0)
            self.stop_calls = 0

        def stop(self, timeout_s: float = 3.0) -> None:
            self.stop_calls += 1

    spy_mgr = _SpyManager()
    win_close = UmaOverlayWindow(
        config_store=store,
        engine_manager=spy_mgr,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    win_close.show()
    win_close.risk_slider.setValue(-4)
    win_close.zero_search_cb.setChecked(True)
    win_close.close()
    qt_app.processEvents()

    assert spy_mgr.stop_calls >= 1
    persisted = store.load_session_config()
    assert persisted.risk_lambda == pytest.approx(-0.4)
    assert persisted.zero_search is True


def test_per_lane_generation_guard_and_async_restart(qt_app: QApplication, tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    gui_tid = threading.get_ident()
    stop_thread_ids: list[int] = []

    class _TrackedManager(EngineProcessManager):
        def __init__(self, exe: Path) -> None:
            super().__init__(executable=exe, port=0)

        def stop(self, timeout_s: float = 3.0) -> None:
            stop_thread_ids.append(threading.get_ident())
            super().stop(timeout_s=timeout_s)

    old_mgr = _TrackedManager(tmp_path / "missing_old.exe")
    win = UmaOverlayWindow(
        config_store=store,
        engine_manager=old_mgr,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    try:
        win.show()
        qt_app.processEvents()

        # 1) Per-lane generation guard drops stale callbacks on infer/engine/devices
        fresh_state = RunState(turn=20, stats=[500, 400, 450, 300, 350], sync_status="synced")
        stale_state = RunState(turn=1, stats=[100, 100, 100, 100, 100], sync_status="stale")

        def _slow_noop() -> str:
            time.sleep(0.02)
            return "ok"

        gid_old_infer = win._submit_worker(_slow_noop, lane="infer")
        gid_new_infer = win._submit_worker(_slow_noop, lane="infer")
        assert gid_new_infer > gid_old_infer

        win._on_reinfer_finished(gid_new_infer, InferOutcome(mode="turn", state_snapshot=fresh_state))
        assert "回合 T20" in win.state_line1_lbl.text()

        # Stale callback with older gid must be completely ignored
        win._on_reinfer_finished(gid_old_infer, InferOutcome(mode="turn", state_snapshot=stale_state))
        assert "回合 T20" in win.state_line1_lbl.text()

        # Same check on engine & devices lanes
        gid_old_eng = win._submit_worker(_slow_noop, lane="engine")
        gid_new_eng = win._submit_worker(_slow_noop, lane="engine")
        win._on_engine_status(gid_new_eng, EngineStatusResult(status="offline", error="fresh"))
        assert win.engine_badge.text() == "引擎离线"
        win._on_engine_status(gid_old_eng, EngineStatusResult(status="missing_exe", error="stale"))
        assert win.engine_badge.text() == "引擎离线"

        # 2) _on_restart_engine_requested must offload old_mgr.stop() off the Qt main thread
        stop_thread_ids.clear()
        win._on_restart_engine_requested(
            {
                "capture_backend": "auto",
                "scan_mode": "auto_5tab",
                "engine_executable": str(tmp_path / "missing_new.exe"),
                "model_high": "",
                "model_balanced": "",
            }
        )
        # Immediately after returning on main thread, stop() has NOT blocked the GUI thread
        assert gui_tid not in stop_thread_ids

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not stop_thread_ids:
            qt_app.processEvents()
            time.sleep(0.02)
        qt_app.processEvents()
        assert len(stop_thread_ids) == 1
        assert stop_thread_ids[0] != gui_tid
    finally:
        win.close()
        qt_app.processEvents()


def test_worker_submission_entry_points_and_cancel_forwarding(
    qt_app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(tmp_path)
    win = UmaOverlayWindow(
        config_store=store,
        auto_start_engine=False,
        auto_discover_devices=False,
        ocr_engine=object(),  # avoid loading RapidOCR weights in this concurrency test
    )
    try:
        win.show()
        win.apply_device_list(_sample_devices())
        qt_app.processEvents()

        def _pump_until(pred: Any, timeout_s: float = 3.0) -> None:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                qt_app.processEvents()
                if pred():
                    return
                time.sleep(0.01)
            assert pred()

        # 1) Direct FunctionWorker & _submit_worker(..., cancel_event=None) must never raise TypeError
        ev = threading.Event()
        seen_direct: dict[str, Any] = {}

        def _direct_task(cancel_event: threading.Event | None = None) -> str:
            seen_direct["ev"] = cancel_event
            return "done"

        fw = FunctionWorker(1, _direct_task, cancel_event=ev, forward_cancel_event=True)
        fw.run()
        assert seen_direct["ev"] is ev

        legacy_done = {"ok": False}
        win._submit_worker(
            _direct_task,
            cancel_event=None,
            lane="test_legacy",
            on_success=lambda _g, _r: legacy_done.__setitem__("ok", True),
        )
        _pump_until(lambda: legacy_done["ok"] is True)
        assert isinstance(seen_direct["ev"], threading.Event)

        # 2) win.trigger_scan_and_infer() -> real _submit_worker + cancel_event propagation
        scan_captured: dict[str, Any] = {}

        def _fake_scan_task(**kwargs: Any) -> InferOutcome:
            scan_captured.update(kwargs)
            return InferOutcome(
                mode="turn",
                state_snapshot=RunState(
                    turn=15,
                    date_text="初级 9月上半月",
                    stats=[310, 210, 350, 220, 190],
                    skill_pt=340,
                    energy=85,
                    mood=5,
                    sync_status="synced",
                    scanned_tabs=["speed", "stamina", "power", "guts", "wit"],
                ),
                infer_response={
                    "scenario": "uaf",
                    "active_profile": "high",
                    "best_action": "train_speed",
                    "latency_ms": 50,
                    "simulations_run": 128,
                    "candidates": [
                        {
                            "action": "train_speed",
                            "visit_ratio": 0.75,
                            "score_mean": 34500.0,
                            "score_std": 500.0,
                            "risk_adjusted_score": 34500.0,
                            "expected_final_stats": [1680, 1120, 1250, 1110, 1200],
                            "expected_final_pt": 3700,
                        }
                    ],
                },
            )

        monkeypatch.setattr("client.ui.main_window.scan_and_infer_task", _fake_scan_task)
        win.trigger_scan_and_infer()
        _pump_until(lambda: win.scan_btn.isEnabled() and "回合 T15" in win.state_line1_lbl.text())
        assert isinstance(scan_captured.get("cancel_event"), threading.Event)
        assert "速度训练" in win.top1_action_lbl.text()

        # 3) win.trigger_reinfer()
        def _fake_reinfer_task(*_args: Any, **_kwargs: Any) -> InferOutcome:
            return InferOutcome(
                mode="turn",
                state_snapshot=RunState(turn=16, date_text="初级 9月下半月", sync_status="synced"),
                infer_response={
                    "scenario": "uaf",
                    "active_profile": "high",
                    "best_action": "rest",
                    "latency_ms": 20,
                    "simulations_run": 64,
                    "candidates": [
                        {
                            "action": "rest",
                            "visit_ratio": 0.80,
                            "score_mean": 34100.0,
                            "score_std": 400.0,
                            "risk_adjusted_score": 34100.0,
                            "expected_final_stats": [1600, 1100, 1200, 1080, 1150],
                            "expected_final_pt": 3500,
                        }
                    ],
                },
            )

        monkeypatch.setattr("client.ui.main_window.reinfer_task", _fake_reinfer_task)
        win.trigger_reinfer()
        _pump_until(lambda: win.reinfer_btn.isEnabled() and "回合 T16" in win.state_line1_lbl.text())
        assert "休息" in win.top1_action_lbl.text()

        # 4) win.refresh_devices()
        monkeypatch.setattr(
            "client.ui.main_window.discover_devices_task",
            lambda connect=True, preferred_device_id=None: DeviceRefreshResult(
                devices=_sample_devices(),
                selected_device_id="mumu:0",
            ),
        )
        win.refresh_devices(connect=False)
        _pump_until(lambda: win.refresh_btn.isEnabled() and (win.selected_device() or _sample_devices()[1]).device_id == "mumu:0")
        assert win.selected_device() is not None and win.selected_device().device_id == "mumu:0"

        # 5) win.start_or_probe_engine() (both managed and external_url lanes)
        monkeypatch.setattr(
            "client.ui.main_window.ensure_engine_health_task",
            lambda manager=None, external_url=None, restart=False, previous_manager=None: EngineStatusResult(
                status="ok",
                base_url=external_url or "http://127.0.0.1:18765",
                health={
                    "active_profile": "high",
                    "protocol_version": "2.1",
                    "onnx_backend": "onnxruntime (DirectML) [batched]",
                    "worker_threads": 14,
                    "hardware_threads": 16,
                    "hardware": {"gpu_name": "RTX 5080", "dedicated_vram_mb": 15977},
                    "models": {"high_ready": True, "balanced_ready": True},
                },
            ),
        )
        win.start_or_probe_engine()
        _pump_until(lambda: win.engine_badge.text() == "High DirectML")

        win.external_engine_url = "http://127.0.0.1:18766"
        win.engine_badge.setText("重置中")
        win.start_or_probe_engine()
        _pump_until(lambda: win.engine_badge.text() == "High DirectML")
    finally:
        win.close()
        qt_app.processEvents()


def test_legacy_larc_session_and_presets_migrate_to_uaf(qt_app: QApplication, tmp_path: Path) -> None:
    assert format_action_cn("outing_normal") == "普通外出"

    store = _make_store(tmp_path)
    store.session_path.write_text(
        json.dumps(
            {
                "scenario": "larc",
                "model_high": "models/larc_standard_fp16.onnx",
                "model_balanced": "C:/old/larc_standard_int8.onnx",
                "larc_model_high": "models/larc_standard_fp16.onnx",
                "uma_id": 100601,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store.presets_path.write_text(
        json.dumps(
            {
                "presets": {
                    "旧凯旋门预设": {
                        "name": "旧凯旋门预设",
                        "scenario": "larc",
                        "uma_id": 100601,
                        "uma_stars": 3,
                        "cards": [{"card_id": 30161, "lb": 4}],
                    }
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    presets = store.load_presets()
    assert presets["旧凯旋门预设"].scenario == "uaf"

    win = UmaOverlayWindow(
        config_store=store,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    try:
        assert win.scenario_combo.findData("larc") == -1
        assert win.scenario_combo.findData("uaf") == 0
        assert win.session_cfg.scenario == "uaf"
        assert win.session_cfg.model_high == ""
        assert win.session_cfg.model_balanced == ""
        assert win.tracker.state.scenario == "uaf"
        assert "迁移至 UAF" in win.notice_banner.text()
        assert not hasattr(win.drawer.manual_tab, "larc_section")
        # Persisted config was migrated so a second load emits no duplicate notices
        cfg_reloaded = store.load_session_config()
        assert cfg_reloaded.scenario == "uaf"
        assert store.last_migration_notices == []
    finally:
        win.close()
        qt_app.processEvents()


def test_searchable_uma_and_card_combos_and_light_theme(qt_app: QApplication, tmp_path: Path) -> None:
    from PySide6.QtGui import QPalette

    store = _make_store(tmp_path)
    win = UmaOverlayWindow(
        config_store=store,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    try:
        win.show()
        qt_app.processEvents()

        # 1) Light theme palette & stylesheet verification
        assert win.palette().color(QPalette.ColorRole.Window).name().lower() == "#ffffff"
        assert win.palette().color(QPalette.ColorRole.WindowText).name().lower() == "#0f172a"
        assert "background-color: #FFFFFF" in win.styleSheet()

        dt = win.drawer.deck_tab
        win.drawer_toggle_btn.setChecked(True)
        win.drawer.setCurrentIndex(1)
        qt_app.processEvents()

        # 2) Uma keyword search by Chinese name & ID
        uma_cb = dt.uma_combo
        assert uma_cb.isEditable()
        matches_oguri = uma_cb.set_search_query("小栗帽")
        assert matches_oguri >= 1
        assert all("小栗帽" in label for label, _ in uma_cb.filtered_items())

        matches_id = uma_cb.set_search_query("100601")
        assert matches_id == 1
        assert uma_cb.select_first_match() is True
        assert uma_cb.currentData() == 100601

        # 3) Support card multi-keyword search (type + name, title, ID) & no duplicate type tag
        card_cb = dt.card_combos[0]
        assert card_cb.isEditable()
        assert not card_cb.itemText(0).startswith("[速] [速]")

        n_spd_goldship = card_cb.set_search_query("速 黄金船")
        assert n_spd_goldship >= 1
        for label, _cid in card_cb.filtered_items():
            assert "[速]" in label
            assert "黄金船" in label

        n_id = card_cb.set_search_query("30160")
        assert n_id >= 1
        assert card_cb.select_first_match() is True
        assert card_cb.currentData() == 30160

        # Invalid query preserves previous valid card_id when collecting and restores canonical text
        card_cb.set_search_query("不存在的随机关键字xyz999")
        assert card_cb.filtered_count() == 0
        assert card_cb.select_first_match() is False
        card_cb._restore_text_if_unfocused()
        assert "30160" in card_cb.lineEdit().text()
        collected = dt.collect_deck_and_uma()
        assert collected["uma_id"] == 100601
        assert collected["cards"][0]["card_id"] == 30160

        # Save screenshot of deck tab scrolled to bottom so Uma & 6 cards are clearly visible
        scroll = win.drawer.widget(1)
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        qt_app.processEvents()
        DEBUG_OUT_DIR.mkdir(parents=True, exist_ok=True)
        deck_cards_png = DEBUG_OUT_DIR / "ui_drawer_deck_cards.png"
        assert win.grab().save(str(deck_cards_png))
    finally:
        win.close()
        qt_app.processEvents()


def test_formation_thumb_matcher_hybrid_scan_and_ui_learning(
    qt_app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from PIL import Image

    from client.core.presets import SupportCardCatalog
    from client.vision.formation_parser import (
        CardThumbMatcher,
        FormationCardSlot,
        FormationParseResult,
        match_support_card_from_ocr,
        scan_formation_hybrid,
    )

    # 1) CardThumbMatcher register + match + correction overwrite
    matcher = CardThumbMatcher(cache_dir=tmp_path / "card_thumbs", enabled=True)
    rng = np.random.default_rng(42)
    crops = [rng.integers(20, 240, size=(48, 64, 3), dtype=np.uint8) for _ in range(6)]
    expected_ids = [30172, 30187, 30168, 30186, 30160, 30183]
    expected_types = [4, 3, 0, 0, 5, 3]

    # Cold cache misses
    assert matcher.match(crops[0], expected_card_type_id=4)[0] is None

    # Register and verify exact match even with slight brightness/noise jitter
    for cid, ctype, crop in zip(expected_ids, expected_types, crops):
        assert matcher.register(cid, crop, card_type_id=ctype, cn_name=f"card_{cid}") is not None

    matcher_reloaded = CardThumbMatcher(cache_dir=tmp_path / "card_thumbs", enabled=True)
    for cid, ctype, crop in zip(expected_ids, expected_types, crops):
        noisy = np.clip(crop.astype(np.int16) + 3, 0, 255).astype(np.uint8)
        got_id, score = matcher_reloaded.match(noisy, expected_card_type_id=ctype)
        assert got_id == cid
        assert score >= 0.90

    # User correction overwrites stale card_id cleanly
    matcher_reloaded.register(30188, crops[4], card_type_id=5, cn_name="corrected_friend")
    got_corrected, _ = matcher_reloaded.match(crops[4], expected_card_type_id=5)
    assert got_corrected == 30188

    # 2) match_support_card_from_ocr matches full CN title + character name accurately
    catalog = SupportCardCatalog.load()
    matched_cid, _cname, mscore = match_support_card_from_ocr(
        ["超稀有", "[黎明将至]", "佐岳鸣", "等级50/50"],
        catalog,
        expected_card_type_id=5,
    )
    assert matched_cid == 30160
    assert mscore >= 0.90

    # 3) scan_formation_hybrid taps only unmatched slots, learns them, and hits 0 taps on 2nd scan
    hybrid_matcher = CardThumbMatcher(cache_dir=tmp_path / "hybrid_thumbs", enabled=True)
    dummy_img = Image.new("RGB", (720, 1280), (255, 255, 255))
    state_page = {"current": "formation", "active_slot": None}
    tap_log: list[tuple[int, int]] = []

    def _fake_grab() -> Image.Image:
        return dummy_img

    def _fake_tap(x: int, y: int) -> None:
        tap_log.append((x, y))
        if y >= 1100:
            state_page["current"] = "formation"
            state_page["active_slot"] = None
        else:
            slot_idx = max(0, min(5, (x - 36) // 109))
            state_page["current"] = "card_detail"
            state_page["active_slot"] = slot_idx

    def _fake_parse_formation(frame: Any, **_kw: Any) -> FormationParseResult:
        slots = []
        for idx in range(6):
            cid, sc = hybrid_matcher.match(crops[idx], expected_card_type_id=expected_types[idx])
            slots.append(
                FormationCardSlot(
                    slot_index=idx,
                    card_type_key="speed",
                    card_type_id=expected_types[idx],
                    lb=3 if idx == 0 else 4,
                    lb_diamonds=3 if idx == 0 else 4,
                    level=45 if idx == 0 else 50,
                    is_friend_borrow=(idx == 5),
                    matched_card_id=cid,
                    matched_card_name=f"cached_{cid}" if cid else "",
                    match_score=sc,
                    match_source="thumb_cache" if cid else "unmatched",
                    bbox=(36 + idx * 109, 644, 136 + idx * 109, 780),
                    art_crop=crops[idx],
                )
            )
        return FormationParseResult(
            is_formation_page=True,
            uma_name_raw="[华丽红玉]第一红宝",
            uma_id=108501,
            uma_cn_name="[华丽红玉]第一红宝",
            uma_stars=3,
            cards=slots,
        )

    def _fake_parse_detail(frame: Any, **_kw: Any) -> dict[str, Any] | None:
        if state_page["current"] != "card_detail":
            return None
        sidx = int(state_page["active_slot"])
        return {
            "title": "协助卡详情",
            "ocr_lines": [f"card_{expected_ids[sidx]}"],
            "card_id": expected_ids[sidx],
            "card_name": f"card_{expected_ids[sidx]}",
            "score": 0.99,
            "close_button": (360, 1180),
        }

    monkeypatch.setattr("client.vision.formation_parser.parse_formation_frame", _fake_parse_formation)
    monkeypatch.setattr("client.vision.formation_parser.parse_card_detail_popup", _fake_parse_detail)
    monkeypatch.setattr(
        "client.vision.formation_parser.is_formation_screen",
        lambda *_a, **_k: state_page["current"] == "formation",
    )

    # First run: cold cache -> taps 6 unmatched cards + 6 close buttons, learns all 6
    res1 = scan_formation_hybrid(
        grab_fn=_fake_grab,
        ocr=object(),  # type: ignore[arg-type]
        tap_fn=_fake_tap,
        card_catalog=catalog,
        thumb_matcher=hybrid_matcher,
        sleep_fn=lambda _s: None,
    )
    assert res1.is_formation_page is True
    assert res1.matched_card_count == 6
    assert [c.matched_card_id for c in res1.cards] == expected_ids
    assert [c.match_source for c in res1.cards] == ["detail_ocr"] * 6
    assert res1.detail_taps_performed == 6

    # Second run: warm cache -> 0 clicks!
    tap_log.clear()
    res2 = scan_formation_hybrid(
        grab_fn=_fake_grab,
        ocr=object(),  # type: ignore[arg-type]
        tap_fn=_fake_tap,
        card_catalog=catalog,
        thumb_matcher=hybrid_matcher,
        sleep_fn=lambda _s: None,
    )
    assert res2.matched_card_count == 6
    assert [c.matched_card_id for c in res2.cards] == expected_ids
    assert [c.match_source for c in res2.cards] == ["thumb_cache"] * 6
    assert res2.detail_taps_performed == 0
    assert tap_log == []

    # 4) UI integration: apply_formation_result updates Uma, stars, 6 cards, LBs, highlights unmatched, and learns on apply
    store = _make_store(tmp_path)
    win = UmaOverlayWindow(
        config_store=store,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    try:
        win.show()
        qt_app.processEvents()

        # Simulate 5 matched + 1 unmatched card
        ui_slots = []
        for idx in range(6):
            ui_slots.append(
                FormationCardSlot(
                    slot_index=idx,
                    card_type_key="wit" if idx == 0 else "speed",
                    card_type_id=expected_types[idx],
                    lb=3 if idx == 0 else 4,
                    lb_diamonds=3 if idx == 0 else 4,
                    level=45 if idx == 0 else 50,
                    is_friend_borrow=(idx == 5),
                    matched_card_id=None if idx == 0 else expected_ids[idx],
                    matched_card_name="" if idx == 0 else f"card_{expected_ids[idx]}",
                    match_score=0.0 if idx == 0 else 0.99,
                    match_source="unmatched" if idx == 0 else "thumb_cache",
                    bbox=(36 + idx * 109, 644, 136 + idx * 109, 780),
                    art_crop=crops[idx],
                )
            )
        ui_res = FormationParseResult(
            is_formation_page=True,
            uma_name_raw="[华丽红玉]第一红宝",
            uma_id=108501,
            uma_cn_name="[华丽红玉]第一红宝",
            uma_stars=3,
            cards=ui_slots,
        )
        win.apply_formation_result(ui_res)
        qt_app.processEvents()

        dt = win.drawer.deck_tab
        assert win.drawer.isVisible() is True
        assert win.drawer.currentIndex() == 1
        assert dt.uma_combo.currentData() == 108501
        assert dt.uma_stars_spin.value() == 3
        assert dt.lb_combos[0].currentData() == 3
        assert dt.lb_combos[1].currentData() == 4
        assert dt.card_combos[4].currentData() == 30160
        assert "D97706" in dt.card_combos[0].styleSheet()  # unmatched slot highlighted in amber
        assert dt.formation_status_lbl.isVisible() is True
        assert "第一红宝" in dt.formation_status_lbl.text()

        # Screenshot the deck tab with formation read banner + amber highlight
        scroll = win.drawer.widget(1)
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        qt_app.processEvents()
        DEBUG_OUT_DIR.mkdir(parents=True, exist_ok=True)
        assert win.grab().save(str(DEBUG_OUT_DIR / "ui_drawer_formation_read.png"))

        # User picks the right card for slot 0 and learns into tmp thumb cache
        idx_30172 = dt.card_combos[0].findData(30172)
        assert idx_30172 >= 0
        dt.card_combos[0].setCurrentIndex(idx_30172)
        assert dt.card_combos[0].styleSheet() == ""  # highlight cleared on user selection

        learn_cache = CardThumbMatcher(cache_dir=tmp_path / "ui_learned_thumbs", enabled=True)
        learned_n = dt.learn_pending_formation_thumbs(thumb_matcher=learn_cache)
        assert learned_n == 6
        assert learn_cache.match(crops[0], expected_card_type_id=4)[0] == 30172

        # Optional race preference input & L'Arc tracker career reset / live observation sync
        assert dt.allow_race_chk.isChecked() is True
        assert dt.race_bias_spin.value() == pytest.approx(10.0)
        dt.allow_race_chk.setChecked(False)  # forbid optional race
        g_forbid = dt.collect_goal_config()
        assert g_forbid["allow_optional_race"] is False
        dt.allow_race_chk.setChecked(True)
        dt.race_bias_spin.setValue(-200.0)  # -200 bias
        g_bias = dt.collect_goal_config()
        assert g_bias["allow_optional_race"] is True
        assert g_bias["optional_race_bias"] == pytest.approx(-200.0)

        tracker = StateTracker(scenario="larc")
        tracker.override_turn(30)
        tracker.override_larc_extra({"ss_persons_count": 5, "is_sss": True})
        assert tracker.state.larc_extra["ss_persons_count"] == 5
        # New career jump back to turn 1 must reset stale SS count and larc_extra
        tracker.override_turn(1)
        assert tracker.state.larc_extra["ss_persons_count"] == 0
        assert tracker.state.larc_extra["is_sss"] is False
        req_t1 = tracker.build_turn_request(goal=g_forbid)
        assert req_t1["state"]["scenario_extra"]["ss_persons_count"] == 0
        assert req_t1["goal"]["allow_optional_race"] is False
    finally:
        win.close()
        qt_app.processEvents()


def test_default_models_auto_loaded_on_fresh_launch_and_restart(
    qt_app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh launch and restart must auto-discover default UAF ONNX weights only (never L'Arc)."""
    fake_models = {
        ("uaf", "high"): tmp_path / "uaf_standard_fp16.onnx",
        ("uaf", "balanced"): tmp_path / "uaf_standard_int8.onnx",
    }
    for p in fake_models.values():
        p.write_bytes(b"onnx")

    monkeypatch.setattr(
        "client.core.engine_client.find_default_model",
        lambda scen, tier: fake_models.get((scen, tier)),
    )

    store = _make_store(tmp_path)
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--scenario",
            "uaf",
            "--engine",
            str(tmp_path / "missing_engine.exe"),
            "--no-device-scan",
        ]
    )
    win = create_overlay_window(args, config_store=store)
    try:
        mgr = win.engine_manager
        assert mgr is not None
        assert mgr.scenario == "uaf"
        assert mgr.model_high == fake_models[("uaf", "high")]
        assert mgr.model_balanced == fake_models[("uaf", "balanced")]
        assert not hasattr(mgr, "larc_model_high")
        assert not hasattr(mgr, "larc_model_balanced")

        cmd = mgr.build_command(tmp_path / "uma_engine.exe", 18765)
        assert "--model-high" in cmd and str(fake_models[("uaf", "high")]) in cmd
        assert "--model-balanced" in cmd and str(fake_models[("uaf", "balanced")]) in cmd
        assert "--larc-model-high" not in cmd
        assert "--larc-model-balanced" not in cmd

        # Restart with blank custom model fields in UAF mode must still auto-load UAF models
        idx_uaf = win.scenario_combo.findData("uaf")
        win.scenario_combo.setCurrentIndex(idx_uaf)
        settings = win.drawer.settings_tab.collect_settings()
        settings["model_high"] = ""
        settings["model_balanced"] = ""
        win._on_restart_engine_requested(settings)
        mgr2 = win.engine_manager
        assert mgr2 is not None
        assert mgr2.model_high == fake_models[("uaf", "high")]
        assert mgr2.model_balanced == fake_models[("uaf", "balanced")]
    finally:
        win.close()
        qt_app.processEvents()


def test_v020_blue_factor_ui_clamping_presets_and_persistence(
    qt_app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(tmp_path)
    win = UmaOverlayWindow(
        config_store=store,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    try:
        dt = win.drawer.deck_tab
        assert [s.value() for s in dt.blue_spins] == [0, 0, 18, 0, 0]
        assert "默认假设" in dt.blue_total_lbl.text()
        assert "18/18" in dt.blue_total_lbl.text()

        # Cannot push sum above 18: speed 12 while power is 18 clamps to 0
        dt.blue_spins[0].setValue(12)
        assert [s.value() for s in dt.blue_spins] == [0, 0, 18, 0, 0]

        # Quick presets update spins and total indicator
        dt.blue_preset_btns["9速9力"].click()
        assert [s.value() for s in dt.blue_spins] == [9, 0, 9, 0, 0]
        assert "默认假设" not in dt.blue_total_lbl.text()
        assert "18/18" in dt.blue_total_lbl.text()

        # Live clamping when room exists
        dt.blue_preset_btns["清零"].click()
        assert [s.value() for s in dt.blue_spins] == [0, 0, 0, 0, 0]
        dt.blue_spins[0].setValue(10)
        dt.blue_spins[2].setValue(12)
        assert [s.value() for s in dt.blue_spins] == [10, 0, 8, 0, 0]
        assert sum(s.value() for s in dt.blue_spins) == 18

        dt.blue_preset_btns["9耐9力"].click()
        assert [s.value() for s in dt.blue_spins] == [0, 9, 9, 0, 0]
        saved = dt.save_named_preset("蓝因子测试", scenario="uaf")
        assert saved.inheritance_blue == [0, 9, 9, 0, 0]

        dt.blue_preset_btns["18力"].click()
        assert [s.value() for s in dt.blue_spins] == [0, 0, 18, 0, 0]
        loaded = dt.load_named_preset("蓝因子测试")
        assert loaded is not None
        assert [s.value() for s in dt.blue_spins] == [0, 9, 9, 0, 0]

        # Deck apply updates tracker via deck_config and persists to session_config.json
        captured: dict[str, Any] = {}
        monkeypatch.setattr(win, "trigger_reinfer", lambda **kw: captured.update(kw))
        win._on_deck_apply(dt.collect_deck_and_uma())
        assert win.session_cfg.inheritance_blue == [0, 9, 9, 0, 0]
        assert captured["deck_config"]["inheritance_blue"] == [0, 9, 9, 0, 0]
        assert store.load_session_config().inheritance_blue == [0, 9, 9, 0, 0]

        # Formation scan auto-apply (6/6 matched) also syncs inheritance_blue to session_cfg & tracker
        from client.vision.formation_parser import FormationCardSlot, FormationParseResult

        dt.blue_preset_btns["9速9力"].click()
        fmt_ok = FormationParseResult(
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
                    is_friend_borrow=False,
                    matched_card_id=30161,
                    matched_card_name="测试卡",
                    match_score=0.99,
                    match_source="thumb_cache",
                )
                for i in range(6)
            ],
        )
        win.apply_formation_result(fmt_ok)
        assert win.session_cfg.inheritance_blue == [9, 0, 9, 0, 0]
        assert win.tracker.state.inheritance_blue == [9, 0, 9, 0, 0]
        assert store.load_session_config().inheritance_blue == [9, 0, 9, 0, 0]
    finally:
        win.close()
        qt_app.processEvents()
