"""Regression tests for Audit Angle 1 (#83) runtime/safety/concurrency fixes."""

from __future__ import annotations

import contextlib
import inspect
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from client.core.fast_scanner import FastTurnScanner, FrameStabilityWatcher
from client.core.state_tracker import StateTracker
from client.device.capture import (
    CaptureBackend,
    CaptureError,
    FramePacket,
    MuMuIpcCapture,
    PersistentCaptureSession,
)
from client.device.emulators import EmulatorDevice
from client.device.touch import MaaTouchClient, MuMuIpcTouch, TouchError
from client.ui.drawers import DeviceAndEngineTab
from client.ui.workers import (
    DeviceSessionPool,
    auto_watch_infer_task,
    scan_and_infer_task,
)
from client.vision.common_parser import CommonFrameParse, load_layout_for_scenario
from client.vision.core.anchor_align import ContentRect
from client.vision.uaf_parser import UafTrainingState

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _StubOcr:
    def read_line(self, crop, **kwargs) -> str:
        return ""

    def read(self, crop, **kwargs):
        return []

    def read_text(self, crop, **kwargs) -> str:
        return ""


def _solid_canvas(color: tuple[int, int, int] = (200, 210, 220)) -> Image.Image:
    return Image.new("RGB", (720, 1280), color)


def test_maatouch_down_cmd_error_never_retries_and_sends_release() -> None:
    writes: list[bytes] = []
    closed = {"flag": False}

    class _FailFlushStream:
        def write(self, data: bytes) -> int:
            writes.append(data)
            return len(data)

        def flush(self) -> None:
            if writes and writes[-1].startswith(b"d 0 "):
                raise BrokenPipeError("simulated ACK loss after down_cmd write")

        def close(self) -> None:
            closed["flag"] = True

    reconnect_calls = {"n": 0}
    client = MaaTouchClient(
        serial="127.0.0.1:5555",
        transport="subprocess",
        sleep_fn=lambda _s: None,
        push_fn=lambda: None,
        register_atexit=False,
    )
    client._stream = _FailFlushStream()
    client.max_x = 720
    client.max_y = 1280
    client.max_pressure = 50
    client._reconnect = lambda: reconnect_calls.__setitem__("n", reconnect_calls["n"] + 1)

    with pytest.raises(TouchError, match="not retried"):
        client.tap_raw(100, 200)

    down_writes = [w for w in writes if w.startswith(b"d 0 ")]
    up_writes = [w for w in writes if w == b"u 0\nc\n"]
    assert len(down_writes) == 1
    assert len(up_writes) >= 1
    assert reconnect_calls["n"] == 0
    assert closed["flag"] is True
    assert client.is_connected is False


def test_maatouch_rejects_landscape_handshake_and_capture_rect() -> None:
    class _FakeProc:
        def __init__(self, header: bytes) -> None:
            import io
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(header)
            self.stderr = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    client_land = MaaTouchClient(
        serial="127.0.0.1:5555",
        transport="subprocess",
        popen_fn=lambda *a, **kw: _FakeProc(b"^ 10 1280 720 50\n"),
        push_fn=lambda: None,
        register_atexit=False,
    )
    with pytest.raises(TouchError, match="landscape"):
        client_land.connect()

    client_ok = MaaTouchClient(
        serial="127.0.0.1:5555",
        transport="subprocess",
        popen_fn=lambda *a, **kw: _FakeProc(b"^ 10 720 1280 50\n"),
        push_fn=lambda: None,
        register_atexit=False,
    )
    client_ok.connect()
    try:
        # Portrait rect succeeds validation, landscape rect fails loudly.
        client_ok._validate_capture_rect(ContentRect(0, 0, 720, 1280, 720, 1280))
        with pytest.raises(TouchError, match="orientation"):
            client_ok._validate_capture_rect(ContentRect(0, 0, 1280, 720, 1280, 720))
    finally:
        client_ok.close()


def test_mumu_ipc_shared_dll_no_freelibrary_and_locked_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    from client.device import capture as cap_mod

    fake_dll_file = tmp_path / "external_renderer_ipc.dll"
    fake_dll_file.write_bytes(b"fake")

    win_dll_calls = {"n": 0}
    free_calls = {"n": 0}
    disconnect_calls: list[int] = []

    class _FakeFunc:
        argtypes = None
        restype = None

        def __init__(self, fn):
            self._fn = fn

        def __call__(self, *args):
            return self._fn(*args)

    class _FakeDll:
        _handle = 12345

        def __init__(self) -> None:
            self.nemu_connect = _FakeFunc(lambda _d, _i: 77)
            self.nemu_disconnect = _FakeFunc(lambda h: disconnect_calls.append(int(h)))
            self.nemu_capture_display = _FakeFunc(lambda *args: 0)
            self.nemu_input_event_touch_down = _FakeFunc(lambda *args: 0)
            self.nemu_input_event_touch_up = _FakeFunc(lambda *args: 0)

    class _FakeK32:
        def __init__(self) -> None:
            self.FreeLibrary = _FakeFunc(lambda _h: free_calls.__setitem__("n", free_calls["n"] + 1) or 1)

    orig_windll = ctypes.WinDLL

    def _fake_windll(path, *args, **kwargs):
        if str(path).lower().endswith("external_renderer_ipc.dll"):
            win_dll_calls["n"] += 1
            return _FakeDll()
        if str(path).lower() == "kernel32":
            return _FakeK32()
        return orig_windll(path, *args, **kwargs)

    monkeypatch.setattr(ctypes, "WinDLL", _fake_windll)
    monkeypatch.setattr(cap_mod, "_LOADED_MUMU_DLLS", {})

    cap = MuMuIpcCapture(install_dir=str(tmp_path), instance_index=0, dll_path=fake_dll_file)
    h1 = cap.get_dll_handle()
    # Second MuMuIpcCapture reuses cached DLL handle instead of calling WinDLL again.
    cap2 = MuMuIpcCapture(install_dir=str(tmp_path), instance_index=1, dll_path=fake_dll_file)
    h2 = cap2.get_dll_handle()
    assert h1 is h2
    assert win_dll_calls["n"] == 1

    touch = MuMuIpcTouch(
        install_dir=str(tmp_path),
        instance_index=0,
        dll_path=fake_dll_file,
        dll_handle_override=h1,
        existing_handle=77,
        owns_handle=False,
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )
    cap._handle = 77
    cap.close()
    cap.__del__()
    touch.close()
    assert disconnect_calls == [77]
    assert free_calls["n"] == 0

    # DeviceSessionPool.ensure_touch borrows DLL via get_dll_handle() before first grab.
    pool = DeviceSessionPool(register_atexit=False)
    dev = EmulatorDevice(
        device_id="mumu:0", kind="mumu", title="MuMu", index=0, adb_serial="127.0.0.1:16384",
        android_id="", size="720x1280", foreground_pkg="", foreground_app="",
        is_uma=True, state="running", mumu_install_dir=str(tmp_path),
        mumu_ipc_dll=str(fake_dll_file), recommended_backend="mumu_ipc",
    )
    pool.ensure_capture(dev, capture_backend="mumu_ipc")
    t_pool = pool.ensure_touch(dev, capture_backend="mumu_ipc", register_atexit=False)
    assert t_pool is not None
    assert t_pool._dll is h1
    pool.close()


def test_auto_watch_respects_cancel_event_and_defaults_core_vision_true() -> None:
    sig_scan = inspect.signature(scan_and_infer_task)
    sig_watch = inspect.signature(auto_watch_infer_task)
    assert sig_scan.parameters["use_core_vision"].default is True
    assert sig_watch.parameters["use_core_vision"].default is True

    tracker = StateTracker(scenario="larc")
    tracker.state.last_page = "home"
    tracker.state.turn = 10
    lock = threading.RLock()
    cancel = threading.Event()
    pkt = FramePacket(
        seq=1,
        timestamp=1.0,
        canvas=_solid_canvas(),
        raw_size=(720, 1280),
        rect=ContentRect.identity(720, 1280),
    )

    called = {"parsed": False}

    class _SpyPipe:
        def parse_frame_with_overlay(self, *args, **kwargs):
            called["parsed"] = True
            return (CommonFrameParse(page_type="training", training={"selected_training": "speed"}), None)

    # Hold lock, set cancel_event before releasing -> task must bail out after lock acquisition.
    def _cancel_while_locked():
        time.sleep(0.05)
        cancel.set()

    with lock:
        t = threading.Thread(
            target=lambda: auto_watch_infer_task(
                packet=pkt, ocr=_StubOcr(), tracker=tracker, tracker_lock=lock,
                goal={}, search_config={}, cancel_event=cancel, core_pipeline=_SpyPipe(),
            )
        )
        t.start()
        _cancel_while_locked()
    t.join(timeout=2.0)
    assert called["parsed"] is False
    assert tracker.state.last_page == "home"


def test_fast_scanner_uaf_legacy_path_ss_match_and_missing_turn_clear() -> None:
    # 1) Legacy parse_fn returning UafTrainingState routes cleanly into uaf_extra (never larc_extra).
    uaf_tracker = StateTracker(scenario="uaf")
    uaf_layout = load_layout_for_scenario("uaf")
    uaf_pkt = FramePacket(1, 1.0, _solid_canvas(), ContentRect.identity(720, 1280), (720, 1280))

    class _SingleSession:
        latest_seq = 1
        latest_frame = uaf_pkt

        def capture_now(self):
            return uaf_pkt

        def burst_mode(self):
            return contextlib.nullcontext()

    uaf_state = UafTrainingState(calibrated=True, consultations_left=2)
    scanner_uaf = FastTurnScanner(
        session=_SingleSession(),
        touch=None,
        ocr=_StubOcr(),
        tracker=uaf_tracker,
        layout=uaf_layout,
        parse_fn=lambda _im, _uc: (
            CommonFrameParse(page_type="training", header={"turn": 5}, training={"selected_training": "speed"}),
            uaf_state,
        ),
    )
    res = scanner_uaf.scan_turn(allow_home_enter=False)
    assert res.status == "ok"
    assert uaf_tracker.state.uaf_extra["consultations_left"] == 2

    # 2) Capture-first starting from ss_match parses speed FULL (skip_turn_static=False),
    #    and clears stale prior-turn tabs when turn OCR is None.
    larc_tracker = StateTracker(scenario="larc")
    larc_tracker.state.scanned_tabs = ["guts"]
    larc_tracker.state.observed_train_deltas = {"guts": [99, 0, 0, 0, 0, 0]}
    larc_layout = load_layout_for_scenario("larc")

    tabs_seq = ["ss_match", "speed", "stamina", "power", "guts", "wit"]
    seq_state = {"idx": 0, "seq": 1}

    def _make_pkt(idx: int) -> FramePacket:
        return FramePacket(idx + 1, float(idx + 1), _solid_canvas((100 + idx * 10, 120, 140)), ContentRect.identity(720, 1280), (720, 1280))

    class _SweepSession:
        @property
        def latest_seq(self) -> int:
            return seq_state["seq"]

        @property
        def latest_frame(self) -> FramePacket:
            return _make_pkt(seq_state["idx"])

        def capture_now(self):
            return _make_pkt(0)

        def wait_for_frame(self, after_seq: int, timeout_s: float = 0.5):
            if seq_state["seq"] <= after_seq:
                return None
            return _make_pkt(seq_state["idx"])

        def burst_mode(self):
            return contextlib.nullcontext()

    class _SweepTouch:
        def tap_canvas(self, x, y, rect=None):
            seq_state["idx"] = min(len(tabs_seq) - 1, seq_state["idx"] + 1)
            seq_state["seq"] += 1

    class _StubPipe:
        def __init__(self) -> None:
            self.calls: list[tuple[str | None, bool]] = []

        def parse_frame_with_overlay(self, canvas, **kwargs):
            # Map canvas R channel back to tab index
            r = int(np.asarray(canvas)[0, 0, 0])
            idx = max(0, min(len(tabs_seq) - 1, (r - 100) // 10))
            tab = tabs_seq[idx]
            self.calls.append((kwargs.get("known_selected_training") or tab, bool(kwargs.get("skip_turn_static"))))
            tabs = ("speed", "stamina", "power", "guts", "wit")
            d = [0, 0, 0, 0, 0, 0]
            if tab in tabs:
                d[tabs.index(tab)] = 10
            else:
                d[0] = 10
            return (
                CommonFrameParse(
                    page_type="training",
                    header={"turn": None},
                    training={"selected_training": tab, "deltas": d},
                ),
                None,
            )

    pipe = _StubPipe()
    watcher = FrameStabilityWatcher(layout=larc_layout, trigger_on_first_frame=False)
    scanner = FastTurnScanner(
        session=_SweepSession(),
        touch=_SweepTouch(),
        ocr=_StubOcr(),
        tracker=larc_tracker,
        layout=larc_layout,
        core_pipeline=pipe,
        classify_page_fn=lambda _c: "training",
        chevron_fn=lambda c, _l: tabs_seq[max(0, min(len(tabs_seq) - 1, (int(np.asarray(c)[0, 0, 0]) - 100) // 10))],
        change_fn=lambda _p, _c, _l: True,
        banner_change_fn=lambda _p, _c, _l: True,
        stable_frames_required=1,
        watcher=watcher,
    )
    res2 = scanner.scan_turn(allow_home_enter=False)
    assert res2.status == "ok"
    # ss_match (idx 0) AND speed (idx 1) must both have skip_turn_static=False!
    assert pipe.calls[0] == ("ss_match", False)
    assert pipe.calls[1] == ("speed", False)
    assert all(skip is True for _tab, skip in pipe.calls[2:])
    # Watcher baseline synced to final frame (wit, seq=6) -> feeding seq=6 does NOT trigger!
    assert watcher._last_seq == 6
    assert watcher.feed_packet(_make_pkt(5)) is False
    # Stale guts delta=99 was cleared and replaced by fresh 10.
    assert larc_tracker.state.observed_train_deltas["guts"] == [0, 0, 0, 10, 0, 0]


def test_state_tracker_detail_epoch_bump_and_multiple_rival_npc() -> None:
    tracker = StateTracker(scenario="larc")
    tracker.state.last_page = "detail"
    tracker.state.turn = 12
    tracker.state.scanned_tabs = ["speed", "wit"]
    tracker.state.observed_train_deltas = {"speed": [30, 0, 0, 0, 0, 0]}
    prev_epoch = tracker.state.turn_epoch

    # detail -> training with turn=None must bump turn_epoch and clear stale tabs!
    parsed = CommonFrameParse(
        page_type="training",
        header={"turn": None},
        training={
            "selected_training": "power",
            "portraits": [
                {"is_npc": True, "npc_role": "rival_npc"},
                {"is_npc": True, "npc_role": "rival_npc"},
                {"is_npc": True, "npc_role": "director"},
                {"is_npc": True, "npc_role": "director"},
            ],
        },
    )
    tracker.ingest_frame(parsed)
    assert tracker.state.turn_epoch == prev_epoch + 1
    assert tracker.state.scanned_tabs == ["power"]
    assert tracker.state.training_distribution["power"]["npcs"] == ["rival_npc", "rival_npc", "director"]


def test_persistent_capture_latches_errors_and_surfaces_align_error() -> None:
    errors: list[str] = []

    class _BlackBackend(CaptureBackend):
        backend_name = "ldplayer"

        def grab_raw(self):
            return Image.new("RGB", (720, 1280), (0, 0, 0))

    sess = PersistentCaptureSession(
        _BlackBackend(),
        idle_fps=5.0,
        max_black_frames=2,
        on_error=errors.append,
        register_atexit=False,
    )
    sess._error_backoff_s = 0.05
    sess.start()
    time.sleep(0.6)
    # Despite multiple retry cycles while minimized, _on_error fired ONCE.
    assert len(errors) == 1
    assert sess.needs_window_restore is True
    sess.close()

    # Non-9:16 frame raising CaptureError in align() must surface once via _on_error.
    align_errors: list[str] = []

    class _WideBackend(CaptureBackend):
        backend_name = "ldplayer"

        def grab_raw(self):
            return Image.new("RGB", (1280, 720), (100, 150, 200))

    sess_wide = PersistentCaptureSession(
        _WideBackend(),
        idle_fps=5.0,
        on_error=align_errors.append,
        register_atexit=False,
    )
    sess_wide.start()
    time.sleep(0.35)
    assert len(align_errors) == 1
    sess_wide.close()


def test_scan_and_infer_does_not_hold_tracker_lock_during_formation_io() -> None:
    tracker = StateTracker(scenario="larc")
    lock = threading.RLock()
    entered_io = threading.Event()
    release_io = threading.Event()

    class _BlockingFmtBackend(CaptureBackend):
        backend_name = "ldplayer"
        calls = 0

        def grab_raw(self):
            self.calls += 1
            if self.calls >= 2:
                entered_io.set()
                release_io.wait(timeout=2.0)
            return _solid_canvas()

    pool = DeviceSessionPool(register_atexit=False)
    pool.capture_session = PersistentCaptureSession(_BlockingFmtBackend(), register_atexit=False)
    pool._device_id = "ldplayer:0"
    pool._capture_backend_key = "ldplayer"

    class _FmtPipe:
        def parse_frame_with_overlay(self, *args, **kwargs):
            return (CommonFrameParse(page_type="formation"), None)

    dev = EmulatorDevice(
        device_id="ldplayer:0", kind="ldplayer", title="LD", index=0, adb_serial=None,
        android_id="", size="720x1280", foreground_pkg="", foreground_app="",
        is_uma=True, state="running", recommended_backend="ldplayer",
    )

    t = threading.Thread(
        target=lambda: scan_and_infer_task(
            device=dev, capture_backend="ldplayer", scan_mode="single_frame",
            ocr=_StubOcr(), tracker=tracker, tracker_lock=lock, goal={}, search_config={},
            session_pool=pool, use_core_vision=True, core_pipeline=_FmtPipe(),
        )
    )
    t.start()
    assert entered_io.wait(timeout=2.0)
    # tracker_lock MUST be acquirable from another thread while formation I/O is blocked!
    acquired = lock.acquire(blocking=False)
    assert acquired is True
    lock.release()
    release_io.set()
    t.join(timeout=3.0)
    pool.close()


def test_drawers_cleanup_npc_button_wired_without_touching_live_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None

    called = {"n": 0}
    from client.vision.core import portrait_embed as pe_mod

    monkeypatch.setattr(
        pe_mod,
        "cleanup_legacy_npc_portraits",
        lambda portraits_dir=None: (called.__setitem__("n", called["n"] + 1) or {"removed_files": 2, "removed_index_entries": 2}),
    )
    tab = DeviceAndEngineTab()
    tab.cleanup_npc_btn.click()
    assert called["n"] == 1
    assert "2 个文件" in tab.diag_label.text()


def test_fast_scanner_uaf_detail_parses_15_levels_with_zero_taps() -> None:
    from client.ui.workers import _scan_status_for_page

    assert _scan_status_for_page("uaf_detail") == "aborted_on_detail"

    tracker = StateTracker(scenario="uaf")
    layout = load_layout_for_scenario("uaf")
    pkt = FramePacket(1, 1.0, _solid_canvas(), ContentRect.identity(720, 1280), (720, 1280))
    taps = {"n": 0}

    class _Sess:
        latest_seq = 1
        latest_frame = pkt

        def capture_now(self):
            return pkt

        def burst_mode(self):
            return contextlib.nullcontext()

    class _Touch:
        def tap_canvas(self, *a, **kw):
            taps["n"] += 1

    uaf_overlay = UafTrainingState(
        calibrated=True,
        detail_grid_parsed=True,
        uaf_levels={
            "blue": [10, 20, 30, 40, 50],
            "red": [11, 21, 31, 41, 51],
            "yellow": [12, 22, 32, 42, 52],
        },
    )

    class _Pipe:
        def parse_frame_with_overlay(self, *args, **kwargs):
            return (CommonFrameParse(page_type="uaf_detail"), uaf_overlay)

    scanner = FastTurnScanner(
        session=_Sess(),
        touch=_Touch(),
        ocr=_StubOcr(),
        tracker=tracker,
        layout=layout,
        core_pipeline=_Pipe(),
        classify_page_fn=lambda _c: "uaf_detail",
    )
    res = scanner.scan_turn(allow_home_enter=True)
    assert res.status == "aborted_on_detail"
    assert res.taps_performed == 0
    assert taps["n"] == 0
    assert tracker.state.uaf_extra["uaf_levels"] == {
        "blue": [10, 20, 30, 40, 50],
        "red": [11, 21, 31, 41, 51],
        "yellow": [12, 22, 32, 42, 52],
    }
