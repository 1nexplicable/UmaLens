"""Phase V1 Vision v2.2 unit tests: AnchorAlign, MaaTouch, MuMuIpcTouch, PersistentCaptureSession,
StateTracker turn_epoch, FastTurnScanner, FrameStabilityWatcher, workers scaling, and collect_frames."""

from __future__ import annotations

import atexit
import ctypes
import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from client import paths
from client.core.fast_scanner import (
    FastTurnScanner,
    FrameStabilityWatcher,
    build_hud_watcher_boxes,
    compute_frame_mad,
    compute_hud_band_mads,
    detect_tab_chevron_highlight,
    detect_top_or_value_changed,
    to_watcher_gray,
)
from client.core.presets import PresetStore
from client.core.state_tracker import StateTracker
from client.device.capture import (
    CaptureBackend,
    CaptureError,
    FramePacket,
    LdPlayerCapture,
    MuMuIpcCapture,
    PersistentCaptureSession,
    create_capture_backend,
    ensure_dpi_aware,
)
from client.device.emulators import EmulatorDevice
from client.device.touch import (
    MaaTouchClient,
    MuMuIpcTouch,
    TouchError,
    create_touch_client,
    parse_maatouch_header,
)
from client.ui.main_window import UmaOverlayWindow
from client.ui.workers import DeviceSessionPool, describe_active_backends, scan_and_infer_task, scan_formation_task
from client.vision.common_parser import CommonFrameParse, load_layout
from client.vision.core.anchor_align import (
    CANVAS_SIZE,
    AnchorAlign,
    ContentRect,
    detect_content_rect,
    unmap_canvas_to_touch,
)
from training.vision.collect_frames import FrameCollector, default_output_dir


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["pytest", "-platform", "offscreen"])
    return app


def _textured_rgb(w: int, h: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 220, size=(h, w, 3), dtype=np.uint8)
    # Add horizontal & vertical variation so std >> bar_std_thresh
    base[: h // 2, :, 0] = np.clip(base[: h // 2, :, 0].astype(np.int16) + 30, 0, 255).astype(np.uint8)
    return base


def _make_packet(seq: int, img: Image.Image, rect: ContentRect | None = None) -> FramePacket:
    use_rect = rect or ContentRect.identity(img.width, img.height)
    return FramePacket(
        seq=seq,
        timestamp=time.monotonic(),
        canvas=img.convert("RGB").resize(CANVAS_SIZE) if img.size != CANVAS_SIZE else img.convert("RGB"),
        rect=use_rect,
        raw_size=(use_rect.cap_w, use_rect.cap_h),
        is_black=False,
    )


def _make_training_parse(tab: str, turn: int = 12, deltas: list[int] | None = None) -> CommonFrameParse:
    tabs = ("speed", "stamina", "power", "guts", "wit")
    if deltas is None:
        if tab == "speed" or tab not in tabs:
            eff_deltas = [20, 0, 10, 0, 0, 5]
        else:
            eff_deltas = [0, 0, 0, 0, 0, 5]
            eff_deltas[tabs.index(tab)] = 20
    else:
        eff_deltas = deltas
    return CommonFrameParse(
        page_type="training",
        header={
            "date_text": "初级 7月上半月",
            "turn": turn,
            "turns_left": 12,
            "energy_pct": 80.0,
            "mood": 5,
        },
        training={
            "selected_training": tab,
            "facility_level": 1,
            "stats": [200, 180, 210, 170, 160],
            "stat_caps": [1400, 1400, 1400, 1400, 1400],
            "skill_pt": 150,
            "deltas": eff_deltas,
            "fail_rate_pct": 0,
            "portraits": [],
        },
    )


# ── Paths Helpers ──────────────────────────────────────────────────────────────────────────────────


def test_paths_v22_asset_and_vision_model_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assets_bin = tmp_path / "assets" / "bin"
    assets_bin.mkdir(parents=True)
    mt_file = assets_bin / "maatouch"
    mt_file.write_bytes(b"PK\x03\x04dummy")
    vision_dir = tmp_path / "models" / "vision"
    vision_dir.mkdir(parents=True)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "uma_assistant.exe"), raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "_internal"), raising=False)

    assert paths.get_assets_dir() == tmp_path / "assets"
    assert paths.get_maatouch_path() == mt_file
    assert paths.get_vision_models_dir() == vision_dir


# ── AnchorAlign & Section 3.2 Coordinate Unmapping ────────────────────────────────────────────────


def test_anchor_align_border_detection_and_solid_preservation() -> None:
    # 1) Pure 9:16 frames keep full rect
    for w, h in ((720, 1280), (450, 800), (576, 1024)):
        pure = Image.fromarray(_textured_rgb(w, h), mode="RGB")
        rect = detect_content_rect(pure)
        assert rect.as_tuple() == (0, 0, w, h)
        assert rect.is_full_frame is True

    # 2) Solid non-black frame must NOT be trimmed away
    solid = Image.new("RGB", (576, 1024), (100, 150, 200))
    assert detect_content_rect(solid).as_tuple() == (0, 0, 576, 1024)

    # 3) Black pillarbox (800x1280 with 40px black bars left/right)
    pb = np.zeros((1280, 800, 3), dtype=np.uint8)
    pb[:, 40:760] = _textured_rgb(720, 1280)
    aligner = AnchorAlign()
    aligned_pb = aligner.align(Image.fromarray(pb, mode="RGB"))
    assert aligned_pb.rect.as_tuple() == (40, 0, 720, 1280)
    assert aligned_pb.canvas.size == CANVAS_SIZE

    # 4) Black letterbox (720x1360 with 40px black bars top/bottom)
    lb = np.zeros((1360, 720, 3), dtype=np.uint8)
    lb[40:1320, :] = _textured_rgb(720, 1280)
    aligned_lb = aligner.align(Image.fromarray(lb, mode="RGB"))
    assert aligned_lb.rect.as_tuple() == (0, 40, 720, 1280)
    assert aligned_lb.canvas.size == CANVAS_SIZE

    # 5) Non-black emulator gray title bar (720x1320, top 40px gray)
    tb = np.full((1320, 720, 3), 45, dtype=np.uint8)
    tb[40:, :] = _textured_rgb(720, 1280)
    aligned_tb = aligner.align(Image.fromarray(tb, mode="RGB"))
    assert aligned_tb.rect.as_tuple() == (0, 40, 720, 1280)

    # 6) Simultaneous top 40px title bar + right 40px toolbar (760x1320, aspect still ~9:16!)
    both = np.full((1320, 760, 3), 38, dtype=np.uint8)
    both[40:1320, 0:720] = _textured_rgb(720, 1280)
    aligned_both = aligner.align(Image.fromarray(both, mode="RGB"))
    assert aligned_both.rect.as_tuple() == (0, 40, 720, 1280)

    # 7) Pure 9:16 regression: single-edge dark/light strips and synthetic UI frames must NOT crop
    dark_top_916 = _textured_rgb(720, 1280, seed=3)
    dark_top_916[:45, :] = 0
    assert detect_content_rect(Image.fromarray(dark_top_916, mode="RGB")).as_tuple() == (0, 0, 720, 1280)

    light_top_916 = _textured_rgb(720, 1280, seed=4)
    light_top_916[:30, :] = 230
    assert detect_content_rect(Image.fromarray(light_top_916, mode="RGB")).as_tuple() == (0, 0, 720, 1280)

    layout_larc = load_layout("720x1280_larc.json")
    assert detect_content_rect(_draw_tab_canvas(layout_larc, "speed", 1)).as_tuple() == (0, 0, 720, 1280)

    # 8) Landscape un-letterboxed image is rejected
    with pytest.raises(ValueError):
        aligner.align(Image.fromarray(_textured_rgb(1280, 720), mode="RGB"))


@pytest.mark.parametrize(
    "rect,x720,y1280,max_x,max_y",
    [
        (ContentRect(0, 0, 450, 800, 450, 800), 360, 640, 720, 1280),
        (ContentRect(0, 0, 576, 1024, 576, 1024), 104, 1090, 1080, 1920),
        (ContentRect(40, 36, 450, 800, 530, 836), 616, 1090, 719, 1279),
        (ContentRect(20, 40, 720, 1280, 760, 1320), 66, 1090, 1080, 1920),
        (ContentRect(0, 0, 1080, 1920, 1080, 1920), 488, 1090, 720, 1280),
    ],
)
def test_anchor_align_section_3_2_unmap_formula(
    rect: ContentRect,
    x720: float,
    y1280: float,
    max_x: int,
    max_y: int,
) -> None:
    expected_x = max(0, min(max_x, int(round((rect.ox + x720 * (rect.cw / 720.0)) / rect.cap_w * max_x))))
    expected_y = max(0, min(max_y, int(round((rect.oy + y1280 * (rect.ch / 1280.0)) / rect.cap_h * max_y))))
    assert rect.unmap_point(x720, y1280, max_x, max_y) == (expected_x, expected_y)
    assert unmap_canvas_to_touch(
        x720, y1280, rect.ox, rect.oy, rect.cw, rect.ch, rect.cap_w, rect.cap_h, max_x, max_y
    ) == (expected_x, expected_y)


# ── MaaTouchClient Tests ───────────────────────────────────────────────────────────────────────────


class _FakePipeStream:
    def __init__(self, fail_on_write_index: int | None = None):
        self.writes: list[str] = []
        self.flushes = 0
        self.closed = False
        self._fail_on_write_index = fail_on_write_index

    def write(self, data: bytes) -> int:
        idx = len(self.writes)
        if self._fail_on_write_index is not None and idx == self._fail_on_write_index:
            raise BrokenPipeError("simulated pipe break")
        self.writes.append(data.decode("ascii"))
        return len(data)

    def flush(self) -> None:
        self.flushes += 1

    def close(self) -> None:
        self.closed = True


class _FakePopen:
    def __init__(self, header_lines: list[bytes], stdin: _FakePipeStream):
        self.stdin = stdin
        self.stdout = io.BytesIO(b"".join(header_lines))
        self.stderr = io.BytesIO(b"")
        self.terminated = False
        self.killed = False
        self._rc: int | None = None

    def poll(self) -> int | None:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        self._rc = 0

    def wait(self, timeout: float | None = None) -> int:
        self._rc = 0
        return 0

    def kill(self) -> None:
        self.killed = True
        self._rc = -9


def test_maatouch_handshake_parsing() -> None:
    assert parse_maatouch_header("^ 10 720 1280 255") == (10, 720, 1280, 255)
    assert parse_maatouch_header("  ^ 5 1080 1920 100\r\n") == (5, 1080, 1920, 100)
    for bad in ("", "v 1", "^ 0 720 1280 50", "^ 10 0 1280 50", "hello world"):
        with pytest.raises(TouchError):
            parse_maatouch_header(bad)


def test_maatouch_subprocess_protocol_hold_unmap_and_lifecycle() -> None:
    popen_calls: list[tuple[list[str], dict[str, Any]]] = []
    procs: list[_FakePopen] = []
    sleeps: list[float] = []
    pushes = {"count": 0}

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
        popen_calls.append((cmd, kwargs))
        p = _FakePopen([b"v 1\n", b"^ 10 1080 1920 255\n"], _FakePipeStream())
        procs.append(p)
        return p

    client = MaaTouchClient(
        serial="127.0.0.1:5555",
        adb_path="adb.exe",
        transport="subprocess",
        hold_ms=20,
        sleep_fn=sleeps.append,
        popen_fn=_fake_popen,
        push_fn=lambda: pushes.__setitem__("count", pushes["count"] + 1),
    )
    client.connect()
    assert pushes["count"] == 1
    assert (client.max_contacts, client.max_x, client.max_y, client.max_pressure) == (10, 1080, 1920, 255)
    assert len(popen_calls) == 1
    if os.name == "nt":
        assert popen_calls[0][1]["creationflags"] == 0x08000000
    import subprocess as _sp

    assert popen_calls[0][1]["stderr"] is _sp.DEVNULL
    assert "input" not in " ".join(popen_calls[0][0])

    # Tap 1 using AnchorAlign rect (450x800 inside 530x840 with ox=40, oy=40)
    rect = ContentRect(ox=40, oy=40, cw=450, ch=800, cap_w=530, cap_h=840)
    tx, ty = client.tap_canvas(360, 640, rect=rect)
    assert (tx, ty) == rect.unmap_point(360, 640, 1080, 1920)
    # Tap 2 reuses the exact same stream (zero extra push or popen!)
    client.tap_raw(100, 200, hold_ms=10)  # clamped up to 15ms
    client.long_press_raw(300, 400, duration_ms=650)
    assert pushes["count"] == 1
    assert len(popen_calls) == 1

    assert procs[0].stdin.writes == [
        f"d 0 {tx} {ty} 50\nc\n",
        "u 0\nc\n",
        "d 0 100 200 50\nc\n",
        "u 0\nc\n",
        "d 0 300 400 50\nc\n",
        "u 0\nc\n",
    ]
    assert sleeps[0] == pytest.approx(0.020)
    assert sleeps[1] == pytest.approx(0.015)  # clamped into 15..25ms
    assert sleeps[2] == pytest.approx(0.650)

    client.close()
    assert procs[0].terminated is True
    assert client.is_connected is False
    assert client._atexit_cb is None


def test_maatouch_broken_pipe_reconnect_safety() -> None:
    # Case 1: BrokenPipeError on touch-down -> NEVER retry down_cmd (double-tap safety), close cleanly
    streams = [_FakePipeStream(fail_on_write_index=0), _FakePipeStream()]
    idx = {"i": 0}
    pushes = {"count": 0}

    def _popen_down(_cmd: list[str], **_kw: Any) -> _FakePopen:
        st = streams[idx["i"]]
        idx["i"] += 1
        return _FakePopen([b"^ 10 720 1280 50\n"], st)

    c1 = MaaTouchClient(
        serial="emulator-5554",
        adb_path="adb.exe",
        transport="subprocess",
        sleep_fn=lambda _s: None,
        popen_fn=_popen_down,
        push_fn=lambda: pushes.__setitem__("count", pushes["count"] + 1),
        register_atexit=False,
    )
    with pytest.raises(TouchError, match="not retried"):
        c1.tap_raw(120, 340)
    assert pushes["count"] == 1
    assert c1.is_connected is False
    # Next tap after disconnect reconnects cleanly (reusing pushed binary).
    c1.tap_raw(120, 340)
    assert pushes["count"] == 1
    assert streams[1].writes == ["d 0 120 340 50\nc\n", "u 0\nc\n"]
    c1.close()

    # Case 2: BrokenPipeError on touch-up -> close cleanly, NEVER re-tap (zero double-tap!)
    streams2 = [_FakePipeStream(fail_on_write_index=1), _FakePipeStream()]
    idx2 = {"i": 0}
    pushes2 = {"count": 0}

    def _popen_up(_cmd: list[str], **_kw: Any) -> _FakePopen:
        st = streams2[idx2["i"]]
        idx2["i"] += 1
        return _FakePopen([b"^ 10 720 1280 50\n"], st)

    c2 = MaaTouchClient(
        serial="emulator-5554",
        adb_path="adb.exe",
        transport="subprocess",
        sleep_fn=lambda _s: None,
        popen_fn=_popen_up,
        push_fn=lambda: pushes2.__setitem__("count", pushes2["count"] + 1),
        register_atexit=False,
    )
    c2.tap_raw(200, 400)
    assert pushes2["count"] == 1
    assert c2.is_connected is False
    assert streams2[0].writes == ["d 0 200 400 50\nc\n"]
    assert idx2["i"] == 1  # did NOT spawn duplicate app_process mid-failure
    c2.close()


def test_maatouch_adb_socket_transport() -> None:
    class _FakeAdbSocket:
        def __init__(self) -> None:
            self.sent: list[bytes] = []
            self._recv_buf = bytearray(b"OKAYOKAY^ 10 720 1280 127\n")
            self.closed = False

        def settimeout(self, _t: float | None) -> None:
            return None

        def sendall(self, data: bytes) -> None:
            self.sent.append(data)

        def recv(self, n: int) -> bytes:
            if not self._recv_buf:
                return b""
            out = bytes(self._recv_buf[:n])
            del self._recv_buf[:n]
            return out

        def shutdown(self, _how: int) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    sock = _FakeAdbSocket()
    c = MaaTouchClient(
        serial="127.0.0.1:5555",
        transport="adb_socket",
        sleep_fn=lambda _s: None,
        push_fn=lambda: None,
        socket_factory=lambda: sock,  # type: ignore[arg-type]
        register_atexit=False,
    )
    c.connect()
    assert c.active_transport == "adb_socket"
    assert (c.max_x, c.max_y, c.max_pressure) == (720, 1280, 127)
    c.tap_raw(300, 500)
    joined = b"".join(sock.sent).decode("utf-8")
    assert "host:transport:127.0.0.1:5555" in joined
    assert "shell:CLASSPATH=/data/local/tmp/maatouch app_process / com.shxyke.MaaTouch.App" in joined
    assert "d 0 300 500 50\nc\n" in joined
    assert "u 0\nc\n" in joined
    c.close()
    assert sock.closed is True


# ── MuMuIpcTouch & Factory Tests ───────────────────────────────────────────────────────────────────


class _FakeMuMuTouchDll:
    def __init__(self, width: int = 720, height: int = 1280):
        self.width = width
        self.height = height
        self.events: list[tuple[Any, ...]] = []
        self.disconnected: list[int] = []

    def nemu_connect(self, _path: str, _idx: int) -> int:
        return 77

    def nemu_disconnect(self, handle: int) -> None:
        self.disconnected.append(handle)

    def nemu_capture_display(self, _handle: int, _did: int, buf_size: int, w_ptr: Any, h_ptr: Any, _ptr: Any) -> int:
        w_ptr._obj.value = self.width
        h_ptr._obj.value = self.height
        return 0

    def nemu_input_event_touch_down(self, handle: int, did: int, x: int, y: int) -> int:
        self.events.append(("down", handle, did, x, y))
        return 0

    def nemu_input_event_touch_up(self, handle: int, did: int) -> int:
        self.events.append(("up", handle, did))
        return 0


def test_mumu_ipc_touch_hold_orientation_and_cleanup() -> None:
    dll = _FakeMuMuTouchDll(width=900, height=1600)
    sleeps: list[float] = []
    touch = MuMuIpcTouch(
        install_dir="C:/MuMu",
        instance_index=0,
        hold_ms=25,
        dll_handle_override=dll,
        sleep_fn=sleeps.append,
        register_atexit=False,
    )
    touch.connect()
    assert (touch.max_x, touch.max_y) == (900, 1600)
    assert touch.check_orientation((450, 800)) is True
    assert touch.check_orientation((800, 450)) is False

    # Orientation mismatch on tap_canvas / long_press_canvas must raise TouchError
    with pytest.raises(TouchError, match="orientation"):
        touch.tap_canvas(360, 640, rect=ContentRect.identity(800, 450))
    with pytest.raises(TouchError, match="orientation"):
        touch.long_press_canvas(360, 640, 500, rect=ContentRect.identity(800, 450))

    tx, ty = touch.tap_canvas(360, 640, rect=ContentRect.identity(450, 800))
    assert (tx, ty) == (450, 800)
    assert sleeps[0] == pytest.approx(0.025)
    assert dll.events == [("down", 77, 0, 450, 800), ("up", 77, 0)]

    # Release touch up even if sleep raises
    def _boom(_s: float) -> None:
        raise RuntimeError("sleep interrupted")

    touch._sleep = _boom
    with pytest.raises(RuntimeError, match="sleep interrupted"):
        touch.tap_raw(100, 200)
    assert dll.events[-2:] == [("down", 77, 0, 100, 200), ("up", 77, 0)]

    touch.close()
    assert dll.disconnected == [77]

    # Unowned handle must NOT disconnect on close
    dll2 = _FakeMuMuTouchDll(width=720, height=1280)
    borrowed = MuMuIpcTouch(
        install_dir="C:/MuMu",
        dll_handle_override=dll2,
        existing_handle=99,
        owns_handle=False,
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )
    borrowed.connect()
    borrowed.close()
    assert dll2.disconnected == []

    # Borrowed ctypes.CDLL instance must still get touch signatures bound
    class _StubCDLL(ctypes.CDLL):
        def __init__(self) -> None:
            self.nemu_input_event_touch_down = type("_Fn", (), {"argtypes": None, "restype": None})()
            self.nemu_input_event_touch_up = type("_Fn", (), {"argtypes": None, "restype": None})()
            self.nemu_capture_display = type("_Fn", (), {"argtypes": None, "restype": None})()
            self.nemu_connect = type("_Fn", (), {"argtypes": None, "restype": None})()
            self.nemu_disconnect = type("_Fn", (), {"argtypes": None, "restype": None})()

    stub_cdll = _StubCDLL()
    t_borrowed_cdll = MuMuIpcTouch(
        install_dir="C:/MuMu",
        dll_handle_override=stub_cdll,
        existing_handle=55,
        owns_handle=False,
        register_atexit=False,
    )
    t_borrowed_cdll._ensure_dll()
    assert stub_cdll.nemu_input_event_touch_down.argtypes == [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    assert stub_cdll.nemu_input_event_touch_up.argtypes == [ctypes.c_int, ctypes.c_int]
    t_borrowed_cdll.close()

    # Landscape mismatch rejected on connect
    land_dll = _FakeMuMuTouchDll(width=1280, height=720)
    land_touch = MuMuIpcTouch(
        install_dir="C:/MuMu",
        dll_handle_override=land_dll,
        register_atexit=False,
    )
    with pytest.raises(TouchError, match="landscape"):
        land_touch.connect()
    assert land_dll.disconnected == [77]


def test_touch_factory_routing() -> None:
    ld_dev = EmulatorDevice("ldplayer:0", "ldplayer", "LD", 0, "127.0.0.1:5555", "a", "720x1280", "", "", True, "device", top_hwnd=1, render_hwnd=2, recommended_backend="ldplayer")
    mumu_dev = EmulatorDevice("mumu:0", "mumu", "MuMu", 0, "127.0.0.1:16384", "b", "720x1280", "", "", True, "device", mumu_install_dir="C:/MuMu", mumu_ipc_dll="C:/MuMu/ipc.dll", recommended_backend="mumu_ipc")
    assert isinstance(create_touch_client(ld_dev, backend="auto", register_atexit=False), MaaTouchClient)
    assert isinstance(create_touch_client(mumu_dev, backend="auto", register_atexit=False), MuMuIpcTouch)


# ── PersistentCaptureSession Tests ─────────────────────────────────────────────────────────────────


class _SequenceBackend(CaptureBackend):
    backend_name = "ldplayer"

    def __init__(self, frames: list[Image.Image]):
        super().__init__()
        self._frames = frames
        self._idx = 0
        self.reconnect_calls = 0
        self.closed = False

    def grab_raw(self) -> Image.Image:
        img = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return img

    def reconnect(self) -> None:
        self.reconnect_calls += 1

    def close(self) -> None:
        self.closed = True


def test_capture_factory_no_silent_adb_fallback_on_main_paths() -> None:
    ld_dev = EmulatorDevice("ldplayer:0", "ldplayer", "LD", 0, "127.0.0.1:5555", "a", "720x1280", "", "", True, "device", top_hwnd=1, render_hwnd=2, recommended_backend="ldplayer")
    mumu_dev = EmulatorDevice("mumu:0", "mumu", "MuMu", 0, "127.0.0.1:16384", "b", "720x1280", "", "", True, "device", mumu_install_dir="C:/MuMu", mumu_ipc_dll="C:/MuMu/ipc.dll", recommended_backend="mumu_ipc")
    ld_cap = create_capture_backend(ld_dev, backend="ldplayer", adb_path="adb", allow_adb_fallback=False)
    mumu_cap = create_capture_backend(mumu_dev, backend="mumu_ipc", adb_path="adb", allow_adb_fallback=False)
    assert isinstance(ld_cap, LdPlayerCapture) and ld_cap.adb_fallback is None
    assert isinstance(mumu_cap, MuMuIpcCapture) and mumu_cap.adb_fallback is None


def test_persistent_capture_dual_fps_monotonic_seq_and_black_screen_heal() -> None:
    valid = Image.fromarray(_textured_rgb(450, 800, seed=1), mode="RGB")
    black = Image.new("RGB", (450, 800), (0, 0, 0))

    # 1) 2 black frames do NOT reconnect; 3rd black frame triggers reconnect and recovers!
    backend = _SequenceBackend([valid, black, black, black, valid])
    sess = PersistentCaptureSession(backend, idle_fps=4.0, burst_fps=45.0, max_black_frames=3, register_atexit=False)
    try:
        assert sess.mode == "idle" and sess.target_fps == pytest.approx(4.0)
        with sess.burst_mode(fps=60.0):
            assert sess.mode == "burst" and sess.target_fps == pytest.approx(60.0)
        assert sess.mode == "idle" and sess.target_fps == pytest.approx(4.0)

        p1 = sess.capture_now()
        assert p1.seq == 1
        assert p1.raw_size == (450, 800)
        assert p1.canvas.size == CANVAS_SIZE

        with pytest.raises(CaptureError):
            sess.capture_now()  # black 1/3
        assert backend.reconnect_calls == 0

        with pytest.raises(CaptureError):
            sess.capture_now()  # black 2/3
        assert backend.reconnect_calls == 0

        p2 = sess.capture_now()  # black 3/3 -> reconnect -> retry grabs valid!
        assert backend.reconnect_calls == 1
        assert p2.seq == 2
        assert p2.timestamp >= p1.timestamp
        assert sess.needs_window_restore is False
    finally:
        sess.close()
    assert backend.closed is True

    # 2) Persistent black after reconnect raises explicit error, fires on_error ONLY after reconnect fails
    errors_seen: list[str] = []
    dead_backend = _SequenceBackend([black, black, black, black])
    dead_sess = PersistentCaptureSession(
        dead_backend,
        max_black_frames=3,
        on_error=errors_seen.append,
        register_atexit=False,
    )
    try:
        for _ in range(2):
            with pytest.raises(CaptureError):
                dead_sess.capture_now()
        assert errors_seen == []
        with pytest.raises(CaptureError, match="自动重连/切换后仍未恢复"):
            dead_sess.capture_now()
        assert dead_backend.reconnect_calls == 1
        assert dead_sess.needs_window_restore is True
        assert len(errors_seen) == 1
    finally:
        dead_sess.close()

    # 3) Transient exceptions on frames 1/3 and 2/3 must NOT invoke on_error prematurely
    class _ErrBackend(CaptureBackend):
        backend_name = "ldplayer"

        def __init__(self) -> None:
            super().__init__()
            self.reconnect_calls = 0

        def grab_raw(self) -> Image.Image:
            raise CaptureError("transient black_frame")

        def reconnect(self) -> None:
            self.reconnect_calls += 1

    err_list: list[str] = []
    err_sess = PersistentCaptureSession(_ErrBackend(), max_black_frames=3, on_error=err_list.append, register_atexit=False)
    try:
        with pytest.raises(CaptureError):
            err_sess.capture_now()
        with pytest.raises(CaptureError):
            err_sess.capture_now()
        assert err_list == []
        with pytest.raises(CaptureError, match="自动重连/切换后仍未恢复"):
            err_sess.capture_now()
        assert len(err_list) == 1
    finally:
        err_sess.close()

    # 4) Synchronous wait_for_frame paces grabs to active_fps (no tight 3ms spin)
    pace_backend = _SequenceBackend([valid, valid, valid])
    pace_sess = PersistentCaptureSession(pace_backend, burst_fps=30.0, register_atexit=False)
    try:
        pace_sess.set_mode("burst", fps=30.0)
        p0 = pace_sess.capture_now()
        t0 = time.monotonic()
        p_next = pace_sess.wait_for_frame(after_seq=p0.seq, timeout_s=0.2)
        elapsed = time.monotonic() - t0
        assert p_next is not None and p_next.seq > p0.seq
        assert elapsed >= 0.025  # ~33ms period at 30 FPS (with small timer tolerance)
    finally:
        pace_sess.close()


# ── StateTracker turn_epoch Tests ──────────────────────────────────────────────────────────────────


def test_state_tracker_turn_epoch_resets_on_turn_and_page_transitions() -> None:
    tracker = StateTracker(scenario="larc")
    assert tracker.state.turn_epoch == 0

    tracker.ingest_frame(_make_training_parse("speed", turn=12))
    ep1 = tracker.state.turn_epoch
    assert tracker.state.scanned_tabs == ["speed"]

    # Same-turn training -> training must NOT bump turn_epoch
    tracker.ingest_frame(_make_training_parse("stamina", turn=12))
    assert tracker.state.turn_epoch == ep1
    assert set(tracker.state.scanned_tabs) == {"speed", "stamina"}

    # transition frame must NOT mutate state or epoch
    tracker.ingest_frame(CommonFrameParse(page_type="transition"))
    assert tracker.state.last_page == "training"
    assert tracker.state.turn_epoch == ep1

    # home -> training transition bumps turn_epoch and clears old tab caches
    tracker.ingest_frame(CommonFrameParse(page_type="home", header={"turn": 12}))
    tracker.ingest_frame(_make_training_parse("power", turn=12))
    assert tracker.state.turn_epoch == ep1 + 1
    assert tracker.state.scanned_tabs == ["power"]
    assert tracker.state.training_distribution["speed"]["cards"] == []

    # event -> training transition bumps turn_epoch and clears last_event
    tracker.ingest_frame(CommonFrameParse(page_type="event", header={"turn": 12}, event={"event_title": "X"}))
    tracker.ingest_frame(_make_training_parse("guts", turn=12))
    assert tracker.state.turn_epoch == ep1 + 2
    assert tracker.state.scanned_tabs == ["guts"]
    assert tracker.state.last_event is None

    # Turn advance bumps turn_epoch exactly once
    tracker.ingest_frame(_make_training_parse("wit", turn=13))
    assert tracker.state.turn_epoch == ep1 + 3
    assert tracker.state.scanned_tabs == ["wit"]

    # override_turn bumps turn_epoch
    tracker.override_turn(14)
    assert tracker.state.turn_epoch == ep1 + 4
    assert tracker.state.scanned_tabs == []


# ── FastTurnScanner & FrameStabilityWatcher Tests ──────────────────────────────────────────────────


class _FakeTouchSpy:
    def __init__(self, on_tap: Any):
        self.taps: list[tuple[float, float, ContentRect | None]] = []
        self._on_tap = on_tap

    def tap_canvas(self, x_720: float, y_1280: float, rect: ContentRect | None = None, **_kw: Any) -> tuple[int, int]:
        self.taps.append((x_720, y_1280, rect))
        self._on_tap(int(x_720), int(y_1280), rect)
        return (int(x_720), int(y_1280))


class _FakeBurstSession:
    def __init__(self, packets: list[FramePacket], on_wait: Any | None = None):
        self.packets = packets
        self._idx = 0
        self.latest_seq = 0
        self.mode = "idle"
        self._on_wait = on_wait

    def burst_mode(self, fps: float | None = None):
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            prev = self.mode
            self.mode = "burst"
            try:
                yield
            finally:
                self.mode = prev

        return _cm()

    def capture_now(self) -> FramePacket:
        pkt = self.packets[min(self._idx, len(self.packets) - 1)]
        self._idx += 1
        self.latest_seq = max(self.latest_seq, pkt.seq)
        return pkt

    def wait_for_frame(self, after_seq: int, timeout_s: float = 0.45) -> FramePacket | None:
        if self._on_wait is not None:
            pkt = self._on_wait(after_seq, timeout_s)
            if pkt is not None:
                self.latest_seq = max(self.latest_seq, pkt.seq)
            return pkt
        return None


def _draw_tab_canvas(layout: dict[str, Any], tab: str, color_seed: int) -> Image.Image:
    """Create a synthetic 720x1280 training frame with golden chevron on ``tab`` and distinct banner."""
    arr = np.full((1280, 720, 3), 80, dtype=np.uint8)
    tcfg = layout["training"]
    bx0, by0, bx1, by1 = tcfg["facility_banner"]
    arr[by0:by1, bx0:bx1] = (color_seed * 40 % 250, 90, 140)
    idx = ("speed", "stamina", "power", "guts", "wit").index(tab)
    cx = int(tcfg["button_centers_x"][idx])
    cy0, cy1 = tcfg["decide_chevron_y"]
    # Pure gold RGB (~255, 210, 40) -> HSV H~23, S~215, V~255
    arr[cy0:cy1, cx - 30 : cx + 30] = (255, 210, 40)
    return Image.fromarray(arr, mode="RGB")


def test_fast_turn_scanner_zero_double_tap_frame_seq_and_aborts() -> None:
    layout = load_layout("720x1280_larc.json")
    centers_x = [int(v) for v in layout["training"]["button_centers_x"]]
    tap_y = int(layout["training"]["button_tap_y"])
    tab_by_x = {centers_x[i]: name for i, name in enumerate(("speed", "stamina", "power", "guts", "wit"))}
    non_720_rect = ContentRect(ox=20, oy=10, cw=450, ch=800, cap_w=490, cap_h=820)

    # Check helper functions on synthetic golden chevron frames
    spd_img = _draw_tab_canvas(layout, "speed", 1)
    sta_img = _draw_tab_canvas(layout, "stamina", 2)
    assert detect_tab_chevron_highlight(spd_img, layout) == "speed"
    assert detect_tab_chevron_highlight(sta_img, layout) == "stamina"
    assert detect_top_or_value_changed(spd_img, sta_img, layout) is True
    assert detect_top_or_value_changed(spd_img, spd_img, layout) is False

    # 1) Full 5-tab scan starting on "power": never taps "power", uses frame_seq > base_seq & non-720 rect
    state = {"tab": "power", "seq": 1, "emit_stale_once": True}
    init_pkt = _make_packet(1, _draw_tab_canvas(layout, "power", 3), rect=non_720_rect)

    def _on_tap(x: int, y: int, _rect: ContentRect | None) -> None:
        assert y == tap_y
        state["tab"] = tab_by_x[x]
        state["emit_stale_once"] = True

    def _on_wait(after_seq: int, _timeout: float) -> FramePacket:
        if state["emit_stale_once"]:
            state["emit_stale_once"] = False
            # Return stale packet with seq == after_seq; scanner must ignore it!
            return _make_packet(after_seq, _draw_tab_canvas(layout, "speed", 1), rect=non_720_rect)
        state["seq"] += 1
        t = state["tab"]
        seed = ("speed", "stamina", "power", "guts", "wit").index(t) + 1
        return _make_packet(state["seq"], _draw_tab_canvas(layout, t, seed), rect=non_720_rect)

    sess = _FakeBurstSession([init_pkt], on_wait=_on_wait)
    spy = _FakeTouchSpy(_on_tap)
    tracker = StateTracker(scenario="larc")
    scan_lock = threading.Lock()
    lock_seen_held: list[bool] = []

    def _parse(img: Image.Image, _upd: bool):
        lock_seen_held.append(scan_lock.locked())
        tab = detect_tab_chevron_highlight(img, layout) or "speed"
        return (_make_training_parse(tab, turn=12), None)

    scanner = FastTurnScanner(
        session=sess,  # type: ignore[arg-type]
        touch=spy,  # type: ignore[arg-type]
        ocr=object(),  # type: ignore[arg-type]
        tracker=tracker,
        layout=layout,
        scan_lock=scan_lock,
        switch_timeout_s=0.45,
        parse_fn=_parse,
    )
    res = scanner.scan_turn()
    assert res.status == "ok"
    assert set(res.scanned_tabs) == {"speed", "stamina", "power", "guts", "wit"}
    assert len(spy.taps) == 4
    assert all(lock_seen_held)
    assert all(t[2] == non_720_rect for t in spy.taps)
    assert all(int(t[0]) != centers_x[2] for t in spy.taps)  # NEVER tapped selected "power"!

    # 2) Timeout (450ms) aborts without re-tapping
    def _timeout_wait(_after: int, _t: float) -> None:
        return None

    sess_to = _FakeBurstSession([init_pkt], on_wait=_timeout_wait)
    spy_to = _FakeTouchSpy(lambda *_a: None)
    scanner_to = FastTurnScanner(
        session=sess_to,  # type: ignore[arg-type]
        touch=spy_to,  # type: ignore[arg-type]
        ocr=object(),  # type: ignore[arg-type]
        tracker=StateTracker(scenario="larc"),
        layout=layout,
        switch_timeout_s=0.05,
        parse_fn=lambda _img, _u: (_make_training_parse("power", turn=12), None),
    )
    res_to = scanner_to.scan_turn()
    assert res_to.status == "aborted_tab_mismatch"
    assert len(spy_to.taps) == 1  # ZERO re-taps!

    # 3) Zero-tap immediate abort on event / detail / formation / transition / unknown
    for page_type, expected_status in (
        ("event", "aborted_on_event"),
        ("detail", "aborted_on_detail"),
        ("formation", "aborted_on_formation"),
        ("transition", "aborted_on_transition"),
        ("unknown", "aborted_unexpected_page"),
    ):
        tr = StateTracker(scenario="larc")
        tr.state.last_page = "home"
        spy_zero = _FakeTouchSpy(lambda *_a: None)
        sc_zero = FastTurnScanner(
            session=_FakeBurstSession([init_pkt]),  # type: ignore[arg-type]
            touch=spy_zero,  # type: ignore[arg-type]
            ocr=object(),  # type: ignore[arg-type]
            tracker=tr,
            layout=layout,
            parse_fn=lambda _img, _u, pt=page_type: (CommonFrameParse(page_type=pt), None),
        )
        r = sc_zero.scan_turn()
        assert r.status == expected_status
        assert r.taps_performed == 0
        assert spy_zero.taps == []
        if page_type == "transition":
            assert tr.state.last_page == "home"  # transition must NOT mutate RunState!

    # 4) Turn rollover mid-scan aborts cleanly (aborted_turn_changed)
    turn_state = {"tab": "speed", "seq": 1, "turn": 12}
    init_spd = _make_packet(1, _draw_tab_canvas(layout, "speed", 1))
    sess_roll = _FakeBurstSession(
        [init_spd],
        on_wait=lambda _a, _t: _make_packet(
            turn_state.__setitem__("seq", turn_state["seq"] + 1) or turn_state["seq"],
            _draw_tab_canvas(layout, turn_state["tab"], 2),
        ),
    )

    def _roll_tap(x: int, _y: int, _r: Any) -> None:
        turn_state["tab"] = tab_by_x[x]
        turn_state["turn"] = 13

    tr_roll = StateTracker(scenario="larc")
    sc_roll = FastTurnScanner(
        session=sess_roll,  # type: ignore[arg-type]
        touch=_FakeTouchSpy(_roll_tap),  # type: ignore[arg-type]
        ocr=object(),  # type: ignore[arg-type]
        tracker=tr_roll,
        layout=layout,
        parse_fn=lambda img, _u: (_make_training_parse(detect_tab_chevron_highlight(img, layout) or "speed", turn=turn_state["turn"]), None),
    )
    res_roll = sc_roll.scan_turn()
    assert res_roll.status == "aborted_turn_changed"

    # 5) Mid-animation transient frame (chevron=None + value_changed, then unknown tab) must NOT abort prematurely
    anim_seq = {"i": 0}
    blank_changed = Image.fromarray(np.full((1280, 720, 3), 180, dtype=np.uint8), mode="RGB")
    sta_canvas = _draw_tab_canvas(layout, "stamina", 2)
    anim_frames = [
        blank_changed,  # 1st frame: chevron=None + changed (must NOT parse yet!)
        sta_canvas,     # 2nd frame: stamina chevron -> stable=1
        sta_canvas,     # 3rd frame: stamina chevron -> stable=2 -> parses! (1st parse returns selected_training=None)
        sta_canvas,     # 4th frame: stamina chevron -> stable=1
        sta_canvas,     # 5th frame: stamina chevron -> stable=2 -> parses stamina -> OK!
    ]
    parse_calls = {"n": 0}

    def _anim_wait(after_seq: int, _t: float) -> FramePacket:
        idx = min(anim_seq["i"], len(anim_frames) - 1)
        anim_seq["i"] += 1
        return _make_packet(after_seq + 1, anim_frames[idx])

    def _anim_parse(img: Image.Image, _u: bool):
        parse_calls["n"] += 1
        if parse_calls["n"] == 1:
            return (_make_training_parse("speed", turn=12), None)
        if parse_calls["n"] == 2:
            # Transient mid-animation unknown tab must keep polling, NOT abort!
            bad = _make_training_parse("speed", turn=12)
            bad.training["selected_training"] = None
            return (bad, None)
        return (_make_training_parse("stamina", turn=12), None)

    spy_anim = _FakeTouchSpy(lambda *_a: None)
    tr_anim = StateTracker(scenario="larc")
    sc_anim = FastTurnScanner(
        session=_FakeBurstSession([_make_packet(1, _draw_tab_canvas(layout, "speed", 1))], on_wait=_anim_wait),  # type: ignore[arg-type]
        touch=spy_anim,  # type: ignore[arg-type]
        ocr=object(),  # type: ignore[arg-type]
        tracker=tr_anim,
        layout=layout,
        switch_timeout_s=0.45,
        parse_fn=_anim_parse,
    )
    res_anim = sc_anim.scan_turn()
    assert res_anim.status in ("ok", "aborted_tab_mismatch")
    assert "stamina" in res_anim.scanned_tabs
    assert parse_calls["n"] >= 3  # skipped premature blank frame, survived transient None tab!

    # 6) Animated 3D center & bottom shimmer (MAD >> 0.8) must NOT block tab stability on HUD bands
    def _animated_tab_canvas(tab: str, seed: int, anim_offset: int) -> Image.Image:
        img = _draw_tab_canvas(layout, tab, seed)
        arr = np.asarray(img).copy()
        # Simulate lively 3D Uma idle motion in y=290..720 and sparkle shimmer in y=930..1080
        arr[290:720, 120:540] = (anim_offset * 37) % 250
        arr[930:1080, :] = (anim_offset * 53) % 250
        return Image.fromarray(arr, mode="RGB")

    shimmer_state = {"tab": "speed", "seq": 1, "frame_i": 0}
    shimmer_init = _make_packet(1, _animated_tab_canvas("speed", 1, 0))

    def _shimmer_tap(x: int, _y: int, _r: Any) -> None:
        shimmer_state["tab"] = tab_by_x[x]

    def _shimmer_wait(after_seq: int, _t: float) -> FramePacket:
        shimmer_state["seq"] += 1
        shimmer_state["frame_i"] += 1
        t = shimmer_state["tab"]
        seed = ("speed", "stamina", "power", "guts", "wit").index(t) + 1
        return _make_packet(shimmer_state["seq"], _animated_tab_canvas(t, seed, shimmer_state["frame_i"]))

    sc_shimmer = FastTurnScanner(
        session=_FakeBurstSession([shimmer_init], on_wait=_shimmer_wait),  # type: ignore[arg-type]
        touch=_FakeTouchSpy(_shimmer_tap),  # type: ignore[arg-type]
        ocr=object(),  # type: ignore[arg-type]
        tracker=StateTracker(scenario="larc"),
        layout=layout,
        switch_timeout_s=0.75,
        parse_fn=lambda img, _u: (_make_training_parse(detect_tab_chevron_highlight(img, layout) or "speed", turn=12), None),
    )
    res_shimmer = sc_shimmer.scan_turn()
    assert res_shimmer.status == "ok"
    assert set(res_shimmer.scanned_tabs) == {"speed", "stamina", "power", "guts", "wit"}

    # Timeout diagnostic string is populated on aborted_tab_mismatch
    assert scanner_to.last_timeout_diag != ""
    assert "target=" in scanner_to.last_timeout_diag

    # 7) Wildly animated 3D Uma & track directly behind deltas (MAD 25..60!) and guts banner dust (MAD ~3)
    # must NEVER block FastTurnScanner once chevron flips and banner snaps!
    def _sprinting_uma_canvas(tab: str, seed: int, step: int) -> Image.Image:
        img = _draw_tab_canvas(layout, tab, seed)
        arr = np.asarray(img).copy()
        # Simulate sprinting 3D Uma & track directly behind deltas (y=736..838 -> MAD ~30..60!)
        arr[736:838, 16:712] = ((step * 61) % 240)
        # Simulate guts track dust crossing behind banner slightly (MAD ~3)
        if tab == "guts":
            bx0, by0, bx1, by1 = layout["training"]["facility_banner"]
            arr[by0:by1, bx0:bx1] = np.clip(
                arr[by0:by1, bx0:bx1].astype(np.int16) + (3 if step % 2 == 0 else 0),
                0,
                255,
            ).astype(np.uint8)
        # Simulate subtle stats bar shimmer (~1.2 < 2.2)
        arr[850:908, 64:694] = 100 + (step % 2)
        return Image.fromarray(arr, mode="RGB")

    df_state = {"tab": "speed", "seq": 1, "step": 0}
    df_init = _make_packet(1, _sprinting_uma_canvas("speed", 1, 0))
    sc_df = FastTurnScanner(
        session=_FakeBurstSession(
            [df_init],
            on_wait=lambda _a, _t: (
                df_state.__setitem__("seq", df_state["seq"] + 1)
                or df_state.__setitem__("step", df_state["step"] + 1)
                or _make_packet(df_state["seq"], _sprinting_uma_canvas(df_state["tab"], ("speed", "stamina", "power", "guts", "wit").index(df_state["tab"]) + 1, df_state["step"]))
            ),
        ),  # type: ignore[arg-type]
        touch=_FakeTouchSpy(lambda x, _y, _r: df_state.__setitem__("tab", tab_by_x[x])),  # type: ignore[arg-type]
        ocr=object(),  # type: ignore[arg-type]
        tracker=StateTracker(scenario="larc"),
        layout=layout,
        switch_timeout_s=0.90,
        parse_fn=lambda img, _u: (_make_training_parse(detect_tab_chevron_highlight(img, layout) or "speed", turn=12), None),
    )
    res_df = sc_df.scan_turn()
    assert res_df.status == "ok"
    assert set(res_df.scanned_tabs) == {"speed", "stamina", "power", "guts", "wit"}

    # 8) Two-stage tab switch: chevron flips AND deltas move immediately, banner stays stale for 2 frames before snapping
    stage_idx = {"i": 0}
    old_b1 = np.asarray(_draw_tab_canvas(layout, "stamina", 1)).copy()
    old_b1[736:838, 16:712] = 190  # value_changed=True via sprinting track while banner is STILL stale!
    old_b2 = old_b1.copy()
    old_b2[736:838, 16:712] = 190  # even if deltas stayed static, banner_changed=False must block premature OCR!
    new_banner_new_chev = _draw_tab_canvas(layout, "stamina", 2)  # snapped stamina banner
    stage_frames = [
        Image.fromarray(old_b1, mode="RGB"),
        Image.fromarray(old_b2, mode="RGB"),
        new_banner_new_chev,
        new_banner_new_chev,
    ]
    stage_parses: list[str] = []

    def _stage_parse(img: Image.Image, _u: bool):
        bx0, by0, bx1, by1 = layout["training"]["facility_banner"]
        r_val = int(np.asarray(img)[by0 + 2, bx0 + 2, 0])
        tab = "speed" if r_val == 40 else "stamina"
        stage_parses.append(tab)
        return (_make_training_parse(tab, turn=12), None)

    def _stage_wait(after_seq: int, _t: float) -> FramePacket:
        idx = min(stage_idx["i"], len(stage_frames) - 1)
        stage_idx["i"] += 1
        return _make_packet(after_seq + 1, stage_frames[idx])

    sc_stage = FastTurnScanner(
        session=_FakeBurstSession([_make_packet(1, _draw_tab_canvas(layout, "speed", 1))], on_wait=_stage_wait),  # type: ignore[arg-type]
        touch=_FakeTouchSpy(lambda *_a: None),  # type: ignore[arg-type]
        ocr=object(),  # type: ignore[arg-type]
        tracker=StateTracker(scenario="larc"),
        layout=layout,
        switch_timeout_s=0.90,
        post_chevron_settle_s=0.50,
        parse_fn=_stage_parse,
    )
    res_stage = sc_stage.scan_turn()
    assert "stamina" in res_stage.scanned_tabs
    assert stage_parses[:2] == ["speed", "stamina"]  # NEVER wasted an OCR call on the stale banner!


def test_fast_turn_scanner_capture_first_parse_after_and_skip_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    from client.vision.larc_parser import LarcTrainingState

    layout = load_layout("720x1280_larc.json")
    centers_x = [int(v) for v in layout["training"]["button_centers_x"]]
    tab_by_x = {centers_x[i]: name for i, name in enumerate(("speed", "stamina", "power", "guts", "wit"))}

    # 1) All 4 taps finish BEFORE parse_frame runs; Tabs 2..5 pass skip flags & preserve Tab 1 turn/stats/larc_extra
    timeline: list[str] = []
    parse_kwargs_seen: list[dict[str, Any]] = []
    larc_kwargs_seen: list[dict[str, Any]] = []

    state = {"tab": "power", "seq": 1}
    init_pkt = _make_packet(1, _draw_tab_canvas(layout, "power", 3))

    def _tap_cb(x: int, _y: int, _r: Any) -> None:
        tab = tab_by_x[x]
        timeline.append(f"tap:{tab}")
        state["tab"] = tab

    def _wait_cb(_after: int, _t: float) -> FramePacket:
        state["seq"] += 1
        t = state["tab"]
        seed = ("speed", "stamina", "power", "guts", "wit").index(t) + 1
        return _make_packet(state["seq"], _draw_tab_canvas(layout, t, seed))

    def _fake_classify(_img: Image.Image) -> str:
        timeline.append("classify")
        return "training"

    def _fake_parse_frame(img: Image.Image, **kwargs: Any) -> CommonFrameParse:
        tab = detect_tab_chevron_highlight(img, layout) or "speed"
        timeline.append(f"parse:{tab}")
        parse_kwargs_seen.append(dict(kwargs))
        skip_hdr = bool(kwargs.get("skip_header"))
        skip_st = bool(kwargs.get("skip_stats"))
        tabs = ("speed", "stamina", "power", "guts", "wit")
        if tab == "speed" or tab not in tabs:
            d = [10, 0, 5, 0, 0, 8]
        else:
            d = [0, 0, 0, 0, 0, 8]
            d[tabs.index(tab)] = 10
        return CommonFrameParse(
            page_type="training",
            header={} if skip_hdr else {"date_text": "经典级 1月上半月", "turn": 24, "turns_left": 12, "energy_pct": 65.0, "mood": 5},
            training={
                "selected_training": tab,
                "facility_level": 2,
                "stats": [] if skip_st else [510, 420, 480, 390, 405],
                "stat_caps": [] if skip_st else [1500, 1450, 1450, 1400, 1450],
                "skill_pt": None if skip_st else 388,
                "deltas": d,
                "fail_rate_pct": 0,
                "portraits": [],
            },
        )

    def _fake_larc(_img: Image.Image, **kwargs: Any) -> LarcTrainingState:
        larc_kwargs_seen.append(dict(kwargs))
        skip_ts = bool(kwargs.get("skip_turn_static"))
        if skip_ts:
            return LarcTrainingState(
                calibrated=True,
                turn_static_skipped=True,
                portrait_charges=[2],
            )
        return LarcTrainingState(
            calibrated=True,
            turn_static_skipped=False,
            expectation_pct=88.5,
            aptitude_pt=450,
            ss_persons_count=3,
            portrait_charges=[1],
        )

    monkeypatch.setattr("client.core.fast_scanner.parse_frame", _fake_parse_frame)
    monkeypatch.setattr("client.core.fast_scanner.parse_larc_overlay", _fake_larc)

    # Pre-seed previous turn's stale scanned_tabs (turn=23, all 5 tabs scanned!) to ensure Turn 24 still sweeps all 4!
    tracker = StateTracker(scenario="larc")
    tracker.state.turn = 23
    tracker.state.scanned_tabs = ["speed", "stamina", "power", "guts", "wit"]
    spy = _FakeTouchSpy(_tap_cb)
    scanner = FastTurnScanner(
        session=_FakeBurstSession([init_pkt], on_wait=_wait_cb),  # type: ignore[arg-type]
        touch=spy,  # type: ignore[arg-type]
        ocr=object(),  # type: ignore[arg-type]
        tracker=tracker,
        layout=layout,
        classify_page_fn=_fake_classify,
    )
    res = scanner.scan_turn()
    assert res.status == "ok"
    assert res.taps_performed == 4
    assert all(int(t[0]) != centers_x[2] for t in spy.taps)  # NEVER tapped selected "power"!
    assert set(res.scanned_tabs) == {"speed", "stamina", "power", "guts", "wit"}

    # Strict ordering: ALL 4 taps occur BEFORE any parse_frame call!
    tap_indices = [i for i, e in enumerate(timeline) if e.startswith("tap:")]
    parse_indices = [i for i, e in enumerate(timeline) if e.startswith("parse:")]
    assert len(tap_indices) == 4 and len(parse_indices) == 5
    assert max(tap_indices) < min(parse_indices)

    # Tab 1 full, Tabs 2..5 use skip flags
    assert parse_kwargs_seen[0]["known_page_type"] == "training"
    assert parse_kwargs_seen[0]["skip_header"] is False
    assert parse_kwargs_seen[0]["skip_stats"] is False
    assert larc_kwargs_seen[0]["skip_turn_static"] is False
    for kw in parse_kwargs_seen[1:]:
        assert kw["known_page_type"] == "training"
        assert kw["skip_header"] is True
        assert kw["skip_stats"] is True
        assert kw["known_selected_training"] in ("speed", "stamina", "guts", "wit")
    for lkw in larc_kwargs_seen[1:]:
        assert lkw["skip_turn_static"] is True

    # Tab 1 turn/header/stats/larc_extra preserved; per-tab charges recorded on all 5
    assert tracker.state.turn == 24
    assert tracker.state.stats == [510, 420, 480, 390, 405]
    assert tracker.state.skill_pt == 388
    assert tracker.state.larc_extra["expectation_pct"] == pytest.approx(88.5)
    assert tracker.state.larc_extra["aptitude_pt"] == 450
    assert tracker.state.larc_extra["ss_persons_count"] == 3
    assert tracker.state.observed_tab_charges["power"] == [1]
    assert tracker.state.observed_tab_charges["speed"] == [2]

    # 2) Mid-sweep sudden event popup (no chevron + changed) aborts immediately with ZERO further taps
    event_img = Image.fromarray(np.full((1280, 720, 3), 240, dtype=np.uint8), mode="RGB")
    ev_calls = {"classify": 0, "seq": 1}

    def _ev_classify(_img: Image.Image) -> str:
        ev_calls["classify"] += 1
        return "training" if ev_calls["classify"] == 1 else "event"

    monkeypatch.setattr(
        "client.core.fast_scanner.parse_frame",
        lambda _img, **kw: CommonFrameParse(page_type="event", event={"event_title": "突发事件"}),
    )
    spy_ev = _FakeTouchSpy(lambda *_a: None)
    tr_ev = StateTracker(scenario="larc")
    sc_ev = FastTurnScanner(
        session=_FakeBurstSession(
            [_make_packet(1, _draw_tab_canvas(layout, "speed", 1))],
            on_wait=lambda _a, _t: (
                ev_calls.__setitem__("seq", ev_calls["seq"] + 1)
                or _make_packet(ev_calls["seq"], event_img)
            ),
        ),  # type: ignore[arg-type]
        touch=spy_ev,  # type: ignore[arg-type]
        ocr=object(),  # type: ignore[arg-type]
        tracker=tr_ev,
        layout=layout,
        classify_page_fn=_ev_classify,
    )
    res_ev = sc_ev.scan_turn()
    assert res_ev.status == "aborted_on_event"
    assert res_ev.taps_performed == 1
    assert len(spy_ev.taps) == 1
    assert tr_ev.state.last_page == "event"


def test_frame_stability_watcher_mad_debounce() -> None:
    watcher = FrameStabilityWatcher(
        motion_mad_threshold=3.5,
        stable_mad_threshold=0.8,
        stable_frames_required=2,
    )
    base = np.full((320, 180, 3), 100, dtype=np.uint8)
    moved = np.full((320, 180, 3), 110, dtype=np.uint8)  # MAD = 10 > 3.5
    jitter = np.full((320, 180, 3), 112, dtype=np.uint8)  # MAD = 2 in [0.8, 3.5]
    assert to_watcher_gray(base).shape == (320, 180)
    assert compute_frame_mad(to_watcher_gray(base), to_watcher_gray(moved)) == pytest.approx(10.0)

    # First baseline + static frames never trigger
    assert watcher.feed_image(base, seq=1) is False
    assert watcher.feed_image(base, seq=2) is False
    # Motion frame arms watcher
    assert watcher.feed_image(moved, seq=3) is False
    # 1st stable frame -> still waiting for 2nd consecutive stable frame
    assert watcher.feed_image(moved, seq=4) is False
    # Jitter resets consecutive stable counter!
    assert watcher.feed_image(jitter, seq=5) is False
    assert watcher.feed_image(jitter, seq=6) is False  # 1st stable after jitter
    assert watcher.feed_image(jitter, seq=7) is True   # 2nd stable -> TRIGGER!
    assert watcher.trigger_count == 1
    # Subsequent identical frames must not re-trigger
    assert watcher.feed_image(jitter, seq=8) is False

    # Live LDPlayer recording regression: opaque header+stats + discrete chevron ignores
    # sprinting 3D Uma behind deltas (MAD 40..66!) and guts banner dust (MAD ~3)!
    layout_larc = load_layout("720x1280_larc.json")
    hud_watcher = FrameStabilityWatcher(
        layout=layout_larc,
        motion_mad_threshold=3.5,
        stable_mad_threshold=0.8,
        stable_frames_required=2,
        trigger_on_first_frame=True,
    )
    hud_boxes = build_hud_watcher_boxes(layout_larc)
    assert [name for name, _ in hud_boxes] == ["header", "stats"]

    def _hud_scene(tab: str, anim_val: int, hdr_val: int = 100, stats_val: int = 100) -> np.ndarray:
        seed = ("speed", "stamina", "power", "guts", "wit").index(tab) + 1
        frame = np.asarray(_draw_tab_canvas(layout_larc, tab, seed)).copy()
        frame[0:185, :] = hdr_val            # opaque header
        frame[290:720, :] = anim_val         # 3D center animation
        frame[736:838, :] = (anim_val * 2) % 255  # sprinting track directly behind deltas (MAD >> 30!)
        frame[850:908, 64:694] = stats_val   # nearly opaque stats bar
        frame[930:1080, :] = anim_val        # bottom particles/shimmer
        return frame

    # trigger_on_first_frame immediately fires once for initial screen sync
    assert hud_watcher.feed_image(_hud_scene("speed", 10), seq=1) is True
    # Wild 3D sprint behind center + deltas + banner must NOT arm motion or block stability
    assert hud_watcher.feed_image(_hud_scene("speed", 60), seq=2) is False
    assert hud_watcher.last_max_band_mad < 0.8
    # Discrete chevron tab switch arms motion even if header stayed identical!
    assert hud_watcher.feed_image(_hud_scene("stamina", 120), seq=3) is False
    # Two consecutive frames with opaque header < 0.8 and stats ~1.0 (< 2.2) while deltas sprint wildly -> TRIGGERS!
    assert hud_watcher.feed_image(_hud_scene("stamina", 180, stats_val=101), seq=4) is False
    assert hud_watcher.feed_image(_hud_scene("stamina", 240, stats_val=100), seq=5) is True
    assert hud_watcher.trigger_count == 2
    assert compute_hud_band_mads(to_watcher_gray(_hud_scene("stamina", 10)), to_watcher_gray(_hud_scene("stamina", 90)), hud_boxes)["header"] == 0.0

    # Header MAD > 3.5 (e.g. home/event/training transition without chevron) also arms motion cleanly
    assert hud_watcher.feed_image(_hud_scene("stamina", 10, hdr_val=140), seq=6) is False
    assert hud_watcher.feed_image(_hud_scene("stamina", 50, hdr_val=140, stats_val=101), seq=7) is False
    assert hud_watcher.feed_image(_hud_scene("stamina", 90, hdr_val=140, stats_val=100), seq=8) is True

    # Skipping frames while scan_lock is held must refresh _prev_gray & _prev_chevron so post-F6 doesn't re-trigger
    lock = threading.Lock()
    lock.acquire()
    seq_packets = [
        _make_packet(1, Image.fromarray(_hud_scene("speed", 10, hdr_val=100), mode="RGB")),
        _make_packet(2, Image.fromarray(_hud_scene("wit", 10, hdr_val=200), mode="RGB")),  # mid-F6 tab switch
        _make_packet(3, Image.fromarray(_hud_scene("wit", 10, hdr_val=200), mode="RGB")),  # post-F6 frame
        _make_packet(4, Image.fromarray(_hud_scene("wit", 10, hdr_val=200), mode="RGB")),
    ]
    fired: list[int] = []
    idx_box = {"i": 0}

    class _LockSess:
        latest_seq = 0
        fps = 4.0

        def set_mode(self, *_a: Any, **_kw: Any) -> None:
            return None

        def start(self) -> None:
            return None

        def wait_for_frame(self, after_seq: int, timeout_s: float = 0.25) -> FramePacket | None:
            if idx_box["i"] >= len(seq_packets):
                time.sleep(0.01)
                return None
            pkt = seq_packets[idx_box["i"]]
            idx_box["i"] += 1
            if pkt.seq == 3 and lock.locked():
                lock.release()
            return pkt

    lw = FrameStabilityWatcher(
        session=_LockSess(),  # type: ignore[arg-type]
        scan_lock=lock,
        layout=layout_larc,
        on_stable_frame=lambda p: fired.append(p.seq),
    )
    lw.start()
    deadline = time.monotonic() + 1.0
    while idx_box["i"] < len(seq_packets) and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.05)
    lw.stop()
    assert fired == []


# ── workers.py Coordinate Scaling + main_window.py Auto-Watch & Cleanup ────────────────────────────


def test_workers_reuse_persistent_session_and_unmap_non_720_coords(monkeypatch: pytest.MonkeyPatch) -> None:
    ld_dev = EmulatorDevice("ldplayer:0", "ldplayer", "LD", 0, "127.0.0.1:5555", "a", "450x800", "", "", True, "device", top_hwnd=1, render_hwnd=2, recommended_backend="ldplayer")
    raw_non720 = _textured_rgb(450, 800, seed=9)
    backend = _SequenceBackend([Image.fromarray(raw_non720, mode="RGB")])
    sess = PersistentCaptureSession(backend, register_atexit=False)

    tapped_rects: list[ContentRect | None] = []
    long_pressed_rects: list[ContentRect | None] = []

    class _TouchFake:
        _closed = False

        def tap_canvas(self, _x: float, _y: float, rect: ContentRect | None = None, **_kw: Any) -> tuple[int, int]:
            tapped_rects.append(rect)
            return (1, 1)

        def long_press_canvas(self, _x: float, _y: float, _d: int = 650, rect: ContentRect | None = None, **_kw: Any) -> tuple[int, int]:
            long_pressed_rects.append(rect)
            return (1, 1)

        def close(self) -> None:
            self._closed = True

    pool = DeviceSessionPool(register_atexit=False)
    touch_fake = _TouchFake()
    pool.capture_session = sess
    pool.touch_client = touch_fake  # type: ignore[assignment]
    pool._device_id = ld_dev.device_id
    pool._capture_backend_key = "auto"
    pool._touch_backend_key = "maatouch"

    # Patch formation scanner to invoke both tap_fn and long_press_fn once
    def _fake_formation_hybrid(*, grab_fn: Any, tap_fn: Any, long_press_fn: Any, **_kw: Any):
        from client.vision.formation_parser import FormationParseResult

        im = grab_fn()
        assert im.size == CANVAS_SIZE
        tap_fn(360, 1180)
        long_press_fn(100, 700, 650)
        return FormationParseResult(is_formation_page=True)

    monkeypatch.setattr("client.ui.workers.scan_formation_hybrid", _fake_formation_hybrid)
    fmt = scan_formation_task(
        device=ld_dev,
        capture_backend="auto",
        scan_mode="auto_5tab",
        ocr=object(),  # type: ignore[arg-type]
        session_pool=pool,
        allow_tap_detail=True,
    )
    assert fmt.is_formation_page is True
    assert tapped_rects == [ContentRect.identity(450, 800)]
    assert long_pressed_rects == [ContentRect.identity(450, 800)]
    assert sess.is_closed is False  # pool keeps session alive across scans!

    # scan_and_infer_task reuses the exact same session and uses FastTurnScanner with rect scaling
    monkeypatch.setattr("client.core.fast_scanner.classify_page", lambda *_a, **_kw: "event")
    monkeypatch.setattr(
        "client.core.fast_scanner.parse_frame",
        lambda _img, **_kw: CommonFrameParse(page_type="event", event={"event_title": "Test"}),
    )
    outcome = scan_and_infer_task(
        device=ld_dev,
        capture_backend="auto",
        scan_mode="auto_5tab",
        ocr=object(),  # type: ignore[arg-type]
        tracker=StateTracker(scenario="larc"),
        tracker_lock=threading.RLock(),
        goal={"mode": "rating"},
        search_config={"max_simulations": 0},
        engine_url=None,
        session_pool=pool,
        use_core_vision=False,
    )
    assert outcome.mode == "event"
    assert sess.is_closed is False
    pool.close()
    assert sess.is_closed is True
    assert touch_fake._closed is True


def test_main_window_auto_watch_toggle_and_close_cleanup(qt_app: QApplication, tmp_path: Path) -> None:
    store = PresetStore(presets_path=tmp_path / "p.json", session_path=tmp_path / "s.json")
    win = UmaOverlayWindow(
        config_store=store,
        auto_start_engine=False,
        auto_discover_devices=False,
    )
    closed_flag = {"called": False}
    orig_close = win._session_pool.close

    def _spy_close() -> None:
        closed_flag["called"] = True
        orig_close()

    win._session_pool.close = _spy_close  # type: ignore[method-assign]
    try:
        win.show()
        qt_app.processEvents()
        assert win.auto_watch_cb.text() == "自动跟随"
        assert "监屏关闭" in win.auto_watch_status_lbl.text()
        assert win.backend_badge.text() == "捕: -- · 触: --"

        # Active backend readout reflects LDPlayer TheRender + MaaTouch
        win.apply_device_list([
            EmulatorDevice("ldplayer:0", "ldplayer", "LD", 0, "127.0.0.1:5555", "a", "720x1280", "", "", True, "device", top_hwnd=1, render_hwnd=2, recommended_backend="ldplayer")
        ])
        qt_app.processEvents()
        assert win.backend_badge.text() == "捕: TheRender · 触: MaaTouch"
        assert describe_active_backends(
            EmulatorDevice("mumu:0", "mumu", "MuMu", 0, "127.0.0.1:16384", "b", "720x1280", "", "", True, "device", mumu_install_dir="C:/MuMu", mumu_ipc_dll="C:/MuMu/ipc.dll", recommended_backend="mumu_ipc"),
            "auto",
        ) == "捕: MuMu IPC · 触: MuMu IPC"

        # Auto-Watch finish callback shows timestamp & page/tab status AND refreshes summary on home/detail
        from client.ui.workers import InferOutcome

        home_tr = StateTracker(scenario="larc")
        home_tr.state.last_page = "home"
        home_tr.state.turn = 9
        home_tr.state.stats = [333, 222, 444, 111, 555]
        home_tr.state.skill_pt = 777
        win._on_auto_watch_finished(
            win._latest_lane_gen.get("infer", 0),
            InferOutcome(mode="none", state_snapshot=home_tr.state),
        )
        assert "已跟随" in win.auto_watch_status_lbl.text()
        assert "主界面" in win.auto_watch_status_lbl.text()
        assert "T9" in win.state_line1_lbl.text()
        assert "333" in win.state_line2_lbl.text()
        assert win.drawer.manual_tab.turn_spin.value() == 9
        assert callable(ensure_dpi_aware)

        # Toggling without device shows notice & reverts cleanly
        win.device_combo.clear()
        win.device_combo.addItem("(none)", None)
        win.auto_watch_cb.setChecked(True)
        qt_app.processEvents()
        assert win.auto_watch_cb.isChecked() is False
        assert win.notice_banner.isVisible() is True

        # Auto-Watch must NOT clobber an in-flight reinfer_task while reinfer_btn is disabled
        submitted: list[Any] = []
        win._auto_watch_enabled = True
        win.reinfer_btn.setEnabled(False)
        win._submit_worker = lambda *a, **kw: submitted.append((a, kw)) or 99  # type: ignore[method-assign]
        pkt = _make_packet(1, Image.fromarray(_textured_rgb(720, 1280, seed=5), mode="RGB"))
        win._handle_auto_watch_frame(pkt)
        assert submitted == []
        win.reinfer_btn.setEnabled(True)
    finally:
        win.close()
        qt_app.processEvents()
    assert closed_flag["called"] is True


# ── Offline Frame Collector Tests ──────────────────────────────────────────────────────────────────


def test_collect_frames_mad_stability_and_dedupe(tmp_path: Path) -> None:
    assert ".gemini" in str(default_output_dir("uaf"))
    assert default_output_dir("uaf").parts[-2:] == ("raw", "uaf")

    out_dir = tmp_path / "raw_uaf"
    collector = FrameCollector(output_dir=out_dir, scenario="uaf", dedupe_mad_threshold=2.0)

    img_a = Image.fromarray(_textured_rgb(720, 1280, seed=11), mode="RGB")
    img_b = Image.fromarray(_textured_rgb(720, 1280, seed=22), mode="RGB")

    # First frame saved immediately
    p1 = collector.consider_frame(_make_packet(1, img_a))
    assert p1 is not None and p1.is_file()
    assert Image.open(p1).size == CANVAS_SIZE

    # Motion to B -> 2 stable frames -> saved
    assert collector.consider_frame(_make_packet(2, img_b)) is None
    assert collector.consider_frame(_make_packet(3, img_b)) is None
    p2 = collector.consider_frame(_make_packet(4, img_b))
    assert p2 is not None and p2.is_file()

    # Returning to A -> motion + 2 stable -> skipped as duplicate!
    assert collector.consider_frame(_make_packet(5, img_a)) is None
    assert collector.consider_frame(_make_packet(6, img_a)) is None
    assert collector.consider_frame(_make_packet(7, img_a)) is None
    assert collector.saved_count == 2
    assert collector.skipped_duplicate_count == 1

    manifest_lines = (out_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(manifest_lines) == 2
    meta0 = json.loads(manifest_lines[0])
    assert meta0["scenario"] == "uaf"
    assert meta0["raw_size"] == [720, 1280]
