"""Unit tests for universal 4-tier auto-probing capture, MuMu v5/v6 multi-dir, ADB raw, WGC crop, ldopengl, and honest UI status."""

from __future__ import annotations

import ctypes
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from client.device.adb import Adb, AdbError, parse_screencap_raw
from client.device.capture import (
    AdbScreencapCapture,
    AutoProbingCapture,
    CaptureBackend,
    CaptureError,
    LdOpenGlCaptureBackend,
    LdPlayerCapture,
    MuMuIpcCapture,
    PersistentCaptureSession,
    WgcCapture,
    create_capture_backend,
)
from client.device.emulators import (
    EmulatorDevice,
    find_mumu_render_hwnd,
    resolve_mumu_connect_dirs,
    resolve_mumu_ipc_dll,
)
from client.device.ldopengl import (
    LdOpenGlCapture,
    LdOpenGlError,
    _extract_vtable_slots,
    parse_display_size,
)
from client.device.touch import MuMuIpcTouch, TouchError
from client.device.wgc import WgcWindowCapture, compute_child_crop_from_rects
from client.ui.main_window import (
    format_device_label,
    format_device_tooltip,
    format_friendly_backends,
)
from client.ui.workers import DeviceSessionPool, describe_active_backends


def _textured(w: int = 720, h: int = 1280, seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _black(w: int = 720, h: int = 1280) -> Image.Image:
    return Image.new("RGB", (w, h), (0, 0, 0))


class _FakeBackend(CaptureBackend):
    def __init__(self, name: str, script: list[Image.Image | Exception]) -> None:
        super().__init__()
        self.backend_name = name
        self.active_sub_backend: str = ""
        self._script = list(script)
        self.grab_calls = 0
        self.reconnect_calls = 0
        self.closed = False

    @property
    def active_backend_name(self) -> str:
        return self.active_sub_backend or self.backend_name

    def grab_raw(self) -> Image.Image:
        self.grab_calls += 1
        if not self._script:
            raise CaptureError(f"{self.backend_name} script exhausted")
        item = self._script.pop(0) if len(self._script) > 1 else self._script[0]
        if isinstance(item, Exception):
            raise item
        return item

    def reconnect(self) -> None:
        self.reconnect_calls += 1

    def close(self) -> None:
        self.closed = True


# ── ADB Raw 12-byte / 16-byte + PNG Fallback ────────────────────────────────────────────────────────


def test_parse_screencap_raw_12b_16b_and_errors() -> None:
    w, h = 4, 3
    rgba = bytes([10, 20, 30, 255] * (w * h))

    hdr12 = struct.pack("<III", w, h, 1)
    img12 = parse_screencap_raw(hdr12 + rgba)
    assert img12.size == (w, h)
    assert img12.mode == "RGB"
    assert img12.getpixel((0, 0)) == (10, 20, 30)

    hdr16 = struct.pack("<IIII", w, h, 1, 0)
    img16 = parse_screencap_raw(hdr16 + rgba)
    assert img16.size == (w, h)
    assert img16.getpixel((3, 2)) == (10, 20, 30)

    with pytest.raises(AdbError):
        parse_screencap_raw(b"bad")
    with pytest.raises(AdbError):
        parse_screencap_raw(struct.pack("<III", w, h, 2) + rgba)
    with pytest.raises(AdbError):
        parse_screencap_raw(hdr12 + rgba[:-4])


def test_adb_screencap_capture_tracks_raw_and_png_sub_backend() -> None:
    sample = _textured(32, 64, seed=1)

    class _RawAdb:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def screencap_fast(self) -> tuple[Image.Image, str]:
            return (sample, self.mode)

    cap_raw = AdbScreencapCapture("127.0.0.1:5555")
    cap_raw.adb = _RawAdb("adb_raw")  # type: ignore[assignment]
    assert cap_raw.grab_raw().size == (32, 64)
    assert cap_raw.active_backend_name == "adb_raw"

    cap_png = AdbScreencapCapture("127.0.0.1:5555")
    cap_png.adb = _RawAdb("adb_png")  # type: ignore[assignment]
    cap_png.grab_raw()
    assert cap_png.active_backend_name == "adb_png"


# ── Version-Agnostic MuMu v5/v6 Discovery & Multi-Dir Probing ──────────────────────────────────────


def test_mumu_v5_v6_wildcard_dll_and_connect_dirs(tmp_path: Path) -> None:
    for ver in ("15.0", "16.0"):
        root = tmp_path / f"CustomMuMu_{ver}"
        dll = root / "nx_device" / ver / "shell" / "sdk" / "external_renderer_ipc.dll"
        dll.parent.mkdir(parents=True)
        dll.write_bytes(b"fake")
        (root / "nx_main").mkdir(parents=True)

        resolved = resolve_mumu_ipc_dll(root)
        assert resolved == dll

        cdirs = resolve_mumu_connect_dirs(root, dll_path=dll)
        assert str(root) in cdirs
        assert str(root / "nx_device" / ver) in cdirs
        assert str(root / "nx_main") in cdirs
        assert str(root / "nx_device" / ver / "shell") in cdirs
        assert len(cdirs) == len(set(cdirs))


def test_mumu_ipc_capture_and_touch_probe_multiple_connect_dirs() -> None:
    calls: list[tuple[str, int]] = []
    valid_w, valid_h = 2, 4
    px_rgba = bytes([100, 120, 140, 255] * (valid_w * valid_h))

    class _FakeDll:
        def __init__(self, accept_dir: str) -> None:
            self.accept_dir = accept_dir
            self.disconnected: list[int] = []
            self.downs: list[tuple[int, int, int, int]] = []
            self.ups: list[tuple[int, int]] = []

        def nemu_connect(self, path: str, idx: int) -> int:
            calls.append((path, idx))
            return 42 if path == self.accept_dir else 0

        def nemu_disconnect(self, h: int) -> None:
            self.disconnected.append(h)

        def nemu_capture_display(self, _h: int, _did: int, buf_len: int, w_ptr: Any, h_ptr: Any, buf: Any) -> int:
            w_ptr._obj.value = valid_w
            h_ptr._obj.value = valid_h
            if buf_len > 0 and buf is not None:
                ctypes.memmove(buf, px_rgba, len(px_rgba))
            return 0

        def nemu_input_event_touch_down(self, h: int, did: int, x: int, y: int) -> int:
            self.downs.append((h, did, x, y))
            return 0

        def nemu_input_event_touch_up(self, h: int, did: int) -> int:
            self.ups.append((h, did))
            return 0

    cdirs = ("Z:/MuMu", "Z:/MuMu/nx_device/16.0", "Z:/MuMu/nx_main")
    dll = _FakeDll(accept_dir="Z:/MuMu/nx_device/16.0")

    cap = MuMuIpcCapture(
        install_dir="Z:/MuMu",
        instance_index=0,
        dll_path="Z:/MuMu/nx_device/16.0/shell/sdk/external_renderer_ipc.dll",
        dll_handle_override=dll,
        connect_dirs=cdirs,
    )
    img = cap.grab_raw()
    assert img.size == (valid_w, valid_h)
    assert cap.active_connect_dir == "Z:/MuMu/nx_device/16.0"
    assert [p for p, _ in calls] == ["Z:/MuMu", "Z:/MuMu/nx_device/16.0"]
    cap.close()

    calls.clear()
    touch = MuMuIpcTouch(
        install_dir="Z:/MuMu",
        instance_index=0,
        dll_path="Z:/MuMu/nx_device/16.0/shell/sdk/external_renderer_ipc.dll",
        dll_handle_override=dll,
        connect_dirs=cdirs,
        sleep_fn=lambda _s: None,
        register_atexit=False,
    )
    touch.connect()
    assert touch.active_connect_dir == "Z:/MuMu/nx_device/16.0"
    assert [p for p, _ in calls] == ["Z:/MuMu", "Z:/MuMu/nx_device/16.0"]
    touch.tap_raw(1, 2)
    assert dll.downs == [(42, 0, 1, 2)]
    assert dll.ups == [(42, 0)]
    touch.close()


# ── WGC Child Crop Geometry & DPI Scaling ───────────────────────────────────────────────────────────


def test_wgc_compute_child_crop_from_rects_with_dpi_scale() -> None:
    # Top window 1000x1400 in logical coords, frame captured at 1.5x physical DPI (1500x2100).
    crop = compute_child_crop_from_rects(
        top_rect=(100, 50, 1100, 1450),
        child_client_rect=(120, 100, 840, 1380),
        frame_size=(1500, 2100),
    )
    assert crop == (30, 75, 1110, 1995)

    # Full-window identity
    assert compute_child_crop_from_rects((0, 0, 720, 1280), (0, 0, 720, 1280), (720, 1280)) == (0, 0, 720, 1280)
    # Invalid / empty rects
    assert compute_child_crop_from_rects((0, 0, 0, 1280), (0, 0, 720, 1280), (720, 1280)) is None


def test_wgc_warm_grab_reuses_last_frame_immediately() -> None:
    import time

    cached = _textured(32, 64, seed=51)

    class _FakeUser32:
        def IsWindow(self, _hwnd: Any) -> int:  # noqa: N802
            return 1

        def IsIconic(self, _hwnd: Any) -> int:  # noqa: N802
            return 0

    cap = WgcWindowCapture(top_hwnd=1234)
    cap._user32 = _FakeUser32()
    cap._last_img = cached
    cap._ensure_initialized = lambda: None  # type: ignore[method-assign]
    cap._try_get_next_frame = lambda: None  # type: ignore[method-assign]

    t0 = time.monotonic()
    out = cap.grab_rgb(timeout_s=1.0, warm_timeout_s=0.0)
    elapsed = time.monotonic() - t0
    assert out == cached
    assert out is not cached
    assert elapsed < 0.2


# ── LDPlayer Native OpenGL Wrapper Safety ───────────────────────────────────────────────────────────


def test_ldopengl_capture_vtable_safety_and_errors() -> None:
    assert parse_display_size("720x1280") == (720, 1280)
    assert parse_display_size("invalid") is None
    assert parse_display_size("0x1280") is None

    w, h = 4, 2
    bgr = (ctypes.c_ubyte * (w * h * 3))()
    # Bottom row in BGR24 = (255, 0, 0) -> RGB (0, 0, 255); top row after flip_y = row h-1
    for px in range(w):
        idx = px * 3
        bgr[idx : idx + 3] = [255, 0, 0]  # bottom row (blue)
        idx_top = (w + px) * 3
        bgr[idx_top : idx_top + 3] = [0, 0, 255]  # top row (red)
    buf_addr = ctypes.addressof(bgr)
    released = {"count": 0}

    class _FakeDll:
        def CreateScreenShotInstance(self, _index: int, _pid: int) -> int:  # noqa: N802
            return 999

    def _vtable(_inst: int):
        return (lambda _p: buf_addr, lambda _p: released.__setitem__("count", released["count"] + 1))

    cap = LdOpenGlCapture(
        "Z:/LD/ldopengl64.dll",
        index=0,
        pid=1234,
        width=w,
        height=h,
        flip_y=True,
        dll_loader=lambda _p: _FakeDll(),
        vtable_reader=_vtable,
        memory_validator=lambda _ptr, n: n == w * h * 3,
    )
    img = cap.grab_rgb()
    assert img.size == (w, h)
    assert img.getpixel((0, 0)) == (255, 0, 0)  # flipped bottom-to-top!
    assert img.getpixel((0, 1)) == (0, 0, 255)
    cap.close()
    cap.close()  # idempotent release
    assert released["count"] == 1

    # Unreadable memory guard must raise before string_at
    bad_cap = LdOpenGlCapture(
        "Z:/LD/ldopengl64.dll",
        index=0,
        pid=1234,
        width=w,
        height=h,
        dll_loader=lambda _p: _FakeDll(),
        vtable_reader=_vtable,
        memory_validator=lambda _ptr, _n: False,
    )
    with pytest.raises(LdOpenGlError, match="unreadable"):
        bad_cap.grab_rgb()
    bad_cap.close()


# ── AutoProbingCapture 4-Tier Cascade & Self-Healing ────────────────────────────────────────────────


def test_auto_probing_cascade_black_frames_and_minimized_temp_adb() -> None:
    good_wgc = _textured(720, 1280, seed=10)
    good_gdi = _textured(720, 1280, seed=11)
    good_adb = _textured(720, 1280, seed=12)
    minimized_flag = {"min": False}

    l1_gl = _FakeBackend("ldopengl", [CaptureError("dll missing")])
    l2_wgc = _FakeBackend("wgc", [_black(), good_wgc, _black(), _black()])
    l3_gdi = _FakeBackend("ldplayer", [good_gdi])
    l4_adb = _FakeBackend("adb", [good_adb])
    l4_adb.active_sub_backend = "adb_raw"  # type: ignore[attr-defined]

    auto = AutoProbingCapture(
        [l1_gl, l2_wgc, l3_gdi, l4_adb],
        top_hwnd=100,
        is_minimized_fn=lambda _h: minimized_flag["min"],
    )

    # First probe skips L1 error + L2 black -> locks onto L3 (ldplayer GDI)
    f1 = auto.grab_raw()
    assert f1 == good_gdi
    assert auto.active_backend_name == "ldplayer"
    assert auto.is_degraded is False
    assert len(auto.probe_log) == 2

    # Minimized -> temporarily borrows ADB (degraded=True), WITHOUT killing L3!
    minimized_flag["min"] = True
    f2 = auto.grab_raw()
    assert f2 == good_adb
    assert auto.active_backend_name == "adb_raw"
    assert auto.is_degraded is True

    # Restored -> seamlessly returns to fast L3 (degraded=False)!
    minimized_flag["min"] = False
    f3 = auto.grab_raw()
    assert f3 == good_gdi
    assert auto.active_backend_name == "ldplayer"
    assert auto.is_degraded is False

    # Now make L3 go persistently black -> retries reconnect once, then cascades to L4 ADB raw!
    l3_gdi._script = [_black(), _black(), _black()]
    f4 = auto.grab_raw()
    assert f4 == good_adb
    assert l3_gdi.reconnect_calls == 1
    assert auto.active_backend_name == "adb_raw"
    assert auto.is_degraded is True

    auto.close()
    assert l1_gl.closed and l2_wgc.closed and l3_gdi.closed and l4_adb.closed


def test_ldopengl_extract_vtable_slots_3slot_msvc_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    fake_buf = ctypes.create_string_buffer(b"\x01\x02\x03")
    fake_buf_addr = ctypes.addressof(fake_buf)

    dtor_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    cap_type = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
    rel_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

    dtor_cb = dtor_type(lambda _this: calls.append("dtor"))
    cap_cb = cap_type(lambda _this: (calls.append("cap"), fake_buf_addr)[1])
    rel_cb = rel_type(lambda _this: calls.append("release"))

    vtable = (ctypes.c_void_p * 3)(
        ctypes.cast(dtor_cb, ctypes.c_void_p).value,
        ctypes.cast(cap_cb, ctypes.c_void_p).value,
        ctypes.cast(rel_cb, ctypes.c_void_p).value,
    )
    instance = (ctypes.c_void_p * 1)(ctypes.addressof(vtable))
    inst_addr = ctypes.addressof(instance)

    cap_fn, rel_fn = _extract_vtable_slots(inst_addr)
    assert cap_fn(inst_addr) == fake_buf_addr
    rel_fn(inst_addr)
    assert calls == ["cap", "release"]

    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    checked_sizes: list[int] = []

    def _only_two_slots_readable(addr: int, length: int) -> bool:
        checked_sizes.append(length)
        if addr == ctypes.addressof(vtable) and length >= ptr_size * 3:
            return False
        return True

    monkeypatch.setattr("client.device.ldopengl._is_readable_region", _only_two_slots_readable)
    with pytest.raises(LdOpenGlError, match="vtable pointer is unreadable"):
        _extract_vtable_slots(inst_addr)
    assert ptr_size * 3 in checked_sizes


def test_auto_probing_minimized_keeps_native_backends_active() -> None:
    for native_name in ("ldopengl", "mumu_ipc"):
        good_native = _textured(720, 1280, seed=21)
        good_adb = _textured(720, 1280, seed=22)
        native = _FakeBackend(native_name, [good_native])
        wgc = _FakeBackend("wgc", [CaptureError("window_minimized")])
        gdi = _FakeBackend("ldplayer", [CaptureError("window_minimized")])
        adb = _FakeBackend("adb", [good_adb])
        adb.active_sub_backend = "adb_raw"  # type: ignore[attr-defined]

        auto = AutoProbingCapture([native, wgc, gdi, adb], top_hwnd=100, is_minimized_fn=lambda _h: True)
        # Initial probe while minimized still uses native OpenGL / MuMu IPC.
        assert auto.grab_raw() == good_native
        assert auto.active_backend_name == native_name
        assert auto.is_degraded is False
        # Steady state while minimized keeps using native backend without touching ADB.
        assert auto.grab_raw() == good_native
        assert auto.is_degraded is False
        assert adb.grab_calls == 0
        assert wgc.grab_calls == 0
        assert gdi.grab_calls == 0
        auto.close()


def test_auto_probing_minimized_initial_probe_recovers_after_restore() -> None:
    good_wgc = _textured(720, 1280, seed=31)
    good_adb = _textured(720, 1280, seed=32)
    minimized_flag = {"min": True}

    l1_gl = _FakeBackend("ldopengl", [CaptureError("dll missing")])
    l2_wgc = _FakeBackend("wgc", [good_wgc])
    l3_gdi = _FakeBackend("ldplayer", [good_wgc])
    l4_adb = _FakeBackend("adb", [good_adb])
    l4_adb.active_sub_backend = "adb_raw"  # type: ignore[attr-defined]

    auto = AutoProbingCapture(
        [l1_gl, l2_wgc, l3_gdi, l4_adb],
        top_hwnd=100,
        is_minimized_fn=lambda _h: minimized_flag["min"],
    )
    # Initial probe while minimized borrows ADB without locking _active_idx to ADB.
    assert auto.grab_raw() == good_adb
    assert auto.active_backend_name == "adb_raw"
    assert auto.is_degraded is True
    assert auto.active_backend is None

    # After window restore, next grab probes WGC and locks onto it!
    minimized_flag["min"] = False
    assert auto.grab_raw() == good_wgc
    assert auto.active_backend_name == "wgc"
    assert auto.is_degraded is False
    assert auto.active_backend is l2_wgc
    auto.close()


def test_auto_probing_black_fade_preserves_proven_fast_backend() -> None:
    good_gl = _textured(720, 1280, seed=41)
    good_adb = _textured(720, 1280, seed=42)

    l1_gl = _FakeBackend("ldopengl", [good_gl])
    l2_adb = _FakeBackend("adb", [good_adb])
    l2_adb.active_sub_backend = "adb_raw"  # type: ignore[attr-defined]

    auto = AutoProbingCapture([l1_gl, l2_adb])
    assert auto.grab_raw() == good_gl
    assert auto.active_backend is l1_gl

    # Simulate an in-game black transition fade seen by BOTH ldopengl and adb.
    l1_gl._script = [_black(), _black(), good_gl]
    l2_adb._script = [_black(), good_adb]
    with pytest.raises(CaptureError, match="black_frame"):
        auto.grab_raw()
    assert l1_gl.reconnect_calls == 1
    assert auto.active_backend is l1_gl

    # Once the fade ends, the proven fast backend resumes directly with zero degradation!
    assert auto.grab_raw() == good_gl
    assert auto.active_backend_name == "ldopengl"
    assert auto.is_degraded is False
    assert l2_adb.grab_calls == 1
    auto.close()


def test_auto_probing_all_fail_raises_with_trail() -> None:
    auto = AutoProbingCapture(
        [_FakeBackend("ldopengl", [CaptureError("no dll")]), _FakeBackend("ldplayer", [_black()])]
    )
    with pytest.raises(CaptureError, match="ldopengl failed.*ldplayer failed"):
        auto.grab_raw()


def test_device_session_pool_mumu_auto_touch_falls_back_to_maatouch(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = EmulatorDevice(
        "mumu:0", "mumu", "MuMu", 0, "127.0.0.1:16384", "a", "720x1280", "", "", True, "device",
        mumu_install_dir="Z:/MuMu",
        mumu_ipc_dll="Z:/MuMu/ipc.dll",
        mumu_connect_dirs=("Z:/MuMu", "Z:/MuMu/nx_device/15.0"),
        recommended_backend="mumu_ipc",
    )
    created: list[str] = []

    class _FailMumuTouch:
        backend_name = "mumu_ipc"
        _closed = False

        def connect(self) -> None:
            raise TouchError("nemu_connect failed")

        def close(self) -> None:
            self._closed = True

    class _OkMaaTouch:
        backend_name = "maatouch"
        _closed = False

        def close(self) -> None:
            self._closed = True

    def _fake_factory(_d: Any, backend: str = "auto", **_kw: Any) -> Any:
        created.append(backend)
        return _FailMumuTouch() if backend == "mumu_ipc" else _OkMaaTouch()

    monkeypatch.setattr("client.ui.workers.create_touch_client", _fake_factory)
    pool = DeviceSessionPool(register_atexit=False)
    tc = pool.ensure_touch(dev, capture_backend="auto")
    assert tc is not None and tc.backend_name == "maatouch"
    assert created == ["mumu_ipc", "maatouch"]
    pool.close()


# ── Honest Live UI Backend Status Formatting ────────────────────────────────────────────────────────


def test_honest_backend_status_and_friendly_labels() -> None:
    dev = EmulatorDevice(
        "ldplayer:0", "ldplayer", "LDPlayer", 0, "127.0.0.1:5555", "a", "720x1280", "", "", True, "device",
        top_hwnd=1, render_hwnd=2, recommended_backend="ldopengl",
    )
    assert "OpenGL快捕" in format_device_label(dev)
    assert "OpenGL" in format_device_tooltip(dev)

    adb_cap = _FakeBackend("adb", [_textured(720, 1280)])
    adb_cap.active_sub_backend = "adb_raw"  # type: ignore[attr-defined]
    wgc_cap = _FakeBackend("wgc", [_black()])
    auto = AutoProbingCapture([wgc_cap, adb_cap])
    sess = PersistentCaptureSession(auto, register_atexit=False)
    try:
        sess.capture_now()
        raw = describe_active_backends(dev, "auto", session=sess)
        assert raw == "捕: ADB高速(保底) · 触: MaaTouch"
        assert format_friendly_backends(raw) == "截图: ADB高速(保底) · 触控: 快速触控"
    finally:
        sess.close()

    assert format_friendly_backends("捕: OpenGL · 触: MaaTouch") == "截图: OpenGL快捕 · 触控: 快速触控"
    assert format_friendly_backends("捕: WGC · 触: MuMu IPC") == "截图: WGC快捕 · 触控: IPC触控"
    assert format_friendly_backends("捕: TheRender · 触: MaaTouch") == "截图: GDI快捕 · 触控: 快速触控"
    assert format_friendly_backends("捕: ADB · 触: MaaTouch") == "截图: ADB截图 · 触控: 快速触控"


def test_create_capture_backend_supports_all_6_modes() -> None:
    dev = EmulatorDevice(
        "ldplayer:0", "ldplayer", "LD", 0, "127.0.0.1:5555", "a", "720x1280", "", "", True, "device",
        top_hwnd=1, render_hwnd=2, ldplayer_opengl_dll="Z:/LD/ldopengl64.dll", player_pid=100, vbox_pid=200,
    )
    assert isinstance(create_capture_backend(dev, backend="auto"), AutoProbingCapture)
    assert isinstance(create_capture_backend(dev, backend="ldopengl", allow_adb_fallback=False), LdOpenGlCaptureBackend)
    assert isinstance(create_capture_backend(dev, backend="wgc", allow_adb_fallback=False), WgcCapture)
    assert isinstance(create_capture_backend(dev, backend="ldplayer", allow_adb_fallback=False), LdPlayerCapture)
    assert isinstance(create_capture_backend(dev, backend="adb"), AdbScreencapCapture)
    with pytest.raises(ValueError):
        create_capture_backend(dev, backend="unknown_mode")
