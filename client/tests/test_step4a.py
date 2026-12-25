"""Step 4A tests: device discovery, capture backends, OCR isolation, UAF stub, and 5 real CN samples."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from client import paths
from client.device import (
    CANVAS_SIZE,
    AdbScreencapCapture,
    AutoProbingCapture,
    CaptureBackend,
    CaptureError,
    EmulatorDevice,
    LdPlayerCapture,
    LdPlayerInstance,
    MuMuIpcCapture,
    create_capture_backend,
    dedupe_devices,
    is_black_or_invalid_frame,
    normalize_to_canvas,
    parse_describe,
    parse_ldconsole_list2,
    parse_mumu_info_output,
    select_device,
)
from client.device.emulators import _build_devices_from_sources
from client.vision import (
    EventIndex,
    OcrEngine,
    PortraitMatcher,
    UmaIndex,
    classify_uaf_color,
    is_event_option_slot,
    load_layout,
    load_uaf_layout,
    parse_cn_date,
    parse_frame,
    parse_uaf_overlay,
    turn_to_cn_date,
)
from client.vision.common_parser import _detect_event_options

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLES_DIR = REPO_ROOT / ".gemini" / "calibration_samples" / "cn_ura_ui"


class _StubCapture(CaptureBackend):
    backend_name = "stub_adb"

    def __init__(self, image: Image.Image):
        super().__init__()
        self._image = image

    def grab_raw(self) -> Image.Image:
        return self._image


def _solid_image(size: tuple[int, int], rgb: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", size, rgb)


# ── Paths & Repo Hygiene ───────────────────────────────────────────────────────────────────────────


def test_runtime_client_has_no_gemini_references() -> None:
    client_dir = REPO_ROOT / "client"
    offenders: list[str] = []
    for p in client_dir.rglob("*"):
        if not p.is_file():
            continue
        if "tests" in p.parts or "__pycache__" in p.parts:
            continue
        if p.suffix.lower() not in (".py", ".json", ".txt", ".md"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if ".gemini" in txt:
            offenders.append(str(p.relative_to(REPO_ROOT)))
    assert offenders == [], f"Runtime client files must not reference .gemini: {offenders}"


def test_paths_resolution_and_frozen_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_user_data = tmp_path / "portable_user_data"
    monkeypatch.setenv("UMA_AI_USER_DATA_DIR", str(custom_user_data))
    created = paths.ensure_user_dirs()
    assert created["user_data"] == custom_user_data.resolve()
    assert (custom_user_data / "portraits").is_dir()
    assert (custom_user_data / "presets").is_dir()
    assert (custom_user_data / "logs").is_dir()

    monkeypatch.delenv("UMA_AI_USER_DATA_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "uma_assistant.exe"), raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "_internal"), raising=False)
    assert paths.get_app_dir() == tmp_path
    assert paths.get_user_data_dir() == tmp_path / "user_data"
    assert paths.get_portraits_dir() == tmp_path / "user_data" / "portraits"


# ── Device Discovery & Deduplication ───────────────────────────────────────────────────────────────


def test_parse_describe_and_dedupe_devices() -> None:
    out_uma = (
        "M=PHM110\n"
        "S=\n"
        "A=c8b49551f9a6d3f\n"
        "Physical size: 720x1280\n"
        "mCurrentFocus=Window{30e031d u0 com.bilibili.umamusu/jp.co.cygames.umamusume.MainActivity}\n"
    )
    desc1 = parse_describe(out_uma)
    assert desc1["model"] == "PHM110"
    assert desc1["serialno"] == ""
    assert desc1["android_id"] == "c8b49551f9a6d3f"
    assert desc1["size"] == "720x1280"
    assert desc1["foreground"] == "com.bilibili.umamusu"
    assert desc1["is_uma"] is True

    out_null_aid = (
        "M=Other\nS=unknown\nA=null\nOverride size: 576x1024\n"
        "mFocusedApp=ActivityRecord{abc u0 com.bilibili.azurlane/.MainActivity}\n"
    )
    desc2 = parse_describe(out_null_aid)
    assert desc2["android_id"] == ""
    assert desc2["serialno"] == ""
    assert desc2["size"] == "576x1024"
    assert desc2["is_uma"] is False

    rows = [
        {"serial": "emulator-5554", "state": "device", "android_id": "vm_ld", "serialno": ""},
        {"serial": "192.168.1.10:5555", "state": "device", "android_id": "vm_ld", "serialno": ""},
        {"serial": "127.0.0.1:5555", "state": "device", "android_id": "vm_ld", "serialno": ""},
        {"serial": "127.0.0.1:16384", "state": "device", "android_id": "vm_mumu", "serialno": ""},
    ]
    deduped = dedupe_devices(rows)
    assert [d["serial"] for d in deduped] == ["127.0.0.1:5555", "127.0.0.1:16384"]


def test_parse_ldconsole_and_mumu_info_and_selection() -> None:
    ld_txt = "0,雷电模拟器,132456,65536,1,1234,5678,720,1280,320\n1,雷电模拟器-1,0,0,0,0,0\n"
    ld_list = parse_ldconsole_list2(ld_txt, lookup_render_hwnd=False)
    assert len(ld_list) == 2
    assert ld_list[0].index == 0
    assert ld_list[0].android_started is True
    assert ld_list[0].top_hwnd == 132456
    assert ld_list[0].expected_adb_port == 5555
    assert ld_list[1].android_started is False

    mumu_json = json.dumps(
        {
            "0": {
                "index": 0,
                "name": "MuMu模拟器12",
                "is_process_started": True,
                "adb_host_ip": "127.0.0.1",
                "adb_port": 16384,
                "main_wnd": "0x20400",
                "render_wnd": "0x20410",
                "width": 720,
                "height": 1280,
            }
        }
    )
    mumu_list = parse_mumu_info_output(mumu_json, install_dir="C:/MuMu", ipc_dll_path="C:/MuMu/ipc.dll")
    assert len(mumu_list) == 1
    assert mumu_list[0].is_running is True
    assert mumu_list[0].adb_serial == "127.0.0.1:16384"
    assert mumu_list[0].main_hwnd == 0x20400

    d_azur = EmulatorDevice("adb:5555", "adb", "Other", None, "127.0.0.1:5555", "a1", "720x1280", "com.x", "X", False, "device")
    d_uma = EmulatorDevice("ldplayer:0", "ldplayer", "LD", 0, "192.168.1.2:5555", "a2", "720x1280", "com.bilibili.umamusu", "赛马娘", True, "device", top_hwnd=100, render_hwnd=101, recommended_backend="ldplayer")
    assert select_device([d_azur, d_uma]).device_id == "ldplayer:0"
    assert select_device([d_azur, d_uma], serial="127.0.0.1:5555").device_id == "adb:5555"


def test_ldplayer_ignores_offline_adb_and_missing_render_hwnd_recommends_adb() -> None:
    ld_with_render = LdPlayerInstance(
        index=0, title="LD0", top_hwnd=100, bind_hwnd=0, android_started=True, pid=1, vbox_pid=2, render_hwnd=200
    )
    ld_no_render = LdPlayerInstance(
        index=1, title="LD1", top_hwnd=300, bind_hwnd=0, android_started=True, pid=3, vbox_pid=4, render_hwnd=None
    )
    adb_rows = [
        {"serial": "127.0.0.1:5555", "state": "offline", "model": ""},
        {
            "serial": "emulator-5554",
            "state": "device",
            "android_id": "vm_ld0",
            "serialno": "",
            "size": "720x1280",
            "foreground": "com.bilibili.umamusu",
            "app": "闪耀！优俊少女(国服)",
            "is_uma": True,
        },
        {
            "serial": "127.0.0.1:5557",
            "state": "device",
            "android_id": "vm_ld1",
            "serialno": "",
            "size": "720x1280",
            "foreground": "",
            "app": "",
            "is_uma": False,
        },
    ]
    devs = _build_devices_from_sources([ld_with_render, ld_no_render], [], adb_rows)
    assert len(devs) == 2
    assert devs[0].device_id == "ldplayer:0"
    assert devs[0].adb_serial == "emulator-5554"
    assert devs[0].state == "device"
    assert devs[0].recommended_backend == "ldplayer"
    # Missing render_hwnd must recommend adb rather than falling back to top_hwnd
    assert devs[1].device_id == "ldplayer:1"
    assert devs[1].adb_serial == "127.0.0.1:5557"
    assert devs[1].recommended_backend == "adb"


# ── Capture Backends & Canvas Normalization ────────────────────────────────────────────────────────


def test_canvas_normalization_and_black_frame_detection() -> None:
    img_08 = _solid_image((576, 1024), (100, 150, 200))
    norm = normalize_to_canvas(img_08)
    assert norm.size == CANVAS_SIZE
    assert norm.mode == "RGB"

    with pytest.raises(CaptureError):
        normalize_to_canvas(_solid_image((1280, 720), (100, 150, 200)))

    with pytest.raises(CaptureError):
        normalize_to_canvas(_solid_image((800, 800), (100, 150, 200)))

    assert is_black_or_invalid_frame(_solid_image((720, 1280), (0, 0, 0))) is True
    assert is_black_or_invalid_frame(_solid_image((720, 1280), (120, 140, 160))) is False


def test_ldplayer_capture_fast_and_fallbacks() -> None:
    adb_stub = _StubCapture(_solid_image((576, 1024), (40, 180, 90)))
    fast_cap = LdPlayerCapture(
        top_hwnd=10,
        render_hwnd=20,
        adb_fallback=adb_stub,
        window_capture_fn=lambda _hwnd: _solid_image((576, 1024), (200, 80, 40)),
        is_minimized_fn=lambda _hwnd: False,
    )
    frame = fast_cap.grab()
    assert frame.size == CANVAS_SIZE
    assert fast_cap.last_used_fallback is False
    assert frame.getpixel((10, 10)) == (200, 80, 40)

    # Minimized window automatically falls back to ADB
    min_cap = LdPlayerCapture(
        top_hwnd=10,
        render_hwnd=20,
        adb_fallback=adb_stub,
        window_capture_fn=lambda _hwnd: _solid_image((720, 1280), (200, 80, 40)),
        is_minimized_fn=lambda _hwnd: True,
    )
    fb1 = min_cap.grab()
    assert min_cap.last_used_fallback is True
    assert min_cap.last_fallback_reason == "window_minimized"
    assert fb1.size == CANVAS_SIZE

    # Black GDI frame automatically falls back to ADB
    blk_cap = LdPlayerCapture(
        top_hwnd=10,
        render_hwnd=20,
        adb_fallback=adb_stub,
        window_capture_fn=lambda _hwnd: _solid_image((720, 1280), (0, 0, 0)),
        is_minimized_fn=lambda _hwnd: False,
    )
    fb2 = blk_cap.grab()
    assert blk_cap.last_used_fallback is True
    assert blk_cap.last_fallback_reason == "black_frame"
    assert fb2.size == CANVAS_SIZE

    # Missing render_hwnd must NOT fall back to top_hwnd (even when top_hwnd > 0)
    called_hwnds: list[int] = []
    no_render_cap = LdPlayerCapture(
        top_hwnd=10,
        render_hwnd=None,
        adb_fallback=adb_stub,
        window_capture_fn=lambda h: called_hwnds.append(h) or _solid_image((720, 1280), (200, 80, 40)),
        is_minimized_fn=lambda _hwnd: False,
    )
    fb3 = no_render_cap.grab()
    assert called_hwnds == []
    assert no_render_cap.last_used_fallback is True
    assert no_render_cap.last_fallback_reason == "missing_render_hwnd"
    assert fb3.size == CANVAS_SIZE


class _FakeMuMuDll:
    def __init__(self, fail_connect: bool = False, black_frame: bool = False):
        self.fail_connect = fail_connect
        self.black_frame = black_frame
        self.connected = False
        self.disconnected_handles: list[int] = []

    def nemu_connect(self, _path: str, _index: int) -> int:
        if self.fail_connect:
            return 0
        self.connected = True
        return 42

    def nemu_disconnect(self, handle: int) -> None:
        self.disconnected_handles.append(handle)
        self.connected = False

    def nemu_capture_display(
        self,
        _handle: int,
        _display_id: int,
        buf_size: int,
        w_ptr: Any,
        h_ptr: Any,
        pixels_ptr: Any,
    ) -> int:
        w, h = 576, 1024
        w_ptr._obj.value = w
        h_ptr._obj.value = h
        if buf_size == 0:
            return 0
        # Top half red, bottom half blue (flipped vertically because flip_y=True by default)
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        if not self.black_frame:
            arr[: h // 2, :, :] = [10, 20, 240, 255]  # bottom in final image
            arr[h // 2 :, :, :] = [240, 30, 10, 255]  # top in final image
        raw_bytes = arr.tobytes()
        ctypes.memmove(pixels_ptr, raw_bytes, len(raw_bytes))
        return 0


def test_mumu_ipc_capture_lifecycle_and_fallback() -> None:
    fake_dll = _FakeMuMuDll()
    adb_stub = _StubCapture(_solid_image((720, 1280), (50, 160, 200)))
    with MuMuIpcCapture("C:/MuMu", 0, adb_fallback=adb_stub, dll_handle_override=fake_dll) as cap:
        frame = cap.grab()
        assert frame.size == CANVAS_SIZE
        assert cap.last_used_fallback is False
        # Top pixel after flip_y should be red [240, 30, 10]
        r, g, b = frame.getpixel((100, 20))
        assert r > 200 and b < 40
    assert fake_dll.disconnected_handles == [42]

    # Failed connect falls back cleanly to ADB
    fail_dll = _FakeMuMuDll(fail_connect=True)
    cap_fb = MuMuIpcCapture("C:/MuMu", 0, adb_fallback=adb_stub, dll_handle_override=fail_dll)
    fb_frame = cap_fb.grab()
    assert cap_fb.last_used_fallback is True
    assert fb_frame.size == CANVAS_SIZE


def test_mumu_ipc_ensure_dll_adds_and_closes_dll_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform != "win32":
        pytest.skip("Win32 add_dll_directory test only applies on Windows.")
    sdk_dir = tmp_path / "shell" / "sdk"
    sdk_dir.mkdir(parents=True)
    dll_file = sdk_dir / "external_renderer_ipc.dll"
    dll_file.write_bytes(b"")

    added: list[str] = []
    closed: list[str] = []

    class _Cookie:
        def __init__(self, path: str):
            self.path = path

        def close(self) -> None:
            closed.append(self.path)

    def _fake_add_dir(p: str) -> _Cookie:
        added.append(p)
        return _Cookie(p)

    class _MockWinDll:
        def __init__(self, _path: str):
            self.nemu_connect = lambda *_a: 0
            self.nemu_disconnect = lambda *_a: None
            self.nemu_capture_display = lambda *_a: 0

    monkeypatch.setattr("client.device.capture.os.add_dll_directory", _fake_add_dir, raising=False)
    monkeypatch.setattr("client.device.capture.ctypes.WinDLL", _MockWinDll)

    cap = MuMuIpcCapture(install_dir=tmp_path, dll_path=dll_file)
    cap._ensure_dll()
    assert added == [str(sdk_dir), str(tmp_path / "shell")]
    assert closed == [str(tmp_path / "shell"), str(sdk_dir)]
    cap.close()


def test_capture_backend_factory_routing() -> None:
    ld_dev = EmulatorDevice(
        "ldplayer:0", "ldplayer", "LD", 0, "127.0.0.1:5555", "a1", "720x1280", "", "", False, "device",
        top_hwnd=1, render_hwnd=2, recommended_backend="ldplayer",
    )
    mumu_dev = EmulatorDevice(
        "mumu:0", "mumu", "MuMu", 0, "127.0.0.1:16384", "a2", "720x1280", "", "", False, "device",
        mumu_install_dir="C:/MuMu", mumu_ipc_dll="C:/MuMu/ipc.dll", recommended_backend="mumu_ipc",
    )

    assert isinstance(create_capture_backend(ld_dev, backend="auto", adb_path="adb"), AutoProbingCapture)
    assert isinstance(create_capture_backend(ld_dev, backend="ldplayer", adb_path="adb"), LdPlayerCapture)
    assert isinstance(create_capture_backend(ld_dev, backend="adb", adb_path="adb"), AdbScreencapCapture)
    assert isinstance(create_capture_backend(mumu_dev, backend="auto", adb_path="adb"), AutoProbingCapture)
    assert isinstance(create_capture_backend(mumu_dev, backend="mumu_ipc", adb_path="adb"), MuMuIpcCapture)
    assert isinstance(create_capture_backend(mumu_dev, backend="adb", adb_path="adb"), AdbScreencapCapture)


# ── RapidOCR Isolation, CN Dates, & UAF Stub ───────────────────────────────────────────────────────


def test_ocr_separate_det_and_rec_instances() -> None:
    ocr = OcrEngine()
    assert ocr.det_engine is not ocr.rec_engine
    ocr.warmup()
    # Regression guard: rec-only followed by det on a larger region must still detect text cleanly
    _ = ocr.read_line(Image.new("RGB", (60, 24), (255, 255, 255)))
    if (SAMPLES_DIR / "home_pre_debut.jpg").is_file():
        img = normalize_to_canvas(Image.open(SAMPLES_DIR / "home_pre_debut.jpg"))
        boxes = ocr.read(img.crop((0, 820, 720, 915)))
        assert any("163" in b.text for b in boxes)


def test_cn_date_to_turn_mapping() -> None:
    assert parse_cn_date("初级 出道前", turns_left=11).turn == 0
    assert parse_cn_date("初级 出道前", turns_left=8).turn == 3
    assert parse_cn_date("初级 出道战").turn == 11
    assert parse_cn_date("初级 7月上半月", turns_left=12).turn == 12
    assert parse_cn_date("初级 7月下半月").turn == 13
    assert parse_cn_date("经典级 7月上半月").turn == 36
    assert parse_cn_date("高级 1月上半月").turn == 48
    assert parse_cn_date("高级 8月下半月").turn == 63
    assert parse_cn_date("总决赛预选赛", turns_left=1).turn == 72
    assert turn_to_cn_date(12) == "初级 7月上半月"
    assert turn_to_cn_date(36) == "经典级 7月上半月"


def test_uaf_stub_schema_and_color_classifier() -> None:
    uaf_layout = load_uaf_layout()
    assert uaf_layout["calibrated"] is True
    # Inline synthetic uncalibrated fallback still safely returns calibrated=False
    uncal_layout = dict(uaf_layout)
    uncal_layout["calibrated"] = False
    st = parse_uaf_overlay(_solid_image((576, 1024), (100, 120, 140)), uaf_layout=uncal_layout)
    assert st.calibrated is False
    extra = st.to_scenario_extra()
    assert set(extra.keys()) == {"turn_facility_colors", "uaf_levels", "consultations_left", "heat_counters"}

    assert classify_uaf_color(_solid_image((32, 32), (40, 140, 245)), uaf_layout) == "blue"
    assert classify_uaf_color(_solid_image((32, 32), (240, 50, 50)), uaf_layout) == "red"
    assert classify_uaf_color(_solid_image((32, 32), (245, 210, 40)), uaf_layout) == "yellow"
    assert classify_uaf_color(_solid_image((32, 32), (120, 120, 120)), uaf_layout) is None


def test_event_option_detector_supports_five_options() -> None:
    layout = load_layout("720x1280_common.json")
    ecfg = layout["event"]
    assert len(ecfg["option_slots"]) == 5

    # Synthetic 720x1280 canvas with 5 bright white option pills across all 5 slots
    canvas = Image.new("RGB", CANVAS_SIZE, (70, 90, 110))
    arr = np.asarray(canvas).copy()
    for x0, y0, x1, y1 in ecfg["option_slots"]:
        arr[y0 + 4 : y1 - 4, x0 + 6 : x1 - 6] = [250, 250, 248]
    img_5 = Image.fromarray(arr)
    assert all(
        is_event_option_slot(img_5.crop((b[0], b[1], b[2], b[3]))) for b in ecfg["option_slots"]
    )

    class _StubOcr:
        def read_text(self, crop: Image.Image, upscale: float = 2.0) -> str:
            return f"opt_h{crop.height}"

        def read(self, *_a, **_kw):
            return []

    opts = _detect_event_options(img_5, _StubOcr(), ecfg)  # type: ignore[arg-type]
    assert len(opts) == 5


# ── End-to-End Accuracy on 5 Real CN 0.8x (576x1024 -> 720x1280) Samples ───────────────────────────


@pytest.fixture(scope="module")
def shared_vision_deps():
    if not SAMPLES_DIR.is_dir():
        pytest.skip("Calibration samples not present locally.")
    ocr = OcrEngine()
    ocr.warmup()
    return {
        "ocr": ocr,
        "layout": load_layout("720x1280_common.json"),
        "events": EventIndex.load(),
        "umas": UmaIndex.load(),
    }


def test_sample1_home_pre_debut(shared_vision_deps) -> None:
    img = Image.open(SAMPLES_DIR / "home_pre_debut.jpg")
    parsed = parse_frame(img, ocr=shared_vision_deps["ocr"], layout=shared_vision_deps["layout"], update_portrait_cache=False)
    assert parsed.page_type == "home"
    assert parsed.canvas_size == (720, 1280)
    assert parsed.header["date_text"] == "初级 出道前"
    assert parsed.header["turns_left"] == 11
    assert parsed.header["turn"] == 0
    assert parsed.header["mood_text"] == "普通"
    assert parsed.header["mood"] == 3
    assert parsed.header["energy_pct"] >= 99.0
    assert parsed.home["stats"] == [163, 78, 194, 119, 105]
    assert parsed.home["stat_caps"] == [1432, 1409, 1425, 1400, 1409]
    assert parsed.home["skill_pt"] == 120


def test_sample2_train_pre_debut_1card_and_portrait_cache(shared_vision_deps, tmp_path: Path) -> None:
    img = Image.open(SAMPLES_DIR / "train_pre_debut_1card.jpg")
    cache_dir = tmp_path / "portraits"
    matcher = PortraitMatcher(cache_dir=cache_dir, cache_enabled=True)

    parsed = parse_frame(
        img,
        ocr=shared_vision_deps["ocr"],
        layout=shared_vision_deps["layout"],
        portrait_matcher=matcher,
        update_portrait_cache=True,
    )
    assert parsed.page_type == "training"
    assert parsed.header["date_text"] == "初级 出道前"
    assert parsed.header["turns_left"] == 11
    assert parsed.header["mood"] == 3
    tr = parsed.training
    assert tr["selected_training"] == "speed"
    assert tr["facility_level"] == 1
    assert tr["deltas"] == [15, 0, 7, 0, 0, 6]
    assert tr["fail_rate_pct"] == 0
    assert tr["stats"] == [163, 78, 194, 119, 105]
    assert tr["stat_caps"] == [1432, 1409, 1425, 1400, 1409]
    assert tr["skill_pt"] == 120
    assert tr["button_hints"] == [True, False, False, False, True]

    assert len(tr["portraits"]) == 1
    p0 = tr["portraits"][0]
    assert p0["slot_index"] == 0
    assert p0["is_npc"] is False
    assert p0["card_type"] == "guts"
    assert p0["has_hint"] is True
    assert p0["has_rainbow"] is False
    assert p0["bond_bars"] == 0
    assert p0["bond_color"] == "gray"
    assert p0["portrait_id"] is not None
    assert (cache_dir / "index.json").is_file()

    # Re-parsing with a fresh PortraitMatcher loaded from disk matches the cached portrait ID
    matcher2 = PortraitMatcher(cache_dir=cache_dir, cache_enabled=True)
    parsed2 = parse_frame(
        img,
        ocr=shared_vision_deps["ocr"],
        layout=shared_vision_deps["layout"],
        portrait_matcher=matcher2,
        update_portrait_cache=True,
    )
    assert parsed2.training["portraits"][0]["portrait_id"] == p0["portrait_id"]
    assert parsed2.training["portraits"][0]["match_score"] >= 0.99


def test_sample3_event_support_3opt(shared_vision_deps) -> None:
    img = Image.open(SAMPLES_DIR / "event_support_3opt.jpg")
    parsed = parse_frame(
        img,
        ocr=shared_vision_deps["ocr"],
        layout=shared_vision_deps["layout"],
        event_index=shared_vision_deps["events"],
        update_portrait_cache=False,
    )
    assert parsed.page_type == "event"
    assert parsed.header["mood_text"] == "极佳"
    assert parsed.header["mood"] == 5
    assert parsed.header["turns_left"] == 8
    assert parsed.header["turn"] == 3
    ev = parsed.event
    assert "协助卡" in ev["event_category"]
    assert ev["event_title"] == "有时也要忘记工作"
    assert len(ev["options"]) == 3
    matched = ev["matched_event"]
    assert matched is not None
    assert matched["event_id"] == "evt_809043004"
    assert matched["owner_id"] == 30160
    assert matched["option_count"] == 3


def test_sample4_train_post_debut_3cards_rainbow(shared_vision_deps) -> None:
    img = Image.open(SAMPLES_DIR / "train_post_debut_3cards_rainbow.jpg")
    parsed = parse_frame(
        img,
        ocr=shared_vision_deps["ocr"],
        layout=shared_vision_deps["layout"],
        update_portrait_cache=False,
    )
    assert parsed.page_type == "training"
    assert parsed.header["date_text"] == "初级 7月上半月"
    assert parsed.header["turn"] == 12
    assert parsed.header["turns_left"] == 12
    assert parsed.header["mood_text"] == "极佳"
    assert parsed.header["mood"] == 5
    assert parsed.header["fans_remaining"] == 1871

    tr = parsed.training
    assert tr["selected_training"] == "speed"
    assert tr["facility_level"] == 1
    assert tr["deltas"] == [43, 0, 28, 0, 0, 13]
    assert tr["fail_rate_pct"] == 0
    assert tr["stats"] == [238, 176, 305, 192, 163]
    assert tr["stat_caps"] == [1432, 1409, 1425, 1400, 1409]
    assert tr["skill_pt"] == 284

    portraits = tr["portraits"]
    assert len(portraits) == 3

    # Slot 0 = Director (no card-type badge, 1-bar bond, no rainbow)
    assert portraits[0]["slot_index"] == 0
    assert portraits[0]["is_npc"] is True
    assert portraits[0]["npc_role"] == "director"
    assert portraits[0]["card_type"] is None
    assert portraits[0]["has_rainbow"] is False
    assert portraits[0]["bond_bars"] == 1

    # Slot 1 = Speed card with rainbow ring and >=4-bar orange bond
    assert portraits[1]["slot_index"] == 1
    assert portraits[1]["is_npc"] is False
    assert portraits[1]["card_type"] == "speed"
    assert portraits[1]["has_rainbow"] is True
    assert portraits[1]["bond_bars"] >= 4
    assert portraits[1]["bond_color"] == "orange"

    # Slot 2 = Speed card with rainbow ring and 4-bar orange bond
    assert portraits[2]["slot_index"] == 2
    assert portraits[2]["is_npc"] is False
    assert portraits[2]["card_type"] == "speed"
    assert portraits[2]["has_rainbow"] is True
    assert portraits[2]["bond_bars"] == 4
    assert portraits[2]["bond_color"] == "orange"


def test_sample5_uma_detail(shared_vision_deps) -> None:
    img = Image.open(SAMPLES_DIR / "uma_detail.jpg")
    parsed = parse_frame(
        img,
        ocr=shared_vision_deps["ocr"],
        layout=shared_vision_deps["layout"],
        uma_index=shared_vision_deps["umas"],
        update_portrait_cache=False,
    )
    assert parsed.page_type == "detail"
    dt = parsed.detail
    assert dt["uma_name"] == "[星光跃动] 小栗帽"
    assert dt["matched_uma_id"] == 100601
    assert dt["uma_stars"] == 3
    assert dt["awakening_level"] == 5
    assert dt["stats"] == [238, 176, 305, 192, 163]
    assert dt["stat_caps"] == [1432, 1409, 1425, 1400, 1409]
    assert dt["aptitudes"] == {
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
    }
    assert dt["growth_rates"] == [20, 0, 10, 0, 0]
    assert any(s["cn_name"] == "幸运体质" for s in dt["statuses"])
