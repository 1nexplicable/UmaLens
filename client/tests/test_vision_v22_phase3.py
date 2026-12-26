"""Unit tests for Vision v2.2 Step 3: FastPageGate, scenario plugins, CoreVisionPipeline & UI."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from client.core.fast_scanner import FastTurnScanner
from client.core.presets import PresetStore, SessionConfig
from client.core.state_tracker import StateTracker
from client.device.capture import FramePacket
from client.ui.drawers import DeviceAndEngineTab
from client.vision.common_parser import load_layout_for_scenario
from client.vision.core import (
    CoreDigitNet,
    CoreSlotNet,
    CoreVisionPipeline,
    DigitReading,
    FastPageGate,
    PortraitEmbedder,
    classify_mood_hsv,
)
from client.vision.portrait_matcher import PortraitSlot
from client.vision.scenarios import LarcVisionPlugin, UafVisionPlugin, get_scenario_plugin

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

CALIB_DIR = Path(__file__).resolve().parents[2] / ".gemini" / "calibration_samples" / "cn_ura_ui"


class _DummyOcr:
    def __init__(self, line_map: dict[str, str] | None = None, default: str = "") -> None:
        self.line_map = line_map or {}
        self.default = default
        self.calls = 0

    def read_line(self, crop, **kwargs) -> str:
        self.calls += 1
        return self.line_map.get("line", self.default)

    def read(self, crop, **kwargs):
        self.calls += 1
        return []

    def read_text(self, crop, **kwargs) -> str:
        self.calls += 1
        return self.default


def _make_mood_canvas(rgb_pill: tuple[int, int, int], *, right_bg_rgb: tuple[int, int, int] = (20, 175, 252)) -> np.ndarray:
    arr = np.full((1280, 720, 3), 240, dtype=np.uint8)
    # Paint the left 75% mood pill body [538..652] and bright blue sky in right quarter [652..690]
    arr[142:184, 538:652] = rgb_pill
    arr[142:184, 652:690] = right_bg_rgb
    return arr


def test_classify_mood_hsv_all_5_levels_and_sky_margin_rejection() -> None:
    layout = load_layout_for_scenario("ura")
    samples = [
        (5, "极佳", (252, 85, 145)),   # pink/magenta H~170
        (4, "上佳", (252, 120, 35)),   # orange H~12 (live CN UAF/L'Arc median H=12)
        (3, "普通", (248, 200, 42)),   # amber-yellow H~22 (live CN URA/UAF/L'Arc median H=20)
        (2, "不佳", (48, 160, 245)),   # blue H~103
        (1, "极差", (152, 82, 232)),   # purple H~135
    ]
    for exp_int, exp_lbl, rgb in samples:
        arr = _make_mood_canvas(rgb)
        lbl, val, conf = classify_mood_hsv(arr, layout)
        assert val == exp_int, f"expected {exp_int} ({exp_lbl}), got {val} ({lbl}, conf={conf})"
        assert lbl == exp_lbl
        assert conf >= 0.65

    # Even with sky H=103 bleeding on x=652..690, orange pill stays mood 4 (never 2).
    arr_orange = _make_mood_canvas((252, 120, 35), right_bg_rgb=(18, 175, 252))
    assert classify_mood_hsv(arr_orange, layout)[1] == 4


def test_fast_page_gate_transitions_modals_and_cn_samples() -> None:
    layout = load_layout_for_scenario("ura")
    gate = FastPageGate()

    # Transition frames: black fade & flat solid (0 OCR)
    black = np.zeros((1280, 720, 3), dtype=np.uint8)
    flat = np.full((1280, 720, 3), 220, dtype=np.uint8)
    ocr = _DummyOcr()
    r_blk = gate.classify(black, layout, ocr=ocr)
    r_flt = gate.classify(flat, layout, ocr=ocr)
    assert r_blk.page_type == "transition" and not r_blk.used_ocr
    assert r_flt.page_type == "transition" and not r_flt.used_ocr
    assert ocr.calls == 0

    # Modal header green bar over realistic dimmed backdrop + white card -> 1x OCR disambiguates
    modal = np.full((1280, 720, 3), (60, 65, 70), dtype=np.uint8)
    modal[90:1160, 32:688] = (245, 245, 245)
    modal[38:90, 230:490] = (90, 195, 60)
    for title, exp in (("编成信息", "formation"), ("优俊少女详情", "detail"), ("协助卡详情", "card_detail")):
        m_ocr = _DummyOcr({"line": title})
        res = gate.classify(modal, layout, ocr=m_ocr)
        assert res.page_type == exp
        assert res.used_ocr is True
        assert m_ocr.calls == 1

    # Real CN calibration samples (when present on disk): 5/5 exact, 0 OCR, <1ms avg
    expected = {
        "event_support_3opt.jpg": ("event", 5),
        "home_pre_debut.jpg": ("home", 3),            # pill reads → 普通 (H=20)
        "train_post_debut_3cards_rainbow.jpg": ("training", 5),
        "train_pre_debut_1card.jpg": ("training", 3), # pill reads → 普通 (H=20)
        "uma_detail.jpg": ("detail", None),
    }
    if CALIB_DIR.is_dir():
        for fname, (exp_page, exp_mood) in expected.items():
            p = CALIB_DIR / fname
            if not p.is_file():
                continue
            arr = np.asarray(Image.open(p).convert("RGB").resize((720, 1280)), dtype=np.uint8)
            _ = gate.classify(arr, layout, ocr=None)
            t0 = time.perf_counter()
            for _ in range(10):
                res = gate.classify(arr, layout, ocr=None)
            avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
            assert res.page_type == exp_page, f"{fname}: got {res}"
            assert res.used_ocr is False
            assert avg_ms < 2.0
            if exp_mood is not None:
                _, mood_val, conf = classify_mood_hsv(arr, layout)
                assert mood_val == exp_mood and conf >= 0.65

    # Ambiguous noisy frame falls back cleanly to legacy OCR classify_page
    rng = np.random.default_rng(1)
    noisy = rng.integers(50, 200, size=(1280, 720, 3), dtype=np.uint8)
    fb_ocr = _DummyOcr({"line": "养成"})
    fb_res = gate.classify(noisy, layout, ocr=fb_ocr)
    assert fb_res.used_ocr is True
    assert fb_ocr.calls >= 1


def test_scenario_plugin_registry_and_uaf_digit_net_batch() -> None:
    assert isinstance(get_scenario_plugin("larc"), LarcVisionPlugin)
    assert isinstance(get_scenario_plugin("uaf"), UafVisionPlugin)
    assert get_scenario_plugin("ura") is None

    uaf = UafVisionPlugin()
    img = Image.new("RGB", (720, 1280), (240, 240, 240))

    # Uncalibrated layout returns safe default state
    uncal_layout = dict(load_layout_for_scenario("uaf"))
    uncal_layout["calibrated"] = False
    st_uncal = uaf.parse_training_overlay(img, uncal_layout, digit_net=None, ocr=None)
    assert st_uncal.calibrated is False

    # Calibrated UAF layout batches level/consultations/heat + 15-sport grid through CoreDigitNet
    cal_layout = {
        "calibrated": True,
        "uaf_training": {
            "sport_name_banner": [90, 232, 280, 276],
            "sport_level_badge": [280, 198, 360, 236],
            "facility_color_pills": [
                [66, 972, 142, 1004],
                [194, 972, 270, 1004],
                [322, 972, 398, 1004],
                [450, 972, 526, 1004],
                [578, 972, 654, 1004],
            ],
            "consultations_left_box": [18, 280, 130, 336],
            "heat_indicators": {
                "blue": [140, 280, 210, 330],
                "red": [214, 280, 284, 330],
                "yellow": [288, 280, 358, 330],
            },
        },
        "uaf_detail_grid": {
            "sport_levels_matrix": {
                "blue": [[150 + i * 90, 300, 230 + i * 90, 345] for i in range(5)],
                "red": [[150 + i * 90, 360, 230 + i * 90, 405] for i in range(5)],
                "yellow": [[150 + i * 90, 420, 230 + i * 90, 465] for i in range(5)],
            }
        },
        "uaf_color_hsv": {
            "blue": {"h_range": [95, 130], "s_min": 100, "v_min": 110},
            "red": {"h_ranges": [[0, 12], [168, 179]], "s_min": 110, "v_min": 110},
            "yellow": {"h_range": [16, 36], "s_min": 110, "v_min": 130},
        },
    }
    arr = np.asarray(img, dtype=np.uint8).copy()
    arr[972:1004, 66:142] = (30, 130, 240)   # blue
    arr[972:1004, 194:270] = (235, 50, 50)   # red
    arr[972:1004, 322:398] = (245, 220, 40)  # yellow
    uaf_img = Image.fromarray(arr)

    calls: list[int] = []

    class _StubDigitNet:
        available = True

        def read_batch(self, crops, field_kinds=None, ocr_fallback=None):
            calls.append(len(crops))
            out = []
            for i, kind in enumerate(field_kinds or []):
                if kind == "uaf_consult":
                    out.append(DigitReading(text="2", value=2, conf=0.99, source="net", field_kind=kind))
                elif kind == "uaf_heat":
                    out.append(DigitReading(text=str(i % 5), value=i % 5, conf=0.99, source="net", field_kind=kind))
                else:
                    out.append(DigitReading(text=str(10 + i), value=10 + i, conf=0.99, source="net", field_kind=kind))
            return out

    dnet = _StubDigitNet()
    ocr = _DummyOcr({"line": "短跑"})
    st = uaf.parse_training_overlay(uaf_img, cal_layout, digit_net=dnet, ocr=ocr)
    assert st.calibrated is True
    assert st.turn_facility_colors[:3] == ["blue", "red", "yellow"]
    assert st.selected_sport_name == "短跑"
    assert st.selected_sport_level == 10
    assert st.consultations_left == 2
    assert st.heat_counters == {"blue": 2, "red": 3, "yellow": 4}
    assert calls == [5]

    grid = uaf.parse_detail_grid(uaf_img, cal_layout, digit_net=dnet, ocr=ocr)
    assert calls == [5, 15]
    assert grid["blue"] == [10, 11, 12, 13, 14]
    assert grid["yellow"] == [20, 21, 22, 23, 24]

    tracker = StateTracker(scenario="uaf")
    uaf.apply_to_tracker(tracker, st)
    assert tracker.state.uaf_extra["consultations_left"] == 2

    # Tab 2..5 with skip_turn_static=True must NOT wipe consultations_left, heat_counters, or prior uaf_levels.
    tracker.state.uaf_extra["uaf_levels"] = {
        "blue": [10, 11, 12, 13, 14],
        "red": [15, 16, 17, 18, 19],
        "yellow": [20, 21, 22, 23, 24],
    }
    st_tab2 = uaf.parse_training_overlay(uaf_img, cal_layout, digit_net=dnet, ocr=ocr, skip_turn_static=True)
    uaf.apply_to_tracker(tracker, st_tab2)
    assert tracker.state.uaf_extra["consultations_left"] == 2
    assert tracker.state.uaf_extra["heat_counters"] == {"blue": 2, "red": 3, "yellow": 4}
    assert tracker.state.uaf_extra["uaf_levels"]["blue"] == [10, 11, 12, 13, 14]
    assert tracker.state.uaf_extra["turn_facility_colors"][:3] == ["blue", "red", "yellow"]


def test_workers_unknown_frame_does_not_mutate_last_page() -> None:
    import threading
    from client.ui.workers import auto_watch_infer_task

    tracker = StateTracker(scenario="larc")
    tracker.state.last_page = "home"
    tracker.state.scanned_tabs = ["speed", "wit"]
    lock = threading.RLock()
    noisy = np.random.default_rng(99).integers(50, 200, size=(1280, 720, 3), dtype=np.uint8)
    pkt = FramePacket(
        seq=5,
        timestamp=1.0,
        canvas=Image.fromarray(noisy),
        raw_size=(720, 1280),
        rect=SimpleNamespace(ox=0, oy=0, cw=720, ch=1280, win_w=720, win_h=1280),
    )

    class _UnknownPipe:
        def parse_frame_with_overlay(self, *args, **kwargs):
            from client.vision.common_parser import CommonFrameParse
            return (CommonFrameParse(page_type="unknown"), None)

    out = auto_watch_infer_task(
        packet=pkt,
        ocr=_DummyOcr(),
        tracker=tracker,
        tracker_lock=lock,
        goal={},
        search_config={},
        use_core_vision=True,
        core_pipeline=_UnknownPipe(),
    )
    assert out.mode == "none"
    assert tracker.state.last_page == "home"
    assert tracker.state.scanned_tabs == ["speed", "wit"]


def test_pipeline_embedder_disables_legacy_cache_and_skips_det_on_empty_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    import client.vision.core.pipeline as pmod

    layout = load_layout_for_scenario("larc")
    arr = _make_mood_canvas((252, 165, 35))
    arr[156:165, 227:504] = (80, 200, 250)
    arr[1105:1165, 31:101] = (245, 205, 45)
    img = Image.fromarray(arr)

    seen_cache_flags: list[bool] = []

    class _SpyMatcher:
        def analyze_slots(self, im, lay, update_cache=True):
            seen_cache_flags.append(bool(update_cache))
            return [
                PortraitSlot(
                    slot_index=0, occupied=True, bbox=(596, 193, 688, 285),
                    is_npc=True, npc_role="director",
                )
            ]

    class _StubEmb:
        available = True

        def try_embed_batch(self, crops):
            return np.zeros((len(crops), 4), dtype=np.float32)

    class _EmptyInvalidDigitNet:
        available = True

        def read_batch(self, crops, field_kinds=None, ocr_fallback=None):
            return [DigitReading("", None, 0.0, "invalid", "delta")]

    class _SpyOcr:
        def __init__(self) -> None:
            self.det_calls = 0

        def read_line(self, crop, **kwargs) -> str:
            return ""

        def read(self, crop, **kwargs):
            self.det_calls += 1
            return []

    monkeypatch.setattr(pmod, "_has_active_base_delta", lambda a, b: int(b[0]) == 370)
    monkeypatch.setattr(pmod, "_has_active_star_delta", lambda a, b: int(b[0]) == 22)

    spy_ocr = _SpyOcr()
    pipe = CoreVisionPipeline(
        slot_net=CoreSlotNet(model_path=Path("missing_slot.onnx")),
        digit_net=_EmptyInvalidDigitNet(),
        embedder=_StubEmb(),
    )
    parsed, _ = pipe.parse_frame_with_overlay(
        img,
        scenario="larc",
        ocr=spy_ocr,
        layout=layout,
        portrait_matcher=_SpyMatcher(),
        update_portrait_cache=True,
        skip_header=True,
        skip_stats=True,
        known_selected_training="speed",
    )
    assert seen_cache_flags == [False]
    assert spy_ocr.det_calls == 0
    assert parsed.training["base_deltas"][3] == 0
    assert parsed.training["star_deltas"][0] == 0


def test_core_vision_pipeline_all_models_slot_fallback_and_no_model_fallback(tmp_path: Path) -> None:
    layout = load_layout_for_scenario("larc")
    arr = _make_mood_canvas((252, 120, 35))  # real CN 上佳 (4) orange H~12
    # Draw energy bar & green training strip so FastPageGate classifies training
    arr[156:165, 227:504] = (80, 200, 250)
    arr[1105:1165, 31:101] = (245, 205, 45)
    img = Image.fromarray(arr)

    # 1) All 3 models ready (stubbed)
    class _StubSlotNet:
        available = True

        def analyze_slots_with_embeddings(self, image, lay, embedder=None):
            s = PortraitSlot(
                slot_index=0, occupied=True, bbox=(592, 185, 700, 293),
                is_npc=False, card_type="speed", has_rainbow=False,
                bond_bars=3, bond_color="green", bond_est=65, has_hint=False,
            )
            return ([s], [np.array([1.0, 0.0], dtype=np.float32)])

    class _StubDigitNet:
        available = True
        batches = 0

        def read_batch(self, crops, field_kinds=None, ocr_fallback=None):
            self.batches += 1
            out = []
            for k in field_kinds:
                if k == "turn":
                    out.append(DigitReading("5", 5, 0.99, "net", k))
                elif k == "stat":
                    out.append(DigitReading("400", 400, 0.99, "net", k))
                elif k == "cap":
                    out.append(DigitReading("1200", 1200, 0.99, "net", k))
                elif k == "skill_pt":
                    out.append(DigitReading("120", 120, 0.99, "net", k))
                else:
                    out.append(DigitReading("0", 0, 0.99, "net", k))
            return out

    class _StubEmbedder:
        available = True

        def try_embed_batch(self, crops):
            return np.stack([np.array([0.0, 1.0], dtype=np.float32) for _ in crops], axis=0)

    dnet = _StubDigitNet()
    pipe_all = CoreVisionPipeline(slot_net=_StubSlotNet(), digit_net=dnet, embedder=_StubEmbedder())
    assert pipe_all.status_summary()["mode_label"] == "v2.2 全模型"

    ocr = _DummyOcr({"line": "速度训练 等级1"})
    parsed, _ = pipe_all.parse_frame_with_overlay(img, scenario="larc", ocr=ocr, layout=layout, update_portrait_cache=False)
    assert parsed.page_type == "training"
    assert parsed.header["mood"] == 4
    assert parsed.header["turns_left"] == 5
    assert parsed.training["stats"] == [400] * 5
    assert parsed.training["stat_caps"] == [1200] * 5
    assert parsed.training["skill_pt"] == 120
    assert dnet.batches == 1
    assert np.allclose(parsed.training["portraits"][0]["embedding"], [1.0, 0.0])

    # 2) SlotNet missing -> falls back to PortraitMatcher AND attaches PortraitEmbedder vector
    class _StubMatcher:
        def __init__(self) -> None:
            self.called = False

        def analyze_slots(self, im, lay, update_cache=True):
            self.called = True
            return [
                PortraitSlot(
                    slot_index=0, occupied=True, bbox=(596, 193, 688, 285),
                    is_npc=False, card_type="speed", bond_bars=2, bond_color="blue", bond_est=45,
                )
            ]

    sm = _StubMatcher()
    pipe_mid = CoreVisionPipeline(
        slot_net=CoreSlotNet(model_path=tmp_path / "missing_slot.onnx"),
        digit_net=dnet,
        embedder=_StubEmbedder(),
    )
    assert pipe_mid.status_summary()["slot_net_ready"] is False
    assert pipe_mid.status_summary()["mode_label"] == "v2.2 混合 (Digit+Embed)"
    parsed_mid, _ = pipe_mid.parse_frame_with_overlay(
        img, scenario="larc", ocr=ocr, layout=layout, portrait_matcher=sm, update_portrait_cache=False
    )
    assert sm.called is True
    assert np.allclose(parsed_mid.training["portraits"][0]["embedding"], [0.0, 1.0])

    # 3) All ONNX missing -> graceful Legacy RapidOCR fallback
    pipe_none = CoreVisionPipeline(
        slot_net=CoreSlotNet(model_path=tmp_path / "no_slot.onnx"),
        digit_net=CoreDigitNet(model_path=tmp_path / "no_digit.onnx"),
        embedder=PortraitEmbedder(model_path=tmp_path / "no_emb.onnx"),
    )
    assert pipe_none.status_summary()["mode_label"] == "Legacy RapidOCR"
    parsed_none, _ = pipe_none.parse_frame_with_overlay(
        img, scenario="larc", ocr=ocr, layout=layout, portrait_matcher=sm, update_portrait_cache=False
    )
    assert parsed_none.page_type == "training"
    assert "embedding" not in parsed_none.training["portraits"][0]


def test_core_vision_pipeline_rejects_unprefixed_delta_false_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    layout = load_layout_for_scenario("larc")
    arr = _make_mood_canvas((252, 165, 35))
    arr[156:165, 227:504] = (80, 200, 250)
    arr[1105:1165, 31:101] = (245, 205, 45)
    img = Image.fromarray(arr)

    import client.vision.core.pipeline as pmod

    # Simulate only delta[3] passing the pixel pre-filter, returning stray '4' without '+'
    monkeypatch.setattr(pmod, "_has_active_base_delta", lambda a, b: int(b[0]) == 370)
    monkeypatch.setattr(pmod, "_has_active_star_delta", lambda a, b: False)

    class _BadDeltaDigitNet:
        available = True

        def read_batch(self, crops, field_kinds=None, ocr_fallback=None):
            return [DigitReading("4", 4, 0.98, "net", "delta")]

    class _EmptySlotNet:
        available = True

        def analyze_slots_with_embeddings(self, image, lay, embedder=None):
            return ([], [])

    pipe = CoreVisionPipeline(slot_net=_EmptySlotNet(), digit_net=_BadDeltaDigitNet(), embedder=PortraitEmbedder(model_path=Path("nonexistent.onnx")))
    ocr = _DummyOcr({"line": ""})
    parsed, _ = pipe.parse_frame_with_overlay(
        img, scenario="larc", ocr=ocr, layout=layout, skip_header=True, skip_stats=True, known_selected_training="power", update_portrait_cache=False
    )
    assert parsed.training["base_deltas"][3] == 0


def test_fast_scanner_supports_uaf_plugin_without_hardcoding_larc() -> None:
    tracker = StateTracker(scenario="uaf")
    layout = load_layout_for_scenario("uaf")
    pkt = FramePacket(
        seq=1,
        timestamp=1.0,
        canvas=Image.new("RGB", (720, 1280), (240, 240, 240)),
        raw_size=(720, 1280),
        rect=SimpleNamespace(ox=0, oy=0, cw=720, ch=1280, win_w=720, win_h=1280),
    )

    class _StubSession:
        latest_seq = 1

        def capture_now(self):
            return pkt

        def burst_mode(self):
            import contextlib
            return contextlib.nullcontext()

    scanner = FastTurnScanner(session=_StubSession(), touch=None, ocr=_DummyOcr(), tracker=tracker, layout=layout)
    assert isinstance(scanner.scenario_plugin, UafVisionPlugin)


def test_drawers_vision_status_card_and_session_config_persistence(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None

    tab = DeviceAndEngineTab()
    assert tab.use_core_vision_cb.isChecked() is True
    tab.set_vision_backend_status(
        {"slot_net_ready": False, "digit_net_ready": True, "embedder_ready": True, "mode_label": "v2.2 混合 (Digit+Embed)"},
        "捕: TheRender · 触: MaaTouch",
        use_core_vision=True,
    )
    txt = tab.vision_status_label.text()
    assert "SlotNet: 回退" in txt
    assert "DigitNet: 就绪" in txt
    assert "Embedder: 就绪" in txt
    assert "MaaTouch" in txt

    tab.use_core_vision_cb.setChecked(False)
    collected = tab.collect_settings()
    assert collected["use_core_vision"] is False
    tab.set_vision_backend_status(None, "捕: ADB · 触: MaaTouch", use_core_vision=False)
    assert "Legacy RapidOCR" in tab.vision_status_label.text()

    store = PresetStore(presets_path=tmp_path / "presets.json", session_path=tmp_path / "session.json")
    cfg = SessionConfig(use_core_vision=False)
    store.save_session_config(cfg)
    reloaded = store.load_session_config()
    assert reloaded.use_core_vision is False
    tab.load_from_config(reloaded)
    assert tab.use_core_vision_cb.isChecked() is False


def test_uaf_color_total_reconciliation_and_non_train_tracking() -> None:
    from client.vision.uaf_parser import UafTrainingState

    plugin = UafVisionPlugin()
    tracker = StateTracker(scenario="uaf")

    # T12: directly read Red spd=14, pow=8; Yellow sta=27, gut=10; Blue wit=4
    # Observed left-side color totals: blue=18, red=46, yellow=79
    tracker.override_turn(12)
    st_t12 = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["red", "yellow", "red", "yellow", "blue"],
        tab_sport_levels=[14, 27, 8, 10, 4],
        consultations_left=3,
        color_level_totals={"blue": 18, "red": 46, "yellow": 79},
        heat_counters={"blue": 0, "red": 0, "yellow": 0},
        parsed_heat_colors=["blue", "red", "yellow"],
    )
    plugin.apply_to_tracker(tracker, st_t12)
    ex = tracker.state.uaf_extra
    assert ex["uaf_levels"]["red"][0] == 14
    assert ex["uaf_levels"]["red"][2] == 8
    assert ex["uaf_levels"]["yellow"][1] == 27
    assert ex["uaf_levels"]["yellow"][3] == 10
    assert ex["uaf_levels"]["blue"][4] == 4
    assert sum(ex["uaf_levels"]["blue"]) == 18
    assert sum(ex["uaf_levels"]["red"]) == 46
    assert sum(ex["uaf_levels"]["yellow"]) == 79
    # T11 is mandatory debut race for default uma_id=100601 (Oguri Cap) -> last_turn_not_train=True
    assert ex.get("last_turn_not_train", False) is True

    # T13 with zero gain across all colors (Rest/Outing/Infirmary/Race) -> last_turn_not_train=True
    tracker.override_turn(13)
    st_t13 = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["blue", "blue", "red", "yellow", "blue"],
        tab_sport_levels=[None, None, 8, 10, 4],
        consultations_left=3,
        color_level_totals={"blue": 18, "red": 46, "yellow": 79},
        heat_counters={"blue": 0, "red": 0, "yellow": 0},
        parsed_heat_colors=["blue", "red", "yellow"],
    )
    plugin.apply_to_tracker(tracker, st_t13)
    assert tracker.state.uaf_extra["last_turn_not_train"] is True

    # T14 with single-color training gain (+12 red) -> last_turn_not_train=False
    tracker.override_turn(14)
    st_t14 = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["red", "blue", "red", "yellow", "blue"],
        tab_sport_levels=[None, None, None, None, None],
        consultations_left=3,
        color_level_totals={"blue": 18, "red": 58, "yellow": 79},
        heat_counters={"blue": 0, "red": 2, "yellow": 0},
        parsed_heat_colors=["blue", "red", "yellow"],
    )
    plugin.apply_to_tracker(tracker, st_t14)
    assert tracker.state.uaf_extra["last_turn_not_train"] is False
    assert sum(tracker.state.uaf_extra["uaf_levels"]["red"]) == 58

    # T15 with +5/+5/+5 (Ryoka outing) -> last_turn_not_train=True
    tracker.override_turn(15)
    st_t15 = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["red", "blue", "red", "yellow", "blue"],
        tab_sport_levels=[None, None, None, None, None],
        consultations_left=3,
        color_level_totals={"blue": 23, "red": 63, "yellow": 84},
        heat_counters={"blue": 0, "red": 2, "yellow": 0},
        parsed_heat_colors=["blue", "red", "yellow"],
    )
    plugin.apply_to_tracker(tracker, st_t15)
    assert tracker.state.uaf_extra["last_turn_not_train"] is True

    # Same-turn skip_static frame must preserve last_turn_not_train and totals
    st_skip = UafTrainingState(calibrated=True, turn_facility_colors=["red", "blue", "red", "yellow", "blue"])
    setattr(st_skip, "_turn_static_skipped", True)
    plugin.apply_to_tracker(tracker, st_skip)
    assert tracker.state.uaf_extra["last_turn_not_train"] is True
    assert sum(tracker.state.uaf_extra["uaf_levels"]["red"]) == 63

    # Real CN UAF sample OCR verification (when raw captures exist locally)
    raw_run1 = Path(__file__).resolve().parents[2] / ".gemini" / "vision_data" / "raw" / "uaf" / "run1"
    sample_png = raw_run1 / "uaf_20261223_223142_840_00061.png"
    if sample_png.is_file():
        from client.vision.ocr import OcrEngine

        layout = load_layout_for_scenario("uaf")
        img = Image.open(sample_png)
        ocr = OcrEngine()
        parsed_uaf = plugin.parse_training_overlay(img, layout, ocr=ocr)
        assert parsed_uaf.color_level_totals == {"blue": 82, "red": 21, "yellow": 39}
