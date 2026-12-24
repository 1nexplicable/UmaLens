"""Regression tests for #84 Audit Fix Wave (Vision, Plugins, AnchorAlign, Day-1 UAF Toolchain)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from client.core.state_tracker import StateTracker
from client.device.capture import FramePacket
from client.vision.core.anchor_align import ContentRect, detect_content_rect
from client.vision.common_parser import CommonFrameParse, load_layout, load_layout_for_scenario, parse_frame
from client.vision.core.digit_net import FIELD_RANGES, CoreDigitNet, DigitReading, is_empty_digit_crop, validate_digit_value
from client.vision.core.page_gate import FastPageGate
from client.vision.core.pipeline import CoreVisionPipeline
from client.vision.core.portrait_embed import extract_inner_portrait_crop
from client.vision.formation_parser import CardThumbMatcher
from client.vision.scenarios.uaf_plugin import UafVisionPlugin
from client.vision.uaf_parser import UafTrainingState

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_mod(name: str, rel_path: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_calibrated_uaf_layout() -> dict[str, Any]:
    cfg = load_layout_for_scenario("uaf")
    raw = json.loads((REPO_ROOT / "client" / "layouts" / "720x1280_uaf.json").read_text(encoding="utf-8"))
    assert raw["calibrated"] is True
    assert raw["training"]["decide_chevron_y"] == [1100, 1170]
    return cfg


def test_p0_1_collect_frames_and_label_slots_run_id_link(tmp_path: Path) -> None:
    collect = _load_mod("_audit_collect_frames", "training/vision/collect_frames.py")
    label = _load_mod("_audit_label_slots_ui", "training/vision/label_slots_ui.py")

    raw_root = tmp_path / "raw" / "uaf"
    # Subfolder mode (new default in collect_frames.py)
    run_a = raw_root / "run_20261223_100000"
    run_b = raw_root / "run_20261223_110000"
    pkt = FramePacket(
        canvas=Image.new("RGB", (720, 1280), (100, 140, 180)),
        rect=ContentRect.identity(720, 1280),
        raw_size=(720, 1280),
        seq=1,
        timestamp=1.0,
    )
    ca = collect.FrameCollector(run_a, scenario="uaf", run_id="run_20261223_100000")
    cb = collect.FrameCollector(run_b, scenario="uaf", run_id="run_20261223_110000")
    pa = ca.consider_frame(pkt)
    pb = cb.consider_frame(pkt)
    assert pa is not None and pb is not None
    assert pa.parent == run_a
    manifest = json.loads((run_a / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert manifest["run_id"] == "run_20261223_100000"

    assert label._infer_run_id(pa, raw_root) == "run_20261223_100000"
    assert label._infer_run_id(pb, raw_root) == "run_20261223_110000"

    # Legacy flat filenames ("uaf_20261223_153045_123_00001.png") must NOT collapse into "uaf"
    f1 = raw_root / "uaf_20261223_153045_123_00001.png"
    f2 = raw_root / "uaf_20261223_164500_456_00001.png"
    assert label._infer_run_id(f1, raw_root) == "uaf_20261223_153045"
    assert label._infer_run_id(f2, raw_root) == "uaf_20261223_164500"
    assert label._infer_run_id(f1, raw_root) != label._infer_run_id(f2, raw_root)


def test_p0_4_and_p1_2_uaf_levels_backfill_detail_grid_and_heat_preservation() -> None:
    cfg = _make_calibrated_uaf_layout()
    plugin = UafVisionPlugin()
    # Synthetic uncalibrated layout still falls back safely.
    uncal = dict(cfg, calibrated=False)
    assert plugin.parse_training_overlay(Image.new("RGB", (720, 1280)), uncal).calibrated is False
    assert plugin.classify_page_override(np.zeros((1280, 720, 3), dtype=np.uint8), uncal) is None
    tracker = StateTracker(scenario="uaf")

    # Tightened field ranges in digit_net.py
    assert FIELD_RANGES["uaf_consult"] == (0, 3)
    assert FIELD_RANGES["uaf_heat"] == (0, 4)
    assert validate_digit_value("2", "uaf_consult") == 2
    assert validate_digit_value("4", "uaf_consult") is None
    assert validate_digit_value("4", "uaf_heat") == 4
    assert validate_digit_value("5", "uaf_heat") is None

    # Tab 1: speed is red, sport_level=27, consult=2, heat=(blue=2, red=None, yellow=1)
    # Pre-seed red heat=3 to verify None NEVER overwrites it with 0!
    tracker.state.uaf_extra = {
        "turn_facility_colors": ["red", "blue", "yellow", "blue", "red"],
        "consultations_left": 3,
        "heat_counters": {"blue": 0, "red": 3, "yellow": 0},
        "uaf_levels": {"blue": [0, 0, 0, 0, 0], "red": [0, 0, 0, 0, 0], "yellow": [0, 0, 0, 0, 0]},
    }
    st1 = UafTrainingState(
        calibrated=True,
        selected_training="speed",
        selected_sport_level=27,
        turn_facility_colors=["red", "blue", "yellow", "blue", "red"],
        consultations_left=2,
        heat_counters={"blue": 2, "red": 0, "yellow": 1},
        parsed_heat_colors=["blue", "yellow"],  # red missed (None)
    )
    plugin.apply_to_tracker(tracker, st1)
    assert tracker.state.uaf_extra["uaf_levels"]["red"][0] == 27
    assert tracker.state.uaf_extra["consultations_left"] == 2
    assert tracker.state.uaf_extra["heat_counters"] == {"blue": 2, "red": 3, "yellow": 1}

    # Detail grid via CoreVisionPipeline.parse_frame_with_overlay(page="uaf_detail")
    class _FakeDigitNet:
        available = True

        def read_batch(self, crops: Any, field_kinds: Any = None, ocr_fallback: Any = None) -> list[DigitReading]:
            return [DigitReading(text=str(10 + i), value=10 + i, conf=0.95, source="net", field_kind="uaf_level") for i in range(len(crops))]

    class _FakeEmptySlot:
        available = False

    class _FakeEmptyEmb:
        available = False

    pipe = CoreVisionPipeline(slot_net=_FakeEmptySlot(), digit_net=_FakeDigitNet(), embedder=_FakeEmptyEmb())  # type: ignore[arg-type]
    parsed, overlay = pipe.parse_frame_with_overlay(
        Image.new("RGB", (720, 1280), (120, 150, 190)),
        scenario="uaf",
        layout=cfg,
        plugin=plugin,
        known_page_type="uaf_detail",
    )
    assert parsed.page_type == "uaf_detail"
    assert overlay is not None and overlay.detail_grid_parsed is True
    plugin.apply_to_tracker(tracker, overlay)
    assert tracker.state.uaf_extra["uaf_levels"]["blue"] == [10, 11, 12, 13, 14]
    assert tracker.state.uaf_extra["uaf_levels"]["red"] == [15, 16, 17, 18, 19]
    assert tracker.state.uaf_extra["uaf_levels"]["yellow"] == [20, 21, 22, 23, 24]
    # Detail modal merge must preserve prior consultations/heat/colors
    assert tracker.state.uaf_extra["consultations_left"] == 2
    assert tracker.state.uaf_extra["heat_counters"] == {"blue": 2, "red": 3, "yellow": 1}


def test_p1_1_and_p2_5_uaf_page_gate_and_white_flash_transition() -> None:
    cfg = _make_calibrated_uaf_layout()
    plugin = UafVisionPlugin()
    gate = FastPageGate()

    # White flash transition with faint noise (mean > 244, std ~ 10 < 14)
    flash = np.full((1280, 720, 3), 250, dtype=np.uint8)
    flash[500:640, :] = 215
    assert gate.classify(flash, cfg).page_type == "transition"

    # UAF training frame with vivid blue/red/yellow pills (NO green bar, NO chevron)
    arr = np.full((1280, 720, 3), 120, dtype=np.uint8)
    arr[:400, :] = (165, 205, 240)
    arr[400:900, :] = (115, 165, 105)
    ecfg = cfg["header"]["energy_bar"]
    arr[ecfg["y0"] : ecfg["y1"], ecfg["x0"] : ecfg["x1"]] = (60, 200, 90)
    arr[1184:1236, 18:142] = (248, 248, 248)
    arr[850:908, 30:690] = (248, 248, 248)
    pill_colors = [(30, 120, 245), (235, 50, 50), (245, 205, 30), (30, 120, 245), (235, 50, 50)]
    for box, col in zip(cfg["uaf_training"]["facility_color_pills"], pill_colors):
        x0, y0, x1, y1 = box
        arr[y0:y1, x0:x1] = col
    res = gate.classify(arr, cfg, plugin=plugin)
    assert res.page_type == "training"
    assert res.used_ocr is False

    # Green modal header with "运动等级" routes to uaf_detail
    modal = np.full((1280, 720, 3), 220, dtype=np.uint8)
    mx0, my0, mx1, my1 = cfg["page_anchors"]["detail_modal_title"]
    modal[my0:my1, mx0:mx1] = (60, 175, 95)

    class _ModalOcr:
        def read_line(self, _img: Any) -> str:
            return "UAF 运动等级"

    mres = gate.classify(modal, cfg, ocr=_ModalOcr(), plugin=plugin)
    assert mres.page_type == "uaf_detail"
    assert mres.used_ocr is True


def test_p1_7_pipeline_unprefixed_delta_fallback_layout_none_and_lazy_status() -> None:
    class _StubDigitNet:
        available = True

        def read_batch(self, crops: Any, field_kinds: Any = None, ocr_fallback: Any = None) -> list[DigitReading]:
            out = []
            for k in field_kinds:
                if k == "delta":
                    # source="net" WITHOUT leading '+' -> must trigger det+rec fallback if read_line also drops '+'
                    out.append(DigitReading(text="21", value=21, conf=0.92, source="net", field_kind="delta"))
                else:
                    out.append(DigitReading(text="100", value=100, conf=0.95, source="net", field_kind=k))
            return out

    class _StubSlot:
        available = False

    class _StubEmb:
        available = False

    class _StubOcr:
        def __init__(self) -> None:
            self.read_calls = 0

        def read_line(self, _crop: Any, upscale: float = 2.0) -> str:
            return "21"  # omits '+'

        def read(self, _crop: Any, upscale: float = 2.0) -> list[Any]:
            self.read_calls += 1
            return [type("B", (), {"text": "+21", "y0": 0, "x0": 0})()]

    pipe = CoreVisionPipeline(slot_net=_StubSlot(), digit_net=_StubDigitNet(), embedder=_StubEmb())  # type: ignore[arg-type]
    # status_summary(lazy_load=False) must NOT construct InferenceSession
    unloaded = CoreVisionPipeline(lazy_load=True)
    summary = unloaded.status_summary(lazy_load=False)
    assert unloaded._slot_loaded is False and unloaded._digit_loaded is False and unloaded._embedder_loaded is False
    assert isinstance(summary["mode_label"], str)

    # layout=None must default to 720x1280_common.json without KeyError
    img = Image.new("RGB", (720, 1280), (100, 100, 100))
    parsed_none, _ = pipe.parse_frame_with_overlay(img, layout=None, ocr=_StubOcr(), known_page_type="transition")  # type: ignore[arg-type]
    assert parsed_none.page_type == "transition"

    # Un-prefixed base_delta with source="net" recovers '+21' via read() instead of returning 0
    arr = np.full((1280, 720, 3), 100, dtype=np.uint8)
    cfg = load_layout("720x1280_common.json")
    dx0, dy0, dx1, dy1 = cfg["training"]["deltas"][0]
    arr[dy0 + 10 : dy1 - 10, dx0 + 20 : dx1 - 20] = (255, 130, 0)
    arr[dy0 + 15 : dy1 - 15, dx0 + 30 : dx1 - 30] = (255, 255, 255)
    ocr = _StubOcr()
    parsed, _ = pipe.parse_frame_with_overlay(
        Image.fromarray(arr),
        layout=cfg,
        ocr=ocr,  # type: ignore[arg-type]
        known_page_type="training",
        skip_header=True,
        skip_stats=True,
        known_selected_training="speed",
        run_scenario_plugin=False,
    )
    assert ocr.read_calls >= 1
    assert parsed.training["deltas"][0] == 21


def test_p1_8_label_slots_ui_uaf_detail_modal_gate() -> None:
    label = _load_mod("_audit_label_slots_ui", "training/vision/label_slots_ui.py")
    cfg = _make_calibrated_uaf_layout()

    black = Image.new("RGB", (720, 1280), (0, 0, 0))
    assert label._is_uaf_detail_modal_frame(black, cfg) is False

    white_home = Image.new("RGB", (720, 1280), (240, 240, 240))
    assert label._is_uaf_detail_modal_frame(white_home, cfg) is False

    modal_arr = np.full((1280, 720, 3), 220, dtype=np.uint8)
    x0, y0, x1, y1 = cfg["uaf_detail_grid"]["modal_anchor"]
    modal_arr[y0:y1, x0:x1] = (60, 175, 95)
    modal_img = Image.fromarray(modal_arr)
    assert label._is_uaf_detail_modal_frame(modal_img, cfg) is True

    class _FmtOcr:
        def read_line(self, _img: Any) -> str:
            return "编成信息"

    class _UafOcr:
        def read_line(self, _img: Any) -> str:
            return "竞技项目等级"

    assert label._is_uaf_detail_modal_frame(modal_img, cfg, ocr=_FmtOcr()) is False
    assert label._is_uaf_detail_modal_frame(modal_img, cfg, ocr=_UafOcr()) is True


def test_p2_fixes_common_to_dict_verify_embedder_anchor_align_and_empty_thin_one() -> None:
    # P2 #7d: CommonFrameParse.to_dict() is JSON-safe with numpy embeddings
    pf = CommonFrameParse(
        page_type="training",
        training={"portraits": [{"slot_index": 0, "embedding": np.array([0.5, 0.5], dtype=np.float32)}]},
    )
    encoded = json.dumps(pf.to_dict())
    assert "[0.5, 0.5]" in encoded

    # P2 #2: verify_embedder circular crop matches runtime extract_inner_portrait_crop (2px inset + symmetric pad)
    ve = _load_mod("_audit_verify_embedder", "training/vision/verify_embedder.py")
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 255, size=(1280, 720, 3), dtype=np.uint8)
    rt = extract_inner_portrait_crop(frame, cx=715, cy=20, radius=42, inner_ratio=0.62, out_size=96)
    off = ve._extract_inner_from_frame(frame, cx=715, cy=20, radius=42, inner_ratio=0.62)
    assert np.array_equal(rt, off)

    # P2 #4: bright white margins on already-9:16 modal frame are NOT trimmed by AnchorAlign
    arr = np.full((1280, 720, 3), 255, dtype=np.uint8)
    arr[120:1160, 80:640] = rng.integers(20, 180, size=(1040, 560, 3), dtype=np.uint8)
    rect = detect_content_rect(arr)
    assert rect.is_full_frame

    # P2 #5: thin white "1" occupying ~0.7% of a wide 118x50 blue box is NOT dropped as empty
    thin = np.full((50, 118, 3), (30, 120, 220), dtype=np.uint8)
    thin[14:35, 58:60] = (255, 255, 255)  # 42 px / 5900 px = 0.71%
    assert is_empty_digit_crop(thin) is False

    # P2 #1: CardThumbMatcher.match() passes normalized 64x48 crop to embedder (same as register())
    seen_shapes: list[tuple[int, int, int]] = []

    class _SpyEmb:
        available = True
        embed_dim = 4

        def embed_one(self, img: np.ndarray) -> np.ndarray:
            seen_shapes.append(img.shape)
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def try_embed_batch(self, imgs: list[np.ndarray]) -> np.ndarray:
            return np.stack([self.embed_one(im) for im in imgs], axis=0)

    matcher = CardThumbMatcher(enabled=True, embedder=_SpyEmb(), use_embedder=True)  # type: ignore[arg-type]
    matcher._loaded = True
    matcher._features = {"1": (np.ones(1296), np.ones(432), np.ones(144))}
    matcher._embeddings = {"1": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)}
    matcher._index = {"1": {"card_id": 30001, "card_type": 0}}
    matcher.match(np.full((120, 160, 3), 128, dtype=np.uint8))
    assert seen_shapes == [(48, 64, 3)]


def test_p2_3_common_parse_frame_skips_unused_plugin_overlay() -> None:
    calls = {"plugin": 0}

    class _SpyPipe:
        def parse_frame_with_overlay(self, *_args: Any, **kwargs: Any) -> tuple[CommonFrameParse, None]:
            if kwargs.get("run_scenario_plugin", True):
                calls["plugin"] += 1
            return (CommonFrameParse(page_type="training"), None)

    parse_frame(Image.new("RGB", (720, 1280)), layout=load_layout("720x1280_common.json"), core_pipeline=_SpyPipe())
    assert calls["plugin"] == 0
