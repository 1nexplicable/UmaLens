"""End-to-end CN UAF Vision v2.2 tests (synthetic unit tests + live 7-shot check when present)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from client.core.fast_scanner import FastTurnScanner
from client.core.state_tracker import StateTracker
from client.device.capture import FramePacket
from client.vision.common_parser import (
    _has_uaf_bonus_pill,
    classify_page,
    load_layout_for_scenario,
    parse_training,
)
from client.vision.core.anchor_align import ContentRect
from client.vision.core.page_gate import FastPageGate, classify_mood_hsv
from client.vision.core.pipeline import CoreVisionPipeline
from client.vision.ocr import OcrEngine
from client.vision.scenarios import get_scenario_plugin

UAF_SHOTS = {
    "img1": "media_1798035595499_3033bd99.jpg",
    "img2": "media_1798035595521_0dcb5da4.jpg",
    "img3": "media_1798035595514_403b7ed0.jpg",
    "img4": "media_1798035595544_3b142eaa.jpg",
    "img5": "media_1798035595541_ccd25921.jpg",
    "img6": "media_1798035595561_8bfb9160.jpg",
    "img7": "media_1798035595584_f09f1578.jpg",
}


class _StubOcr:
    def __init__(self, text_map: dict[tuple[int, int], str] | None = None, default: str = "") -> None:
        self.text_map = text_map or {}
        self.default = default
        self.calls: list[tuple[int, int]] = []

    def read_line(self, crop: Image.Image, **_kw: Any) -> str:
        self.calls.append(crop.size)
        return self.text_map.get(crop.size, self.default)

    def read(self, crop: Image.Image, **_kw: Any) -> list[Any]:
        self.calls.append(crop.size)
        return []


def _paint_bonus_pill(arr: np.ndarray, box: list[int]) -> None:
    x0, y0, x1, y1 = box
    # White pill body
    arr[y0 + 8 : y1 - 8, x0 + 18 : x1 - 18] = (255, 255, 255)
    # Gold border around pill
    arr[y0 + 4 : y0 + 8, x0 + 18 : x1 - 18] = (245, 200, 40)
    arr[y1 - 8 : y1 - 4, x0 + 18 : x1 - 18] = (245, 200, 40)
    arr[y0 + 8 : y1 - 8, x0 + 12 : x0 + 18] = (245, 200, 40)
    # Warm orange '+3' stroke pixels inside white body
    arr[y0 + 16 : y0 + 30, x0 + 40 : x0 + 70] = (245, 110, 20)


def test_uaf_bonus_pill_detector_rejects_sleeve_and_detects_pill() -> None:
    # Plain dark/empty background -> False
    empty = np.full((49, 118, 3), 60, dtype=np.uint8)
    assert _has_uaf_bonus_pill(empty) is False

    # Red tracksuit + white zipper (no gold border) -> False
    sleeve = np.full((49, 118, 3), (200, 35, 35), dtype=np.uint8)
    sleeve[:, 50:72] = (250, 250, 250)
    assert _has_uaf_bonus_pill(sleeve) is False

    # Glowing white/gold pill with orange +N -> True
    pill = np.full((49, 118, 3), 70, dtype=np.uint8)
    _paint_bonus_pill(pill, [0, 0, 118, 49])
    assert _has_uaf_bonus_pill(pill) is True


def test_uaf_chevron_authoritative_and_bonus_independent_of_base() -> None:
    layout = load_layout_for_scenario("uaf")
    tcfg = layout["training"]
    arr = np.full((1280, 720, 3), 90, dtype=np.uint8)

    # Paint golden chevron on 'guts' (tab 3)
    cx = int(tcfg["button_centers_x"][3])
    cy0, cy1 = tcfg["decide_chevron_y"]
    arr[cy0:cy1, cx - 30 : cx + 30] = (255, 210, 40)

    # Paint bonus pills on stamina (col 1, base=0!) and guts (col 3)
    _paint_bonus_pill(arr, tcfg["bonus_deltas"][1])
    _paint_bonus_pill(arr, tcfg["bonus_deltas"][3])

    ocr = _StubOcr(default="+3")
    parsed_tr = parse_training(
        Image.fromarray(arr, mode="RGB"),
        ocr,  # type: ignore[arg-type]
        layout,
        update_portrait_cache=False,
        skip_stats=True,
    )
    assert parsed_tr["selected_training"] == "guts"
    assert parsed_tr["facility_banner"] == ""
    assert parsed_tr["base_deltas"] == [0, 0, 0, 0, 0, 0]
    assert parsed_tr["bonus_deltas"] == [0, 3, 0, 3, 0, 0]
    assert parsed_tr["deltas"] == [0, 3, 0, 3, 0, 0]


def test_uaf_consult_modal_gate_and_fast_scanner_zero_tap_abort() -> None:
    layout = load_layout_for_scenario("uaf")
    modal = np.full((1280, 720, 3), (60, 65, 70), dtype=np.uint8)
    modal[90:1160, 32:688] = (245, 245, 245)
    modal[38:90, 230:490] = (90, 195, 60)

    ocr = _StubOcr(default="商量")
    gate_res = FastPageGate().classify(modal, layout, ocr=ocr)
    assert gate_res.page_type == "uaf_consult"
    assert gate_res.used_ocr is True
    assert classify_page(Image.fromarray(modal, mode="RGB"), ocr, layout) == "uaf_consult"  # type: ignore[arg-type]

    taps: list[tuple[int, int]] = []

    class _TouchSpy:
        def tap_canvas(self, x: int, y: int, **_kw: Any) -> None:
            taps.append((x, y))

    pkt = FramePacket(
        seq=1,
        timestamp=1.0,
        canvas=Image.fromarray(modal, mode="RGB"),
        rect=ContentRect.identity(720, 1280),
        raw_size=(720, 1280),
    )

    class _Sess:
        latest_seq = 1

        def burst_mode(self, fps: float | None = None):
            from contextlib import nullcontext

            return nullcontext()

        def capture_now(self) -> FramePacket:
            return pkt

    tracker = StateTracker(scenario="uaf")
    scanner = FastTurnScanner(
        session=_Sess(),  # type: ignore[arg-type]
        touch=_TouchSpy(),  # type: ignore[arg-type]
        ocr=ocr,  # type: ignore[arg-type]
        tracker=tracker,
        layout=layout,
        classify_page_fn=lambda _img: "uaf_consult",
    )
    res = scanner.scan_turn(allow_home_enter=True, update_portrait_cache=False)
    assert res.status == "aborted_on_detail"
    assert res.taps_performed == 0
    assert taps == []


def test_mood_hsv_distinguishes_cn_normal_3_from_good_4() -> None:
    layout = load_layout_for_scenario("uaf")
    for exp_mood, exp_cn, rgb in (
        (5, "极佳", (249, 86, 132)),  # H~171
        (4, "上佳", (254, 145, 59)),  # H~13
        (3, "普通", (252, 198, 31)),  # H~23 (live CN URA/UAF/L'Arc 普通!)
    ):
        arr = np.full((1280, 720, 3), 240, dtype=np.uint8)
        arr[142:184, 538:652] = rgb
        cn, val, conf = classify_mood_hsv(arr, layout)
        assert val == exp_mood and cn == exp_cn and conf >= 0.65


def test_uaf_pipeline_skips_banner_ocr_on_training() -> None:
    layout = load_layout_for_scenario("uaf")
    tcfg = layout["training"]
    arr = np.full((1280, 720, 3), 90, dtype=np.uint8)
    cx = int(tcfg["button_centers_x"][0])
    cy0, cy1 = tcfg["decide_chevron_y"]
    arr[cy0:cy1, cx - 30 : cx + 30] = (255, 210, 40)
    # Paint energy bar + white 返回 button so FastPageGate picks training/speed via chevron
    eb = layout["header"]["energy_bar"]
    arr[eb["y0"] : eb["y1"], eb["x0"] : eb["x1"]] = (40, 210, 80)
    arr[1184:1236, 18:142] = (248, 248, 248)

    ocr = _StubOcr(default="0%")
    pipe = CoreVisionPipeline(lazy_load=True)
    parsed, _ov = pipe.parse_frame_with_overlay(
        Image.fromarray(arr, mode="RGB"),
        scenario="uaf",
        ocr=ocr,  # type: ignore[arg-type]
        layout=layout,
        update_portrait_cache=False,
        read_goal_box=False,
        skip_header=True,
        skip_stats=True,
        run_scenario_plugin=False,
    )
    assert parsed.page_type == "training"
    assert parsed.training["selected_training"] == "speed"
    assert parsed.training["facility_banner"] == ""
    bx0, by0, bx1, by1 = tcfg["facility_banner"]
    assert (bx1 - bx0, by1 - by0) not in ocr.calls


def _live_uaf_dir() -> Path | None:
    raw = os.environ.get("UMA_UAF_LIVE_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    try:
        return p if p.is_dir() and all((p / f).is_file() for f in UAF_SHOTS.values()) else None
    except OSError:
        return None


@pytest.mark.skipif(_live_uaf_dir() is None, reason="Set UMA_UAF_LIVE_DIR to run live CN UAF E2E test")
def test_live_uaf_core_deltas_mood_and_gates() -> None:
    upload_dir = _live_uaf_dir()
    assert upload_dir is not None
    layout = load_layout_for_scenario("uaf")
    pipe = CoreVisionPipeline(lazy_load=False)
    ocr = OcrEngine()
    plugin = get_scenario_plugin("uaf")

    # Img 1: Summer Camp guts
    img1 = Image.open(upload_dir / UAF_SHOTS["img1"]).convert("RGB")
    p1, _ = pipe.parse_frame_with_overlay(
        img1, scenario="uaf", ocr=ocr, layout=layout, plugin=plugin, update_portrait_cache=False, read_goal_box=False
    )
    assert p1.page_type == "training"
    assert p1.header["turn"] == 36
    assert p1.header["turns_left"] == 9
    assert p1.header["mood"] == 5
    assert p1.training["selected_training"] == "guts"
    assert p1.training["stats"] == [611, 305, 424, 585, 239]
    assert p1.training["stat_caps"] == [1737, 1511, 1530, 1500, 1311]
    assert p1.training["skill_pt"] == 985
    assert p1.training["base_deltas"] == [4, 0, 1, 19, 0, 6]
    assert p1.training["bonus_deltas"] == [0, 0, 0, 1, 0, 0]
    assert p1.training["deltas"] == [4, 0, 1, 20, 0, 6]
    assert p1.training["fail_rate_pct"] == 0
    assert p1.training["button_hints"] == [True, False, True, False, True]
    assert p1.training["portraits"] == []

    # Img 2: Home (must NOT be hijacked by golden 外出 button overlapping decide_chevron_y!)
    img2 = Image.open(upload_dir / UAF_SHOTS["img2"]).convert("RGB")
    p2, _ = pipe.parse_frame_with_overlay(
        img2, scenario="uaf", ocr=ocr, layout=layout, plugin=plugin, update_portrait_cache=False, read_goal_box=False
    )
    assert p2.page_type == "home"
    assert p2.header["turn"] == 0
    assert p2.header["turns_left"] == 11
    assert p2.header["mood"] == 3
    assert p2.home["stats"] == [178, 108, 164, 119, 105]
    assert p2.home["stat_caps"] == [1732, 1509, 1525, 1500, 1309]
    assert p2.home["skill_pt"] == 120

    # Img 3: UAF 15-sport detail modal
    img3 = Image.open(upload_dir / UAF_SHOTS["img3"]).convert("RGB")
    p3, ov3 = pipe.parse_frame_with_overlay(
        img3, scenario="uaf", ocr=ocr, layout=layout, plugin=plugin, update_portrait_cache=False, read_goal_box=False
    )
    assert p3.page_type == "uaf_detail"
    assert ov3 is not None and ov3.detail_grid_parsed is True
    assert ov3.uaf_levels == {"blue": [1] * 5, "red": [1] * 5, "yellow": [1] * 5}

    # Img 4: Normal speed
    img4 = Image.open(upload_dir / UAF_SHOTS["img4"]).convert("RGB")
    p4, _ = pipe.parse_frame_with_overlay(
        img4, scenario="uaf", ocr=ocr, layout=layout, plugin=plugin, update_portrait_cache=False, read_goal_box=False
    )
    assert p4.page_type == "training"
    assert p4.header["turn"] == 0
    assert p4.header["turns_left"] == 11
    assert p4.header["mood"] == 3
    assert p4.training["selected_training"] == "speed"
    assert p4.training["base_deltas"] == [11, 0, 1, 0, 0, 11]
    assert p4.training["bonus_deltas"] == [1, 0, 0, 1, 0, 1]
    assert p4.training["deltas"] == [12, 0, 1, 1, 0, 12]
    assert p4.training["fail_rate_pct"] == 0

    # Img 5: Consultation modal -> zero-tap modal
    img5 = Image.open(upload_dir / UAF_SHOTS["img5"]).convert("RGB")
    g5 = pipe.page_gate.classify(img5, layout, ocr=ocr, plugin=plugin)
    assert g5.page_type == "uaf_consult"

    # Img 6: Event
    img6 = Image.open(upload_dir / UAF_SHOTS["img6"]).convert("RGB")
    p6, _ = pipe.parse_frame_with_overlay(
        img6, scenario="uaf", ocr=ocr, layout=layout, plugin=plugin, update_portrait_cache=False, read_goal_box=False
    )
    assert p6.page_type == "event"
    assert p6.header["turn"] == 3
    assert p6.header["turns_left"] == 8
    assert p6.header["mood"] == 4
    assert p6.event["event_title"] == "尽享比赛与美食"
    assert len(p6.event["options"]) == 2

    # Img 7: Normal guts + Blue Heat (bonus_deltas active on stamina/wit even though base==0!)
    img7 = Image.open(upload_dir / UAF_SHOTS["img7"]).convert("RGB")
    p7, _ = pipe.parse_frame_with_overlay(
        img7, scenario="uaf", ocr=ocr, layout=layout, plugin=plugin, update_portrait_cache=False, read_goal_box=False
    )
    assert p7.page_type == "training"
    assert p7.header["turn"] == 13
    assert p7.header["turns_left"] == 11
    assert p7.header["mood"] == 4
    assert p7.training["selected_training"] == "guts"
    assert p7.training["stats"] == [257, 159, 234, 216, 144]
    assert p7.training["stat_caps"] == [1732, 1509, 1525, 1500, 1309]
    assert p7.training["skill_pt"] == 413
    assert p7.training["base_deltas"] == [6, 0, 2, 24, 0, 13]
    assert p7.training["bonus_deltas"] == [3, 3, 4, 5, 3, 21]
    assert p7.training["deltas"] == [9, 3, 6, 29, 3, 34]
    assert p7.training["fail_rate_pct"] == 0
    assert len(p7.training["portraits"]) == 4
