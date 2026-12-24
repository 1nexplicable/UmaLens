"""Calibration and parser unit tests for CN UAF (Ready! GO!) 720x1280 layout."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from client.core.state_tracker import StateTracker
from client.vision.common_parser import load_layout_for_scenario
from client.vision.core.digit_net import DigitReading
from client.vision.scenarios.uaf_plugin import UafVisionPlugin
from client.vision.uaf_parser import (
    UafTrainingState,
    classify_uaf_color,
    normalize_uaf_int,
    parse_uaf_overlay,
)


class _MapOcr:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls = 0

    def read_line(self, crop: Image.Image, **kwargs: Any) -> str:
        self.calls += 1
        return str(self._fn(crop, self.calls, kwargs))


def test_uaf_layout_schema_and_non_overlapping_rois() -> None:
    cfg = load_layout_for_scenario("uaf")
    assert cfg["scenario"] == "uaf"
    assert cfg["calibrated"] is True
    assert cfg["canvas"] == {"width": 720, "height": 1280}
    assert "uaf_consult" in cfg["home"]["buttons"]

    tcfg = cfg["training"]
    assert tcfg["fail_rate_has_cjk"] is True
    assert len(tcfg["deltas"]) == 6
    assert len(tcfg["bonus_deltas"]) == 6
    for base_b, bonus_b in zip(tcfg["deltas"], tcfg["bonus_deltas"]):
        assert bonus_b[3] <= base_b[1], f"bonus_deltas {bonus_b} overlaps deltas {base_b}"

    pcfg = tcfg["portraits"]
    assert pcfg["allow_max_bond_pill"] is True
    assert pcfg["allow_npc_white_ring"] is False
    assert pcfg["slot_envelope_offset"] == [-50, -54, 58, 54]

    ucfg = cfg["uaf_training"]
    assert len(ucfg["facility_color_pills"]) == 5
    assert len(ucfg["button_level_boxes"]) == 5
    for entry in ucfg["button_level_boxes"]:
        assert {"normal", "linked", "raised"} <= set(entry.keys())
    assert set(ucfg["heat_pill_boxes"].keys()) == {"blue", "red", "yellow"}
    assert "consultations_left_box" in ucfg

    matrix = cfg["uaf_detail_grid"]["sport_levels_matrix"]
    assert set(matrix.keys()) == {"blue", "red", "yellow"}
    for row in matrix.values():
        assert len(row) == 5
        for a, b in zip(row, row[1:]):
            assert a[2] <= b[0], f"detail grid overlap: {a} vs {b}"
    assert "modal_anchor" in cfg["uaf_consult_modal"]


def test_classify_uaf_color_pastel_cards_and_nfkc_int() -> None:
    cfg = load_layout_for_scenario("uaf")
    assert classify_uaf_color(Image.new("RGB", (18, 32), (255, 195, 177)), cfg) == "red"
    assert classify_uaf_color(Image.new("RGB", (18, 32), (171, 224, 255)), cfg) == "blue"
    assert classify_uaf_color(Image.new("RGB", (18, 32), (255, 240, 152)), cfg) == "yellow"
    assert classify_uaf_color(Image.new("RGB", (18, 32), (250, 250, 250)), cfg) is None

    assert normalize_uaf_int("①") == 1
    assert normalize_uaf_int("②") == 2
    assert normalize_uaf_int("③") == 3
    assert normalize_uaf_int("剩余2次") == 2
    assert normalize_uaf_int("no digits") is None


def test_uaf_classify_page_override_modals_training_home_and_event() -> None:
    cfg = load_layout_for_scenario("uaf")
    plugin = UafVisionPlugin()

    # Blank green modal -> None (defers to FastPageGate OCR)
    modal = np.full((1280, 720, 3), 245, dtype=np.uint8)
    mx0, my0, mx1, my1 = cfg["page_anchors"]["detail_modal_title"]
    modal[my0:my1, mx0:mx1] = (90, 195, 60)
    assert plugin.classify_page_override(modal, cfg) is None

    # uaf_detail modal: 3 vertical left color panels (blue/red/yellow)
    detail = modal.copy()
    detail[130:395, 28:220] = (60, 165, 245)
    detail[425:690, 28:220] = (245, 80, 85)
    detail[720:920, 28:220] = (250, 200, 50)
    assert plugin.classify_page_override(detail, cfg) == "uaf_detail"

    # uaf_consult modal: 3 horizontal swap headers
    consult = modal.copy()
    consult[830:865, 30:235] = (60, 165, 245)
    consult[830:865, 255:465] = (245, 80, 85)
    consult[830:865, 485:690] = (250, 200, 50)
    assert plugin.classify_page_override(consult, cfg) == "uaf_consult"

    # Home screen with golden Outing button overlapping decide_chevron_y but <3 color pills -> None
    home = np.full((1280, 720, 3), 130, dtype=np.uint8)
    ecfg = cfg["header"]["energy_bar"]
    home[ecfg["y0"] : ecfg["y1"], ecfg["x0"] : ecfg["x1"]] = (60, 200, 90)
    home[1100:1170, 210:345] = (250, 200, 35)
    assert plugin.classify_page_override(home, cfg) is None

    # Real event screen (colored category banner + >=2 pure-white >242 option pills) -> None
    event = home.copy()
    ex0, ey0, ex1, ey1 = cfg["page_anchors"]["event_category"]
    event[ey0:ey1, ex0:ex1] = (245, 130, 160)
    for sx0, sy0, sx1, sy1 in cfg["event"]["option_slots"][3:5]:
        event[sy0:sy1, sx0:sx1] = (252, 252, 252)
    assert plugin.classify_page_override(event, cfg) is None

    # Training screen with bright orange summer banner & partial bright background (<0.52 white pills) -> training
    train = np.full((1280, 720, 3), 150, dtype=np.uint8)
    train[ecfg["y0"] : ecfg["y1"], ecfg["x0"] : ecfg["x1"]] = (60, 200, 90)
    train[ey0:ey1, ex0:ex1] = (250, 135, 35)
    train[1184:1236, 18:142] = (248, 248, 248)  # opaque white 返回 button
    train[850:908, 30:690] = (248, 248, 248)  # opaque white stats bar
    sx0, sy0, sx1, sy1 = cfg["event"]["option_slots"][0]
    train[sy0:sy1, sx0 : sx0 + 250] = (250, 250, 250)  # ~0.38 < 0.52
    for box, col in zip(
        cfg["uaf_training"]["facility_color_pills"],
        [(255, 195, 177), (171, 224, 255), (255, 240, 152), (255, 195, 177), (171, 224, 255)],
    ):
        x0, y0, x1, y1 = box
        train[y0:y1, x0:x1] = col
    assert plugin.classify_page_override(train, cfg) == "training"

    # Negative chrome checks: removing white 返回 rejects training even with golden chevron or green strip.
    from client.vision.core.page_gate import FastPageGate

    leaked = train.copy()
    leaked[1184:1236, 18:142] = (120, 160, 90)
    # Paint golden chevron overlap + green bottom bar
    cx0 = int(cfg["training"]["button_centers_x"][0])
    cy0, cy1 = [int(v) for v in cfg["training"]["decide_chevron_y"]]
    leaked[cy0:cy1, cx0 - 30 : cx0 + 30] = (250, 200, 35)
    leaked[960:1160, 40:680] = (80, 195, 70)
    assert plugin.classify_page_override(leaked, cfg) is None
    assert FastPageGate().classify(leaked, cfg, ocr=None, plugin=plugin).page_type != "training"

    # Removing white stats bar also rejects plugin_override (e.g. mid-transition animation).
    no_sb = train.copy()
    no_sb[850:908, 30:690] = (120, 120, 140)
    assert plugin.classify_page_override(no_sb, cfg) is None


def test_uaf_parse_training_overlay_linked_levels_pink_badges_and_tracker_merge() -> None:
    cfg = load_layout_for_scenario("uaf")
    plugin = UafVisionPlugin()
    ucfg = cfg["uaf_training"]

    arr = np.full((1280, 720, 3), 240, dtype=np.uint8)
    pill_colors = [(255, 195, 177), (255, 195, 177), (255, 240, 152), (255, 240, 152), (255, 195, 177)]
    for box, col in zip(ucfg["facility_color_pills"], pill_colors):
        x0, y0, x1, y1 = box
        arr[y0:y1, x0:x1] = col

    # Paint pink consultation badge (3) and blue heat pill (2); leave red/yellow heat absent.
    cx0, cy0, cx1, cy1 = ucfg["consultations_left_box"]
    arr[cy0 + 10 : cy1 - 12, cx0 + 4 : cx1 - 4] = (245, 55, 125)
    bx0, by0, bx1, by1 = ucfg["heat_pill_boxes"]["blue"]
    arr[by0 + 4 : by1 - 4, bx0 + 8 : bx1 - 8] = (245, 55, 125)

    # Return cropped-level simulation keyed by crop size and call order.
    level_seq = iter(["Lv 16", "Lv11", "LV9", "Lv9", "Lv 10", "Lv4"])

    def _fake_ocr(crop: Image.Image, _idx: int, kwargs: dict[str, Any]) -> str:
        w, h = crop.size
        if (w, h) == (240, 44):  # sport_name_banner
            return "潜艇闭气"
        if (w, h) == (80, 32):  # button_level_boxes
            return next(level_seq)
        if kwargs.get("upscale") == 3.0:  # tight consultations badge
            return "③"
        if (w, h) == (88, 30):  # blue heat pill
            return "剩余2次"
        return ""

    ocr = _MapOcr(_fake_ocr)
    st = plugin.parse_training_overlay(Image.fromarray(arr), cfg, ocr=ocr, selected_training="guts")
    assert st.turn_facility_colors == ["red", "red", "yellow", "yellow", "red"]
    assert st.tab_sport_levels == [16, 11, 9, 10, 4]
    assert st.selected_sport_level == 10
    assert st.consultations_left == 3
    assert st.heat_counters == {"blue": 2, "red": 0, "yellow": 0}
    assert sorted(st.parsed_heat_colors) == ["blue", "red", "yellow"]
    assert st.selected_sport_name == "潜艇闭气"
    # 1 sport banner + 6 button level reads (tab 2 retried linked) + 1 consult + 1 heat + 3 color totals = 12
    assert ocr.calls == 12

    # Standalone parse_uaf_overlay delegates directly (no redundant sport_name_banner OCR).
    zero_ocr = _MapOcr(lambda *_a: "")
    st_zero = parse_uaf_overlay(Image.new("RGB", (720, 1280), (240, 240, 240)), ocr=zero_ocr, uaf_layout=cfg)
    assert st_zero.consultations_left == 0
    assert st_zero.heat_counters == {"blue": 0, "red": 0, "yellow": 0}
    assert st_zero.color_level_totals == {"blue": None, "red": None, "yellow": None}
    # 1 sport banner + 5*(normal+linked+raised) + 3 color totals = 19
    assert zero_ocr.calls == 19

    # When selected_training is None, tab probing falls back to "raised" if normal/linked miss.
    calls_seq = iter(["Lv 16", "Lv11", "LV9", "Lv9", "", "", "Lv 32", "Lv4"])
    fb_ocr = _MapOcr(lambda crop, _i, _kw: "潜艇闭气" if crop.size == (240, 44) else (next(calls_seq, "") if crop.size == (80, 32) else ""))
    st_fb = plugin.parse_training_overlay(Image.fromarray(arr), cfg, ocr=fb_ocr, selected_training=None, skip_turn_static=False)
    assert st_fb.tab_sport_levels == [16, 11, 9, 32, 4]

    # skip_turn_static=True only reads selected tab's raised box (1 OCR call, 0 when selected_training=None).
    skip_ocr = _MapOcr(lambda *_a: "Lv 10")
    st_skip_real = plugin.parse_training_overlay(
        Image.fromarray(arr), cfg, ocr=skip_ocr, selected_training="guts", skip_turn_static=True
    )
    assert skip_ocr.calls == 1
    assert st_skip_real.tab_sport_levels == [None, None, None, 10, None]
    assert st_skip_real.selected_sport_level == 10

    skip_none_ocr = _MapOcr(lambda *_a: "Lv 10")
    st_skip_none = plugin.parse_training_overlay(
        Image.fromarray(arr), cfg, ocr=skip_none_ocr, selected_training=None, skip_turn_static=True
    )
    assert skip_none_ocr.calls == 0
    assert st_skip_none.tab_sport_levels == [None, None, None, None, None]

    # Tracker merge writes all 5 tab levels while preserving non-zero levels of other colors.
    tracker = StateTracker(scenario="uaf")
    tracker.state.uaf_extra = {
        "uaf_levels": {
            "blue": [7, 0, 0, 0, 0],
            "red": [0, 0, 0, 0, 0],
            "yellow": [0, 0, 0, 0, 0],
        },
        "turn_facility_colors": ["blue"] * 5,
        "consultations_left": 3,
        "heat_counters": {"blue": 2, "red": 1, "yellow": 0},
    }
    plugin.apply_to_tracker(tracker, st)
    assert tracker.state.uaf_extra["uaf_levels"]["blue"][0] == 7
    assert tracker.state.uaf_extra["uaf_levels"]["red"] == [16, 11, 0, 0, 4]
    assert tracker.state.uaf_extra["uaf_levels"]["yellow"] == [0, 0, 9, 10, 0]

    # skip_turn_static=True preserves prior consult/heat values.
    st_skip = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["red", "red", "yellow", "yellow", "red"],
        tab_sport_levels=[18, 11, 9, 10, 4],
        consultations_left=None,
        heat_counters={"blue": 0, "red": 0, "yellow": 0},
        parsed_heat_colors=[],
    )
    setattr(st_skip, "_turn_static_skipped", True)
    plugin.apply_to_tracker(tracker, st_skip)
    assert tracker.state.uaf_extra["uaf_levels"]["red"][0] == 18
    assert tracker.state.uaf_extra["consultations_left"] == 3
    assert tracker.state.uaf_extra["heat_counters"] == {"blue": 2, "red": 0, "yellow": 0}


def test_uaf_parse_detail_grid_digit_net_batch_and_ocr_fallback() -> None:
    cfg = load_layout_for_scenario("uaf")
    plugin = UafVisionPlugin()
    img = Image.new("RGB", (720, 1280), (255, 255, 255))

    seen_sizes: list[tuple[int, int]] = []

    class _FakeDigitNet:
        available = True

        def read_batch(self, crops: list[Image.Image], field_kinds: Any = None, ocr_fallback: Any = None) -> list[DigitReading]:
            seen_sizes.extend(c.size for c in crops)
            out = []
            for i, kind in enumerate(field_kinds):
                if i == 7:
                    out.append(DigitReading("", None, 0.2, "invalid", kind))
                else:
                    out.append(DigitReading(str(i + 1), i + 1, 0.99, "net", kind))
            return out

    ocr = _MapOcr(lambda *_a: "等级99")
    levels = plugin.parse_detail_grid(img, cfg, digit_net=_FakeDigitNet(), ocr=ocr)
    assert len(seen_sizes) == 15
    assert all(w < 55 for w, _h in seen_sizes)
    assert ocr.calls == 1
    assert levels["blue"] == [1, 2, 3, 4, 5]
    assert levels["red"] == [6, 7, 99, 9, 10]
    assert levels["yellow"] == [11, 12, 13, 14, 15]


def test_prepare_consult_badge_crops_strips_outer_white_ring() -> None:
    import cv2
    from client.vision.scenarios.uaf_plugin import _prepare_consult_badge_crops

    badge = np.full((40, 40, 3), (240, 40, 120), dtype=np.uint8)
    # Draw outer white circular ring (causes RapidOCR to misread '1' as '0')
    cv2.circle(badge, (20, 20), 17, (255, 255, 255), thickness=2)
    # Draw inner vertical white '1' stroke
    badge[14:27, 19:22] = (255, 255, 255)

    res = _prepare_consult_badge_crops(badge)
    assert res is not None
    raw_img, ocr_img = res
    assert ocr_img is not raw_img
    bw = np.asarray(ocr_img, dtype=np.uint8)
    # Center stroke must become dark glyph pixels on white background
    ch, cw = bw.shape[:2]
    assert int(bw[ch // 2, cw // 2, 0]) == 20
    # Outer ring pixels near badge border must be stripped to white (255)
    assert int(bw[8 + 3, cw // 2, 0]) == 255


def test_classify_badge_color_friend_vs_power_and_slot_occupied_guards() -> None:
    from client.vision.portrait_matcher import PortraitMatcher, _classify_badge_color

    friend_badge = np.full((28, 28, 3), (251, 186, 47), dtype=np.uint8)
    power_badge = np.full((28, 28, 3), (241, 149, 41), dtype=np.uint8)
    assert _classify_badge_color(friend_badge) == "friend"
    assert _classify_badge_color(power_badge) == "power"

    cfg = load_layout_for_scenario("uaf")
    pcfg = cfg["training"]["portraits"]
    cy = int(pcfg["cy_start"])
    bx0, bx1 = [int(v) for v in pcfg["bond_border_x"]]
    top_y = cy + int(pcfg["bond_bar_top_dy"])
    bot_y = cy + int(pcfg["bond_bar_bot_dy"])
    mid_y0, mid_y1 = [cy + int(d) for d in pcfg["bond_bar_mid_dy"]]

    # 1) Uniform dark wooden fence -> must be rejected
    fence = np.full((1280, 720, 3), 65, dtype=np.uint8)
    fence[top_y, bx0:bx1] = 70
    fence[bot_y, bx0:bx1] = 81
    fence[mid_y0:mid_y1, pcfg["bond_dividers_x"]] = 67
    assert PortraitMatcher._is_slot_occupied(fence, cy, pcfg) is False

    # 2) Real 0-bar gray bond bar (segs ~ 109, borders/dividers ~ 76..86) -> accepted
    zero_bar = np.full((1280, 720, 3), 109, dtype=np.uint8)
    zero_bar[top_y, bx0:bx1] = 86
    zero_bar[bot_y, bx0:bx1] = 81
    zero_bar[mid_y0:mid_y1, pcfg["bond_dividers_x"]] = 76
    assert PortraitMatcher._is_slot_occupied(zero_bar, cy, pcfg) is True

    # 3) Partially-filled 4th segment (std ~ 38 < 52, median std low) -> accepted
    part_bar = zero_bar.copy()
    for i in range(3):
        sx0, sx1 = [int(v) for v in pcfg["bond_segments_x"][i]]
        part_bar[mid_y0:mid_y1, sx0:sx1] = 187
    sx0, sx1 = [int(v) for v in pcfg["bond_segments_x"][3]]
    part_bar[mid_y0:mid_y1, sx0 : (sx0 + sx1) // 2] = 187
    part_bar[mid_y0:mid_y1, (sx0 + sx1) // 2 : sx1] = 109
    assert PortraitMatcher._is_slot_occupied(part_bar, cy, pcfg) is True

    # 4) Uniform warm-beige gym floor/wall -> _is_max_bond_pill must reject
    beige = np.full((1280, 720, 3), (220, 175, 110), dtype=np.uint8)
    assert PortraitMatcher._is_max_bond_pill(beige, cy, pcfg) is False


@pytest.mark.skipif(
    not os.environ.get("UMA_UAF_LIVE_DIR"),
    reason="Set UMA_UAF_LIVE_DIR to run live 7-screenshot CN UAF accuracy checks.",
)
def test_uaf_live_7_screenshots_ground_truth() -> None:
    from client.vision.core.digit_net import CoreDigitNet
    from client.vision.ocr import OcrEngine

    base = Path(os.environ["UMA_UAF_LIVE_DIR"])
    cfg = load_layout_for_scenario("uaf")
    plugin = UafVisionPlugin()
    ocr = OcrEngine()
    dnet = CoreDigitNet()

    files = {
        "img1": "media_1798035595499_3033bd99.jpg",
        "img2": "media_1798035595521_0dcb5da4.jpg",
        "img3": "media_1798035595514_403b7ed0.jpg",
        "img4": "media_1798035595544_3b142eaa.jpg",
        "img5": "media_1798035595541_ccd25921.jpg",
        "img6": "media_1798035595561_8bfb9160.jpg",
        "img7": "media_1798035595584_f09f1578.jpg",
    }
    imgs = {k: Image.open(base / v).convert("RGB") for k, v in files.items()}

    expected_cls = {
        "img1": "training",
        "img2": None,
        "img3": "uaf_detail",
        "img4": "training",
        "img5": "uaf_consult",
        "img6": None,
        "img7": "training",
    }
    for key, exp in expected_cls.items():
        assert plugin.classify_page_override(np.asarray(imgs[key]), cfg) == exp

    s1 = plugin.parse_training_overlay(imgs["img1"], cfg, digit_net=dnet, ocr=ocr, selected_training="guts")
    assert s1.turn_facility_colors == ["red", "red", "blue", "yellow", "red"]
    assert s1.tab_sport_levels == [36, 16, 22, 32, 20]
    assert s1.heat_counters == {"blue": 0, "red": 1, "yellow": 2}
    assert s1.consultations_left == 3

    s4 = plugin.parse_training_overlay(imgs["img4"], cfg, digit_net=dnet, ocr=ocr, selected_training="speed")
    assert s4.turn_facility_colors == ["red", "blue", "yellow", "red", "blue"]
    assert s4.tab_sport_levels == [1, 1, 1, 1, 1]
    assert s4.heat_counters == {"blue": 0, "red": 0, "yellow": 0}
    assert s4.consultations_left == 3

    s7 = plugin.parse_training_overlay(imgs["img7"], cfg, digit_net=dnet, ocr=ocr, selected_training="guts")
    assert s7.turn_facility_colors == ["red", "red", "yellow", "yellow", "red"]
    assert s7.tab_sport_levels == [16, 11, 9, 10, 4]
    assert s7.heat_counters == {"blue": 2, "red": 0, "yellow": 0}
    assert s7.consultations_left == 3

    grid = plugin.parse_detail_grid(imgs["img3"], cfg, digit_net=dnet, ocr=ocr)
    assert grid == {"blue": [1] * 5, "red": [1] * 5, "yellow": [1] * 5}
