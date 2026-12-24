"""Regression and speed tests for #97 zero-waste header/goal/event/sub-banner parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from client.vision.common_parser import EventIndex, EventMatch, load_layout, load_layout_for_scenario, parse_event
from client.vision.core.digit_net import DigitReading
from client.vision.core.pipeline import CoreVisionPipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
EVENT_SAMPLE = REPO_ROOT / ".gemini" / "calibration_samples" / "cn_ura_ui" / "event_support_3opt.jpg"


class _StubSlotUnavailable:
    available = False


class _StubEmbedUnavailable:
    available = False


class _StubDigitNet:
    available = True

    def read_batch(self, crops: Any, field_kinds: Any = None, ocr_fallback: Any = None) -> list[DigitReading]:
        out: list[DigitReading] = []
        for k in field_kinds or []:
            if k == "turn":
                out.append(DigitReading(text="9", value=9, conf=0.99, source="net", field_kind=k))
            elif k == "delta":
                out.append(DigitReading(text="+12", value=12, conf=0.99, source="net", field_kind=k))
            elif k == "fail_rate":
                out.append(DigitReading(text="0%", value=0, conf=0.99, source="net", field_kind=k))
            elif k == "cap":
                out.append(DigitReading(text="/1400", value=1400, conf=0.99, source="net", field_kind=k))
            else:
                out.append(DigitReading(text="200", value=200, conf=0.99, source="net", field_kind=k))
        return out


class _CountingOcr:
    def __init__(self, line_map: dict[str, str] | None = None) -> None:
        self.line_calls: list[tuple[int, int]] = []
        self.read_calls: list[tuple[int, int]] = []
        self.text_calls: list[tuple[int, int]] = []
        self.line_map = line_map or {}

    def read_line(self, img: Image.Image, upscale: float = 2.0, min_score: float | None = None) -> str:
        self.line_calls.append(img.size)
        key = f"{img.width}x{img.height}"
        return self.line_map.get(key, "初级 7月上半月")

    def read(self, img: Image.Image, upscale: float = 2.0, min_score: float | None = None) -> list[Any]:
        self.read_calls.append(img.size)
        return [type("Box", (), {"text": "剩余 1871人", "y0": 0, "x0": 0})()]

    def read_text(self, img: Image.Image, upscale: float = 2.0, min_score: float | None = None) -> str:
        self.text_calls.append(img.size)
        return "选项文本"


def test_read_goal_box_false_skips_goal_ocr() -> None:
    layout = load_layout("720x1280_common.json")
    arr = np.full((1280, 720, 3), 210, dtype=np.uint8)
    # Paint mood pill orange (4 = 上佳)
    mx0, my0, mx1, my1 = layout["header"]["mood"]
    arr[my0:my1, mx0 : mx0 + 100] = (245, 120, 35)
    img = Image.fromarray(arr)

    ocr = _CountingOcr()
    pipe = CoreVisionPipeline(
        slot_net=_StubSlotUnavailable(),  # type: ignore[arg-type]
        digit_net=_StubDigitNet(),        # type: ignore[arg-type]
        embedder=_StubEmbedUnavailable(), # type: ignore[arg-type]
    )
    hdr = pipe._read_header_with_fast_path(
        img,
        arr,
        ocr,  # type: ignore[arg-type]
        layout,
        pre_turns_left=9,
        use_pre_turns_left=True,
        read_goal_box=False,
    )
    assert ocr.read_calls == []
    assert hdr["goal_text"] == ""
    assert hdr["fans_remaining"] is None
    assert hdr["mood"] == 4
    assert hdr["turns_left"] == 9


def test_header_roi_cache_hit_invalidation_and_clear() -> None:
    layout = load_layout("720x1280_common.json")
    arr = np.full((1280, 720, 3), 200, dtype=np.uint8)
    mx0, my0, mx1, my1 = layout["header"]["mood"]
    arr[my0:my1, mx0 : mx0 + 100] = (245, 120, 35)
    img = Image.fromarray(arr)

    ocr = _CountingOcr()
    pipe = CoreVisionPipeline(
        slot_net=_StubSlotUnavailable(),  # type: ignore[arg-type]
        digit_net=_StubDigitNet(),        # type: ignore[arg-type]
        embedder=_StubEmbedUnavailable(), # type: ignore[arg-type]
    )

    # First read: 1 date read_line + 1 goal read
    h1 = pipe._read_header_with_fast_path(img, arr, ocr, layout, pre_turns_left=9, use_pre_turns_left=True, read_goal_box=True)  # type: ignore[arg-type]
    assert len(ocr.line_calls) == 1
    assert len(ocr.read_calls) == 1
    assert h1["fans_remaining"] == 1871

    # Second identical frame: 0 OCR calls (both date and goal served from cache)
    h2 = pipe._read_header_with_fast_path(img, arr, ocr, layout, pre_turns_left=9, use_pre_turns_left=True, read_goal_box=True)  # type: ignore[arg-type]
    assert len(ocr.line_calls) == 1
    assert len(ocr.read_calls) == 1
    assert h2["date_raw"] == h1["date_raw"]
    assert h2["fans_remaining"] == 1871

    # Perturb date crop only -> date invalidates, goal remains cached
    arr2 = arr.copy()
    dx0, dy0, dx1, dy1 = layout["header"]["date"]
    arr2[dy0 + 4 : dy1 - 4, dx0 + 10 : dx0 + 50] = (20, 20, 20)
    pipe._read_header_with_fast_path(Image.fromarray(arr2), arr2, ocr, layout, pre_turns_left=8, use_pre_turns_left=True, read_goal_box=True)  # type: ignore[arg-type]
    assert len(ocr.line_calls) == 2
    assert len(ocr.read_calls) == 1

    # Perturb goal crop -> goal invalidates
    arr3 = arr2.copy()
    gx0, gy0, gx1, gy1 = layout["header"]["goal_box"]
    arr3[gy0 + 10 : gy1 - 10, gx0 + 10 : gx0 + 60] = (15, 15, 15)
    pipe._read_header_with_fast_path(Image.fromarray(arr3), arr3, ocr, layout, pre_turns_left=8, use_pre_turns_left=True, read_goal_box=True)  # type: ignore[arg-type]
    assert len(ocr.line_calls) == 2
    assert len(ocr.read_calls) == 2

    # Explicit clear_header_cache() forces fresh reads on unchanged pixels
    pipe.clear_header_cache()
    pipe._read_header_with_fast_path(Image.fromarray(arr3), arr3, ocr, layout, pre_turns_left=8, use_pre_turns_left=True, read_goal_box=True)  # type: ignore[arg-type]
    assert len(ocr.line_calls) == 3
    assert len(ocr.read_calls) == 3


def test_core_pipeline_skips_sub_banner_ocr() -> None:
    layout = load_layout_for_scenario("larc")
    arr = np.full((1280, 720, 3), 180, dtype=np.uint8)
    arr[0:600, :] = (140, 195, 240)
    arr[600:1000, :] = (95, 160, 95)
    ecfg = layout["header"]["energy_bar"]
    arr[ecfg["y0"] : ecfg["y1"], ecfg["x0"] : ecfg["x1"]] = (60, 200, 90)
    tcfg = layout["training"]
    y0, y1 = tcfg["decide_chevron_y"]
    cx = tcfg["button_centers_x"][0]
    arr[y0 + 5 : y1 - 5, cx - 25 : cx + 25] = (240, 200, 50)

    sb = tcfg["sub_banner"]
    sb_size = (sb[2] - sb[0], sb[3] - sb[1])
    ocr = _CountingOcr({f"{tcfg['facility_banner'][2] - tcfg['facility_banner'][0]}x{tcfg['facility_banner'][3] - tcfg['facility_banner'][1]}": "速度 等级1"})
    pipe = CoreVisionPipeline(
        slot_net=_StubSlotUnavailable(),  # type: ignore[arg-type]
        digit_net=_StubDigitNet(),        # type: ignore[arg-type]
        embedder=_StubEmbedUnavailable(), # type: ignore[arg-type]
    )
    parsed, _ = pipe.parse_frame_with_overlay(
        Image.fromarray(arr),
        scenario="ura",
        layout=layout,
        ocr=ocr,  # type: ignore[arg-type]
        skip_header=True,
        run_scenario_plugin=False,
    )
    assert parsed.page_type == "training"
    assert parsed.training["sub_banner"] == ""
    assert sb_size not in ocr.line_calls


def test_parse_event_fast_skip_option_ocr_and_low_conf_fallback() -> None:
    layout = load_layout("720x1280_common.json")
    arr = np.full((1280, 720, 3), 120, dtype=np.uint8)
    for box in layout["event"]["option_slots"][:3]:
        x0, y0, x1, y1 = box
        arr[y0:y1, x0:x1] = (248, 248, 248)
    img = Image.fromarray(arr)

    class _FakeIndex:
        def __init__(self, score: float) -> None:
            self.score = score
            self.seen_counts: list[int | None] = []

        def match(self, title: str, option_count: int | None = None) -> EventMatch | None:
            self.seen_counts.append(option_count)
            if self.score < 0.5:
                return None
            return EventMatch(
                event_id="ev_123",
                cn_title="测试事件",
                category="协助卡",
                owner_id=30001,
                option_count=3,
                score=self.score,
                matched_by="exact",
                options=[{"label": "上选项"}, {"label": "中选项"}, {"label": "下选项"}],
            )

    # High confidence (>= 0.85): 1 title read_line ONLY, 0 category OCR, 0 option det+rec!
    ocr_fast = _CountingOcr()
    idx_hi = _FakeIndex(0.95)
    ev_fast = parse_event(img, ocr_fast, layout, event_index=idx_hi, fast_skip_option_ocr=True)  # type: ignore[arg-type]
    assert len(ocr_fast.line_calls) == 1
    assert ocr_fast.text_calls == []
    assert ocr_fast.read_calls == []
    assert idx_hi.seen_counts == [3]
    assert ev_fast["event_category"] == "协助卡"
    assert ev_fast["options"] == ["上选项", "中选项", "下选项"]
    assert ev_fast["matched_event"]["event_id"] == "ev_123"

    # Low confidence (< 0.85): transparently falls back to category + full option OCR
    ocr_fb = _CountingOcr()
    idx_lo = _FakeIndex(0.72)
    ev_fb = parse_event(img, ocr_fb, layout, event_index=idx_lo, fast_skip_option_ocr=True)  # type: ignore[arg-type]
    assert len(ocr_fb.line_calls) == 2   # title + category
    assert len(ocr_fb.text_calls) == 3   # all 3 visible option pills
    assert len(idx_lo.seen_counts) == 2
    assert ev_fb["options"] == ["选项文本", "选项文本", "选项文本"]


def test_real_event_sample_fast_skip_parity() -> None:
    if not EVENT_SAMPLE.is_file():
        return
    from client.vision.ocr import OcrEngine

    layout = load_layout("720x1280_common.json")
    img = Image.open(EVENT_SAMPLE).convert("RGB")
    ocr = OcrEngine()
    idx = EventIndex.load()

    ev_legacy = parse_event(img, ocr, layout, event_index=idx, fast_skip_option_ocr=False)
    ev_fast = parse_event(img, ocr, layout, event_index=idx, fast_skip_option_ocr=True)
    assert ev_legacy["matched_event"] is not None
    assert ev_fast["matched_event"] is not None
    assert ev_fast["matched_event"]["event_id"] == ev_legacy["matched_event"]["event_id"]
    assert len(ev_fast["options"]) == len(ev_legacy["options"])
