"""Regression tests for UAF live scan bugs (diag_20261226_182958_uaf_T40)."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import numpy as np
from PIL import Image

from client.core.fast_scanner import FastTurnScanner, detect_tab_chevron_highlight
from client.core.state_tracker import StateTracker
from client.device.capture import FramePacket
from client.vision.common_parser import CommonFrameParse, _detect_selected_tab_by_chevron, load_layout_for_scenario
from client.vision.core.anchor_align import ContentRect
from client.vision.core.page_gate import FastPageGate
from client.vision.scenarios.uaf_plugin import UafVisionPlugin


class _StubOcr:
    def __init__(self, text: str = "") -> None:
        self._text = text
        self.calls = 0

    def read_line(self, _img: Image.Image, **_kw: Any) -> str:
        self.calls += 1
        return self._text


def _make_uaf_home_with_blue_sky_and_gold_outing(layout: dict[str, Any]) -> np.ndarray:
    """Build a synthetic UAF home screen with ev_sat > 0.8 and gold 外出 overlapping stamina."""
    arr = np.full((1280, 720, 3), (120, 130, 145), dtype=np.uint8)

    # Energy bar (presence >= 0.65)
    eb = layout["header"]["energy_bar"]
    arr[eb["y0"] : eb["y1"], eb["x0"] : eb["x1"]] = (55, 205, 85)

    # High-saturation blue sky / character region overlapping event_category [108, 204, 320, 238]
    ex0, ey0, ex1, ey1 = layout["page_anchors"]["event_category"]
    arr[ey0:ey1, ex0:ex1] = (20, 155, 250)

    # Bottom white home action buttons (bottom_white >= 0.14, bottom_green < 0.18, ev_pills < 2)
    arr[965:1050, 40:230] = (248, 248, 248)
    arr[965:1050, 490:680] = (248, 248, 248)
    arr[965:1050, 255:465] = (85, 195, 70)  # green training button (partial)
    arr[1090:1175, 40:170] = (248, 248, 248)

    # Golden 外出 button overlapping stamina x=231 across [1100, 1176]
    arr[1100:1176, 196:270] = (255, 208, 35)
    return arr


def _make_uaf_training_yellow_stamina_selected_wit(layout: dict[str, Any]) -> np.ndarray:
    """Unselected yellow stamina card + link badge vs selected wit card lower chevron."""
    arr = np.full((1280, 720, 3), (70, 75, 88), dtype=np.uint8)

    # Energy bar + opaque white 返回 button
    eb = layout["header"]["energy_bar"]
    arr[eb["y0"] : eb["y1"], eb["x0"] : eb["x1"]] = (55, 205, 85)
    arr[1184:1236, 18:142] = (248, 248, 248)

    centers_x = [int(x) for x in layout["training"]["button_centers_x"]]
    sta_cx = centers_x[1]
    wit_cx = centers_x[4]

    # Unselected yellow stamina facility card (y=1010..1132) + gold 连携 badge (y=1110..1142)
    arr[1010:1132, sta_cx - 48 : sta_cx + 48] = (255, 212, 42)
    arr[1110:1142, sta_cx - 40 : sta_cx + 40] = (250, 195, 30)

    # Selected wit card: white "决定" text band (y=1100..1145) + lower gold chevron (y=1146..1176)
    arr[1100:1146, wit_cx - 40 : wit_cx + 40] = (245, 245, 245)
    arr[1146:1176, wit_cx - 32 : wit_cx + 32] = (255, 208, 38)
    return arr


def test_uaf_home_high_sat_sky_classified_without_ocr() -> None:
    layout = load_layout_for_scenario("uaf")
    plugin = UafVisionPlugin()
    home_arr = _make_uaf_home_with_blue_sky_and_gold_outing(layout)
    ocr = _StubOcr(text="should_not_be_called")

    res = FastPageGate().classify(home_arr, layout, ocr=ocr, plugin=plugin)
    assert res.page_type == "home"
    assert res.used_ocr is False
    assert ocr.calls == 0


def test_uaf_home_to_training_wait_ignores_raw_chevron_shortcut() -> None:
    layout = load_layout_for_scenario("uaf")
    plugin = UafVisionPlugin()
    home_img = Image.fromarray(_make_uaf_home_with_blue_sky_and_gold_outing(layout), mode="RGB")

    # Confirm the raw chevron function really does fire "stamina" on this home frame
    # (due to the golden 外出 button overlapping stamina decide_chevron_y).
    assert detect_tab_chevron_highlight(home_img, layout) == "stamina"

    taps: list[tuple[int, int]] = []

    class _TouchSpy:
        def tap_canvas(self, x: int, y: int, **_kw: Any) -> None:
            taps.append((x, y))

    class _HomeOnlySession:
        latest_seq = 1

        def burst_mode(self, fps: float | None = None):
            return nullcontext()

        def capture_now(self) -> FramePacket:
            return FramePacket(
                seq=1,
                timestamp=1.0,
                canvas=home_img,
                rect=ContentRect.identity(720, 1280),
                raw_size=(720, 1280),
            )

        def wait_for_frame(self, after_seq: int, timeout_s: float) -> FramePacket | None:
            if after_seq >= 3:
                return None
            self.latest_seq = after_seq + 1
            return FramePacket(
                seq=self.latest_seq,
                timestamp=1.0 + 0.02 * self.latest_seq,
                canvas=home_img,
                rect=ContentRect.identity(720, 1280),
                raw_size=(720, 1280),
            )

    gate = FastPageGate()
    ocr = _StubOcr()
    scanner = FastTurnScanner(
        session=_HomeOnlySession(),  # type: ignore[arg-type]
        touch=_TouchSpy(),  # type: ignore[arg-type]
        ocr=ocr,  # type: ignore[arg-type]
        tracker=StateTracker(scenario="uaf"),
        layout=layout,
        home_enter_timeout_s=0.2,
        classify_page_fn=lambda img: gate.classify(img, layout, ocr=None, plugin=plugin).page_type,
    )
    res = scanner.scan_turn(allow_home_enter=True, update_portrait_cache=False)

    assert res.status == "failed_enter_training"
    # Only the single tap on Home's Training button; must NOT tap Speed on Home!
    assert len(taps) == 1
    assert taps[0] == tuple(layout["home"]["buttons"]["training"])
    assert "training" not in res.pages_seen


def test_uaf_chevron_y_ignores_yellow_stamina_card_and_selects_wit() -> None:
    layout = load_layout_for_scenario("uaf")
    assert layout["training"]["decide_chevron_y"] == [1146, 1176]

    plugin = UafVisionPlugin()
    arr = _make_uaf_training_yellow_stamina_selected_wit(layout)
    img = Image.fromarray(arr, mode="RGB")

    assert detect_tab_chevron_highlight(img, layout) == "wit"
    gate_res = FastPageGate().classify(arr, layout, ocr=None, plugin=plugin)
    assert gate_res.page_type == "training"
    assert gate_res.selected_tab == "wit"
    assert gate_res.used_ocr is False


def test_uaf_chevron_rejects_blonde_hair_and_selects_wit() -> None:
    layout = load_layout_for_scenario("uaf")
    tcfg = layout["training"]
    y0, y1 = (int(v) for v in tcfg["decide_chevron_y"])
    sta_cx = int(tcfg["button_centers_x"][1])
    wit_cx = int(tcfg["button_centers_x"][4])

    arr = np.full((1280, 720, 3), (70, 75, 88), dtype=np.uint8)
    eb = layout["header"]["energy_bar"]
    arr[eb["y0"] : eb["y1"], eb["x0"] : eb["x1"]] = (55, 205, 85)
    arr[1184:1236, 18:142] = (248, 248, 248)

    # Measured Neo Universe blonde-hair RGB (H~18.8, S~123, V~225) covering stamina chevron band.
    arr[y0:y1, sta_cx - 35 : sta_cx + 35] = (225, 185, 117)
    hair_only_img = Image.fromarray(arr, mode="RGB")
    assert detect_tab_chevron_highlight(hair_only_img, layout) is None
    assert _detect_selected_tab_by_chevron(hair_only_img, tcfg) is None

    # Realistic golden 决定 chevron (255, 223, 64; H=26, S=191, V=255) on wit must beat blonde hair on stamina.
    arr[y0:y1, wit_cx - 32 : wit_cx + 32] = (255, 223, 64)
    wit_img = Image.fromarray(arr, mode="RGB")
    assert detect_tab_chevron_highlight(wit_img, layout) == "wit"
    assert _detect_selected_tab_by_chevron(wit_img, tcfg) == "wit"
    gate_res = FastPageGate().classify(arr, layout, ocr=None, plugin=UafVisionPlugin())
    assert gate_res.page_type == "training"
    assert gate_res.selected_tab == "wit"


def test_state_tracker_blocks_mismatched_tab_deltas_unless_capped() -> None:
    tracker = StateTracker(scenario="uaf")
    parsed_bad = CommonFrameParse(
        page_type="training",
        header={"turn": 68, "energy": 100, "max_energy": 100, "mood": 5},
        training={
            "selected_training": "stamina",
            "facility_level": 1,
            "stats": [1416, 1156, 995, 839, 673],
            "stat_caps": [1705, 1557, 1564, 1500, 1307],
            "skill_pt": 2586,
            "base_deltas": [3, 0, 0, 6, 36, 25],
            "deltas": [3, 0, 0, 6, 36, 25],
            "portraits": [],
        },
    )
    tracker.ingest_frame(parsed_bad)
    assert "stamina" not in tracker.state.observed_train_deltas
    assert "stamina" not in tracker.state.scanned_tabs
    assert tracker.state.stats == [1416, 1156, 995, 839, 673]
    assert tracker.state.skill_pt == 2586

    # When stamina is at/near cap, zero stamina gain with large cross-stat gain is legitimate.
    parsed_capped = CommonFrameParse(
        page_type="training",
        header={"turn": 68, "energy": 100, "max_energy": 100, "mood": 5},
        training={
            "selected_training": "stamina",
            "facility_level": 1,
            "stats": [1416, 1557, 995, 839, 673],
            "stat_caps": [1705, 1557, 1564, 1500, 1307],
            "skill_pt": 2586,
            "base_deltas": [3, 0, 0, 6, 36, 25],
            "deltas": [3, 0, 0, 6, 36, 25],
            "portraits": [],
        },
    )
    tracker.ingest_frame(parsed_capped)
    assert tracker.state.observed_train_deltas["stamina"] == [3, 0, 0, 6, 36, 25]
    assert "stamina" in tracker.state.scanned_tabs


def test_uaf_raised_button_rejects_bare_gain_badges_and_keeps_lv() -> None:
    layout = load_layout_for_scenario("uaf")
    plugin = UafVisionPlugin()
    img = Image.new("RGB", (720, 1280), (90, 95, 110))

    for bad_text in ("+4", "41", "+3", "Ki"):
        ocr = _StubOcr(text=bad_text)
        st = plugin.parse_training_overlay(
            img,
            layout,
            ocr=ocr,  # type: ignore[arg-type]
            selected_training="guts",
            skip_turn_static=True,
        )
        assert st.tab_sport_levels[3] is None, f"Expected None for {bad_text!r}"
        assert st.selected_sport_level is None, f"Expected None for {bad_text!r}"

    for good_text, exp_lv in (("Lv 50", 50), ("Lv 最大", 100)):
        ocr = _StubOcr(text=good_text)
        st = plugin.parse_training_overlay(
            img,
            layout,
            ocr=ocr,  # type: ignore[arg-type]
            selected_training="guts",
            skip_turn_static=True,
        )
        assert st.tab_sport_levels[3] == exp_lv
        assert st.selected_sport_level == exp_lv
