"""Unit tests for periodic UAF 15-sport detail modal exact sync and safety invariants."""

from __future__ import annotations

import contextlib
import threading
from typing import Any

import numpy as np
from PIL import Image

from client.core.fast_scanner import FastTurnScanner
from client.core.state_tracker import StateTracker
from client.ui.workers import auto_watch_infer_task
from client.device.capture import FramePacket
from client.vision.common_parser import CommonFrameParse, load_layout_for_scenario
from client.vision.core.anchor_align import ContentRect
from client.vision.scenarios.uaf_plugin import UafVisionPlugin, should_sync_uaf_detail
from client.vision.uaf_parser import UafTrainingState


def _solid_canvas(rgb: tuple[int, int, int] = (40, 80, 120)) -> Image.Image:
    return Image.fromarray(np.full((1280, 720, 3), rgb, dtype=np.uint8), mode="RGB")


def _pkt(seq: int, rgb: tuple[int, int, int] = (40, 80, 120), ts: float | None = None) -> FramePacket:
    return FramePacket(
        seq=seq,
        timestamp=float(seq) * 0.05 if ts is None else ts,
        canvas=_solid_canvas(rgb),
        rect=ContentRect.identity(720, 1280),
        raw_size=(720, 1280),
    )


class _StubOcr:
    def read_line(self, _img: Any, **_kw: Any) -> str:
        return ""

    def read(self, _img: Any, **_kw: Any) -> list[Any]:
        return []


class _StubWatcher:
    def __init__(self) -> None:
        self.synced_packets: list[FramePacket] = []

    def sync_baseline(self, pkt: FramePacket) -> None:
        self.synced_packets.append(pkt)


def test_should_sync_uaf_detail_schedule_and_reset() -> None:
    tracker = StateTracker(scenario="uaf")
    tracker.state.turn = 10
    assert should_sync_uaf_detail(tracker.state) is True

    # Simulate exact sync at turn 10
    tracker.state.uaf_extra["_last_detail_sync_turn"] = 10
    assert should_sync_uaf_detail(tracker.state) is False

    # T+1 skipped
    tracker.state.turn = 11
    assert should_sync_uaf_detail(tracker.state) is False

    # T+2 triggers again
    tracker.state.turn = 12
    assert should_sync_uaf_detail(tracker.state) is True

    # Pre-comp turns (22, 34, 46, 58, 70) trigger even if T-1 was synced
    for pre_t in (22, 34, 46, 58, 70):
        tracker.state.uaf_extra["_last_detail_sync_turn"] = pre_t - 1
        tracker.state.turn = pre_t
        assert should_sync_uaf_detail(tracker.state) is True
        tracker.state.uaf_extra["_last_detail_sync_turn"] = pre_t
        assert should_sync_uaf_detail(tracker.state) is False

    # Turn jumped backward triggers sync
    tracker.state.uaf_extra["_last_detail_sync_turn"] = 40
    tracker.state.turn = 5
    assert should_sync_uaf_detail(tracker.state) is True

    # Career reset clears sync metadata so next turn always syncs
    tracker.state.uaf_extra["_last_detail_sync_turn"] = 12
    tracker.state.uaf_extra["_detail_synced_turn"] = 12
    tracker.state.turn = 12
    tracker._reset_career_scoped_state()
    assert "_last_detail_sync_turn" not in tracker.state.uaf_extra
    assert "_detail_synced_turn" not in tracker.state.uaf_extra
    assert should_sync_uaf_detail(tracker.state) is True

    # Non-UAF scenario never syncs
    larc_tracker = StateTracker(scenario="larc")
    assert should_sync_uaf_detail(larc_tracker.state) is False


def test_same_turn_detail_levels_protected_from_water_bucket() -> None:
    plugin = UafVisionPlugin()
    tracker = StateTracker(scenario="uaf")
    tracker.state.turn = 18

    exact_levels = {
        "blue": [12, 5, 18, 9, 11],
        "red": [14, 7, 10, 16, 8],
        "yellow": [9, 15, 6, 13, 12],
    }
    detail_ov = UafTrainingState(calibrated=True, uaf_levels=exact_levels, detail_grid_parsed=True)
    plugin.apply_to_tracker(tracker, detail_ov)

    assert tracker.state.uaf_extra["uaf_levels"] == exact_levels
    assert tracker.state.uaf_extra["_last_detail_sync_turn"] == 18
    assert tracker.state.uaf_extra["_detail_synced_turn"] == 18
    assert tracker.state.uaf_extra["_observed_color_totals"] == {
        "blue": sum(exact_levels["blue"]),
        "red": sum(exact_levels["red"]),
        "yellow": sum(exact_levels["yellow"]),
    }

    # Subsequent training frame on the SAME turn must NOT overwrite or water-bucket average levels,
    # while still updating turn_facility_colors, consultations_left, and heat_counters.
    same_turn_ov = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["red", "blue", "yellow", "blue", "red"],
        tab_sport_levels=[20, 20, 20, 20, 20],
        consultations_left=1,
        heat_counters={"blue": 2, "red": 1, "yellow": 0},
        parsed_heat_colors=["blue", "red", "yellow"],
        color_level_totals={"blue": 90, "red": 80, "yellow": 70},
    )
    plugin.apply_to_tracker(tracker, same_turn_ov)
    assert tracker.state.uaf_extra["uaf_levels"] == exact_levels
    assert tracker.state.uaf_extra["turn_facility_colors"] == ["red", "blue", "yellow", "blue", "red"]
    assert tracker.state.uaf_extra["consultations_left"] == 1
    assert tracker.state.uaf_extra["heat_counters"] == {"blue": 2, "red": 1, "yellow": 0}

    # On T+1 (non-sync turn), normal training frame updates visible tabs + reconciles unseen slots.
    tracker.state.turn = 19
    next_turn_ov = UafTrainingState(
        calibrated=True,
        turn_facility_colors=["blue", "blue", "blue", "blue", "blue"],
        tab_sport_levels=[13, 6, 19, 10, 12],
        color_level_totals={"blue": 60, "red": 60, "yellow": 60},
    )
    plugin.apply_to_tracker(tracker, next_turn_ov)
    assert tracker.state.uaf_extra["uaf_levels"]["blue"] == [13, 6, 19, 10, 12]
    assert sum(tracker.state.uaf_extra["uaf_levels"]["red"]) == 60
    assert sum(tracker.state.uaf_extra["uaf_levels"]["yellow"]) == 60


class _ScriptedSession:
    """Mock PersistentCaptureSession driven by tap hooks."""

    def __init__(self, initial_pkt: FramePacket, on_tap: Any) -> None:
        self._seq = initial_pkt.seq
        self.latest_frame = initial_pkt
        self._queue: list[FramePacket] = []
        self._on_tap = on_tap

    @property
    def latest_seq(self) -> int:
        return self._seq

    def burst_mode(self):
        return contextlib.nullcontext()

    def capture_now(self) -> FramePacket:
        return self.latest_frame

    def push_frame(self, rgb: tuple[int, int, int]) -> FramePacket:
        self._seq += 1
        pkt = _pkt(self._seq, rgb)
        self._queue.append(pkt)
        self.latest_frame = pkt
        return pkt

    def wait_for_frame(self, after_seq: int, timeout_s: float = 0.5) -> FramePacket | None:
        for pkt in self._queue:
            if pkt.seq > after_seq:
                return pkt
        return None


class _FakePipeline:
    class _DummyDigitNet:
        available = False

    digit_net = _DummyDigitNet()

    def __init__(self, turn_ref: dict[str, int]) -> None:
        self._turn_ref = turn_ref

    def parse_frame_with_overlay(self, canvas: Image.Image, **kwargs: Any):
        sel = kwargs.get("known_selected_training") or "speed"
        parsed = CommonFrameParse(
            page_type="training",
            header={"turn": self._turn_ref["turn"]},
            training={"selected_training": sel, "deltas": [10, 0, 0, 0, 0, 5]},
        )
        ov = UafTrainingState(
            calibrated=True,
            turn_facility_colors=["blue", "red", "yellow", "blue", "red"],
            tab_sport_levels=[10, 10, 10, 10, 10],
            consultations_left=2,
            heat_counters={"blue": 0, "red": 0, "yellow": 0},
            parsed_heat_colors=["blue", "red", "yellow"],
            color_level_totals={"blue": 50, "red": 50, "yellow": 50},
        )
        return (parsed, ov)


class _FakePlugin(UafVisionPlugin):
    def __init__(self, levels: dict[str, list[int]]) -> None:
        self._levels = levels

    def parse_detail_grid(self, _image: Image.Image, _layout: dict[str, Any] | None = None, **_kw: Any):
        return {k: list(v) for k, v in self._levels.items()}


def _make_sweep_fixture(
    turn: int,
    exact_levels: dict[str, list[int]],
    *,
    modal_behavior: str = "normal",
    cancel_on_info_tap: threading.Event | None = None,
):
    layout = load_layout_for_scenario("uaf")
    info_btn = tuple(layout["uaf_training"]["detail_info_button"])
    close_btn = tuple(layout["uaf_detail_grid"]["close_button"])
    centers_x = [int(v) for v in layout["training"]["button_centers_x"]]
    tab_names = ["speed", "stamina", "power", "guts", "wit"]
    tab_colors = {
        "speed": (10, 10, 10),
        "stamina": (20, 20, 20),
        "power": (30, 30, 30),
        "guts": (40, 40, 40),
        "wit": (50, 50, 50),
    }
    detail_rgb = (200, 200, 200)
    event_rgb = (250, 0, 0)
    consult_rgb = (0, 250, 0)
    post_close_rgb = (55, 55, 55)

    color_to_page = {
        detail_rgb: "uaf_detail",
        event_rgb: "event",
        consult_rgb: "uaf_consult",
    }
    color_to_tab = {v: k for k, v in tab_colors.items()}
    color_to_tab[post_close_rgb] = "wit"

    taps: list[tuple[int, int]] = []
    turn_ref = {"turn": turn}
    watcher = _StubWatcher()

    def _classify(img: Image.Image) -> str:
        rgb = tuple(int(v) for v in np.asarray(img)[0, 0, :3])
        return color_to_page.get(rgb, "training")

    def _chevron(img: Image.Image, _layout: dict[str, Any]) -> str | None:
        rgb = tuple(int(v) for v in np.asarray(img)[0, 0, :3])
        return color_to_tab.get(rgb)

    session_holder: list[_ScriptedSession] = []

    def _on_tap(x: int, y: int) -> None:
        taps.append((x, y))
        sess = session_holder[0]
        if (x, y) == info_btn:
            if cancel_on_info_tap is not None:
                cancel_on_info_tap.set()
                return
            if modal_behavior == "normal":
                sess.push_frame(detail_rgb)
                sess.push_frame(detail_rgb)
            elif modal_behavior == "timeout_open":
                return
            elif modal_behavior == "event_popup":
                sess.push_frame(event_rgb)
            elif modal_behavior == "consult_popup":
                sess.push_frame(consult_rgb)
            elif modal_behavior == "timeout_close":
                sess.push_frame(detail_rgb)
                sess.push_frame(detail_rgb)
            return
        if (x, y) == close_btn:
            if modal_behavior == "normal":
                sess.push_frame(post_close_rgb)
            return
        for idx, cx in enumerate(centers_x):
            if abs(x - cx) <= 5:
                sess.push_frame(tab_colors[tab_names[idx]])
                sess.push_frame(tab_colors[tab_names[idx]])
                return

    sess = _ScriptedSession(_pkt(1, tab_colors["speed"]), on_tap=_on_tap)
    session_holder.append(sess)

    class _TouchSpy:
        def tap_canvas(self, x: int, y: int, **_kw: Any) -> None:
            _on_tap(x, y)

    tracker = StateTracker(scenario="uaf")
    scanner = FastTurnScanner(
        session=sess,  # type: ignore[arg-type]
        touch=_TouchSpy(),  # type: ignore[arg-type]
        ocr=_StubOcr(),  # type: ignore[arg-type]
        tracker=tracker,
        layout=layout,
        classify_page_fn=_classify,
        chevron_fn=_chevron,
        change_fn=lambda a, b, _l: np.asarray(a)[0, 0, 0] != np.asarray(b)[0, 0, 0],
        banner_change_fn=lambda a, b, _l: np.asarray(a)[0, 0, 0] != np.asarray(b)[0, 0, 0],
        core_pipeline=_FakePipeline(turn_ref),
        scenario_plugin=_FakePlugin(exact_levels),
        watcher=watcher,  # type: ignore[arg-type]
        detail_modal_timeout_s=0.15,
    )
    return scanner, tracker, taps, watcher, sess, turn_ref, info_btn, close_btn


def test_fast_scanner_uaf_detail_sync_cadence_and_watcher_baseline() -> None:
    levels_t10 = {
        "blue": [12, 5, 18, 9, 11],
        "red": [14, 7, 10, 16, 8],
        "yellow": [9, 15, 6, 13, 12],
    }
    scanner, tracker, taps, watcher, sess, turn_ref, info_btn, close_btn = _make_sweep_fixture(10, levels_t10)

    # First scan (turn 10): 4 tab taps + 1 `i` tap + 1 `关闭` tap = 6 taps
    res1 = scanner.scan_turn(allow_home_enter=False, update_portrait_cache=False)
    assert res1.status == "ok"
    assert res1.taps_performed == 6
    assert taps[-2:] == [info_btn, close_btn]
    assert scanner.last_uaf_detail_synced is True
    assert scanner.last_uaf_detail_sync_status == "synced"
    assert tracker.state.last_page == "training"
    assert tracker.state.uaf_extra["uaf_levels"] == levels_t10
    assert tracker.state.uaf_extra["_last_detail_sync_turn"] == 10
    assert watcher.synced_packets[-1].seq == sess.latest_seq

    # Turn 11 (T+1): skipped -> only 4 tab taps, 0 modal taps
    taps.clear()
    turn_ref["turn"] = 11
    sess.push_frame((10, 10, 10))
    res2 = scanner.scan_turn(allow_home_enter=False, update_portrait_cache=False)
    assert res2.status == "ok"
    assert res2.taps_performed == 4
    assert info_btn not in taps and close_btn not in taps
    assert scanner.last_uaf_detail_synced is False
    assert scanner.last_uaf_detail_sync_status == "skipped"

    # Turn 12 (T+2): syncs again -> 6 taps
    taps.clear()
    turn_ref["turn"] = 12
    sess.push_frame((10, 10, 10))
    res3 = scanner.scan_turn(allow_home_enter=False, update_portrait_cache=False)
    assert res3.status == "ok"
    assert res3.taps_performed == 6
    assert taps[-2:] == [info_btn, close_btn]
    assert scanner.last_uaf_detail_synced is True
    assert scanner.last_uaf_detail_sync_status == "synced"
    assert tracker.state.uaf_extra["_last_detail_sync_turn"] == 12


def test_fast_scanner_uaf_detail_timeout_popup_and_cancel_zero_retry() -> None:
    levels = {
        "blue": [10, 10, 10, 10, 10],
        "red": [10, 10, 10, 10, 10],
        "yellow": [10, 10, 10, 10, 10],
    }

    # 1) Open timeout: exact 1 tap on `i`, zero retries, zero tap on `关闭`
    scanner, tracker, taps, _w, _s, _t, info_btn, close_btn = _make_sweep_fixture(
        10, levels, modal_behavior="timeout_open"
    )
    res = scanner.scan_turn(allow_home_enter=False, update_portrait_cache=False)
    assert res.status == "ok"
    assert taps.count(info_btn) == 1
    assert close_btn not in taps
    assert scanner.last_uaf_detail_synced is False
    assert scanner.last_uaf_detail_sync_status == "timeout_open"
    assert "_last_detail_sync_turn" not in tracker.state.uaf_extra

    # 2) Unexpected event / uaf_consult popup after `i`: zero tap on `关闭`
    for behav in ("event_popup", "consult_popup"):
        scanner, tracker, taps, _w, _s, _t, info_btn, close_btn = _make_sweep_fixture(
            10, levels, modal_behavior=behav
        )
        res = scanner.scan_turn(allow_home_enter=False, update_portrait_cache=False)
        assert res.status == "ok"
        assert taps.count(info_btn) == 1
        assert close_btn not in taps
        assert scanner.last_uaf_detail_synced is False
        assert scanner.last_uaf_detail_sync_status == "aborted_page"

    # 3) cancel_event set on `i` tap: stops immediately without tapping `关闭`
    cancel_ev = threading.Event()
    scanner, _tr, taps, _w, _s, _t, info_btn, close_btn = _make_sweep_fixture(
        10, levels, modal_behavior="normal", cancel_on_info_tap=cancel_ev
    )
    res = scanner.scan_turn(allow_home_enter=False, update_portrait_cache=False, cancel_event=cancel_ev)
    assert res.status == "ok"
    assert taps.count(info_btn) == 1
    assert close_btn not in taps
    assert scanner.last_uaf_detail_sync_status == "cancelled"


def test_auto_watch_never_clicks_for_uaf_detail_sync() -> None:
    tracker = StateTracker(scenario="uaf")
    tracker.state.turn = 10
    assert should_sync_uaf_detail(tracker.state) is True

    class _StubPipe:
        class _Gate:
            def classify(self, _arr: Any, _layout: Any, **_kw: Any):
                class _R:
                    page_type = "training"
                    selected_tab = "speed"

                return _R()

        page_gate = _Gate()

        def parse_frame_with_overlay(self, _img: Any, **_kw: Any):
            return (
                CommonFrameParse(
                    page_type="training",
                    header={"turn": 10},
                    training={"selected_training": "speed", "deltas": [5, 0, 0, 0, 0, 2]},
                ),
                UafTrainingState(calibrated=True, turn_facility_colors=["blue"] * 5),
            )

    # auto_watch_infer_task doesn't even accept a touch client; verify it completes with 0 clicks
    # and leaves _last_detail_sync_turn unset.
    out = auto_watch_infer_task(
        packet=_pkt(1),
        ocr=_StubOcr(),  # type: ignore[arg-type]
        tracker=tracker,
        tracker_lock=threading.RLock(),
        goal={"mode": "rating"},
        search_config={"max_simulations": 64},
        engine_url=None,
        use_core_vision=True,
        core_pipeline=_StubPipe(),  # type: ignore[arg-type]
    )
    assert out.mode == "turn"
    assert "_last_detail_sync_turn" not in tracker.state.uaf_extra
