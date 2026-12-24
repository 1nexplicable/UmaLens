"""Regression and latency tests for Vision v2.2 Auto-Watch speed optimizations (#96)."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import pytest
from PIL import Image

from client.core.fast_scanner import (
    FastTurnScanner,
    FrameStabilityWatcher,
    WATCHER_FPS_DEFAULT,
    WATCHER_SETTLE_FPS_DEFAULT,
    call_parse_frame_with_overlay,
)
from client.core.state_tracker import StateTracker
from client.device.capture import FramePacket, PersistentCaptureSession
from client.ui.workers import (
    AutoWatchTurnCache,
    auto_watch_infer_task,
    reset_auto_watch_cache,
)
from client.vision.common_parser import TRAINING_NAMES, CommonFrameParse, load_layout
from client.vision.core.anchor_align import ContentRect
from client.vision.core.page_gate import PageGateResult


def _make_packet(seq: int, img: Image.Image, ts: float | None = None) -> FramePacket:
    return FramePacket(
        seq=seq,
        timestamp=time.monotonic() if ts is None else ts,
        canvas=img,
        rect=ContentRect.identity(img.width, img.height),
        raw_size=img.size,
    )


def _draw_training_scene(
    layout: dict[str, Any],
    tab: str,
    *,
    banner_color: tuple[int, int, int] = (50, 120, 180),
    hdr_val: int = 100,
    date_val: int = 200,
    turns_val: int = 210,
    mood_val: int = 220,
    energy_val: int = 150,
    stat_val: int = 180,
    cap_val: int = 190,
    skill_val: int = 170,
    anim_val: int = 80,
) -> Image.Image:
    """Build a synthetic 720x1280 training frame with controllable HUD ROIs."""
    arr = np.full((1280, 720, 3), anim_val, dtype=np.uint8)
    arr[0:185, :] = hdr_val

    hcfg = layout["header"]
    for key, v in (("date", date_val), ("turns_left", turns_val), ("mood", mood_val)):
        x0, y0, x1, y1 = hcfg[key]
        arr[y0:y1, x0:x1] = v
    ebar = hcfg["energy_bar"]
    arr[ebar["y0"] : ebar["y1"], ebar["x0"] : ebar["x1"]] = energy_val

    sbar = layout["stats_bar"]
    for b in sbar["stat_values"]:
        arr[b[1] : b[3], b[0] : b[2]] = stat_val
    for b in sbar["stat_caps"]:
        arr[b[1] : b[3], b[0] : b[2]] = cap_val
    sk = sbar["skill_pt"]
    arr[sk[1] : sk[3], sk[0] : sk[2]] = skill_val

    tcfg = layout["training"]
    bx0, by0, bx1, by1 = tcfg["facility_banner"]
    arr[by0:by1, bx0:bx1] = banner_color

    idx = TRAINING_NAMES.index(tab)
    cx = int(tcfg["button_centers_x"][idx])
    cy0, cy1 = tcfg["decide_chevron_y"]
    arr[cy0:cy1, cx - 30 : cx + 30] = (255, 210, 40)
    return Image.fromarray(arr, mode="RGB")


class _ScriptedSession:
    """Fake capture session recording every ``set_mode`` transition."""

    def __init__(self, frames: list[tuple[float, FramePacket]]) -> None:
        self._frames = list(frames)
        self._idx = 0
        self.latest_seq = 0
        self.mode_calls: list[tuple[str, float | None]] = []
        self.started = False
        self._cond = threading.Condition()

    def set_mode(self, mode: str, fps: float | None = None) -> None:
        with self._cond:
            self.mode_calls.append((mode, fps))

    def start(self) -> None:
        self.started = True

    def push(self, pkt: FramePacket) -> None:
        with self._cond:
            self._frames.append((0.0, pkt))
            self._cond.notify_all()

    def wait_for_frame(self, after_seq: int, timeout_s: float = 0.25) -> FramePacket | None:
        deadline = time.monotonic() + max(0.005, timeout_s)
        with self._cond:
            while self._idx < len(self._frames):
                delay_s, pkt = self._frames[self._idx]
                if delay_s > 0.0:
                    self._cond.release()
                    try:
                        time.sleep(delay_s)
                    finally:
                        self._cond.acquire()
                self._idx += 1
                if pkt.seq > after_seq:
                    self.latest_seq = max(self.latest_seq, pkt.seq)
                    return pkt
            remaining = deadline - time.monotonic()
            if remaining > 0:
                self._cond.wait(timeout=remaining)
            while self._idx < len(self._frames):
                delay_s, pkt = self._frames[self._idx]
                self._idx += 1
                if pkt.seq > after_seq:
                    self.latest_seq = max(self.latest_seq, pkt.seq)
                    return pkt
            return None


def test_adaptive_burst_idle_to_burst_to_idle_on_settle() -> None:
    layout = load_layout("720x1280_larc.json")
    f_spd = _draw_training_scene(layout, "speed", banner_color=(40, 100, 180))
    f_sta = _draw_training_scene(layout, "stamina", banner_color=(190, 80, 60))

    sess = _ScriptedSession(
        [
            (0.0, _make_packet(1, f_spd)),
            (0.01, _make_packet(2, f_sta)),  # motion (chevron + banner changed) -> enter BURST(18)
            (0.01, _make_packet(3, f_sta)),  # stable 1
            (0.01, _make_packet(4, f_sta)),  # stable 2 -> trigger + restore IDLE(4)
        ]
    )
    fired: list[int] = []
    watcher = FrameStabilityWatcher(
        session=sess,  # type: ignore[arg-type]
        layout=layout,
        fps=WATCHER_FPS_DEFAULT,
        settle_fps=WATCHER_SETTLE_FPS_DEFAULT,
        on_stable_frame=lambda p: fired.append(p.seq),
    )
    watcher.start()
    deadline = time.monotonic() + 1.5
    while not fired and time.monotonic() < deadline:
        time.sleep(0.01)
    watcher.stop()

    assert fired == [4]
    assert sess.mode_calls[0] == (PersistentCaptureSession.MODE_IDLE, 4.0)
    assert (PersistentCaptureSession.MODE_BURST, 18.0) in sess.mode_calls
    burst_idx = sess.mode_calls.index((PersistentCaptureSession.MODE_BURST, 18.0))
    assert (PersistentCaptureSession.MODE_IDLE, 4.0) in sess.mode_calls[burst_idx + 1 :]
    assert sess.mode_calls[-1] == (PersistentCaptureSession.MODE_IDLE, 4.0)
    assert watcher.is_burst_active is False


def test_adaptive_burst_timeout_safety_valve_restores_idle() -> None:
    layout = load_layout("720x1280_larc.json")
    seq_frames = [
        (0.0, _make_packet(1, _draw_training_scene(layout, "speed", hdr_val=100))),
        (0.01, _make_packet(2, _draw_training_scene(layout, "speed", hdr_val=140))),  # arms burst
    ]
    # Unending header oscillation prevents stability from settling.
    for i in range(3, 18):
        hv = 100 if i % 2 == 0 else 180
        seq_frames.append((0.025, _make_packet(i, _draw_training_scene(layout, "speed", hdr_val=hv))))

    sess = _ScriptedSession(seq_frames)
    fired: list[int] = []
    watcher = FrameStabilityWatcher(
        session=sess,  # type: ignore[arg-type]
        layout=layout,
        fps=4.0,
        settle_fps=18.0,
        settle_timeout_s=0.12,
        on_stable_frame=lambda p: fired.append(p.seq),
    )
    watcher.start()
    time.sleep(0.40)
    watcher.stop()

    assert fired == []
    assert (PersistentCaptureSession.MODE_BURST, 18.0) in sess.mode_calls
    burst_idx = sess.mode_calls.index((PersistentCaptureSession.MODE_BURST, 18.0))
    assert (PersistentCaptureSession.MODE_IDLE, 4.0) in sess.mode_calls[burst_idx + 1 :]
    assert sess.mode_calls[-1] == (PersistentCaptureSession.MODE_IDLE, 4.0)
    assert watcher.is_burst_active is False
    # Safety valve must not oscillate back into burst during the same unbroken motion.
    burst_count = sum(1 for m, _ in sess.mode_calls if m == PersistentCaptureSession.MODE_BURST)
    assert burst_count == 1


def test_adaptive_burst_does_not_interfere_with_scan_lock() -> None:
    layout = load_layout("720x1280_larc.json")
    lock = threading.Lock()
    lock.acquire()
    sess = _ScriptedSession(
        [
            (0.0, _make_packet(1, _draw_training_scene(layout, "speed", banner_color=(40, 100, 180)))),
            (0.01, _make_packet(2, _draw_training_scene(layout, "wit", banner_color=(50, 170, 90), hdr_val=190))),
            (0.01, _make_packet(3, _draw_training_scene(layout, "wit", banner_color=(50, 170, 90), hdr_val=190))),
            (0.01, _make_packet(4, _draw_training_scene(layout, "wit", banner_color=(50, 170, 90), hdr_val=190))),
        ]
    )
    fired: list[int] = []
    watcher = FrameStabilityWatcher(
        session=sess,  # type: ignore[arg-type]
        scan_lock=lock,
        layout=layout,
        fps=4.0,
        settle_fps=18.0,
        on_stable_frame=lambda p: fired.append(p.seq),
    )
    watcher.start()
    time.sleep(0.08)
    # While FastTurnScanner holds scan_lock, watcher must NOT touch MODE_BURST or fire.
    assert sess.mode_calls == [(PersistentCaptureSession.MODE_IDLE, 4.0)]
    lock.release()
    time.sleep(0.08)
    watcher.stop()
    assert fired == []
    assert sess.mode_calls == [(PersistentCaptureSession.MODE_IDLE, 4.0)]


def test_training_chevron_waits_for_banner_snap_or_settle_timer() -> None:
    layout = load_layout("720x1280_larc.json")
    watcher = FrameStabilityWatcher(
        layout=layout,
        post_chevron_settle_s=0.24,
        stable_frames_required=2,
    )
    spd = _draw_training_scene(layout, "speed", banner_color=(40, 100, 180))
    # Stage 1: chevron moved to stamina, banner STILL speed (stale!).
    sta_stale_banner = _draw_training_scene(layout, "stamina", banner_color=(40, 100, 180))
    # Stage 2: banner snapped to stamina!
    sta_new_banner = _draw_training_scene(layout, "stamina", banner_color=(200, 70, 60))

    assert watcher.feed_image(spd, seq=1, timestamp=10.00) is False
    assert watcher.feed_image(sta_stale_banner, seq=2, timestamp=10.05) is False
    # Multiple opaque-stable frames with stale banner BEFORE 0.24s must NOT trigger!
    assert watcher.feed_image(sta_stale_banner, seq=3, timestamp=10.10) is False
    assert watcher.feed_image(sta_stale_banner, seq=4, timestamp=10.15) is False
    assert watcher.feed_image(sta_stale_banner, seq=5, timestamp=10.20) is False
    # Banner snaps at t=10.22 -> 1st stable post-snap frame = False, 2nd = True!
    assert watcher.feed_image(sta_new_banner, seq=6, timestamp=10.22) is False
    assert watcher.feed_image(sta_new_banner, seq=7, timestamp=10.27) is True
    assert watcher.trigger_count == 1

    # Fallback timer check: if banner never changes, triggers once 0.24s elapses + 2 stable frames.
    pwr_stale = _draw_training_scene(layout, "power", banner_color=(200, 70, 60))
    assert watcher.feed_image(pwr_stale, seq=8, timestamp=11.00) is False
    assert watcher.feed_image(pwr_stale, seq=9, timestamp=11.15) is False
    assert watcher.feed_image(pwr_stale, seq=10, timestamp=11.20) is False
    assert watcher.feed_image(pwr_stale, seq=11, timestamp=11.25) is False  # elapsed 0.25s -> stable #1
    assert watcher.feed_image(pwr_stale, seq=12, timestamp=11.30) is True   # stable #2 -> trigger!
    assert watcher.trigger_count == 2


def test_same_turn_autowatch_fast_path_and_invalidations() -> None:
    layout = load_layout("720x1280_larc.json")
    tracker = StateTracker(scenario="larc")
    lock = threading.RLock()
    cache = AutoWatchTurnCache()
    reset_auto_watch_cache(tracker)

    calls: list[dict[str, Any]] = []

    class _FakeGate:
        mood_conf_threshold = 0.35

        def __init__(self) -> None:
            self.next_page = "training"
            self.next_tab = "speed"

        def classify(self, _arr: Any, _cfg: Any, **_kw: Any) -> PageGateResult:
            return PageGateResult(page_type=self.next_page, selected_tab=self.next_tab, used_ocr=False, reason="fake")

    class _FakePipe:
        def __init__(self) -> None:
            self.page_gate = _FakeGate()
            self.digit_net = None

        def parse_frame_with_overlay(self, _canvas: Image.Image, **kwargs: Any) -> tuple[CommonFrameParse, None]:
            calls.append(dict(kwargs))
            page = str(kwargs.get("known_page_type") or self.page_gate.next_page)
            parsed = CommonFrameParse(page_type=page, canvas_size=(720, 1280))
            if page == "training":
                if not kwargs.get("skip_header"):
                    parsed.header = {
                        "date_raw": "初级出道前",
                        "date_text": "初级出道前",
                        "turn": 1,
                        "turns_left": 11,
                        "mood": 3,
                        "energy_pct": 100.0,
                    }
                parsed.training = {
                    "selected_training": kwargs.get("known_selected_training") or self.page_gate.next_tab,
                    "deltas": [10, 0, 5, 0, 0, 2],
                    "fail_rate_pct": 0,
                    "stats": [] if kwargs.get("skip_stats") else [100, 100, 100, 100, 100],
                    "stat_caps": [] if kwargs.get("skip_stats") else [1200, 1200, 1200, 1200, 1200],
                    "skill_pt": None if kwargs.get("skip_stats") else 50,
                    "portraits": [],
                }
            return (parsed, None)

    class _DummyOcr:
        def read_line(self, *_a: Any, **_kw: Any) -> str:
            return ""

    pipe = _FakePipe()
    ocr = _DummyOcr()

    def _run(img: Image.Image, seq: int) -> None:
        auto_watch_infer_task(
            packet=_make_packet(seq, img),
            ocr=ocr,  # type: ignore[arg-type]
            tracker=tracker,
            tracker_lock=lock,
            goal={},
            search_config={},
            engine_url=None,
            use_core_vision=True,
            core_pipeline=pipe,  # type: ignore[arg-type]
            turn_cache=cache,
        )

    # 1) First training frame: full parse, read_goal_box=False.
    pipe.page_gate.next_tab = "speed"
    _run(_draw_training_scene(layout, "speed", energy_val=150), seq=1)
    assert len(calls) == 1
    assert calls[-1]["read_goal_box"] is False
    assert calls[-1]["skip_header"] is False
    assert calls[-1]["skip_stats"] is False
    assert calls[-1]["skip_turn_static"] is False

    # 2) Same turn, switch to stamina, DIFFERENT energy_bar preview -> FAST PATH HIT!
    pipe.page_gate.next_tab = "stamina"
    _run(_draw_training_scene(layout, "stamina", energy_val=40), seq=2)
    assert calls[-1]["read_goal_box"] is False
    assert calls[-1]["known_page_type"] == "training"
    assert calls[-1]["known_selected_training"] == "stamina"
    assert calls[-1]["skip_header"] is True
    assert calls[-1]["skip_stats"] is True
    assert calls[-1]["skip_turn_static"] is True

    # 3) Date changed -> MUST run full parse!
    pipe.page_gate.next_tab = "power"
    _run(_draw_training_scene(layout, "power", date_val=120), seq=3)
    assert calls[-1]["skip_header"] is False
    assert calls[-1]["skip_stats"] is False
    assert calls[-1]["skip_turn_static"] is False

    # 4) Mood changed -> MUST run full parse!
    pipe.page_gate.next_tab = "guts"
    _run(_draw_training_scene(layout, "guts", date_val=120, mood_val=90), seq=4)
    assert calls[-1]["skip_header"] is False

    # 5) Stats changed -> MUST run full parse!
    pipe.page_gate.next_tab = "wit"
    _run(_draw_training_scene(layout, "wit", date_val=120, mood_val=90, stat_val=10), seq=5)
    assert calls[-1]["skip_header"] is False

    # 6) turn_epoch bumped externally -> MUST run full parse even with identical pixels!
    tracker.bump_turn_epoch()
    _run(_draw_training_scene(layout, "wit", date_val=120, mood_val=90, stat_val=10), seq=6)
    assert calls[-1]["skip_header"] is False

    # 7) Non-training page (event) clears cache -> next training frame runs full parse!
    pipe.page_gate.next_page = "event"
    _run(_draw_training_scene(layout, "wit", date_val=120, mood_val=90, stat_val=10), seq=7)
    assert calls[-1]["read_goal_box"] is False
    pipe.page_gate.next_page = "training"
    _run(_draw_training_scene(layout, "wit", date_val=120, mood_val=90, stat_val=10), seq=8)
    assert calls[-1]["skip_header"] is False

    # 8) Real-LDPlayer translucent top-bar fallback: paint mood pill HSV orange (mood=4, 上佳)
    #    and shift date/mood bg while opaque stat_values+skill_pt match.
    def _with_mood_orange(img: Image.Image, date_bg: int) -> Image.Image:
        a = np.asarray(img).copy()
        dx0, dy0, dx1, dy1 = layout["header"]["date"]
        a[dy0:dy1, dx0:dx1] = date_bg
        mx0, my0, mx1, my1 = layout["header"]["mood"]
        # H~12 (real CN 上佳 orange -> mood=4), S~200, V=230 -> RGB (230, 118, 50)
        a[my0:my1, mx0:mx1] = (230, 118, 50)
        return Image.fromarray(a, mode="RGB")

    ocr_state = {"date": "初级出道前", "turns": "11"}

    class _SemanticOcr:
        def read_line(self, crop: Image.Image, *_a: Any, **_kw: Any) -> str:
            return ocr_state["date"] if crop.width > 120 else ocr_state["turns"]

    orig_parse = pipe.parse_frame_with_overlay

    def _parse_mood4(canvas: Image.Image, **kwargs: Any) -> tuple[CommonFrameParse, None]:
        p, ov = orig_parse(canvas, **kwargs)
        if p.header:
            p.header["mood"] = 4
            p.header["date_raw"] = ocr_state["date"]
            p.header["turns_left"] = int(ocr_state["turns"])
        return (p, ov)

    pipe.parse_frame_with_overlay = _parse_mood4  # type: ignore[method-assign]
    ocr = _SemanticOcr()
    cache.clear()
    _run(_with_mood_orange(_draw_training_scene(layout, "speed"), date_bg=150), seq=9)
    assert calls[-1]["skip_header"] is False
    # Date bg shifts wildly (150 -> 210), opaque stats unchanged, mood/turns/date semantic match -> FAST HIT!
    _run(_with_mood_orange(_draw_training_scene(layout, "stamina"), date_bg=210), seq=10)
    assert calls[-1]["skip_header"] is True
    assert calls[-1]["skip_stats"] is True
    # Rested turn (same stats, same mood, turns_left 11 -> 10) -> MUST invalidate to full parse!
    ocr_state["turns"] = "10"
    _run(_with_mood_orange(_draw_training_scene(layout, "power"), date_bg=215), seq=11)
    assert calls[-1]["skip_header"] is False


def test_fast_turn_scanner_passes_read_goal_box_false_and_handles_legacy_mock() -> None:
    layout = load_layout("720x1280_larc.json")
    tracker = StateTracker(scenario="larc")
    canvas = _draw_training_scene(layout, "speed")
    pkt = _make_packet(1, canvas)

    class _Sess:
        latest_seq = 1

        def burst_mode(self, fps: float | None = None):
            from contextlib import nullcontext

            return nullcontext()

        def capture_now(self) -> FramePacket:
            return pkt

    seen_kwargs: list[dict[str, Any]] = []

    class _PipeWithGoalKw:
        page_gate = None

        def parse_frame_with_overlay(
            self,
            _img: Image.Image,
            *,
            read_goal_box: bool = True,
            **_kw: Any,
        ) -> tuple[CommonFrameParse, None]:
            seen_kwargs.append({"read_goal_box": read_goal_box})
            p = CommonFrameParse(page_type="training", canvas_size=(720, 1280))
            p.training = {"selected_training": "speed", "deltas": [0] * 6, "portraits": []}
            return (p, None)

    class _DummyOcr:
        def read_line(self, *_a: Any, **_kw: Any) -> str:
            return ""

    scanner = FastTurnScanner(
        session=_Sess(),  # type: ignore[arg-type]
        touch=None,
        ocr=_DummyOcr(),  # type: ignore[arg-type]
        tracker=tracker,
        layout=layout,
        core_pipeline=_PipeWithGoalKw(),
        classify_page_fn=lambda _img: "training",
    )
    res = scanner.scan_turn(allow_home_enter=False, update_portrait_cache=False)
    assert res.status == "ok"
    assert seen_kwargs == [{"read_goal_box": False}]

    # Legacy mock without read_goal_box or **kwargs must still succeed cleanly.
    legacy_calls: list[str] = []

    class _LegacyPipe:
        def parse_frame_with_overlay(self, _img: Image.Image, scenario: str = "larc") -> tuple[CommonFrameParse, None]:
            legacy_calls.append(scenario)
            return (CommonFrameParse(page_type="training", canvas_size=(720, 1280)), None)

    out, _ = call_parse_frame_with_overlay(_LegacyPipe(), canvas, scenario="larc", read_goal_box=False)
    assert out.page_type == "training"
    assert legacy_calls == ["larc"]


def test_f6_preemption_of_watcher_burst_always_restores_idle() -> None:
    """Regression (#104): F6 saving prev_mode=BURST + watcher yielding mid-F6 must restore IDLE."""
    layout = load_layout("720x1280_larc.json")
    f_spd = _draw_training_scene(layout, "speed", banner_color=(40, 100, 180))
    f_sta = _draw_training_scene(layout, "stamina", banner_color=(190, 80, 60))

    class _ModeTrackSession:
        def __init__(self) -> None:
            self.mode = PersistentCaptureSession.MODE_IDLE
            self.active_fps = 4.0
            self.latest_seq = 1
            self.calls: list[tuple[str, float | None]] = []

        def set_mode(self, mode: str, fps: float | None = None) -> None:
            self.mode = mode
            self.active_fps = float(fps) if fps is not None else self.active_fps
            self.calls.append((mode, fps))

    sess = _ModeTrackSession()
    watcher = FrameStabilityWatcher(
        session=sess,  # type: ignore[arg-type]
        layout=layout,
        fps=4.0,
        settle_fps=18.0,
    )

    # 1) Watcher sees motion and enters MODE_BURST(18).
    watcher._set_burst_mode(True)
    assert sess.mode == PersistentCaptureSession.MODE_BURST
    assert watcher.is_burst_active is True

    # 2) User hits F6: FastTurnScanner enters burst_mode(), saving prev_mode = MODE_BURST.
    saved_prev_mode = sess.mode
    sess.set_mode(PersistentCaptureSession.MODE_BURST, fps=45.0)

    # 3) Watcher wakes mid-F6, sees scan_lock busy, calls sync_baseline(..., restore_idle=False).
    #    Repeat once more to ensure a second frame does not clear _burst_preempted.
    watcher.sync_baseline(_make_packet(2, f_spd), restore_idle=False)
    watcher.sync_baseline(_make_packet(3, f_sta), restore_idle=False)
    assert watcher.is_burst_active is False
    assert sess.mode == PersistentCaptureSession.MODE_BURST  # still inside F6 burst!

    # 4) F6 exits burst_mode() (restoring saved prev_mode=BURST), then calls sync_baseline(..., restore_idle=True).
    sess.set_mode(saved_prev_mode, fps=18.0)
    watcher.sync_baseline(_make_packet(4, f_sta), restore_idle=True)

    assert sess.mode == PersistentCaptureSession.MODE_IDLE
    assert sess.active_fps == 4.0
    assert sess.calls[-1] == (PersistentCaptureSession.MODE_IDLE, 4.0)
    assert watcher.is_burst_active is False
    assert watcher._burst_preempted is False

