"""Fast frame_seq-synchronized 5-tab scanner and Auto-Watch stability controller.

Safety invariants (VISION_UPGRADE_V2.2_PLAN.md Sections 3.1, 6.1):
- NEVER taps the currently selected training tab (zero double-tap confirm risk).
- NEVER taps confirm, rest, outing, infirmary, race, or event-option buttons.
- NEVER taps any training tab more than once per scan.
- Immediately aborts with zero further taps on ``event``, ``detail``, ``formation``,
  ``transition``, or ``unknown`` screens (and never mutates ``RunState`` on ``transition``).
- Shares a mutex ``scan_lock`` with :class:`FrameStabilityWatcher` so Auto-Watch
  automatically suspends during a 5-tab scan.
"""

from __future__ import annotations

import inspect
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from client.device.capture import FramePacket, PersistentCaptureSession
from client.device.touch import FastTouchClient
from client.vision.common_parser import (
    TRAINING_NAMES,
    CommonFrameParse,
    classify_page,
    load_layout_for_scenario,
    parse_frame,
)
from client.vision.core.anchor_align import ContentRect
from client.vision.larc_parser import LarcTrainingState, parse_larc_overlay
from client.vision.ocr import OcrEngine
from client.vision.portrait_matcher import PortraitMatcher
from client.vision.scenarios import ScenarioVisionPlugin, get_scenario_plugin
from client.vision.scenarios.uaf_plugin import should_sync_uaf_detail
from client.vision.uaf_parser import UafTrainingState

from .diagnostic_logger import summarize_parsed_frame
from .state_tracker import ScanResult, StateTracker

WATCHER_SIZE: tuple[int, int] = (180, 320)  # (width, height)
DEFAULT_SWITCH_TIMEOUT_S = 0.90
DEFAULT_HOME_ENTER_TIMEOUT_S = 1.0
DEFAULT_POST_CHEVRON_SETTLE_S = 0.28
DEFAULT_AUTOWATCH_POST_CHEVRON_SETTLE_S = 0.24
DEFAULT_MOTION_MAD = 3.5
DEFAULT_STABLE_MAD = 0.8  # opaque header ceiling (live 30 FPS max=0.38, 4 FPS max=0.72)
DEFAULT_STABLE_OPAQUE_MAX_MAD = 0.8
DEFAULT_STABLE_STATS_MAX_MAD = 2.2  # nearly opaque stats bar (live 30 FPS max=1.46, 4 FPS max=1.85)
DEFAULT_STABLE_BAND_MAX_MAD = DEFAULT_STABLE_STATS_MAX_MAD
DEFAULT_STABLE_FRAMES = 2
WATCHER_FPS_DEFAULT = 4.0
WATCHER_FPS_RANGE: tuple[float, float] = (3.0, 5.0)
WATCHER_SETTLE_FPS_DEFAULT = 18.0
WATCHER_SETTLE_TIMEOUT_S_DEFAULT = 1.0


def call_parse_frame_with_overlay(
    pipeline: Any,
    canvas: Image.Image,
    **kwargs: Any,
) -> tuple[CommonFrameParse, Any | None]:
    """Call ``pipeline.parse_frame_with_overlay``, omitting ``read_goal_box`` for legacy mocks."""
    fn = pipeline.parse_frame_with_overlay
    if "read_goal_box" in kwargs:
        try:
            sig = inspect.signature(fn)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if not has_var_kw and "read_goal_box" not in sig.parameters:
                kwargs = {k: v for k, v in kwargs.items() if k != "read_goal_box"}
        except (TypeError, ValueError):
            pass
    return fn(canvas, **kwargs)

# Strictly opaque HUD bands in 720x1280 logical coords.
# Empirically verified on live 30 FPS LDPlayer 9 recording (826 frames):
# - deltas sits directly over the sprinting 3D Uma/track (4 FPS max=66.02!) -> EXCLUDED.
# - banner hits 3.10 on guts due to track dust shadows -> EXCLUDED from raw MAD stability.
# - header (0,0,720,185): opaque (30 FPS max=0.38, 4 FPS max=0.72, switch spike=9.9..23.8).
# - stats (64,848,696,908): nearly opaque (30 FPS max=1.46, 4 FPS max=1.85).
DEFAULT_HUD_BANDS_720: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
    ("header", (0, 0, 720, 185)),
    ("stats", (64, 848, 696, 908)),
)


def build_hud_watcher_boxes(
    layout: dict[str, Any] | None = None,
    size: tuple[int, int] = WATCHER_SIZE,
) -> tuple[tuple[str, tuple[int, int, int, int]], ...]:
    """Scale strictly opaque HUD stability boxes (``header``, ``stats``) to ``size``."""
    tw, th = int(size[0]), int(size[1])
    sx = float(tw) / 720.0
    sy = float(th) / 1280.0

    raw_bands: list[tuple[str, tuple[int, int, int, int]]] = [
        ("header", (0, 0, 720, 185)),
    ]
    stats_box: tuple[int, int, int, int] = (64, 848, 696, 908)
    if layout:
        sbar = layout.get("stats_bar") or {}
        s_boxes = list(sbar.get("stat_values") or []) + list(sbar.get("stat_caps") or [])
        if sbar.get("skill_pt"):
            s_boxes.append(sbar["skill_pt"])
        if s_boxes:
            stats_box = (
                min(int(b[0]) for b in s_boxes),
                min(int(b[1]) for b in s_boxes),
                max(int(b[2]) for b in s_boxes),
                max(int(b[3]) for b in s_boxes),
            )
    raw_bands.append(("stats", stats_box))

    scaled: list[tuple[str, tuple[int, int, int, int]]] = []
    for name, (x0, y0, x1, y1) in raw_bands:
        sx0 = max(0, min(tw - 1, int(round(x0 * sx))))
        sy0 = max(0, min(th - 1, int(round(y0 * sy))))
        sx1 = max(sx0 + 1, min(tw, int(round(x1 * sx))))
        sy1 = max(sy0 + 1, min(th, int(round(y1 * sy))))
        scaled.append((name, (sx0, sy0, sx1, sy1)))
    return tuple(scaled)


def compute_hud_band_mads(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    hud_boxes: tuple[tuple[str, tuple[int, int, int, int]], ...],
) -> dict[str, float]:
    """Compute per-band MAD across opaque HUD regions (``header``, ``stats``)."""
    if prev_gray.shape != curr_gray.shape:
        return {name: 255.0 for name, _ in hud_boxes}
    out: dict[str, float] = {}
    for name, (x0, y0, x1, y1) in hud_boxes:
        out[name] = compute_frame_mad(prev_gray[y0:y1, x0:x1], curr_gray[y0:y1, x0:x1])
    return out


def is_hud_bands_stable(
    band_mads: dict[str, float],
    *,
    mean_mad_threshold: float | None = None,
    opaque_max_threshold: float = DEFAULT_STABLE_OPAQUE_MAX_MAD,
    stats_max_threshold: float = DEFAULT_STABLE_STATS_MAX_MAD,
    deltas_max_threshold: float | None = None,
) -> bool:
    """Return True when opaque HUD bands are stable (``header < 0.8``, ``stats < 2.2``)."""
    if not band_mads:
        return True
    s_cap = stats_max_threshold if deltas_max_threshold is None else deltas_max_threshold
    for name, val in band_mads.items():
        if name == "header" or name == "full":
            cap = opaque_max_threshold if mean_mad_threshold is None else mean_mad_threshold
        elif name == "stats":
            cap = s_cap
        else:
            cap = s_cap
        if val >= cap:
            return False
    return True


def to_watcher_gray(image: Image.Image | np.ndarray, size: tuple[int, int] = WATCHER_SIZE) -> np.ndarray:
    """Downscale an RGB frame to ``180x320`` ``uint8`` grayscale for lightweight MAD comparison."""
    if isinstance(image, np.ndarray):
        arr = image
    else:
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if arr.ndim == 3:
        gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        gray = arr
    tw, th = int(size[0]), int(size[1])
    if gray.shape[1] == tw and gray.shape[0] == th:
        return gray
    return cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA)


def compute_frame_mad(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Compute Mean Absolute Difference (0..255) between two grayscale arrays."""
    if prev_gray.shape != curr_gray.shape:
        return 255.0
    diff = np.abs(curr_gray.astype(np.int16) - prev_gray.astype(np.int16))
    return float(diff.mean())


def detect_tab_chevron_highlight(image: Image.Image, layout: dict[str, Any]) -> str | None:
    """Return the training tab key (or ``ss_match``) displaying the golden ``决定`` chevron."""
    tcfg = layout.get("training") or {}
    if "decide_chevron_y" not in tcfg or "button_centers_x" not in tcfg:
        return None
    y0, y1 = (int(v) for v in tcfg["decide_chevron_y"])
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    candidates: list[tuple[str, int]] = list(zip(TRAINING_NAMES, [int(x) for x in tcfg["button_centers_x"]]))
    if "ss_button_center_x" in tcfg:
        candidates.append(("ss_match", int(tcfg["ss_button_center_x"])))

    best_key: str | None = None
    best_ratio = 0.0
    for key, cx in candidates:
        x0 = max(0, cx - 35)
        x1 = min(arr.shape[1], cx + 35)
        patch = arr[max(0, y0) : min(arr.shape[0], y1), x0:x1]
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        gold_mask = (
            (hsv[:, :, 0] >= 18)
            & (hsv[:, :, 0] <= 34)
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 200)
        )
        gold_ratio = float(gold_mask.mean())
        if gold_ratio > best_ratio:
            best_ratio = gold_ratio
            best_key = key
    return best_key if best_ratio >= 0.16 else None


def _roi_mad(prev_arr: np.ndarray, curr_arr: np.ndarray, box: list[int] | tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = (int(v) for v in box)
    h, w = prev_arr.shape[:2]
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    diff = np.abs(curr_arr[y0:y1, x0:x1].astype(np.int16) - prev_arr[y0:y1, x0:x1].astype(np.int16))
    return float(diff.mean())


def detect_banner_changed(
    prev_canvas: Image.Image,
    curr_canvas: Image.Image,
    layout: dict[str, Any],
    *,
    banner_mad_thresh: float = 4.0,
) -> bool:
    """Return True if the training facility banner / sub-banner text changed between frames."""
    prev_arr = np.asarray(prev_canvas.convert("RGB"), dtype=np.uint8)
    curr_arr = np.asarray(curr_canvas.convert("RGB"), dtype=np.uint8)
    if prev_arr.shape != curr_arr.shape:
        return True
    tcfg = layout.get("training") or {}
    banner_box = tcfg.get("facility_banner")
    if banner_box and _roi_mad(prev_arr, curr_arr, banner_box) >= banner_mad_thresh:
        return True
    sub_box = tcfg.get("sub_banner")
    if sub_box and _roi_mad(prev_arr, curr_arr, sub_box) >= banner_mad_thresh:
        return True
    return False


def detect_top_or_value_changed(
    prev_canvas: Image.Image,
    curr_canvas: Image.Image,
    layout: dict[str, Any],
    *,
    banner_mad_thresh: float = 4.0,
    delta_mad_thresh: float = 3.0,
) -> bool:
    """Return True if the facility banner or training gain area changed visibly between frames."""
    if detect_banner_changed(prev_canvas, curr_canvas, layout, banner_mad_thresh=banner_mad_thresh):
        return True
    prev_arr = np.asarray(prev_canvas.convert("RGB"), dtype=np.uint8)
    curr_arr = np.asarray(curr_canvas.convert("RGB"), dtype=np.uint8)
    if prev_arr.shape != curr_arr.shape:
        return True

    tcfg = layout.get("training") or {}
    delta_boxes = tcfg.get("deltas") or []
    if delta_boxes:
        x0 = min(int(b[0]) for b in delta_boxes)
        y0 = min(int(b[1]) for b in delta_boxes)
        x1 = max(int(b[2]) for b in delta_boxes)
        y1 = max(int(b[3]) for b in delta_boxes)
        if _roi_mad(prev_arr, curr_arr, (x0, y0, x1, y1)) >= delta_mad_thresh:
            return True

    return False


class FastTurnScanner:
    """Persistent-session 5-tab scanner synchronized via monotonic ``frame_seq``.

    Replaces fixed ``sleep(0.25s)`` waits with burst capture (30~60 FPS), strict
    ``frame_seq > base_seq`` gating, target tab golden chevron verification, and
    top-banner / delta-value change detection with a ``450ms`` timeout.
    """

    def __init__(
        self,
        session: PersistentCaptureSession,
        touch: FastTouchClient | None,
        ocr: OcrEngine,
        tracker: StateTracker,
        layout: dict[str, Any] | None = None,
        portrait_matcher: PortraitMatcher | None = None,
        *,
        scan_lock: threading.Lock | None = None,
        switch_timeout_s: float = DEFAULT_SWITCH_TIMEOUT_S,
        home_enter_timeout_s: float = DEFAULT_HOME_ENTER_TIMEOUT_S,
        post_chevron_settle_s: float = DEFAULT_POST_CHEVRON_SETTLE_S,
        stable_frames_required: int = DEFAULT_STABLE_FRAMES,
        stable_mad_threshold: float = DEFAULT_STABLE_MAD,
        stable_stats_max_threshold: float = DEFAULT_STABLE_STATS_MAX_MAD,
        parse_fn: Callable[[Image.Image, bool], tuple[CommonFrameParse, LarcTrainingState | None]] | None = None,
        classify_page_fn: Callable[[Image.Image], str] | None = None,
        chevron_fn: Callable[[Image.Image, dict[str, Any]], str | None] | None = None,
        change_fn: Callable[[Image.Image, Image.Image, dict[str, Any]], bool] | None = None,
        banner_change_fn: Callable[[Image.Image, Image.Image, dict[str, Any]], bool] | None = None,
        core_pipeline: Any | None = None,
        scenario_plugin: ScenarioVisionPlugin | None = None,
        tracker_lock: threading.RLock | None = None,
        watcher: "FrameStabilityWatcher | None" = None,
        enable_uaf_detail_sync: bool = True,
        uaf_detail_sync_interval: int = 2,
        detail_modal_timeout_s: float = DEFAULT_SWITCH_TIMEOUT_S,
    ) -> None:
        self.session = session
        self.touch = touch
        self.ocr = ocr
        self.tracker = tracker
        self.tracker_lock = tracker_lock
        self._watcher = watcher
        self.layout = layout if layout is not None else load_layout_for_scenario(tracker.state.scenario)
        self.portrait_matcher = portrait_matcher
        self.core_pipeline = core_pipeline
        self.scenario_plugin = (
            scenario_plugin
            if scenario_plugin is not None
            else get_scenario_plugin(tracker.state.scenario)
        )
        self.scan_lock = scan_lock if scan_lock is not None else threading.Lock()
        self.switch_timeout_s = float(switch_timeout_s)
        self.home_enter_timeout_s = float(home_enter_timeout_s)
        self.post_chevron_settle_s = max(0.0, float(post_chevron_settle_s))
        self.stable_frames_required = max(1, int(stable_frames_required))
        self.stable_mad_threshold = float(stable_mad_threshold)
        self.stable_opaque_max_threshold = float(stable_mad_threshold)
        self.stable_band_max_threshold = max(float(stable_stats_max_threshold), self.stable_mad_threshold)
        self._hud_boxes = build_hud_watcher_boxes(self.layout, size=WATCHER_SIZE)
        self.last_timeout_diag: str = ""
        self.last_scan_end_seq: int = 0
        self.last_captured_frames: dict[str, Image.Image] = {}
        self.last_tab_summaries: dict[str, dict[str, Any]] = {}
        self.last_sweep_abort: str | None = None
        self.enable_uaf_detail_sync: bool = bool(enable_uaf_detail_sync)
        self.uaf_detail_sync_interval: int = max(1, int(uaf_detail_sync_interval))
        self.detail_modal_timeout_s: float = float(detail_modal_timeout_s)
        self.last_uaf_detail_synced: bool = False
        self.last_uaf_detail_sync_ms: float = 0.0
        self.last_uaf_detail_sync_status: str = "skipped"
        self._parse_fn = parse_fn
        self._classify_page_fn = classify_page_fn
        self._chevron_fn = chevron_fn or detect_tab_chevron_highlight
        self._change_fn = change_fn or detect_top_or_value_changed
        self._banner_change_fn = banner_change_fn or detect_banner_changed

    def _classify_canvas(self, canvas: Image.Image) -> str:
        if self._classify_page_fn is not None:
            return str(self._classify_page_fn(canvas))
        if self.core_pipeline is not None:
            gate_res = self.core_pipeline.page_gate.classify(
                canvas,
                self.layout,
                ocr=self.ocr,
                plugin=self.scenario_plugin,
            )
            return str(gate_res.page_type)
        return classify_page(canvas, self.ocr, self.layout)

    def _ingest_with_overlay(self, parsed: CommonFrameParse, overlay_state: Any | None) -> None:
        def _apply() -> None:
            if isinstance(overlay_state, LarcTrainingState):
                self.tracker.ingest_frame(parsed, larc_state=overlay_state)
            elif overlay_state is not None and self.scenario_plugin is not None:
                self.tracker.ingest_frame(parsed)
                self.scenario_plugin.apply_to_tracker(self.tracker, overlay_state)
            else:
                self.tracker.ingest_frame(parsed)

        if self.tracker_lock is not None:
            with self.tracker_lock:
                _apply()
        else:
            _apply()

    def _clear_stale_tabs_for_fresh_sweep(self) -> None:
        """Clear prior per-turn tab maps before ingesting a fresh full 5-tab sweep."""
        def _clear() -> None:
            st = self.tracker.state
            st.training_distribution = {t: {"cards": [], "npcs": [], "hint_cards": []} for t in TRAINING_NAMES}
            st.observed_train_deltas = {}
            st.observed_train_rainbows = {}
            st.observed_tab_charges = {}
            st.scanned_tabs = []

        if self.tracker_lock is not None:
            with self.tracker_lock:
                _clear()
        else:
            _clear()

    def _sync_watcher_after_scan(self, fallback_pkt: FramePacket | None = None) -> None:
        latest = getattr(self.session, "latest_frame", None) or fallback_pkt
        if latest is not None:
            self.last_scan_end_seq = max(self.last_scan_end_seq, int(latest.seq))
            if self._watcher is not None:
                self._watcher.sync_baseline(latest)

    def _parse_frame_image(
        self,
        canvas: Image.Image,
        update_cache: bool = True,
        *,
        known_page_type: str | None = None,
        skip_header: bool = False,
        skip_stats: bool = False,
        known_selected_training: str | None = None,
        skip_turn_static: bool = False,
    ) -> tuple[CommonFrameParse, Any | None]:
        if self._parse_fn is not None:
            return self._parse_fn(canvas, update_cache)
        if self.core_pipeline is not None:
            return call_parse_frame_with_overlay(
                self.core_pipeline,
                canvas,
                scenario=self.tracker.state.scenario,
                ocr=self.ocr,
                layout=self.layout,
                plugin=self.scenario_plugin,
                portrait_matcher=self.portrait_matcher,
                update_portrait_cache=update_cache,
                known_page_type=known_page_type,
                skip_header=skip_header,
                skip_stats=skip_stats,
                known_selected_training=known_selected_training,
                skip_turn_static=skip_turn_static,
                read_goal_box=False,
            )
        parsed = parse_frame(
            canvas,
            ocr=self.ocr,
            layout=self.layout,
            portrait_matcher=self.portrait_matcher,
            update_portrait_cache=update_cache,
            known_page_type=known_page_type,
            skip_header=skip_header,
            skip_stats=skip_stats,
            known_selected_training=known_selected_training,
        )
        overlay_state: Any | None = None
        if self.tracker.state.scenario == "larc" and parsed.page_type == "training":
            # Keep fast_scanner.parse_larc_overlay monkeypatchable for existing tests.
            overlay_state = parse_larc_overlay(
                canvas,
                ocr=self.ocr,
                larc_layout=self.layout,
                selected_training=parsed.training.get("selected_training"),
                skip_turn_static=skip_turn_static,
            )
        elif self.scenario_plugin is not None and parsed.page_type == "training":
            overlay_state = self.scenario_plugin.parse_training_overlay(
                canvas,
                self.layout,
                digit_net=None,
                ocr=self.ocr,
                selected_training=parsed.training.get("selected_training"),
                skip_turn_static=skip_turn_static,
            )
        return (parsed, overlay_state)

    def _abort_status_for_page(self, page_type: str) -> str | None:
        if page_type == "event":
            return "aborted_on_event"
        if page_type in ("detail", "uaf_detail", "uaf_consult"):
            return "aborted_on_detail"
        if page_type == "formation":
            return "aborted_on_formation"
        if page_type == "transition":
            return "aborted_on_transition"
        return None

    def _tap_canvas_safe(self, x_720: int, y_1280: int, rect: ContentRect) -> None:
        if self.touch is None:
            raise RuntimeError("FastTouchClient is required for read-only tab tapping.")
        self.touch.tap_canvas(x_720, y_1280, rect=rect)

    def _wait_for_tab_switch(
        self,
        *,
        base_seq: int,
        prev_canvas: Image.Image,
        target_tab: str,
        update_portrait_cache: bool,
        pages_seen: list[str],
    ) -> tuple[str, FramePacket | None, CommonFrameParse | None, LarcTrainingState | None]:
        """Wait read-only for ``target_tab`` after a tap, up to ``switch_timeout_s``."""
        has_chevron_roi = "decide_chevron_y" in (self.layout.get("training") or {})
        deadline = time.monotonic() + self.switch_timeout_s
        last_seq = base_seq
        prev_new_gray: np.ndarray | None = None
        stable_new_count = 0
        frames_seen = 0
        last_chevron: str | None = None
        last_changed = False
        last_banner_changed = False
        last_hdr_mad = 0.0
        last_sts_mad = 0.0
        chevron_matched_at: float | None = None
        self.last_timeout_diag = ""

        def _fmt_diag() -> str:
            return (
                f"target={target_tab} frames={frames_seen} chevron={last_chevron} "
                f"changed={last_changed} banner_chg={last_banner_changed} "
                f"hdr_mad={last_hdr_mad:.2f} sts_mad={last_sts_mad:.2f}"
            )

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.last_timeout_diag = _fmt_diag()
                return ("timeout", None, None, None)
            pkt = self.session.wait_for_frame(after_seq=last_seq, timeout_s=remaining)
            if pkt is None:
                self.last_timeout_diag = _fmt_diag()
                return ("timeout", None, None, None)
            if pkt.seq <= last_seq:
                continue
            last_seq = pkt.seq
            frames_seen += 1

            curr_gray = to_watcher_gray(pkt.canvas)
            value_changed = self._change_fn(prev_canvas, pkt.canvas, self.layout)
            banner_changed = self._banner_change_fn(prev_canvas, pkt.canvas, self.layout)
            chevron_tab = self._chevron_fn(pkt.canvas, self.layout) if has_chevron_roi else None
            last_chevron = chevron_tab
            last_changed = value_changed
            last_banner_changed = banner_changed

            if chevron_tab == target_tab:
                if chevron_matched_at is None:
                    chevron_matched_at = time.monotonic()
            else:
                chevron_matched_at = None

            # Stability uses strictly opaque HUD bands (header < 0.8, stats < 2.2) —
            # never deltas or banner, which sit over the sprinting 3D Uma/track.
            is_hud_stable = True
            if prev_new_gray is not None:
                band_mads = compute_hud_band_mads(prev_new_gray, curr_gray, self._hud_boxes)
                last_hdr_mad = float(band_mads.get("header", 0.0))
                last_sts_mad = float(band_mads.get("stats", 0.0))
                is_hud_stable = is_hud_bands_stable(
                    band_mads,
                    mean_mad_threshold=self.stable_mad_threshold,
                    opaque_max_threshold=self.stable_opaque_max_threshold,
                    stats_max_threshold=self.stable_band_max_threshold,
                )

            ready_for_parse = False
            if has_chevron_roi:
                if chevron_tab == target_tab and value_changed:
                    # Wait for the 2-stage banner snap (+100..267ms after chevron) or fallback settle timer.
                    settle_elapsed = (time.monotonic() - chevron_matched_at) if chevron_matched_at is not None else 0.0
                    stage2_ready = banner_changed or (settle_elapsed >= self.post_chevron_settle_s)
                    if stage2_ready:
                        if prev_new_gray is None or is_hud_stable:
                            stable_new_count += 1
                        else:
                            stable_new_count = 1
                        ready_for_parse = stable_new_count >= self.stable_frames_required
                    else:
                        stable_new_count = 0
                    prev_new_gray = curr_gray
                elif chevron_tab is None and value_changed:
                    if prev_new_gray is None or is_hud_stable:
                        stable_new_count += 1
                    else:
                        stable_new_count = 1
                    prev_new_gray = curr_gray
                    ready_for_parse = stable_new_count >= self.stable_frames_required
                else:
                    stable_new_count = 0
                    prev_new_gray = curr_gray
            else:
                if value_changed:
                    if prev_new_gray is None or is_hud_stable:
                        stable_new_count += 1
                    else:
                        stable_new_count = 1
                    prev_new_gray = curr_gray
                    ready_for_parse = stable_new_count >= self.stable_frames_required
                else:
                    stable_new_count = 0
                    prev_new_gray = curr_gray

            if not ready_for_parse:
                continue

            parsed, larc_state = self._parse_frame_image(pkt.canvas, update_cache=update_portrait_cache)
            pages_seen.append(parsed.page_type)
            abort = self._abort_status_for_page(parsed.page_type)
            if abort is not None:
                if parsed.page_type != "transition":
                    self._ingest_with_overlay(parsed, larc_state)
                return (abort, pkt, parsed, larc_state)
            if parsed.page_type != "training":
                return ("aborted_unexpected_page", pkt, parsed, larc_state)

            seen_tab = parsed.training.get("selected_training")
            if seen_tab not in TRAINING_NAMES:
                # Transient mid-animation frame: keep polling read-only until timeout, never re-tap.
                stable_new_count = 0
                continue
            if seen_tab == target_tab:
                return ("ok", pkt, parsed, larc_state)

            # Frame lagged or OCR saw a different tab; keep polling read-only without re-tapping.
            stable_new_count = 0

    def _wait_for_tab_switch_cv(
        self,
        *,
        base_seq: int,
        prev_canvas: Image.Image,
        target_tab: str,
        update_portrait_cache: bool,
        pages_seen: list[str],
    ) -> tuple[str, FramePacket | None, CommonFrameParse | None, LarcTrainingState | None]:
        """Pure-CV tab-switch settle waiter (zero OCR between taps on the happy path)."""
        deadline = time.monotonic() + self.switch_timeout_s
        last_seq = base_seq
        prev_new_gray: np.ndarray | None = None
        stable_new_count = 0
        frames_seen = 0
        last_chevron: str | None = None
        last_changed = False
        last_banner_changed = False
        last_hdr_mad = 0.0
        last_sts_mad = 0.0
        last_pkt: FramePacket | None = None
        chevron_matched_at: float | None = None
        self.last_timeout_diag = ""

        def _fmt_diag() -> str:
            return (
                f"target={target_tab} frames={frames_seen} chevron={last_chevron} "
                f"changed={last_changed} banner_chg={last_banner_changed} "
                f"hdr_mad={last_hdr_mad:.2f} sts_mad={last_sts_mad:.2f}"
            )

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            pkt = self.session.wait_for_frame(after_seq=last_seq, timeout_s=remaining)
            if pkt is None:
                break
            if pkt.seq <= last_seq:
                continue
            last_seq = pkt.seq
            last_pkt = pkt
            frames_seen += 1

            curr_gray = to_watcher_gray(pkt.canvas)
            value_changed = self._change_fn(prev_canvas, pkt.canvas, self.layout)
            banner_changed = self._banner_change_fn(prev_canvas, pkt.canvas, self.layout)
            chevron_tab = self._chevron_fn(pkt.canvas, self.layout)
            last_chevron = chevron_tab
            last_changed = value_changed
            last_banner_changed = banner_changed

            if chevron_tab == target_tab:
                if chevron_matched_at is None:
                    chevron_matched_at = time.monotonic()
            else:
                chevron_matched_at = None

            is_hud_stable = True
            if prev_new_gray is not None:
                band_mads = compute_hud_band_mads(prev_new_gray, curr_gray, self._hud_boxes)
                last_hdr_mad = float(band_mads.get("header", 0.0))
                last_sts_mad = float(band_mads.get("stats", 0.0))
                is_hud_stable = is_hud_bands_stable(
                    band_mads,
                    mean_mad_threshold=self.stable_mad_threshold,
                    opaque_max_threshold=self.stable_opaque_max_threshold,
                    stats_max_threshold=self.stable_band_max_threshold,
                )

            if chevron_tab == target_tab and value_changed:
                settle_elapsed = (time.monotonic() - chevron_matched_at) if chevron_matched_at is not None else 0.0
                stage2_ready = banner_changed or (settle_elapsed >= self.post_chevron_settle_s)
                if stage2_ready:
                    if prev_new_gray is None or is_hud_stable:
                        stable_new_count += 1
                    else:
                        stable_new_count = 1
                    if stable_new_count >= self.stable_frames_required:
                        return ("ok", pkt, None, None)
                else:
                    stable_new_count = 0
                prev_new_gray = curr_gray
            elif chevron_tab is None and value_changed:
                if prev_new_gray is None or is_hud_stable:
                    stable_new_count += 1
                else:
                    stable_new_count = 1
                prev_new_gray = curr_gray
                if stable_new_count >= self.stable_frames_required:
                    # Possible sudden event/detail/formation/transition popup: verify via classify_page().
                    page_type = self._classify_canvas(pkt.canvas)
                    pages_seen.append(page_type)
                    abort = self._abort_status_for_page(page_type)
                    if abort is not None:
                        if page_type in ("event", "detail", "uaf_detail"):
                            parsed, larc_state = self._parse_frame_image(
                                pkt.canvas,
                                update_cache=update_portrait_cache,
                                known_page_type=page_type,
                            )
                            self._ingest_with_overlay(parsed, larc_state)
                            return (abort, pkt, parsed, larc_state)
                        return (abort, pkt, None, None)
                    if page_type != "training":
                        return ("aborted_unexpected_page", pkt, None, None)
                    stable_new_count = 0
            else:
                stable_new_count = 0
                prev_new_gray = curr_gray

        self.last_timeout_diag = _fmt_diag()
        if last_pkt is not None and last_chevron != target_tab:
            page_type = self._classify_canvas(last_pkt.canvas)
            abort = self._abort_status_for_page(page_type)
            if abort is not None:
                pages_seen.append(page_type)
                if page_type in ("event", "detail", "uaf_detail"):
                    parsed, larc_state = self._parse_frame_image(
                        last_pkt.canvas,
                        update_cache=update_portrait_cache,
                        known_page_type=page_type,
                    )
                    self._ingest_with_overlay(parsed, larc_state)
                    return (abort, last_pkt, parsed, larc_state)
                return (abort, last_pkt, None, None)
        return ("timeout", None, None, None)

    def _sync_uaf_detail_modal(
        self,
        current_pkt: FramePacket,
        *,
        cancel_event: threading.Event | None,
        pages_seen: list[str],
    ) -> tuple[int, FramePacket]:
        """Tap UAF training ``i`` once, read the 15-sport grid, and tap ``关闭`` once (zero retries)."""
        t0 = time.monotonic()
        ucfg = self.layout.get("uaf_training") or {}
        dcfg = self.layout.get("uaf_detail_grid") or {}
        info_btn = ucfg.get("detail_info_button")
        close_btn = dcfg.get("close_button")
        if not info_btn or not close_btn or self.touch is None:
            self.last_uaf_detail_sync_status = "skipped"
            return (0, current_pkt)

        if cancel_event is not None and cancel_event.is_set():
            self.last_uaf_detail_sync_status = "cancelled"
            return (0, current_pkt)

        with self.session.burst_mode():
            # 1) Pre-gate: ensure we are still on training before tapping `i`.
            cur_page = self._classify_canvas(current_pkt.canvas)
            if cur_page != "training":
                self.last_uaf_detail_sync_status = "aborted_page"
                self.last_uaf_detail_sync_ms = (time.monotonic() - t0) * 1000.0
                return (0, current_pkt)

            # 2) Single tap on `i` button (zero retries).
            ix, iy = int(info_btn[0]), int(info_btn[1])
            last_seq = max(self.session.latest_seq, current_pkt.seq)
            self._tap_canvas_safe(ix, iy, current_pkt.rect)
            taps_added = 1
            latest_pkt = current_pkt

            # 3) Wait for uaf_detail modal to settle.
            deadline = time.monotonic() + self.detail_modal_timeout_s
            modal_pkt: FramePacket | None = None
            modal_first_seen: float | None = None
            prev_modal_gray: np.ndarray | None = None
            stable_modal_count = 0

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self.last_uaf_detail_sync_status = "cancelled"
                    self.last_uaf_detail_sync_ms = (time.monotonic() - t0) * 1000.0
                    return (taps_added, latest_pkt)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                pkt = self.session.wait_for_frame(after_seq=last_seq, timeout_s=remaining)
                if pkt is None:
                    break
                if pkt.seq <= last_seq:
                    continue
                last_seq = pkt.seq
                latest_pkt = pkt

                page = self._classify_canvas(pkt.canvas)
                if page in ("event", "uaf_consult", "detail", "formation"):
                    pages_seen.append(page)
                    self.last_uaf_detail_sync_status = "aborted_page"
                    self.last_uaf_detail_sync_ms = (time.monotonic() - t0) * 1000.0
                    return (taps_added, pkt)
                if page == "uaf_detail":
                    if modal_first_seen is None:
                        modal_first_seen = time.monotonic()
                    modal_pkt = pkt
                    curr_gray = to_watcher_gray(pkt.canvas)
                    if prev_modal_gray is not None and compute_frame_mad(prev_modal_gray, curr_gray) < 2.0:
                        stable_modal_count += 1
                    else:
                        stable_modal_count = 1
                    prev_modal_gray = curr_gray
                    if stable_modal_count >= 2 or (time.monotonic() - modal_first_seen) >= 0.35:
                        break
                else:
                    modal_pkt = None
                    modal_first_seen = None
                    prev_modal_gray = None
                    stable_modal_count = 0

            if modal_pkt is None:
                self.last_uaf_detail_sync_status = "timeout_open"
                self.last_uaf_detail_sync_ms = (time.monotonic() - t0) * 1000.0
                return (taps_added, latest_pkt)

            pages_seen.append("uaf_detail")

            # 4) Parse 15-sport matrix and write directly via apply_to_tracker (preserve last_page == "training").
            parsed_ok = False
            plugin = self.scenario_plugin
            if plugin is not None and hasattr(plugin, "parse_detail_grid"):
                dnet = (
                    self.core_pipeline.digit_net
                    if (self.core_pipeline is not None and self.core_pipeline.digit_net.available)
                    else None
                )
                levels = plugin.parse_detail_grid(
                    modal_pkt.canvas,
                    self.layout,
                    digit_net=dnet,
                    ocr=self.ocr,
                )
                valid_cells = sum(
                    1 for row in (levels or {}).values() for v in row if 1 <= int(v or 0) <= 100
                )
                if valid_cells >= 10:
                    detail_state = UafTrainingState(
                        calibrated=True,
                        uaf_levels=levels,
                        detail_grid_parsed=True,
                    )
                    if self.tracker_lock is not None:
                        with self.tracker_lock:
                            plugin.apply_to_tracker(self.tracker, detail_state)
                    else:
                        plugin.apply_to_tracker(self.tracker, detail_state)
                    parsed_ok = True

            if cancel_event is not None and cancel_event.is_set():
                self.last_uaf_detail_synced = parsed_ok
                self.last_uaf_detail_sync_status = "cancelled"
                self.last_uaf_detail_sync_ms = (time.monotonic() - t0) * 1000.0
                return (taps_added, modal_pkt)

            # 5) Single tap on `关闭` button (zero retries), only while still on uaf_detail.
            if self._classify_canvas(modal_pkt.canvas) != "uaf_detail":
                self.last_uaf_detail_synced = parsed_ok
                self.last_uaf_detail_sync_status = "aborted_page" if parsed_ok else "parse_empty"
                self.last_uaf_detail_sync_ms = (time.monotonic() - t0) * 1000.0
                return (taps_added, modal_pkt)

            cx, cy = int(close_btn[0]), int(close_btn[1])
            close_seq = max(self.session.latest_seq, modal_pkt.seq)
            self._tap_canvas_safe(cx, cy, modal_pkt.rect)
            taps_added += 1
            latest_pkt = modal_pkt

            close_deadline = time.monotonic() + self.detail_modal_timeout_s
            returned_to_training = False
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self.last_uaf_detail_synced = parsed_ok
                    self.last_uaf_detail_sync_status = "cancelled"
                    self.last_uaf_detail_sync_ms = (time.monotonic() - t0) * 1000.0
                    return (taps_added, latest_pkt)
                remaining = close_deadline - time.monotonic()
                if remaining <= 0:
                    break
                pkt = self.session.wait_for_frame(after_seq=close_seq, timeout_s=remaining)
                if pkt is None:
                    break
                if pkt.seq <= close_seq:
                    continue
                close_seq = pkt.seq
                latest_pkt = pkt
                page = self._classify_canvas(pkt.canvas)
                if page == "training":
                    returned_to_training = True
                    break

            if not parsed_ok:
                self.last_uaf_detail_synced = False
                self.last_uaf_detail_sync_status = "parse_empty"
            elif returned_to_training:
                self.last_uaf_detail_synced = True
                self.last_uaf_detail_sync_status = "synced"
            else:
                self.last_uaf_detail_synced = True
                self.last_uaf_detail_sync_status = "timeout_close"
            self.last_uaf_detail_sync_ms = (time.monotonic() - t0) * 1000.0
            return (taps_added, latest_pkt)

    def _scan_turn_capture_first(
        self,
        *,
        allow_home_enter: bool,
        update_portrait_cache: bool,
        cancel_event: threading.Event | None,
    ) -> ScanResult:
        """Two-phase fast sweep: burst-capture all 5 tabs with zero inter-tap OCR, then parse."""
        taps = 0
        pages_seen: list[str] = []
        has_chevron_roi = "decide_chevron_y" in (self.layout.get("training") or {})

        with self.session.burst_mode():
            # Phase 1: Initial frame gate (zero taps before verifying safe page).
            current_pkt = self.session.capture_now()
            page_type = self._classify_canvas(current_pkt.canvas)
            pages_seen.append(page_type)

            abort = self._abort_status_for_page(page_type)
            if abort is not None:
                if page_type in ("event", "detail", "uaf_detail"):
                    parsed, larc_state = self._parse_frame_image(
                        current_pkt.canvas,
                        update_cache=update_portrait_cache,
                        known_page_type=page_type,
                    )
                    self._ingest_with_overlay(parsed, larc_state)
                return ScanResult(abort, list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

            if page_type == "home":
                if not allow_home_enter or self.touch is None:
                    parsed, larc_state = self._parse_frame_image(
                        current_pkt.canvas,
                        update_cache=update_portrait_cache,
                        known_page_type="home",
                    )
                    self._ingest_with_overlay(parsed, larc_state)
                    return ScanResult("failed_enter_training", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                tx, ty = (int(v) for v in self.layout["home"]["buttons"]["training"])
                base_seq = max(self.session.latest_seq, current_pkt.seq)
                self._tap_canvas_safe(tx, ty, current_pkt.rect)
                taps += 1

                deadline = time.monotonic() + self.home_enter_timeout_s
                last_seq = base_seq
                entered = False
                while time.monotonic() < deadline:
                    if cancel_event is not None and cancel_event.is_set():
                        return ScanResult("aborted_cancelled", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                    remaining = deadline - time.monotonic()
                    pkt = self.session.wait_for_frame(after_seq=last_seq, timeout_s=remaining)
                    if pkt is None:
                        break
                    if pkt.seq <= last_seq:
                        continue
                    last_seq = pkt.seq
                    current_pkt = pkt
                    page_type = self._classify_canvas(pkt.canvas)
                    pages_seen.append(page_type)
                    abort = self._abort_status_for_page(page_type)
                    if abort is not None:
                        if page_type in ("event", "detail", "uaf_detail"):
                            parsed, larc_state = self._parse_frame_image(
                                pkt.canvas,
                                update_cache=update_portrait_cache,
                                known_page_type=page_type,
                            )
                            self._ingest_with_overlay(parsed, larc_state)
                        return ScanResult(abort, list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                    if page_type == "training":
                        entered = True
                        break
                if not entered:
                    return ScanResult("failed_enter_training", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

            if page_type != "training":
                return ScanResult("aborted_unexpected_page", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

            current_tab = self._chevron_fn(current_pkt.canvas, self.layout) if has_chevron_roi else None
            pre_parsed_0: tuple[CommonFrameParse, LarcTrainingState | None] | None = None
            if current_tab not in TRAINING_NAMES and current_tab != "ss_match":
                pre_parsed_0 = self._parse_frame_image(
                    current_pkt.canvas,
                    update_cache=update_portrait_cache,
                    known_page_type="training",
                    skip_header=False,
                    skip_stats=False,
                    skip_turn_static=False,
                )
                current_tab = pre_parsed_0[0].training.get("selected_training")
                if current_tab not in TRAINING_NAMES and current_tab != "ss_match":
                    return ScanResult("aborted_unknown_tab", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

            # Phase 2: Burst 4-tab sweep (zero inter-tap OCR when chevron ROI is available).
            buffered: list[tuple[str, FramePacket, tuple[CommonFrameParse, LarcTrainingState | None] | None]] = [
                (str(current_tab), current_pkt, pre_parsed_0)
            ]
            buffered_tabs: set[str] = {str(current_tab)}
            tapped_tabs: set[str] = set()
            sweep_abort: str | None = None

            if self.touch is not None:
                centers_x = [int(v) for v in self.layout["training"]["button_centers_x"]]
                tap_y = int(self.layout["training"].get("button_tap_y", 1090))

                for idx, target_tab in enumerate(TRAINING_NAMES):
                    if cancel_event is not None and cancel_event.is_set():
                        return ScanResult("aborted_cancelled", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                    if current_tab not in TRAINING_NAMES and current_tab != "ss_match":
                        sweep_abort = "aborted_unknown_tab"
                        break
                    # HARD SAFETY INVARIANT: never tap currently selected tab or tap any tab twice.
                    if target_tab == current_tab or target_tab in buffered_tabs or target_tab in tapped_tabs:
                        continue

                    base_seq = max(self.session.latest_seq, current_pkt.seq)
                    prev_canvas = current_pkt.canvas
                    tapped_tabs.add(target_tab)
                    self._tap_canvas_safe(centers_x[idx], tap_y, current_pkt.rect)
                    taps += 1

                    if has_chevron_roi:
                        status, new_pkt, _np, _nl = self._wait_for_tab_switch_cv(
                            base_seq=base_seq,
                            prev_canvas=prev_canvas,
                            target_tab=target_tab,
                            update_portrait_cache=update_portrait_cache,
                            pages_seen=pages_seen,
                        )
                    else:
                        status, new_pkt, new_parsed, new_larc = self._wait_for_tab_switch(
                            base_seq=base_seq,
                            prev_canvas=prev_canvas,
                            target_tab=target_tab,
                            update_portrait_cache=update_portrait_cache,
                            pages_seen=pages_seen,
                        )
                        if status == "ok" and new_pkt is not None and new_parsed is not None:
                            buffered.append((target_tab, new_pkt, (new_parsed, new_larc)))
                            buffered_tabs.add(target_tab)
                            current_pkt = new_pkt
                            current_tab = new_parsed.training.get("selected_training")
                            continue

                    if status == "timeout":
                        sweep_abort = "aborted_tab_mismatch"
                        break
                    if status != "ok" or new_pkt is None:
                        return ScanResult(status, list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

                    buffered.append((target_tab, new_pkt, None))
                    buffered_tabs.add(target_tab)
                    current_pkt = new_pkt
                    current_tab = target_tab

        # Phase 3: Fast batch parsing of buffered frames.
        # Ensure at least one real TRAINING_NAMES tab (not "ss_match") is parsed full
        # before enabling skip_header / skip_stats / skip_turn_static on later tabs.
        self.last_sweep_abort = sweep_abort
        if len(buffered_tabs & set(TRAINING_NAMES)) >= len(TRAINING_NAMES):
            self._clear_stale_tabs_for_fresh_sweep()

        full_training_parsed = False
        cleared_on_missing_turn = False
        scan_epoch: int | None = None
        for i, (exp_tab, pkt, pre_parsed) in enumerate(buffered):
            if cancel_event is not None and cancel_event.is_set():
                return ScanResult("aborted_cancelled", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
            use_skip = full_training_parsed and exp_tab in TRAINING_NAMES
            if pre_parsed is not None:
                parsed, larc_state = pre_parsed
            elif not use_skip:
                parsed, larc_state = self._parse_frame_image(
                    pkt.canvas,
                    update_cache=update_portrait_cache,
                    known_page_type="training",
                    skip_header=False,
                    skip_stats=False,
                    known_selected_training=None,
                    skip_turn_static=False,
                )
            else:
                parsed, larc_state = self._parse_frame_image(
                    pkt.canvas,
                    update_cache=update_portrait_cache,
                    known_page_type="training",
                    skip_header=True,
                    skip_stats=True,
                    known_selected_training=exp_tab if exp_tab in TRAINING_NAMES else None,
                    skip_turn_static=True,
                )
                pages_seen.append(parsed.page_type)

            abort = self._abort_status_for_page(parsed.page_type)
            if abort is not None:
                if parsed.page_type != "transition":
                    self._ingest_with_overlay(parsed, larc_state)
                return ScanResult(abort, list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
            if parsed.page_type != "training":
                return ScanResult("aborted_unexpected_page", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

            if not use_skip and not cleared_on_missing_turn and parsed.header.get("turn") is None:
                # If turn OCR returned None on the first full frame of a multi-tab sweep,
                # wipe stale prior-turn tabs before ingesting fresh data.
                if len(buffered_tabs & set(TRAINING_NAMES)) >= 2:
                    self._clear_stale_tabs_for_fresh_sweep()
                cleared_on_missing_turn = True

            tab_key = str(parsed.training.get("selected_training") or exp_tab)
            self.last_captured_frames[tab_key] = pkt.canvas
            self.last_tab_summaries[tab_key] = summarize_parsed_frame(
                parsed, overlay=larc_state, scenario=self.tracker.state.scenario
            )

            self._ingest_with_overlay(parsed, larc_state)
            if not use_skip:
                if scan_epoch is None:
                    scan_epoch = self.tracker.state.turn_epoch
                elif self.tracker.state.turn_epoch != scan_epoch:
                    return ScanResult("aborted_turn_changed", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                if parsed.training.get("selected_training") in TRAINING_NAMES:
                    full_training_parsed = True

        if (
            self.touch is not None
            and self.enable_uaf_detail_sync
            and self.tracker.state.scenario == "uaf"
            and sweep_abort is None
            and not (cancel_event is not None and cancel_event.is_set())
            and should_sync_uaf_detail(self.tracker.state, interval_turns=self.uaf_detail_sync_interval)
        ):
            detail_taps, current_pkt = self._sync_uaf_detail_modal(
                current_pkt,
                cancel_event=cancel_event,
                pages_seen=pages_seen,
            )
            taps += detail_taps

        self._sync_watcher_after_scan(current_pkt)
        return ScanResult(sweep_abort or "ok", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

    def scan_turn(
        self,
        *,
        allow_home_enter: bool = True,
        update_portrait_cache: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> ScanResult:
        """Scan up to all 5 training tabs using persistent burst capture and zero double-tap risk."""
        with self.scan_lock:
            self.last_captured_frames = {}
            self.last_tab_summaries = {}
            self.last_sweep_abort = None
            self.last_uaf_detail_synced = False
            self.last_uaf_detail_sync_ms = 0.0
            self.last_uaf_detail_sync_status = "skipped"
            try:
                if cancel_event is not None and cancel_event.is_set():
                    return ScanResult("aborted_cancelled", list(self.tracker.state.scanned_tabs), 0, [], self.tracker.state)
                if self._parse_fn is None:
                    return self._scan_turn_capture_first(
                        allow_home_enter=allow_home_enter,
                        update_portrait_cache=update_portrait_cache,
                        cancel_event=cancel_event,
                    )

                taps = 0
                pages_seen: list[str] = []

                with self.session.burst_mode():
                    current_pkt = self.session.capture_now()
                    parsed, larc_state = self._parse_frame_image(current_pkt.canvas, update_cache=update_portrait_cache)
                    pages_seen.append(parsed.page_type)

                    abort = self._abort_status_for_page(parsed.page_type)
                    if abort is not None:
                        if parsed.page_type != "transition":
                            self._ingest_with_overlay(parsed, larc_state)
                        return ScanResult(abort, list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

                    self._ingest_with_overlay(parsed, larc_state)

                    if parsed.page_type == "home":
                        if not allow_home_enter or self.touch is None:
                            return ScanResult("failed_enter_training", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                        tx, ty = (int(v) for v in self.layout["home"]["buttons"]["training"])
                        base_seq = max(self.session.latest_seq, current_pkt.seq)
                        self._tap_canvas_safe(tx, ty, current_pkt.rect)
                        taps += 1

                        deadline = time.monotonic() + self.home_enter_timeout_s
                        last_seq = base_seq
                        entered = False
                        while time.monotonic() < deadline:
                            if cancel_event is not None and cancel_event.is_set():
                                return ScanResult("aborted_cancelled", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                            remaining = deadline - time.monotonic()
                            pkt = self.session.wait_for_frame(after_seq=last_seq, timeout_s=remaining)
                            if pkt is None:
                                break
                            if pkt.seq <= last_seq:
                                continue
                            last_seq = pkt.seq
                            current_pkt = pkt
                            parsed, larc_state = self._parse_frame_image(pkt.canvas, update_cache=update_portrait_cache)
                            pages_seen.append(parsed.page_type)
                            abort = self._abort_status_for_page(parsed.page_type)
                            if abort is not None:
                                if parsed.page_type != "transition":
                                    self._ingest_with_overlay(parsed, larc_state)
                                return ScanResult(abort, list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                            if parsed.page_type == "training":
                                self._ingest_with_overlay(parsed, larc_state)
                                entered = True
                                break
                        if not entered:
                            return ScanResult("failed_enter_training", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

                    if parsed.page_type != "training":
                        return ScanResult("aborted_unexpected_page", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

                    current_tab = parsed.training.get("selected_training")
                    if current_tab not in TRAINING_NAMES and current_tab != "ss_match":
                        return ScanResult("aborted_unknown_tab", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

                    scan_epoch = self.tracker.state.turn_epoch
                    if self.touch is None:
                        return ScanResult("ok", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

                    centers_x = [int(v) for v in self.layout["training"]["button_centers_x"]]
                    tap_y = int(self.layout["training"].get("button_tap_y", 1090))
                    tapped_tabs: set[str] = set()

                    for idx, target_tab in enumerate(TRAINING_NAMES):
                        if cancel_event is not None and cancel_event.is_set():
                            return ScanResult("aborted_cancelled", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                        if current_tab not in TRAINING_NAMES and current_tab != "ss_match":
                            return ScanResult("aborted_unknown_tab", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                        # HARD SAFETY INVARIANT: never tap currently selected tab or tap any tab twice.
                        if (
                            target_tab == current_tab
                            or target_tab in self.tracker.state.scanned_tabs
                            or target_tab in tapped_tabs
                        ):
                            continue

                        base_seq = max(self.session.latest_seq, current_pkt.seq)
                        prev_canvas = current_pkt.canvas
                        tapped_tabs.add(target_tab)
                        self._tap_canvas_safe(centers_x[idx], tap_y, current_pkt.rect)
                        taps += 1

                        status, new_pkt, new_parsed, new_larc = self._wait_for_tab_switch(
                            base_seq=base_seq,
                            prev_canvas=prev_canvas,
                            target_tab=target_tab,
                            update_portrait_cache=update_portrait_cache,
                            pages_seen=pages_seen,
                        )
                        if status == "timeout":
                            return ScanResult("aborted_tab_mismatch", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                        if status != "ok" or new_pkt is None or new_parsed is None:
                            return ScanResult(status, list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

                        self._ingest_with_overlay(new_parsed, new_larc)
                        if self.tracker.state.turn_epoch != scan_epoch:
                            return ScanResult("aborted_turn_changed", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

                        current_pkt = new_pkt
                        current_tab = new_parsed.training.get("selected_training")

                    return ScanResult("ok", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
            finally:
                self._sync_watcher_after_scan()


class FrameStabilityWatcher:
    """Adaptive Auto-Watch controller: 3~5 FPS idle with burst-on-motion settling.

    Monitors opaque HUD bands (``header`` / ``stats``) and the discrete golden ``决定``
    chevron at low idle FPS (default 4 FPS). On motion (``chevron_changed`` or HUD
    ``MAD > 3.5``), temporarily switches the session into burst mode (``settle_fps``,
    default 18 FPS; capped by ``settle_timeout_s = 1.0s``) to settle in ~2 frames, then
    immediately restores ``MODE_IDLE``. For training-tab switches armed by chevron change,
    waits for ``detect_banner_changed()`` against the pre-motion frame OR
    ``post_chevron_settle_s`` (default 0.24s) so a lagging banner never fires early.
    """

    def __init__(
        self,
        session: PersistentCaptureSession | None = None,
        *,
        on_stable_frame: Callable[[FramePacket], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        scan_lock: threading.Lock | None = None,
        layout: dict[str, Any] | None = None,
        fps: float = WATCHER_FPS_DEFAULT,
        settle_fps: float = WATCHER_SETTLE_FPS_DEFAULT,
        settle_timeout_s: float = WATCHER_SETTLE_TIMEOUT_S_DEFAULT,
        post_chevron_settle_s: float = DEFAULT_AUTOWATCH_POST_CHEVRON_SETTLE_S,
        motion_mad_threshold: float = DEFAULT_MOTION_MAD,
        stable_mad_threshold: float = DEFAULT_STABLE_MAD,
        stable_opaque_max_threshold: float = DEFAULT_STABLE_OPAQUE_MAX_MAD,
        stable_band_max_threshold: float = DEFAULT_STABLE_STATS_MAX_MAD,
        stable_frames_required: int = DEFAULT_STABLE_FRAMES,
        trigger_on_first_frame: bool = False,
        use_hud_mask: bool = True,
        size: tuple[int, int] = WATCHER_SIZE,
        banner_change_fn: Callable[[Image.Image, Image.Image, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.session = session
        self._on_stable_frame = on_stable_frame
        self._on_error = on_error
        self.scan_lock = scan_lock if scan_lock is not None else threading.Lock()
        self.layout = layout
        self.fps = max(WATCHER_FPS_RANGE[0], min(WATCHER_FPS_RANGE[1], float(fps)))
        self.settle_fps = max(self.fps, float(settle_fps))
        self.settle_timeout_s = max(0.05, float(settle_timeout_s))
        self.post_chevron_settle_s = max(0.0, float(post_chevron_settle_s))
        self.motion_mad_threshold = float(motion_mad_threshold)
        self.stable_mad_threshold = float(stable_mad_threshold)
        self.stable_opaque_max_threshold = float(stable_opaque_max_threshold)
        self.stable_band_max_threshold = max(float(stable_band_max_threshold), self.stable_mad_threshold)
        self.stable_frames_required = max(1, int(stable_frames_required))
        self.trigger_on_first_frame = bool(trigger_on_first_frame)
        self.use_hud_mask = bool(use_hud_mask)
        self.size = (int(size[0]), int(size[1]))
        self._hud_boxes = build_hud_watcher_boxes(self.layout, size=self.size)
        self._banner_change_fn = banner_change_fn or detect_banner_changed

        self._prev_gray: np.ndarray | None = None
        self._prev_chevron: str | None = None
        self._prev_canvas: Image.Image | None = None
        self._pre_motion_canvas: Image.Image | None = None
        self._armed_by_training_chevron: bool = False
        self._chevron_armed_at: float | None = None
        self._motion_seen: bool = False
        self._stable_count: int = 0
        self._last_seq: int = -1
        self._burst_lock = threading.Lock()
        self._burst_active: bool = False
        self._burst_preempted: bool = False
        self._burst_timed_out: bool = False
        self._burst_started_at: float = 0.0
        self.last_mad: float = 0.0
        self.last_max_band_mad: float = 0.0
        self.last_band_mads: dict[str, float] = {}
        self.trigger_count: int = 0

        self._paused = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def set_layout(self, layout: dict[str, Any] | None) -> None:
        """Update HUD stability boxes when the active scenario changes."""
        self.layout = layout
        self._hud_boxes = build_hud_watcher_boxes(layout, size=self.size)

    def _set_burst_mode(self, active: bool, *, force: bool = False) -> None:
        """Transition session between ``MODE_IDLE`` and ``MODE_BURST`` only on state edges."""
        if self.session is None:
            return
        with self._burst_lock:
            if not force and active == self._burst_active:
                return
            self._burst_active = active
            self._burst_preempted = False
            if active:
                self._burst_started_at = time.monotonic()
                self.session.set_mode(PersistentCaptureSession.MODE_BURST, fps=self.settle_fps)
            else:
                self._burst_started_at = 0.0
                self.session.set_mode(PersistentCaptureSession.MODE_IDLE, fps=self.fps)

    def _clear_burst_flag_only(self, *, mark_preempted: bool = False) -> None:
        with self._burst_lock:
            if mark_preempted and (self._burst_active or self._burst_preempted):
                self._burst_preempted = True
            else:
                self._burst_preempted = False
            self._burst_active = False
            self._burst_started_at = 0.0
            self._burst_timed_out = False

    def reset(self) -> None:
        """Reset motion/stability debounce state."""
        self._prev_gray = None
        self._prev_chevron = None
        self._prev_canvas = None
        self._pre_motion_canvas = None
        self._armed_by_training_chevron = False
        self._chevron_armed_at = None
        self._motion_seen = False
        self._stable_count = 0
        self._last_seq = -1
        self._clear_burst_flag_only()
        self.last_mad = 0.0
        self.last_max_band_mad = 0.0
        self.last_band_mads = {}

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_burst_active(self) -> bool:
        with self._burst_lock:
            return self._burst_active

    def feed_image(
        self,
        image: Image.Image | np.ndarray,
        *,
        seq: int | None = None,
        timestamp: float | None = None,
    ) -> bool:
        """Feed one frame into the MAD state machine; return True once settled after motion."""
        if seq is not None and seq <= self._last_seq:
            return False
        if seq is not None:
            self._last_seq = int(seq)

        now = time.monotonic() if timestamp is None else float(timestamp)
        gray = to_watcher_gray(image, size=self.size)
        has_chevron_roi = bool(self.use_hud_mask and self.layout and "decide_chevron_y" in (self.layout.get("training") or {}))
        pil_img: Image.Image | None = None
        curr_chevron: str | None = None
        if has_chevron_roi:
            pil_img = image if isinstance(image, Image.Image) else Image.fromarray(image, mode="RGB")
            assert self.layout is not None
            curr_chevron = detect_tab_chevron_highlight(pil_img, self.layout)

        if self._prev_gray is None:
            self._prev_gray = gray
            self._prev_chevron = curr_chevron
            self._prev_canvas = pil_img
            self._pre_motion_canvas = None
            self._armed_by_training_chevron = False
            self._chevron_armed_at = None
            self.last_mad = 0.0
            self.last_max_band_mad = 0.0
            self.last_band_mads = {}
            if self.trigger_on_first_frame:
                self.trigger_count += 1
                return True
            return False

        chevron_changed = curr_chevron != self._prev_chevron
        self._prev_chevron = curr_chevron

        if self.use_hud_mask:
            band_mads = compute_hud_band_mads(self._prev_gray, gray, self._hud_boxes)
            mean_mad = sum(band_mads.values()) / max(1, len(band_mads))
            max_mad = max(band_mads.values()) if band_mads else 0.0
            self.last_band_mads = band_mads
        else:
            full = compute_frame_mad(self._prev_gray, gray)
            mean_mad = full
            max_mad = full
            self.last_band_mads = {"full": full}

        prev_canvas = self._prev_canvas
        self._prev_gray = gray
        self._prev_canvas = pil_img
        self.last_mad = mean_mad
        self.last_max_band_mad = max_mad

        if chevron_changed or max_mad > self.motion_mad_threshold:
            if not self._motion_seen:
                self._pre_motion_canvas = prev_canvas
            self._motion_seen = True
            self._stable_count = 0
            if chevron_changed:
                if curr_chevron in TRAINING_NAMES or curr_chevron == "ss_match":
                    self._armed_by_training_chevron = True
                    self._chevron_armed_at = now
                else:
                    self._armed_by_training_chevron = False
                    self._chevron_armed_at = None
            return False

        if self._motion_seen:
            stage2_ready = True
            if self._armed_by_training_chevron and self.post_chevron_settle_s > 0.0:
                elapsed = (now - self._chevron_armed_at) if self._chevron_armed_at is not None else 0.0
                banner_ready = False
                if self._pre_motion_canvas is not None and pil_img is not None and self.layout is not None:
                    banner_ready = bool(self._banner_change_fn(self._pre_motion_canvas, pil_img, self.layout))
                stage2_ready = banner_ready or (elapsed >= self.post_chevron_settle_s)
            if not stage2_ready:
                self._stable_count = 0
                return False

            stable = (
                is_hud_bands_stable(
                    self.last_band_mads,
                    mean_mad_threshold=self.stable_mad_threshold,
                    opaque_max_threshold=self.stable_opaque_max_threshold,
                    stats_max_threshold=self.stable_band_max_threshold,
                )
                if self.use_hud_mask
                else (mean_mad < self.stable_mad_threshold and max_mad < self.stable_band_max_threshold)
            )
            if stable:
                self._stable_count += 1
                if self._stable_count >= self.stable_frames_required:
                    self._motion_seen = False
                    self._stable_count = 0
                    self._pre_motion_canvas = None
                    self._armed_by_training_chevron = False
                    self._chevron_armed_at = None
                    self.trigger_count += 1
                    return True
            else:
                # Intermediate opaque HUD animation/jitter: reset consecutive stable counter.
                self._stable_count = 0
        return False

    def sync_baseline(self, packet: FramePacket, *, restore_idle: bool = True) -> None:
        """Advance watcher baseline to ``packet`` so post-F6 frames never re-trigger."""
        self._prev_gray = to_watcher_gray(packet.canvas, size=self.size)
        has_chevron_roi = bool(self.use_hud_mask and self.layout and "decide_chevron_y" in (self.layout.get("training") or {}))
        if has_chevron_roi:
            assert self.layout is not None
            self._prev_chevron = detect_tab_chevron_highlight(packet.canvas, self.layout)
            self._prev_canvas = packet.canvas
        else:
            self._prev_canvas = None
        self._last_seq = max(self._last_seq, int(packet.seq))
        self._motion_seen = False
        self._stable_count = 0
        self._pre_motion_canvas = None
        self._armed_by_training_chevron = False
        self._chevron_armed_at = None
        self._burst_timed_out = False
        if restore_idle:
            sess_in_burst = self.session is not None and getattr(self.session, "mode", None) == PersistentCaptureSession.MODE_BURST
            force_restore = bool(self._burst_active or self._burst_preempted or sess_in_burst)
            self._set_burst_mode(False, force=force_restore)
        else:
            self._clear_burst_flag_only(mark_preempted=True)

    def feed_packet(self, packet: FramePacket) -> bool:
        """Feed a :class:`FramePacket` respecting ``seq`` monotonicity."""
        ts = float(packet.timestamp) if packet.timestamp and packet.timestamp > 0.0 else None
        return self.feed_image(packet.canvas, seq=packet.seq, timestamp=ts)

    def _run_loop(self) -> None:
        assert self.session is not None
        last_seen_seq = self.session.latest_seq
        idle_poll_timeout = max(0.05, 1.0 / self.fps)
        burst_poll_timeout = max(0.02, 1.0 / self.settle_fps)

        while not self._stop_event.is_set():
            if self._paused.is_set():
                if self.is_burst_active and self.scan_lock.acquire(blocking=False):
                    try:
                        self._burst_timed_out = False
                        self._set_burst_mode(False)
                    finally:
                        self.scan_lock.release()
                self._stop_event.wait(timeout=idle_poll_timeout)
                continue

            # Safety valve: never stay pinned at settle_fps if motion never settles.
            if self.is_burst_active and (time.monotonic() - self._burst_started_at) >= self.settle_timeout_s:
                if self.scan_lock.acquire(blocking=False):
                    try:
                        if self.is_burst_active and (time.monotonic() - self._burst_started_at) >= self.settle_timeout_s:
                            self._burst_timed_out = True
                            self._set_burst_mode(False)
                    finally:
                        self.scan_lock.release()

            poll_timeout = burst_poll_timeout if self.is_burst_active else idle_poll_timeout
            try:
                pkt = self.session.wait_for_frame(after_seq=last_seen_seq, timeout_s=poll_timeout)
            except Exception as exc:
                if self._on_error is not None:
                    self._on_error(str(exc))
                self._stop_event.wait(timeout=0.5)
                continue

            if pkt is None or pkt.seq <= last_seen_seq:
                continue
            last_seen_seq = pkt.seq

            # Respect active FastTurnScanner mutex: sync baseline without altering scanner's burst mode.
            if not self.scan_lock.acquire(blocking=False):
                self.sync_baseline(pkt, restore_idle=False)
                continue
            try:
                if pkt.seq <= self._last_seq:
                    continue
                triggered = self.feed_packet(pkt)
                if triggered or not self._motion_seen:
                    self._burst_timed_out = False
                    if self.is_burst_active:
                        self._set_burst_mode(False)
                elif self._motion_seen and not self.is_burst_active and not self._burst_timed_out:
                    self._set_burst_mode(True)
                elif self.is_burst_active and (time.monotonic() - self._burst_started_at) >= self.settle_timeout_s:
                    self._burst_timed_out = True
                    self._set_burst_mode(False)
            finally:
                self.scan_lock.release()

            if triggered and self._on_stable_frame is not None and not self._stop_event.is_set():
                try:
                    self._on_stable_frame(pkt)
                except Exception as exc:
                    if self._on_error is not None:
                        self._on_error(str(exc))

    def start(self) -> None:
        """Start background Auto-Watch monitoring at 3~5 FPS with adaptive burst-on-motion."""
        if self.session is None:
            raise ValueError("FrameStabilityWatcher requires a PersistentCaptureSession to start().")
        if self.is_running:
            return
        self.reset()
        self._stop_event.clear()
        self._paused.clear()
        self.session.set_mode(PersistentCaptureSession.MODE_IDLE, fps=self.fps)
        self.session.start()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="auto-watch-stability",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        """Stop background Auto-Watch cleanly and restore ``MODE_IDLE`` if watcher held burst."""
        self._stop_event.set()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout_s)
        if (self.is_burst_active or self._burst_preempted) and self.scan_lock.acquire(blocking=False):
            try:
                self._burst_timed_out = False
                self._set_burst_mode(False, force=True)
            finally:
                self.scan_lock.release()
        else:
            self._clear_burst_flag_only()
