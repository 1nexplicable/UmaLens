"""Background Qt worker tasks keeping emulator capture, OCR, and engine IPC off the UI thread.

Phase V1 upgrade:
- Reuses one :class:`PersistentCaptureSession` and one :class:`FastTouchClient` per device
  via :class:`DeviceSessionPool` (no repeated handle/DLL creation, zero runtime
  ``adb shell input tap`` calls).
- Unmaps all logical ``720x1280`` taps/long-presses through :class:`ContentRect` from
  :class:`AnchorAlign` across both training 5-tab scans and formation scans.
- Shares a mutex ``scan_lock`` between :class:`FastTurnScanner` and Auto-Watch.
"""

from __future__ import annotations

import atexit
import copy
import threading
import weakref
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Signal

from client.core.diagnostic_logger import (
    DiagnosticLogger,
    build_turn_vision_summary,
    summarize_parsed_frame,
)
from client.core.engine_client import EngineClient, EngineError, EngineProcessManager
from client.core.fast_scanner import FastTurnScanner, call_parse_frame_with_overlay
from client.core.state_tracker import RunState, ScanResult, StateTracker
from client.device.capture import (
    AutoProbingCapture,
    FramePacket,
    MuMuIpcCapture,
    PersistentCaptureSession,
    normalize_to_canvas,
)
from client.device.emulators import EmulatorDevice, discover_devices, select_device
from client.device.touch import FastTouchClient, TouchError, create_touch_client
from client.vision.common_parser import (
    TRAINING_NAMES,
    _crop_box,
    _parse_int_from_text,
    load_layout_for_scenario,
    parse_frame,
)
from client.vision.core.anchor_align import ContentRect
from client.vision.core.page_gate import classify_mood_hsv
from client.vision.core.pipeline import CoreVisionPipeline
from client.vision.formation_parser import CardThumbMatcher, FormationParseResult, scan_formation_hybrid
from client.vision.larc_parser import LarcTrainingState
from client.vision.ocr import OcrEngine
from client.vision.scenarios import get_scenario_plugin


class WorkerSignals(QObject):
    """Qt signals emitted by :class:`FunctionWorker` back to the GUI thread."""

    succeeded = Signal(int, object)
    failed = Signal(int, str)
    finished = Signal(int)


class FunctionWorker(QRunnable):
    """Cancellable background task for ``QThreadPool`` with generation tagging."""

    def __init__(
        self,
        generation_id: int,
        fn: Callable[..., Any],
        *args: Any,
        cancel_event: threading.Event | None = None,
        forward_cancel_event: bool = False,
        **kwargs: Any,
    ):
        super().__init__()
        self.setAutoDelete(False)
        self.generation_id = int(generation_id)
        self.fn = fn
        self.args = args
        self.kwargs = dict(kwargs)
        self.cancel_event = cancel_event or threading.Event()
        if forward_cancel_event:
            self.kwargs["cancel_event"] = self.cancel_event
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            if self.cancel_event.is_set():
                return
            result = self.fn(*self.args, **self.kwargs)
            if not self.cancel_event.is_set():
                self.signals.succeeded.emit(self.generation_id, result)
        except Exception as exc:  # pragma: no cover - defensive GUI boundary
            if not self.cancel_event.is_set():
                self.signals.failed.emit(self.generation_id, f"{type(exc).__name__}: {exc}")
        finally:
            try:
                self.signals.finished.emit(self.generation_id)
            except RuntimeError:
                pass


@dataclass
class DeviceRefreshResult:
    devices: list[EmulatorDevice]
    selected_device_id: str | None


@dataclass
class EngineStatusResult:
    status: str  # "ok" | "missing_exe" | "offline"
    health: dict[str, Any] | None = None
    error: str = ""
    base_url: str = ""


@dataclass
class InferOutcome:
    mode: str  # "turn" | "event" | "formation" | "none"
    state_snapshot: RunState
    scan_result: ScanResult | None = None
    infer_response: dict[str, Any] | None = None
    engine_error: str = ""
    formation_result: FormationParseResult | None = None


class DeviceSessionPool:
    """Thread-safe holder reusing persistent capture & fast touch handles for the active device."""

    def __init__(self, register_atexit: bool = True) -> None:
        self._lock = threading.RLock()
        self.scan_lock = threading.Lock()
        self._device_id: str | None = None
        self._capture_backend_key: str | None = None
        self._touch_backend_key: str | None = None
        self.capture_session: PersistentCaptureSession | None = None
        self.touch_client: FastTouchClient | None = None
        self._atexit_cb: Callable[[], None] | None = None

        if register_atexit:
            ref = weakref.ref(self)

            def _cleanup() -> None:
                obj = ref()
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass

            self._atexit_cb = _cleanup
            atexit.register(_cleanup)

    def _close_locked(self) -> None:
        # Close touch client before capture session so any borrowed MuMu DLL remains valid during disconnect.
        tc = self.touch_client
        self.touch_client = None
        self._touch_backend_key = None
        if tc is not None:
            try:
                tc.close()
            except Exception:
                pass

        cs = self.capture_session
        self.capture_session = None
        self._capture_backend_key = None
        self._device_id = None
        if cs is not None:
            try:
                cs.close()
            except Exception:
                pass

    def ensure_capture(
        self,
        device: EmulatorDevice,
        capture_backend: str = "auto",
        **kwargs: Any,
    ) -> PersistentCaptureSession:
        """Return the persistent capture session for ``(device, capture_backend)``."""
        norm_backend = (capture_backend or "auto").strip().lower()
        with self._lock:
            if (
                self.capture_session is not None
                and not self.capture_session.is_closed
                and self._device_id == device.device_id
                and self._capture_backend_key == norm_backend
            ):
                return self.capture_session

            self._close_locked()
            session = PersistentCaptureSession.from_device(device, backend=norm_backend, **kwargs)
            self.capture_session = session
            self._device_id = device.device_id
            self._capture_backend_key = norm_backend
            return session

    def ensure_touch(
        self,
        device: EmulatorDevice,
        capture_backend: str = "auto",
        **kwargs: Any,
    ) -> FastTouchClient | None:
        """Return the persistent fast touch client for ``device``, or None if no touch transport exists."""
        norm_backend = (capture_backend or "auto").strip().lower()
        touch_key = "mumu_ipc" if (norm_backend == "mumu_ipc" or (norm_backend == "auto" and device.kind == "mumu" and device.mumu_ipc_dll)) else "maatouch"
        with self._lock:
            if self._device_id is not None and self._device_id != device.device_id:
                self._close_locked()
            if (
                self.touch_client is not None
                and not getattr(self.touch_client, "_closed", False)
                and self._device_id == device.device_id
                and self._touch_backend_key == touch_key
            ):
                return self.touch_client

            if self.touch_client is not None:
                try:
                    self.touch_client.close()
                except Exception:
                    pass
                self.touch_client = None
                self._touch_backend_key = None

            if not device.adb_serial and not (touch_key == "mumu_ipc" and device.mumu_ipc_dll):
                return None

            mumu_dll_handle = None
            if touch_key == "mumu_ipc" and self.capture_session is not None:
                backend_obj = self.capture_session.backend
                if isinstance(backend_obj, AutoProbingCapture):
                    inner_mumu = backend_obj.find_inner_backend(MuMuIpcCapture)
                    if inner_mumu is not None:
                        backend_obj = inner_mumu
                getter = getattr(backend_obj, "get_dll_handle", None)
                if callable(getter):
                    try:
                        mumu_dll_handle = getter()
                    except Exception:
                        mumu_dll_handle = getattr(backend_obj, "_dll", None)
                else:
                    mumu_dll_handle = getattr(backend_obj, "_dll", None)

            touch = create_touch_client(
                device,
                backend=touch_key,
                mumu_dll_handle=mumu_dll_handle,
                **kwargs,
            )
            if touch_key == "mumu_ipc" and norm_backend == "auto" and device.adb_serial:
                try:
                    touch.connect()
                except TouchError:
                    try:
                        touch.close()
                    except Exception:
                        pass
                    touch_key = "maatouch"
                    touch = create_touch_client(
                        device,
                        backend="maatouch",
                        **kwargs,
                    )
            self.touch_client = touch
            self._device_id = device.device_id
            self._touch_backend_key = touch_key
            return touch

    def stop_capture_stream(self) -> None:
        """Stop background capture polling while keeping handles warm for instant scans."""
        with self._lock:
            if self.capture_session is not None and not self.capture_session.is_closed:
                self.capture_session.stop()

    def close(self) -> None:
        """Cleanly release both touch and capture handles."""
        with self._lock:
            self._close_locked()
        if self._atexit_cb is not None:
            try:
                atexit.unregister(self._atexit_cb)
            except Exception:
                pass
            self._atexit_cb = None


def _make_scaled_touch_actions(
    touch: FastTouchClient | None,
    rect_holder: list[ContentRect],
) -> tuple[Callable[[int, int], None] | None, Callable[[int, int, int], None] | None]:
    if touch is None:
        return (None, None)

    def _current_rect() -> ContentRect:
        return rect_holder[0] if rect_holder else ContentRect.identity(720, 1280)

    def _tap(x: int, y: int) -> None:
        touch.tap_canvas(x, y, rect=_current_rect())

    def _long_press(x: int, y: int, dur_ms: int = 650) -> None:
        touch.long_press_canvas(x, y, duration_ms=dur_ms, rect=_current_rect())

    return (_tap, _long_press)


def _run_formation_on_session(
    session: PersistentCaptureSession,
    touch: FastTouchClient | None,
    ocr: OcrEngine,
    layout: dict[str, Any],
    *,
    allow_tap_detail: bool,
    thumb_matcher: CardThumbMatcher | None = None,
    cancel_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    diag_logger: DiagnosticLogger | None = None,
) -> FormationParseResult:
    rect_holder: list[ContentRect] = [session.last_rect or ContentRect.identity(720, 1280)]
    captured_first = False

    def _grab():
        nonlocal captured_first
        pkt = session.capture_now()
        rect_holder[0] = pkt.rect
        if diag_logger is not None and not captured_first:
            captured_first = True
            try:
                diag_logger.store_formation_frame(pkt.canvas)
            except Exception:
                pass
        return pkt.canvas

    tap_fn, long_press_fn = _make_scaled_touch_actions(touch, rect_holder) if allow_tap_detail else (None, None)
    return scan_formation_hybrid(
        grab_fn=_grab,
        ocr=ocr,
        layout=layout,
        tap_fn=tap_fn,
        long_press_fn=long_press_fn,
        thumb_matcher=thumb_matcher,
        allow_tap_detail=allow_tap_detail,
        sleep_fn=sleep_fn,
        cancel_event=cancel_event,
    )


def scan_formation_task(
    device: EmulatorDevice,
    capture_backend: str,
    scan_mode: str,
    ocr: OcrEngine,
    scenario: str = "uaf",
    allow_tap_detail: bool | None = None,
    thumb_matcher: CardThumbMatcher | None = None,
    cancel_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    session_pool: DeviceSessionPool | None = None,
    diag_logger: DiagnosticLogger | None = None,
) -> FormationParseResult:
    """Capture emulator '编成信息' modal using persistent capture/fast touch + AnchorAlign scaling."""
    if cancel_event is not None and cancel_event.is_set():
        return FormationParseResult(is_formation_page=False, message="读取已取消。")

    layout = load_layout_for_scenario(scenario)
    tap_allowed = (scan_mode != "single_frame") if allow_tap_detail is None else bool(allow_tap_detail)
    owns_pool = session_pool is None
    pool = session_pool if session_pool is not None else DeviceSessionPool(register_atexit=False)
    try:
        with pool.scan_lock:
            session = pool.ensure_capture(device, capture_backend=capture_backend)
            touch = pool.ensure_touch(device, capture_backend=capture_backend) if tap_allowed else None
            return _run_formation_on_session(
                session=session,
                touch=touch,
                ocr=ocr,
                layout=layout,
                allow_tap_detail=tap_allowed and touch is not None,
                thumb_matcher=thumb_matcher,
                cancel_event=cancel_event,
                sleep_fn=sleep_fn,
                diag_logger=diag_logger,
            )
    finally:
        if owns_pool:
            pool.close()


def discover_devices_task(
    connect: bool = True,
    preferred_device_id: str | None = None,
) -> DeviceRefreshResult:
    """Discover running emulators/ADB devices and pick the preferred ★ Uma instance."""
    devices = discover_devices(connect=connect)
    if not devices:
        return DeviceRefreshResult(devices=[], selected_device_id=None)

    selected_id: str | None = None
    if preferred_device_id and any(d.device_id == preferred_device_id for d in devices):
        selected_id = preferred_device_id
    else:
        try:
            chosen = select_device(devices)
            selected_id = chosen.device_id
        except Exception:
            selected_id = devices[0].device_id
    return DeviceRefreshResult(devices=devices, selected_device_id=selected_id)


def ensure_engine_health_task(
    manager: EngineProcessManager | None,
    external_url: str | None = None,
    restart: bool = False,
    previous_manager: EngineProcessManager | None = None,
) -> EngineStatusResult:
    """Stop any superseded manager and start/query the C++ inference engine off the main thread."""
    if previous_manager is not None and previous_manager is not manager:
        try:
            previous_manager.stop()
        except Exception:
            pass

    if external_url:
        try:
            with EngineClient(external_url) as client:
                health = client.health(timeout_s=2.0)
            return EngineStatusResult(status="ok", health=health, base_url=external_url)
        except EngineError as exc:
            return EngineStatusResult(status="offline", error=str(exc), base_url=external_url)

    if manager is None:
        return EngineStatusResult(
            status="missing_exe",
            error="未配置外部引擎且自动托管已关闭",
        )

    try:
        manager.resolve_executable()
    except EngineError as exc:
        return EngineStatusResult(status="missing_exe", error=str(exc))

    try:
        client = manager.restart() if restart else manager.client()
        health = client.health(timeout_s=2.0)
        return EngineStatusResult(status="ok", health=health, base_url=manager.base_url)
    except EngineError as exc:
        return EngineStatusResult(status="offline", error=str(exc), base_url=manager.base_url)


def _infer_current_state_with_request(
    tracker: StateTracker,
    tracker_lock: threading.RLock,
    goal: dict[str, Any],
    search_config: dict[str, Any],
    client: EngineClient | None,
    prefer_event: bool,
) -> tuple[str, dict[str, Any] | None, str, RunState, dict[str, Any] | None]:
    """Build payload & snapshot under ``tracker_lock``, keeping only HTTP I/O unlocked."""
    with tracker_lock:
        st = tracker.state
        if prefer_event or st.last_page == "event":
            ev = st.last_event or {}
            matched = ev.get("matched_event")
            opts = ev.get("options") or []
            if not matched and not opts:
                return ("event", None, "识别到事件弹窗，但未识别到可用选项。", copy.deepcopy(st), None)
            if client is None:
                return ("event", None, "事件状态已识别，引擎离线。", copy.deepcopy(st), None)
            try:
                req = tracker.build_event_request(goal=goal, search_config=search_config)
            except ValueError as exc:
                return ("event", None, str(exc), copy.deepcopy(st), None)
            mode = "event"
        else:
            if client is None:
                return ("turn", None, "面板状态已同步，引擎离线（仅显示OCR解析结果）。", copy.deepcopy(st), None)
            req = tracker.build_turn_request(goal=goal, search_config=search_config)
            mode = "turn"

    if mode == "event":
        try:
            resp = client.infer_event(req)
            err = ""
        except EngineError as exc:
            resp = None
            err = str(exc)
        with tracker_lock:
            return ("event", resp, err, copy.deepcopy(tracker.state), req)

    try:
        resp = client.infer_turn(req)
        err = ""
    except EngineError as exc:
        resp = None
        err = str(exc)
    with tracker_lock:
        if resp is not None:
            tracker.record_inference_result(resp)
        return ("turn", resp, err, copy.deepcopy(tracker.state), req)


def _infer_current_state_locked(
    tracker: StateTracker,
    tracker_lock: threading.RLock,
    goal: dict[str, Any],
    search_config: dict[str, Any],
    client: EngineClient | None,
    prefer_event: bool,
) -> tuple[str, dict[str, Any] | None, str, RunState]:
    mode, resp, err, snap, _req = _infer_current_state_with_request(
        tracker=tracker,
        tracker_lock=tracker_lock,
        goal=goal,
        search_config=search_config,
        client=client,
        prefer_event=prefer_event,
    )
    return (mode, resp, err, snap)


def _safe_log_infer(
    diag_logger: DiagnosticLogger | None,
    *,
    trigger: str,
    capture_backend: str,
    scan_mode: str,
    use_core_vision: bool,
    mode: str,
    snap: RunState,
    scan_res: ScanResult | None,
    sweep_abort: str | None,
    last_timeout_diag: str,
    tab_summaries: dict[str, dict[str, Any]] | None,
    req: dict[str, Any] | None,
    resp: dict[str, Any] | None,
    err: str,
    uaf_detail_synced: bool = False,
    uaf_detail_sync_ms: float = 0.0,
    uaf_detail_sync_status: str = "skipped",
) -> None:
    if diag_logger is None:
        return
    try:
        scan_status = scan_res.status if scan_res is not None else "none"
        eff_abort = sweep_abort if sweep_abort else (
            scan_status if (scan_res is not None and scan_status != "ok") else None
        )
        scan_diag = {
            "scanned_tabs": list(scan_res.scanned_tabs) if scan_res is not None else list(snap.scanned_tabs),
            "sweep_abort": eff_abort,
            "scan_status": scan_status,
            "taps_performed": int(scan_res.taps_performed) if scan_res is not None else 0,
            "last_timeout_diag": str(last_timeout_diag or ""),
            "sync_status": str(snap.sync_status),
            "uaf_detail_synced": bool(uaf_detail_synced),
            "uaf_detail_sync_ms": round(float(uaf_detail_sync_ms), 2),
            "uaf_detail_sync_status": str(uaf_detail_sync_status or "skipped"),
            "turn_vision_summary": build_turn_vision_summary(tab_summaries, snap),
        }
        diag_logger.log_infer(
            scenario=snap.scenario,
            uma_id=snap.uma_id,
            turn=snap.turn,
            meta={
                "trigger": trigger,
                "capture_backend": str(capture_backend or ""),
                "scan_mode": str(scan_mode or ""),
                "use_core_vision": bool(use_core_vision),
                "mode": str(mode),
            },
            scan_diag=scan_diag,
            engine_request=req,
            engine_response=resp,
            error=err,
        )
    except Exception:
        pass


def describe_active_backends(
    device: EmulatorDevice | None,
    capture_backend: str = "auto",
    *,
    session: PersistentCaptureSession | None = None,
    touch: FastTouchClient | None = None,
) -> str:
    """Format compact readout of active capture and fast touch backends for the overlay.

    When a live ``session`` is provided and has probed a backend, reports the ACTUAL
    running backend (plus ``(保底)`` when cascaded/degraded to ADB) instead of
    guessing statically from ``device.kind``.
    """
    if device is None:
        return "捕: -- · 触: --"

    _CAP_LABELS = {
        "ldopengl": "OpenGL",
        "mumu_ipc": "MuMu IPC",
        "wgc": "WGC",
        "ldplayer": "TheRender",
        "adb_raw": "ADB高速",
        "adb_png": "ADB",
        "adb": "ADB",
    }
    norm = (capture_backend or "auto").strip().lower()
    live_name = str(getattr(session, "active_backend_name", "") or "").strip().lower() if session is not None else ""
    live_degraded = bool(getattr(session, "is_degraded", False)) if session is not None else False
    if live_name and live_name != "auto":
        cap_label = _CAP_LABELS.get(live_name, live_name)
        if live_degraded:
            cap_label = f"{cap_label}(保底)"
    elif norm in _CAP_LABELS:
        cap_label = _CAP_LABELS[norm]
    elif device.kind == "adb":
        cap_label = "ADB"
    elif device.kind == "mumu":
        cap_label = "MuMu IPC"
    else:
        cap_label = "TheRender"

    if touch is not None:
        t_name = str(getattr(touch, "backend_name", "") or "").strip().lower()
        touch_label = "MuMu IPC" if t_name == "mumu_ipc" else ("MaaTouch" if t_name == "maatouch" else (t_name or "无"))
    else:
        use_mumu_touch = norm == "mumu_ipc" or (
            norm == "auto" and device.kind == "mumu" and bool(device.mumu_ipc_dll)
        )
        if use_mumu_touch:
            touch_label = "MuMu IPC"
        elif device.adb_serial:
            touch_label = "MaaTouch"
        else:
            touch_label = "无"
    return f"捕: {cap_label} · 触: {touch_label}"


def _scan_status_for_page(page_type: str) -> str:
    if page_type == "event":
        return "aborted_on_event"
    if page_type == "formation":
        return "aborted_on_formation"
    if page_type in ("detail", "uaf_detail"):
        return "aborted_on_detail"
    if page_type == "transition":
        return "aborted_on_transition"
    return "ok"


_shared_core_pipeline_lock = threading.Lock()
_shared_core_pipeline: CoreVisionPipeline | None = None

AUTOWATCH_STATIC_MAD_MAX = 1.5
AUTOWATCH_OPAQUE_STATS_MAD_MAX = 2.0


@dataclass
class _AutoWatchTurnSig:
    scenario: str
    turn_epoch: int
    stat_values_crops: tuple[np.ndarray, ...]  # opaque stat_values + skill_pt
    static_all_crops: tuple[np.ndarray, ...]   # date + turns_left + mood + stats_bar (EXCLUDES energy_bar)
    date_raw: str = ""
    turns_left: int | None = None
    mood_val: int | None = None


class AutoWatchTurnCache:
    """Thread-safe cache of the last full Auto-Watch training turn signature."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sig: _AutoWatchTurnSig | None = None

    def get(self) -> _AutoWatchTurnSig | None:
        with self._lock:
            return self._sig

    def set(self, sig: _AutoWatchTurnSig) -> None:
        with self._lock:
            self._sig = sig

    def clear(self) -> None:
        with self._lock:
            self._sig = None


_default_watch_caches_lock = threading.Lock()
_default_watch_caches: weakref.WeakKeyDictionary[StateTracker, AutoWatchTurnCache] = weakref.WeakKeyDictionary()


def _get_watch_cache(tracker: StateTracker, turn_cache: AutoWatchTurnCache | None) -> AutoWatchTurnCache:
    if turn_cache is not None:
        return turn_cache
    with _default_watch_caches_lock:
        cache = _default_watch_caches.get(tracker)
        if cache is None:
            cache = AutoWatchTurnCache()
            _default_watch_caches[tracker] = cache
        return cache


def reset_auto_watch_cache(tracker: StateTracker | None = None) -> None:
    """Clear cached Auto-Watch same-turn static signatures."""
    with _default_watch_caches_lock:
        if tracker is None:
            for c in list(_default_watch_caches.values()):
                c.clear()
            _default_watch_caches.clear()
        else:
            c = _default_watch_caches.get(tracker)
            if c is not None:
                c.clear()


def _crop_gray_u8(arr: np.ndarray, box: list[int] | tuple[int, int, int, int]) -> np.ndarray:
    h, w = arr.shape[:2]
    x0 = max(0, min(w - 1, int(box[0])))
    y0 = max(0, min(h - 1, int(box[1])))
    x1 = max(x0 + 1, min(w, int(box[2])))
    y1 = max(y0 + 1, min(h, int(box[3])))
    patch = arr[y0:y1, x0:x1]
    if patch.ndim == 3:
        return cv2.cvtColor(patch[:, :, :3], cv2.COLOR_RGB2GRAY)
    return patch.copy()


def _extract_watch_crops(arr: np.ndarray, layout: dict[str, Any]) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Extract grayscale static-turn crops (strictly EXCLUDING ``header.energy_bar``)."""
    hcfg = layout.get("header") or {}
    sbar = layout.get("stats_bar") or {}
    opaque: list[np.ndarray] = []
    all_static: list[np.ndarray] = []

    for key in ("date", "turns_left", "mood"):
        if key in hcfg:
            all_static.append(_crop_gray_u8(arr, hcfg[key]))
    for b in sbar.get("stat_values") or []:
        c = _crop_gray_u8(arr, b)
        opaque.append(c)
        all_static.append(c)
    for b in sbar.get("stat_caps") or []:
        all_static.append(_crop_gray_u8(arr, b))
    if "skill_pt" in sbar:
        c = _crop_gray_u8(arr, sbar["skill_pt"])
        opaque.append(c)
        all_static.append(c)
    return (tuple(opaque), tuple(all_static))


def _crops_match(a: tuple[np.ndarray, ...], b: tuple[np.ndarray, ...], max_mad: float) -> bool:
    """Return True only if every paired ROI has identical shape and per-ROI ``MAD < max_mad``."""
    if not a or len(a) != len(b):
        return False
    for ca, cb in zip(a, b):
        if ca.shape != cb.shape:
            return False
        mad = float(np.abs(ca.astype(np.int16) - cb.astype(np.int16)).mean())
        if mad >= max_mad:
            return False
    return True


def _is_same_turn_autowatch_hit(
    *,
    img: Any,
    arr: np.ndarray,
    layout: dict[str, Any],
    pipe: Any,
    ocr: OcrEngine,
    cached: _AutoWatchTurnSig,
    opaque_crops: tuple[np.ndarray, ...],
    all_crops: tuple[np.ndarray, ...],
) -> bool:
    """Verify exact same-turn static fields before enabling ``skip_header/stats/turn_static``.

    Fast path 1 (<0.1 ms, 0 OCR): all ``date+turns_left+mood+stats_bar`` ROIs match ``MAD < 1.5``.
    Fast path 2 (~8 ms, real LDPlayer 9 translucent top bar): opaque ``stat_values+skill_pt``
    match ``MAD < 2.0``, HSV mood matches, ``turns_left`` matches (DigitNet), and ``date_raw``
    matches (single ``read_line``). ``energy_bar`` is always excluded.
    """
    if _crops_match(all_crops, cached.static_all_crops, AUTOWATCH_STATIC_MAD_MAX):
        return True
    if not _crops_match(opaque_crops, cached.stat_values_crops, AUTOWATCH_OPAQUE_STATS_MAD_MAX):
        return False
    if not cached.date_raw or cached.turns_left is None or cached.mood_val is None:
        return False

    hcfg = layout.get("header") or {}
    if "date" not in hcfg or "turns_left" not in hcfg:
        return False

    mood_val: int | None
    mood_conf: float
    mood_thresh = float(getattr(getattr(pipe, "page_gate", None), "mood_conf_threshold", 0.35))
    _mood_cn, mood_val, mood_conf = classify_mood_hsv(arr, layout)
    if mood_val is None or mood_conf < mood_thresh or int(mood_val) != int(cached.mood_val):
        return False

    turns_val: int | None = None
    dnet = getattr(pipe, "digit_net", None)
    if dnet is not None and bool(getattr(dnet, "available", False)):
        x0, y0, x1, y1 = (int(v) for v in hcfg["turns_left"])
        tcrop = arr[max(0, y0) : min(arr.shape[0], y1), max(0, x0) : min(arr.shape[1], x1)]
        readings = dnet.read_batch([tcrop], field_kinds=["turn"], ocr_fallback=ocr)
        if readings:
            turns_val = readings[0].value
    else:
        turns_val = _parse_int_from_text(ocr.read_line(_crop_box(img, hcfg["turns_left"])))
    if turns_val is None or int(turns_val) != int(cached.turns_left):
        return False

    date_raw = ocr.read_line(_crop_box(img, hcfg["date"]))
    return bool(date_raw) and date_raw == cached.date_raw


def get_shared_core_pipeline() -> CoreVisionPipeline:
    """Return the lazily initialized process-wide :class:`CoreVisionPipeline`."""
    global _shared_core_pipeline
    with _shared_core_pipeline_lock:
        if _shared_core_pipeline is None:
            _shared_core_pipeline = CoreVisionPipeline(lazy_load=True)
        return _shared_core_pipeline


def _parse_single_frame_with_plugin(
    canvas: Any,
    *,
    scenario: str,
    ocr: OcrEngine,
    layout: dict[str, Any],
    tracker: StateTracker,
    use_core_vision: bool = True,
    core_pipeline: CoreVisionPipeline | None = None,
    read_goal_box: bool = True,
    known_page_type: str | None = None,
    skip_header: bool = False,
    skip_stats: bool = False,
    known_selected_training: str | None = None,
    skip_turn_static: bool = False,
) -> tuple[Any, Any | None]:
    plugin = get_scenario_plugin(scenario)
    if use_core_vision:
        pipe = core_pipeline if core_pipeline is not None else get_shared_core_pipeline()
        parsed, overlay = call_parse_frame_with_overlay(
            pipe,
            canvas,
            scenario=scenario,
            ocr=ocr,
            layout=layout,
            plugin=plugin,
            update_portrait_cache=True,
            read_goal_box=read_goal_box,
            known_page_type=known_page_type,
            skip_header=skip_header,
            skip_stats=skip_stats,
            known_selected_training=known_selected_training,
            skip_turn_static=skip_turn_static,
        )
    else:
        parsed = parse_frame(
            canvas,
            ocr=ocr,
            layout=layout,
            update_portrait_cache=True,
            known_page_type=known_page_type,
            skip_header=skip_header,
            skip_stats=skip_stats,
            known_selected_training=known_selected_training,
        )
        overlay = None
        if plugin is not None and parsed.page_type == "training":
            overlay = plugin.parse_training_overlay(
                canvas,
                layout,
                digit_net=None,
                ocr=ocr,
                selected_training=parsed.training.get("selected_training"),
                skip_turn_static=skip_turn_static,
            )
    if parsed.page_type not in ("transition", "unknown"):
        if isinstance(overlay, LarcTrainingState):
            tracker.ingest_frame(parsed, larc_state=overlay)
        elif overlay is not None and plugin is not None:
            tracker.ingest_frame(parsed)
            plugin.apply_to_tracker(tracker, overlay)
        else:
            tracker.ingest_frame(parsed)
    return (parsed, overlay)


def scan_and_infer_task(
    device: EmulatorDevice,
    capture_backend: str,
    scan_mode: str,
    ocr: OcrEngine,
    tracker: StateTracker,
    tracker_lock: threading.RLock,
    goal: dict[str, Any],
    search_config: dict[str, Any],
    engine_url: str | None = None,
    cancel_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    session_pool: DeviceSessionPool | None = None,
    use_core_vision: bool = True,
    core_pipeline: CoreVisionPipeline | None = None,
    watcher: Any | None = None,
    diag_logger: DiagnosticLogger | None = None,
) -> InferOutcome:
    """Grab emulator screen (or safely fast-cycle unselected 5 tabs), parse, and infer."""
    owns_pool = session_pool is None
    pool = session_pool if session_pool is not None else DeviceSessionPool(register_atexit=False)
    active_pipe = (core_pipeline if core_pipeline is not None else get_shared_core_pipeline()) if use_core_vision else None
    try:
        with tracker_lock:
            if cancel_event is not None and cancel_event.is_set():
                return InferOutcome(mode="none", state_snapshot=copy.deepcopy(tracker.state))
            scenario = tracker.state.scenario

        # Perform capture/touch/OCR I/O outside tracker_lock so GUI-thread reads/overrides stay responsive.
        layout = load_layout_for_scenario(scenario)
        session = pool.ensure_capture(device, capture_backend=capture_backend)

        last_timeout_diag = ""
        last_sweep_abort: str | None = None
        last_uaf_detail_synced = False
        last_uaf_detail_sync_ms = 0.0
        last_uaf_detail_sync_status = "skipped"
        tab_summaries: dict[str, dict[str, Any]] = {}
        if scan_mode == "auto_5tab":
            touch: FastTouchClient | None = None
            try:
                touch = pool.ensure_touch(device, capture_backend=capture_backend)
            except TouchError as exc:
                with tracker_lock:
                    snap = copy.deepcopy(tracker.state)
                return InferOutcome(
                    mode="none",
                    state_snapshot=snap,
                    engine_error=f"极速触控初始化失败：{exc}",
                )
            scanner = FastTurnScanner(
                session=session,
                touch=touch,
                ocr=ocr,
                tracker=tracker,
                layout=layout,
                scan_lock=pool.scan_lock,
                core_pipeline=active_pipe,
                tracker_lock=tracker_lock,
                watcher=watcher,
            )
            scan_res = scanner.scan_turn(
                allow_home_enter=True,
                update_portrait_cache=True,
                cancel_event=cancel_event,
            )
            last_timeout_diag = scanner.last_timeout_diag
            last_sweep_abort = getattr(scanner, "last_sweep_abort", None)
            last_uaf_detail_synced = bool(getattr(scanner, "last_uaf_detail_synced", False))
            last_uaf_detail_sync_ms = float(getattr(scanner, "last_uaf_detail_sync_ms", 0.0))
            last_uaf_detail_sync_status = str(getattr(scanner, "last_uaf_detail_sync_status", "skipped"))
            tab_summaries = dict(getattr(scanner, "last_tab_summaries", None) or {})
            if diag_logger is not None:
                try:
                    captured_frames = getattr(scanner, "last_captured_frames", None) or {}
                    if captured_frames:
                        diag_logger.store_training_frames(captured_frames, replace=True)
                except Exception:
                    pass
        else:
            with pool.scan_lock:
                pkt = session.capture_now()
                with tracker_lock:
                    if cancel_event is not None and cancel_event.is_set():
                        return InferOutcome(mode="none", state_snapshot=copy.deepcopy(tracker.state))
                    parsed, _overlay = _parse_single_frame_with_plugin(
                        pkt.canvas,
                        scenario=tracker.state.scenario,
                        ocr=ocr,
                        layout=layout,
                        tracker=tracker,
                        use_core_vision=use_core_vision,
                        core_pipeline=active_pipe,
                    )
                    scan_res = ScanResult(
                        status=_scan_status_for_page(parsed.page_type),
                        scanned_tabs=list(tracker.state.scanned_tabs),
                        taps_performed=0,
                        pages_seen=[parsed.page_type],
                        state=tracker.state,
                    )
                    if parsed.page_type == "training":
                        sel_tab = str(parsed.training.get("selected_training") or "unknown")
                        tab_summaries[sel_tab] = summarize_parsed_frame(
                            parsed, overlay=_overlay, scenario=tracker.state.scenario
                        )
                        if diag_logger is not None:
                            try:
                                diag_logger.store_training_frames({sel_tab: pkt.canvas}, replace=True)
                            except Exception:
                                pass
                if watcher is not None:
                    watcher.sync_baseline(pkt)

        if scan_res.status == "aborted_on_formation":
            tap_allowed = scan_mode != "single_frame"
            touch_fmt: FastTouchClient | None = None
            if tap_allowed:
                try:
                    touch_fmt = pool.ensure_touch(device, capture_backend=capture_backend)
                except TouchError:
                    tap_allowed = False
            with pool.scan_lock:
                fmt_res = _run_formation_on_session(
                    session=session,
                    touch=touch_fmt,
                    ocr=ocr,
                    layout=layout,
                    allow_tap_detail=tap_allowed and touch_fmt is not None,
                    cancel_event=cancel_event,
                    sleep_fn=sleep_fn,
                    diag_logger=diag_logger,
                )
            with tracker_lock:
                snap = copy.deepcopy(tracker.state)
            return InferOutcome(
                mode="formation",
                state_snapshot=snap,
                scan_result=scan_res,
                formation_result=fmt_res,
            )

        if cancel_event is not None and cancel_event.is_set():
            with tracker_lock:
                snap = copy.deepcopy(tracker.state)
            return InferOutcome(mode="none", state_snapshot=snap, scan_result=scan_res)

        if scan_res.status in (
            "failed_enter_training",
            "aborted_unexpected_page",
            "aborted_unknown_tab",
            "aborted_on_transition",
            "aborted_turn_changed",
            "aborted_cancelled",
        ):
            with tracker_lock:
                snap = copy.deepcopy(tracker.state)
            return InferOutcome(
                mode="none",
                state_snapshot=snap,
                scan_result=scan_res,
                engine_error=f"读取未完成：{scan_res.status}（请切至育成主界面、训练页或事件页后重试）",
            )

        client = EngineClient(engine_url) if engine_url else None
        try:
            with tracker_lock:
                prefer_event = scan_res.status == "aborted_on_event" or tracker.state.last_page == "event"
            mode, resp, err, snap, req = _infer_current_state_with_request(
                tracker=tracker,
                tracker_lock=tracker_lock,
                goal=goal,
                search_config=search_config,
                client=client,
                prefer_event=prefer_event,
            )
            if scan_res.status == "aborted_tab_mismatch" and not err:
                diag_part = f" [{last_timeout_diag}]" if last_timeout_diag else ""
                err = f"部分训练页切换超时，已保留已扫数据并计算推荐{diag_part}（可重试读取）"
            _safe_log_infer(
                diag_logger,
                trigger="f6_scan",
                capture_backend=capture_backend,
                scan_mode=scan_mode,
                use_core_vision=use_core_vision,
                mode=mode,
                snap=snap,
                scan_res=scan_res,
                sweep_abort=last_sweep_abort,
                last_timeout_diag=last_timeout_diag,
                tab_summaries=tab_summaries,
                req=req,
                resp=resp,
                err=err,
                uaf_detail_synced=last_uaf_detail_synced,
                uaf_detail_sync_ms=last_uaf_detail_sync_ms,
                uaf_detail_sync_status=last_uaf_detail_sync_status,
            )
            return InferOutcome(
                mode=mode,
                state_snapshot=snap,
                scan_result=scan_res,
                infer_response=resp,
                engine_error=err,
            )
        finally:
            if client is not None:
                client.close()
    finally:
        if owns_pool:
            pool.close()


def auto_watch_infer_task(
    packet: FramePacket,
    ocr: OcrEngine,
    tracker: StateTracker,
    tracker_lock: threading.RLock,
    goal: dict[str, Any],
    search_config: dict[str, Any],
    engine_url: str | None = None,
    cancel_event: threading.Event | None = None,
    use_core_vision: bool = True,
    core_pipeline: CoreVisionPipeline | None = None,
    turn_cache: AutoWatchTurnCache | None = None,
    diag_logger: DiagnosticLogger | None = None,
    capture_backend: str = "",
) -> InferOutcome:
    """Silently parse and infer a settled Auto-Watch frame without injecting any clicks."""
    if cancel_event is not None and cancel_event.is_set():
        with tracker_lock:
            snap = copy.deepcopy(tracker.state)
        return InferOutcome(mode="none", state_snapshot=snap)

    cache = _get_watch_cache(tracker, turn_cache)
    with tracker_lock:
        if cancel_event is not None and cancel_event.is_set():
            return InferOutcome(mode="none", state_snapshot=copy.deepcopy(tracker.state))
        scenario = tracker.state.scenario
        layout = load_layout_for_scenario(scenario)
        plugin = get_scenario_plugin(scenario)

        same_turn_hit = False
        known_page_type: str | None = None
        known_selected_training: str | None = None
        opaque_crops: tuple[np.ndarray, ...] = ()
        all_crops: tuple[np.ndarray, ...] = ()

        if use_core_vision:
            pipe = core_pipeline if core_pipeline is not None else get_shared_core_pipeline()
            page_gate = getattr(pipe, "page_gate", None)
            if page_gate is not None:
                img = normalize_to_canvas(packet.canvas)
                arr = np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
                gate_res = page_gate.classify(arr, layout, ocr=ocr, plugin=plugin)
                gate_page = str(gate_res.page_type)
                gate_tab = gate_res.selected_tab
                if gate_page in ("transition", "unknown"):
                    return InferOutcome(mode="none", state_snapshot=copy.deepcopy(tracker.state))
                known_page_type = gate_page
                opaque_crops, all_crops = _extract_watch_crops(arr, layout)
                cached = cache.get()
                if (
                    cached is not None
                    and tracker.state.last_page == "training"
                    and gate_page == "training"
                    and cached.scenario == scenario
                    and cached.turn_epoch == tracker.state.turn_epoch
                    and _is_same_turn_autowatch_hit(
                        img=img,
                        arr=arr,
                        layout=layout,
                        pipe=pipe,
                        ocr=ocr,
                        cached=cached,
                        opaque_crops=opaque_crops,
                        all_crops=all_crops,
                    )
                ):
                    same_turn_hit = True
                    if gate_tab in TRAINING_NAMES:
                        known_selected_training = gate_tab
        else:
            cache.clear()

        parsed, _overlay = _parse_single_frame_with_plugin(
            packet.canvas,
            scenario=scenario,
            ocr=ocr,
            layout=layout,
            tracker=tracker,
            use_core_vision=use_core_vision,
            core_pipeline=core_pipeline,
            read_goal_box=False,
            known_page_type=known_page_type,
            skip_header=same_turn_hit,
            skip_stats=same_turn_hit,
            known_selected_training=known_selected_training,
            skip_turn_static=same_turn_hit,
        )
        if use_core_vision:
            if parsed.page_type == "training" and not same_turn_hit and all_crops:
                cache.set(
                    _AutoWatchTurnSig(
                        scenario=tracker.state.scenario,
                        turn_epoch=tracker.state.turn_epoch,
                        stat_values_crops=opaque_crops,
                        static_all_crops=all_crops,
                        date_raw=str(parsed.header.get("date_raw") or ""),
                        turns_left=parsed.header.get("turns_left"),
                        mood_val=parsed.header.get("mood"),
                    )
                )
            elif parsed.page_type in ("home", "event", "detail", "uaf_detail", "formation"):
                cache.clear()

        if parsed.page_type in ("transition", "unknown"):
            return InferOutcome(mode="none", state_snapshot=copy.deepcopy(tracker.state))
        page_type = parsed.page_type
        if page_type not in ("training", "event"):
            return InferOutcome(mode="none", state_snapshot=copy.deepcopy(tracker.state))

    if cancel_event is not None and cancel_event.is_set():
        with tracker_lock:
            snap = copy.deepcopy(tracker.state)
        return InferOutcome(mode="none", state_snapshot=snap)

    watch_tab_summaries: dict[str, dict[str, Any]] = {}
    if page_type == "training":
        sel_tab = str(parsed.training.get("selected_training") or "")
        if sel_tab:
            watch_tab_summaries[sel_tab] = summarize_parsed_frame(
                parsed, overlay=_overlay, scenario=scenario
            )
            if diag_logger is not None:
                try:
                    diag_logger.store_training_frames({sel_tab: packet.canvas}, replace=False)
                except Exception:
                    pass

    client = EngineClient(engine_url) if engine_url else None
    try:
        mode, resp, err, snap, req = _infer_current_state_with_request(
            tracker=tracker,
            tracker_lock=tracker_lock,
            goal=goal,
            search_config=search_config,
            client=client,
            prefer_event=(page_type == "event"),
        )
        _safe_log_infer(
            diag_logger,
            trigger="auto_watch",
            capture_backend=capture_backend,
            scan_mode="auto_watch",
            use_core_vision=use_core_vision,
            mode=mode,
            snap=snap,
            scan_res=None,
            sweep_abort=None,
            last_timeout_diag="",
            tab_summaries=watch_tab_summaries,
            req=req,
            resp=resp,
            err=err,
        )
        return InferOutcome(
            mode=mode,
            state_snapshot=snap,
            scan_result=None,
            infer_response=resp,
            engine_error=err,
        )
    finally:
        if client is not None:
            client.close()


def reinfer_task(
    tracker: StateTracker,
    tracker_lock: threading.RLock,
    goal: dict[str, Any],
    search_config: dict[str, Any],
    engine_url: str | None = None,
    prefer_event: bool | None = None,
    state_overrides: dict[str, Any] | None = None,
    deck_config: dict[str, Any] | None = None,
    diag_logger: DiagnosticLogger | None = None,
    trigger: str = "manual_reinfer",
    capture_backend: str = "",
    scan_mode: str = "",
    use_core_vision: bool = True,
) -> InferOutcome:
    """Apply optional manual overrides / deck preset and re-run engine inference without emulator I/O."""
    with tracker_lock:
        if deck_config:
            if "scenario" in deck_config:
                tracker.set_scenario(str(deck_config["scenario"]))
            if "uma_id" in deck_config:
                tracker.set_uma(
                    int(deck_config["uma_id"]),
                    stars=int(deck_config.get("uma_stars", tracker.state.uma_stars)),
                )
            if "inheritance_blue" in deck_config and deck_config["inheritance_blue"] is not None:
                tracker.set_inheritance_blue(deck_config["inheritance_blue"])
            if "cards" in deck_config and isinstance(deck_config["cards"], list):
                tracker.set_deck_ids(
                    [(int(c["card_id"]), int(c.get("lb", 4))) for c in deck_config["cards"]],
                    preserve_prototypes=bool(deck_config.get("preserve_prototypes", False)),
                )

        if state_overrides:
            if "turn" in state_overrides:
                tracker.override_turn(int(state_overrides["turn"]))
            if "stats" in state_overrides:
                tracker.override_stats(
                    [int(v) for v in state_overrides["stats"]],
                    skill_pt=int(state_overrides.get("skill_pt", tracker.state.skill_pt)),
                )
            elif "skill_pt" in state_overrides:
                tracker.override_stats(tracker.state.stats, skill_pt=int(state_overrides["skill_pt"]))
            if "energy" in state_overrides or "max_energy" in state_overrides:
                tracker.override_energy(
                    int(state_overrides.get("energy", tracker.state.energy)),
                    max_energy=int(state_overrides.get("max_energy", tracker.state.max_energy)),
                )
            if "mood" in state_overrides:
                tracker.override_mood(int(state_overrides["mood"]))
            if "fans" in state_overrides:
                tracker.override_fans(int(state_overrides["fans"]))
            if any(k in state_overrides for k in ("friend_stage", "friend_outing_step", "friend_outing_unlocked")):
                tracker.override_friend_state(
                    friend_stage=state_overrides.get("friend_stage"),
                    friend_outing_step=state_overrides.get("friend_outing_step"),
                    friend_outing_unlocked=state_overrides.get("friend_outing_unlocked"),
                )
            if "consecutive_races" in state_overrides:
                tracker.override_consecutive_races(int(state_overrides["consecutive_races"]))
            if "statuses" in state_overrides:
                tracker.override_statuses([str(s) for s in state_overrides["statuses"]])
            if "facility_levels" in state_overrides:
                tracker.override_facility_levels([int(x) for x in state_overrides["facility_levels"]])
            if "larc_extra" in state_overrides and isinstance(state_overrides["larc_extra"], dict):
                tracker.override_larc_extra(state_overrides["larc_extra"])

        use_event = (tracker.state.last_page == "event") if prefer_event is None else bool(prefer_event)

    client = EngineClient(engine_url) if engine_url else None
    try:
        mode, resp, err, snap, req = _infer_current_state_with_request(
            tracker=tracker,
            tracker_lock=tracker_lock,
            goal=goal,
            search_config=search_config,
            client=client,
            prefer_event=use_event,
        )
        _safe_log_infer(
            diag_logger,
            trigger=trigger,
            capture_backend=capture_backend,
            scan_mode=scan_mode,
            use_core_vision=use_core_vision,
            mode=mode,
            snap=snap,
            scan_res=None,
            sweep_abort=None,
            last_timeout_diag="",
            tab_summaries=None,
            req=req,
            resp=resp,
            err=err,
        )
        return InferOutcome(
            mode=mode,
            state_snapshot=snap,
            scan_result=None,
            infer_response=resp,
            engine_error=err,
        )
    finally:
        if client is not None:
            client.close()
