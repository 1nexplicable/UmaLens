"""Silent background JSONL turn diagnostic logger and one-click ``.zip`` bundle exporter.

Design invariants:
- Writes compact UTF-8 JSONL (``ensure_ascii=False``) to ``user_data/logs/`` on every
  inference, formation scan, deck apply, and manual override.
- Zero image files are written to disk during normal play; only the most recent
  training scan frames (up to 5 tabs) and formation frame (1 image) are retained in
  memory as JPEG bytes (Q=92) until the user explicitly exports a diagnostic bundle.
- Thread-safe and strictly fail-silent: any I/O or serialization error degrades
  quietly so F6 scanning and UI responsiveness are never impacted.
- Automatically rotates to a new run file on new run signals (``turn < prev_turn``,
  ``reset()``, or ``scenario``/``uma_id`` change) and enforces retention caps
  (20 ``run_*.jsonl``, 10 ``diag_*.zip``, 50 MB total).
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
from PIL import Image

from client import __version__
from client.paths import get_logs_dir

SCHEMA_VERSION = 1
MAX_RUN_LOGS = 20
MAX_DIAG_ZIPS = 10
MAX_LOGS_TOTAL_BYTES = 50 * 1024 * 1024
MAX_TRAIN_FRAMES = 5
JPEG_QUALITY = 92

_WIN_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")
_UNC_ABS_RE = re.compile(r"^\\\\[^\\/]+")
_POSIX_USER_ABS_RE = re.compile(r"^/(?:Users|home|tmp|var|opt|root)/")
_PATH_KEY_SUFFIXES = ("_path", "_dir", "_file", "_exe", "_executable")
_EXPLICIT_PATH_KEYS = frozenset({"engine_executable", "model_high", "model_balanced", "larc_model_high", "larc_model_balanced"})
_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _safe_filename_token(value: Any, fallback: str = "na") -> str:
    txt = _SAFE_TOKEN_RE.sub("", str(value if value is not None else "")).strip("_-")
    return txt or fallback


def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _stamp_now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _to_basename_if_path(val: str) -> str:
    s = val.strip()
    if not s:
        return ""
    if _WIN_ABS_RE.match(s) or _UNC_ABS_RE.match(s):
        return PureWindowsPath(s).name
    if _POSIX_USER_ABS_RE.match(s):
        return PurePosixPath(s).name
    return val


def _sanitize_value(key: str, value: Any) -> Any:
    lk = key.lower()
    if isinstance(value, Path):
        return value.name
    if isinstance(value, str):
        if lk in _EXPLICIT_PATH_KEYS or lk.endswith(_PATH_KEY_SUFFIXES):
            return PureWindowsPath(value).name if ("\\" in value or _WIN_ABS_RE.match(value)) else PurePosixPath(value).name
        return _to_basename_if_path(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(key, item) for item in value]
    return value


def sanitize_session_snapshot(session_cfg: Any) -> dict[str, Any]:
    """Return a JSON-safe snapshot of ``SessionConfig`` with all absolute paths stripped to basename."""
    if session_cfg is None:
        return {}
    if hasattr(session_cfg, "to_dict") and callable(session_cfg.to_dict):
        raw = session_cfg.to_dict()
    elif isinstance(session_cfg, dict):
        raw = dict(session_cfg)
    else:
        raw = {}
    return {str(k): _sanitize_value(str(k), v) for k, v in raw.items()}


def _encode_frame_jpeg(frame: Any, quality: int = JPEG_QUALITY) -> bytes | None:
    """Encode PIL Image, RGB numpy ndarray, or raw JPEG bytes into compact JPEG bytes."""
    if frame is None:
        return None
    if isinstance(frame, (bytes, bytearray)):
        return bytes(frame)
    try:
        if isinstance(frame, Image.Image):
            img = frame if frame.mode == "RGB" else frame.convert("RGB")
        elif isinstance(frame, np.ndarray):
            arr = frame[:, :, :3] if frame.ndim == 3 else frame
            img = Image.fromarray(np.asarray(arr, dtype=np.uint8)).convert("RGB")
        else:
            return None
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(quality), optimize=True)
        return buf.getvalue()
    except Exception:
        return None


def _round_opt(val: Any, ndigits: int = 4) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return round(float(val), ndigits)
    except (TypeError, ValueError):
        return None


def _compact_portraits(raw_portraits: Any) -> list[dict[str, Any]]:
    """Compact ``PortraitSlot`` dicts while keeping NPC role, bond bars/est, MAX guard, and confidences."""
    out: list[dict[str, Any]] = []
    if not isinstance(raw_portraits, list):
        return out
    for p in raw_portraits:
        if not isinstance(p, dict):
            continue
        bond_bars = p.get("bond_bars")
        bond_color = p.get("bond_color")
        bond_est = p.get("bond_est")
        has_slot_bond = ("bond_bars" in p) or ("bond_color" in p) or ("bond_est" in p)
        if has_slot_bond:
            is_max_bond = bool(
                (bond_bars is not None and int(bond_bars) >= 5)
                or str(bond_color or "") == "max"
                or (bond_est is not None and int(bond_est) >= 100)
            )
        else:
            is_max_bond = bool(p.get("is_max_bond", p.get("max_bond", False)))
        npc_role = p.get("npc_role") if "npc_role" in p else p.get("npc_type")
        raw_bond_bars = p.get("raw_bond_bars", bond_bars)
        raw_bond_est = p.get("raw_bond_est", bond_est)
        adopted_bond_bars = p.get("adopted_bond_bars", bond_bars)
        adopted_bond_est = p.get("adopted_bond_est", bond_est)
        out.append(
            {
                "slot_index": p.get("slot_index", p.get("slot")),
                "occupied": bool(p.get("occupied", False)),
                "is_npc": bool(p.get("is_npc", False)),
                "npc_role": npc_role,
                "card_type": p.get("card_type"),
                "has_rainbow": bool(p.get("has_rainbow", False)),
                "has_hint": bool(p.get("has_hint", False)),
                "bond_bars": int(bond_bars) if bond_bars is not None and not isinstance(bond_bars, bool) else None,
                "bond_color": bond_color,
                "bond_est": int(bond_est) if bond_est is not None and not isinstance(bond_est, bool) else None,
                "is_max_bond": is_max_bond,
                "raw_bond_bars": int(raw_bond_bars) if raw_bond_bars is not None and not isinstance(raw_bond_bars, bool) else None,
                "raw_bond_est": int(raw_bond_est) if raw_bond_est is not None and not isinstance(raw_bond_est, bool) else None,
                "adopted_bond_bars": int(adopted_bond_bars) if adopted_bond_bars is not None and not isinstance(adopted_bond_bars, bool) else None,
                "adopted_bond_est": int(adopted_bond_est) if adopted_bond_est is not None and not isinstance(adopted_bond_est, bool) else None,
                "max_guard_checked": bool(p.get("max_guard_checked", False)),
                "max_guard_is_pill": p.get("max_guard_is_pill"),
                "max_guard_downgraded": bool(p.get("max_guard_downgraded", False)),
                "max_guard_fill_frac": _round_opt(p.get("max_guard_fill_frac")),
                "max_guard_tail_frac": _round_opt(p.get("max_guard_tail_frac")),
                "match_score": _round_opt(p.get("match_score")),
                "occupied_conf": _round_opt(p.get("occupied_conf")),
                "entity_conf": _round_opt(p.get("entity_conf")),
                "bond_conf": _round_opt(p.get("bond_conf")),
                "portrait_id": p.get("portrait_id"),
            }
        )
    return out


def summarize_parsed_frame(
    parsed: Any,
    overlay: Any | None = None,
    scenario: str = "uaf",
) -> dict[str, Any]:
    """Extract a compact, JSON-serializable vision summary for one parsed training tab."""
    tr = getattr(parsed, "training", None)
    if not isinstance(tr, dict):
        tr = {}
    summary: dict[str, Any] = {
        "selected_training": tr.get("selected_training"),
        "base_deltas": [int(x) for x in (tr.get("base_deltas") or tr.get("deltas") or [])],
        "bonus_deltas": [int(x) for x in (tr.get("bonus_deltas") or [])],
        "deltas": [int(x) for x in (tr.get("deltas") or [])],
        "fail_rate_pct": tr.get("fail_rate_pct"),
        "portraits": _compact_portraits(tr.get("portraits")),
        "uaf": None,
    }
    if scenario == "uaf" and overlay is not None:
        raw_colors = getattr(overlay, "turn_facility_colors", None)
        raw_levels = getattr(overlay, "tab_sport_levels", None)
        raw_heat = getattr(overlay, "heat_counters", None)
        raw_totals = getattr(overlay, "color_level_totals", None)
        summary["uaf"] = {
            "turn_facility_colors": list(raw_colors) if isinstance(raw_colors, (list, tuple)) else None,
            "tab_sport_levels": list(raw_levels) if isinstance(raw_levels, (list, tuple)) else None,
            "consultations_left": getattr(overlay, "consultations_left", None),
            "heat_counters": dict(raw_heat) if isinstance(raw_heat, dict) else None,
            "color_level_totals": dict(raw_totals) if isinstance(raw_totals, dict) else None,
        }
    return summary


def build_turn_vision_summary(
    tab_summaries: dict[str, dict[str, Any]] | None,
    state_snapshot: Any | None,
) -> dict[str, Any]:
    """Combine per-tab parsed summaries with aggregate UAF state fields."""
    tabs_copy: dict[str, dict[str, Any]] = {}
    if isinstance(tab_summaries, dict):
        for k, v in tab_summaries.items():
            if isinstance(v, dict):
                tabs_copy[str(k)] = dict(v)

    uaf_summary: dict[str, Any] | None = None
    if state_snapshot is not None and getattr(state_snapshot, "scenario", "") == "uaf":
        ux = getattr(state_snapshot, "uaf_extra", None) or {}
        tab_levels: list[int | None] | None = None
        color_totals: dict[str, int | None] | None = None
        for tsum in tabs_copy.values():
            uinfo = tsum.get("uaf")
            if isinstance(uinfo, dict):
                if tab_levels is None and isinstance(uinfo.get("tab_sport_levels"), list):
                    tab_levels = list(uinfo["tab_sport_levels"])
                if color_totals is None and isinstance(uinfo.get("color_level_totals"), dict):
                    color_totals = dict(uinfo["color_level_totals"])
        if color_totals is None and isinstance(ux.get("uaf_levels"), dict):
            lv_map = ux["uaf_levels"]
            color_totals = {
                c: (int(sum(int(x) for x in lv_map[c])) if isinstance(lv_map.get(c), list) else None)
                for c in ("blue", "red", "yellow")
            }
        uaf_summary = {
            "turn_facility_colors": list(ux.get("turn_facility_colors") or []),
            "tab_sport_levels": tab_levels,
            "consultations_left": ux.get("consultations_left"),
            "heat_counters": dict(ux.get("heat_counters") or {}),
            "color_level_totals": color_totals,
            "last_turn_not_train": bool(ux.get("last_turn_not_train", False)),
            "last_detail_sync_turn": ux.get("_last_detail_sync_turn"),
            "uaf_levels": ux.get("uaf_levels"),
        }

    return {
        "tabs": tabs_copy,
        "uaf_summary": uaf_summary,
    }


def summarize_formation_result(
    result: Any,
    *,
    applied_to_config: bool = False,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Convert a ``FormationParseResult`` into a compact JSONL payload dict."""
    slots_out: list[dict[str, Any]] = []
    for c in getattr(result, "cards", None) or []:
        slots_out.append(
            {
                "slot_index": int(getattr(c, "slot_index", 0)),
                "card_type": str(getattr(c, "card_type_key", "")),
                "card_type_id": int(getattr(c, "card_type_id", -1)),
                "lb": int(getattr(c, "lb", 0)),
                "is_borrowed": bool(getattr(c, "is_friend_borrow", False)),
                "card_id": int(c.matched_card_id) if getattr(c, "matched_card_id", None) is not None else None,
                "cn_name": str(getattr(c, "matched_card_name", "") or ""),
                "match_source": str(getattr(c, "match_source", "unmatched")),
                "match_score": round(float(getattr(c, "match_score", 0.0)), 4),
            }
        )
    warn_list = list(warnings) if warnings is not None else []
    if not getattr(result, "is_formation_page", False):
        msg = str(getattr(result, "message", "") or "")
        if msg and msg not in warn_list:
            warn_list.append(msg)
    elif getattr(result, "uma_id", None) is None:
        warn_list.append("uma_unmatched")
    unmatched = [s["slot_index"] for s in slots_out if s["card_id"] is None]
    if unmatched:
        warn_list.append(f"unmatched_slots:{unmatched}")
    return {
        "is_formation_page": bool(getattr(result, "is_formation_page", False)),
        "uma_id": int(result.uma_id) if getattr(result, "uma_id", None) is not None else None,
        "uma_name_raw": str(getattr(result, "uma_name_raw", "") or ""),
        "uma_stars": int(result.uma_stars) if getattr(result, "uma_stars", None) is not None else None,
        "matched_card_count": int(getattr(result, "matched_card_count", 0)),
        "slots": slots_out,
        "applied_to_config": bool(applied_to_config),
        "warnings": warn_list,
        "message": str(getattr(result, "message", "") or ""),
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.name
    return str(obj)


class DiagnosticLogger:
    """Thread-safe silent JSONL turn logger with in-memory latest-frame cache & zip exporter."""

    def __init__(
        self,
        logs_dir: str | Path | None = None,
        *,
        app_version: str = __version__,
        max_run_logs: int = MAX_RUN_LOGS,
        max_diag_zips: int = MAX_DIAG_ZIPS,
        max_total_bytes: int = MAX_LOGS_TOTAL_BYTES,
    ) -> None:
        self._explicit_logs_dir = Path(logs_dir) if logs_dir is not None else None
        self.app_version = str(app_version)
        self.max_run_logs = max(1, int(max_run_logs))
        self.max_diag_zips = max(1, int(max_diag_zips))
        self.max_total_bytes = max(1024, int(max_total_bytes))

        self._lock = threading.RLock()
        self._active_log_path: Path | None = None
        self._active_scenario: str | None = None
        self._active_uma_id: int | None = None
        self._last_turn: int | None = None
        self._active_line_count = 0

        # Strictly in-memory latest scan frame buffers (zero disk writes during normal play).
        self._train_frames_jpg: dict[str, bytes] = {}
        self._formation_frame_jpg: bytes | None = None

    @property
    def logs_dir(self) -> Path:
        return self._explicit_logs_dir if self._explicit_logs_dir is not None else get_logs_dir()

    @property
    def active_log_path(self) -> Path | None:
        with self._lock:
            return self._active_log_path

    def buffered_frame_names(self) -> list[str]:
        with self._lock:
            names = [f"train_{tab}.jpg" for tab in self._train_frames_jpg]
            if self._formation_frame_jpg is not None:
                names.append("formation.jpg")
            return names

    def reset(self) -> None:
        """Start a fresh run log on the next event (does not delete prior logs)."""
        with self._lock:
            self._active_log_path = None
            self._active_scenario = None
            self._active_uma_id = None
            self._last_turn = None
            self._active_line_count = 0

    def store_training_frames(self, frames: dict[str, Any], *, replace: bool = True) -> None:
        """Cache latest training scan frames (<=5 tabs) purely in memory as JPEG Q=92 bytes."""
        try:
            encoded: dict[str, bytes] = {}
            for tab, frame in (frames or {}).items():
                if not tab:
                    continue
                jb = _encode_frame_jpeg(frame)
                if jb is not None:
                    encoded[str(tab)] = jb
            with self._lock:
                if replace:
                    self._train_frames_jpg = {}
                for tab, jb in encoded.items():
                    if tab in self._train_frames_jpg:
                        self._train_frames_jpg[tab] = jb
                    elif len(self._train_frames_jpg) < MAX_TRAIN_FRAMES:
                        self._train_frames_jpg[tab] = jb
                    else:
                        oldest_key = next(iter(self._train_frames_jpg))
                        del self._train_frames_jpg[oldest_key]
                        self._train_frames_jpg[tab] = jb
        except Exception:
            pass

    def store_formation_frame(self, frame: Any) -> None:
        """Cache the latest formation scan frame purely in memory as JPEG Q=92 bytes."""
        try:
            jb = _encode_frame_jpeg(frame)
            if jb is not None:
                with self._lock:
                    self._formation_frame_jpg = jb
        except Exception:
            pass

    def _should_rotate_locked(self, scenario: str, uma_id: int | None, turn: int | None) -> bool:
        if self._active_log_path is None:
            return True
        if self._active_scenario is not None and scenario != self._active_scenario:
            return True
        if uma_id is not None and self._active_uma_id is not None and int(uma_id) != int(self._active_uma_id):
            return True
        if turn is not None and self._last_turn is not None and int(turn) < int(self._last_turn):
            return True
        return False

    def _allocate_run_log_locked(self, scenario: str, uma_id: int | None) -> Path:
        ldir = self.logs_dir
        ldir.mkdir(parents=True, exist_ok=True)
        sc_tok = _safe_filename_token(scenario, "uaf")
        uma_tok = _safe_filename_token(uma_id, "0")
        stem = f"run_{_stamp_now()}_{sc_tok}_{uma_tok}"
        cand = ldir / f"{stem}.jsonl"
        suffix = 1
        while cand.exists():
            cand = ldir / f"{stem}_{suffix}.jsonl"
            suffix += 1
        self._active_log_path = cand
        self._active_scenario = scenario
        self._active_uma_id = int(uma_id) if uma_id is not None else None
        self._last_turn = None
        self._active_line_count = 0
        return cand

    def _enforce_retention_locked(self) -> None:
        ldir = self.logs_dir
        if not ldir.is_dir():
            return
        active = self._active_log_path.resolve() if self._active_log_path is not None else None

        def _sorted_files(pattern: str) -> list[Path]:
            items = [p for p in ldir.glob(pattern) if p.is_file()]
            items.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
            return items

        run_files = _sorted_files("run_*.jsonl")
        for old in run_files[self.max_run_logs :]:
            if active is not None and old.resolve() == active:
                continue
            try:
                old.unlink()
            except OSError:
                pass

        zip_files = _sorted_files("diag_*.zip")
        for old in zip_files[self.max_diag_zips :]:
            try:
                old.unlink()
            except OSError:
                pass

        # Total size cap across managed run_*.jsonl and diag_*.zip (never delete active run log).
        managed = [
            p
            for p in list(ldir.glob("run_*.jsonl")) + list(ldir.glob("diag_*.zip"))
            if p.is_file()
        ]
        total = 0
        for p in managed:
            try:
                total += p.stat().st_size
            except OSError:
                pass
        if total <= self.max_total_bytes:
            return
        managed.sort(key=lambda p: (p.stat().st_mtime, p.name))
        for p in managed:
            if total <= self.max_total_bytes:
                break
            if active is not None and p.resolve() == active:
                continue
            try:
                sz = p.stat().st_size
                p.unlink()
                total -= sz
            except OSError:
                pass

    def _append_record(
        self,
        *,
        event: str,
        scenario: str,
        payload: dict[str, Any],
        uma_id: int | None = None,
        turn: int | None = None,
    ) -> Path | None:
        try:
            with self._lock:
                rotated = self._should_rotate_locked(scenario, uma_id, turn)
                if rotated:
                    path = self._allocate_run_log_locked(scenario, uma_id)
                else:
                    assert self._active_log_path is not None
                    path = self._active_log_path
                    if self._active_uma_id is None and uma_id is not None:
                        self._active_uma_id = int(uma_id)

                rec: dict[str, Any] = {
                    "schema_version": SCHEMA_VERSION,
                    "ts": _iso_now(),
                    "event": str(event),
                    "app_version": self.app_version,
                    "scenario": str(scenario),
                }
                rec.update(payload)
                line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), default=_json_default) + "\n"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                self._active_line_count += 1
                if turn is not None:
                    self._last_turn = int(turn)
                if rotated:
                    self._enforce_retention_locked()
                return path
        except Exception:
            return None

    def log_infer(
        self,
        *,
        scenario: str,
        uma_id: int | None,
        turn: int | None,
        meta: dict[str, Any],
        scan_diag: dict[str, Any],
        engine_request: dict[str, Any] | None,
        engine_response: dict[str, Any] | None,
        error: str = "",
    ) -> Path | None:
        """Append one ``infer`` JSONL record containing the exact 1:1 engine request & response."""
        return self._append_record(
            event="infer",
            scenario=scenario,
            uma_id=uma_id,
            turn=turn,
            payload={
                "meta": dict(meta),
                "scan_diag": dict(scan_diag),
                "engine_request": engine_request,
                "engine_response": engine_response,
                "error": str(error) if error else None,
            },
        )

    def log_formation_scan(
        self,
        *,
        scenario: str,
        result: Any,
        applied_to_config: bool = False,
        warnings: list[str] | None = None,
    ) -> Path | None:
        """Append one ``formation_scan`` JSONL record."""
        body = summarize_formation_result(
            result,
            applied_to_config=applied_to_config,
            warnings=warnings,
        )
        return self._append_record(
            event="formation_scan",
            scenario=scenario,
            uma_id=body.get("uma_id"),
            turn=None,
            payload=body,
        )

    def log_deck_apply(
        self,
        *,
        scenario: str,
        uma_id: int,
        uma_stars: int,
        goal_key: str,
        course: str,
        active_preset_name: str,
        old_card_ids: list[int],
        new_cards: list[dict[str, Any]],
        turn: int | None = None,
    ) -> Path | None:
        """Append one ``deck_apply`` JSONL record."""
        return self._append_record(
            event="deck_apply",
            scenario=scenario,
            uma_id=uma_id,
            turn=turn,
            payload={
                "uma_id": int(uma_id),
                "uma_stars": int(uma_stars),
                "goal_key": str(goal_key),
                "course": str(course),
                "active_preset_name": str(active_preset_name or ""),
                "old_card_ids": [int(x) for x in old_card_ids],
                "new_cards": [
                    {"card_id": int(c["card_id"]), "lb": int(c.get("lb", 4))}
                    for c in new_cards
                ],
            },
        )

    def log_manual_override(
        self,
        *,
        scenario: str,
        source: str,
        overrides: dict[str, Any],
        uma_id: int | None = None,
        turn: int | None = None,
    ) -> Path | None:
        """Append one ``manual_override`` JSONL record."""
        return self._append_record(
            event="manual_override",
            scenario=scenario,
            uma_id=uma_id,
            turn=turn,
            payload={
                "source": str(source),
                "overrides": dict(overrides or {}),
                "turn": int(turn) if turn is not None else None,
            },
        )

    def export_diagnostic_bundle(
        self,
        session_cfg: Any,
        *,
        state_snapshot: Any | None = None,
        out_path: str | Path | None = None,
    ) -> Path:
        """Write a shareable ``diag_*.zip`` bundle containing log, sanitized config, frames, and README."""
        with self._lock:
            ldir = self.logs_dir
            ldir.mkdir(parents=True, exist_ok=True)
            scenario = str(
                getattr(state_snapshot, "scenario", None)
                or self._active_scenario
                or getattr(session_cfg, "scenario", None)
                or "uaf"
            )
            uma_id = getattr(state_snapshot, "uma_id", None)
            if uma_id is None:
                uma_id = self._active_uma_id
            if uma_id is None:
                uma_id = getattr(session_cfg, "uma_id", None)
            uma_name = str(getattr(state_snapshot, "uma_name", "") or "")
            turn = getattr(state_snapshot, "turn", None)
            if turn is None:
                turn = self._last_turn
            turn_tok = _safe_filename_token(turn if turn is not None else 0, "0")
            sc_tok = _safe_filename_token(scenario, "uaf")

            if out_path is not None:
                zip_path = Path(out_path)
                zip_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                stem = f"diag_{_stamp_now()}_{sc_tok}_T{turn_tok}"
                zip_path = ldir / f"{stem}.zip"
                suffix = 1
                while zip_path.exists():
                    zip_path = ldir / f"{stem}_{suffix}.zip"
                    suffix += 1

            log_path = self._active_log_path
            log_bytes: bytes | None = None
            log_name = ""
            log_lines = 0
            if log_path is not None and log_path.is_file():
                log_bytes = log_path.read_bytes()
                log_name = log_path.name
                log_lines = sum(1 for ln in log_bytes.splitlines() if ln.strip())

            snapshot_dict = sanitize_session_snapshot(session_cfg)
            snapshot_bytes = (
                json.dumps(snapshot_dict, ensure_ascii=False, indent=2, default=_json_default) + "\n"
            ).encode("utf-8")

            frame_items: list[tuple[str, bytes]] = []
            for tab, jb in self._train_frames_jpg.items():
                safe_tab = _safe_filename_token(tab, "tab")
                frame_items.append((f"frames/train_{safe_tab}.jpg", jb))
            if self._formation_frame_jpg is not None:
                frame_items.append(("frames/formation.jpg", self._formation_frame_jpg))

            readme_lines = [
                f"UmaTools AI Diagnostic Bundle",
                f"generated_at: {_iso_now()}",
                f"app_version: {self.app_version}",
                f"scenario: {scenario}",
                f"uma_id: {uma_id if uma_id is not None else ''}",
                f"uma_name: {uma_name}",
                f"turn: {turn if turn is not None else ''}",
                f"log_file: {log_name or '(none)'}",
                f"log_lines: {log_lines}",
                f"frame_count: {len(frame_items)}",
                f"frames: {', '.join(name for name, _ in frame_items) if frame_items else '(none)'}",
            ]
            readme_bytes = ("\n".join(readme_lines) + "\n").encode("utf-8")

            with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                if log_bytes is not None and log_name:
                    zf.writestr(log_name, log_bytes)
                zf.writestr("session_snapshot.json", snapshot_bytes)
                for arcname, jb in frame_items:
                    zf.writestr(arcname, jb)
                zf.writestr("README.txt", readme_bytes)

            self._enforce_retention_locked()
            return zip_path
