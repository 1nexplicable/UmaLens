"""Headless slot/digit dataset extractor and PySide6 tiled grid reviewer (Vision v2.2).

Designed for rapid Day-1 UAF labeling (Step 2.2 & 2.3):

1. ``--extract`` (headless): scans ``.gemini/vision_data/raw/<scenario>/`` (grouped by
   ``run_id`` subfolder or filename session prefix), filters training frames, crops 5 slots
   per frame using ``extract_slot_crops()`` (``SLOT_ENVELOPE_OFFSET = (-50, -54, +58, +54)``
   and ``cx/cy_start/cy_step`` from the scenario layout JSON), pre-labels with heuristic
   ``PortraitMatcher``, writes crops + ``labels.json`` strictly under
   ``.gemini/vision_data/slots/<scenario>/``, and prints run counts + split preview.
2. ``--extract-digits`` (headless): slices real digit boxes (stats/caps/skill_pt/deltas/
   fail_rate + scenario extras) from raw frames, pre-labels high-confidence (``>= 0.95``)
   crops with RapidOCR, and saves to ``.gemini/vision_data/real_digits/<scenario>/`` in the
   exact ``labels.jsonl`` format ``train_digit_net.py --real-dir`` expects.
3. Default PySide6 Grid Reviewer UI (``--labels <path>``): fast tiled grid of ``96x96``
   slot crops with filters (``all / unreviewed / rainbow / no_rainbow / npc / hint / bond``),
   one-click & hotkey toggles (``occupied``, ``entity_type``, ``has_rainbow``,
   ``bond_level 0..5``, ``has_hint``, ``is_hard_flash``), instant JSON save, and run-level
   train/val split summary.

Safety: all extracted crops and manifests default strictly under ``.gemini/vision_data/``
(never committed into git).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import unicodedata
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VISION_DATA_ROOT = REPO_ROOT / ".gemini" / "vision_data"
RAW_DEFAULT_ROOT = VISION_DATA_ROOT / "raw"
SLOTS_DEFAULT_ROOT = VISION_DATA_ROOT / "slots"
REAL_DIGITS_DEFAULT_ROOT = VISION_DATA_ROOT / "real_digits"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _load_slot_net_mod() -> Any:
    name = "_uma_core_slot_net"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO_ROOT / "client" / "vision" / "core" / "slot_net.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_sn = _load_slot_net_mod()
ENTITY_TYPES: tuple[str, ...] = _sn.ENTITY_TYPES
NPC_ENTITY_TYPES: frozenset[str] = _sn.NPC_ENTITY_TYPES
extract_slot_crops = _sn.extract_slot_crops


def _infer_run_id(frame_path: Path, raw_dir: Path) -> str:
    rel = frame_path.relative_to(raw_dir)
    if len(rel.parts) >= 2:
        # Subfolder name (e.g. run_20261223_120000, sess_01, run_01)
        return rel.parts[0]
    stem = frame_path.stem
    m = re.match(r"^(run[_-]?\d+(?:[_-]\d+)?|sess[_-]?\d+|\d{8}[_-]\d{4,6})", stem, re.IGNORECASE)
    if m:
        return m.group(1)
    # Match flat collector filenames like "uaf_20261223_153045_123_00001"
    m_flat = re.match(r"^([a-z0-9]+_\d{8}_\d{6})", stem, re.IGNORECASE)
    if m_flat:
        return m_flat.group(1)
    m_date = re.match(r"^([a-z0-9]+_\d{8})", stem, re.IGNORECASE)
    if m_date:
        return m_date.group(1)
    if "_" in stem:
        return stem.split("_", 1)[0]
    return "run_default"


def _iter_raw_images(raw_dir: Path) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    if not raw_dir.is_dir():
        return items
    for p in sorted(raw_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            items.append((_infer_run_id(p, raw_dir), p))
    return items


_TRAINING_NAMES: tuple[str, ...] = ("speed", "stamina", "power", "guts", "wit")


def _classify_extract_frame(
    img: Image.Image,
    layout: dict[str, Any],
    scenario: str,
    ocr: Any | None = None,
) -> tuple[str, str | None]:
    """Classify a raw frame using ``FastPageGate`` + scenario plugin (0 OCR on calibrated UAF).

    Preserves compatibility with minimal synthetic test layouts (lacking ``header.energy_bar``)
    when ``ocr is None`` and ``scenario != "uaf"``.
    """
    from client.vision.common_parser import _detect_selected_tab_by_chevron
    from client.vision.core.page_gate import FastPageGate, _energy_bar_presence
    from client.vision.scenarios import get_scenario_plugin

    plugin = get_scenario_plugin(scenario)
    gate = FastPageGate().classify(img, layout, ocr=ocr, plugin=plugin)
    if gate.page_type != "unknown":
        return (gate.page_type, gate.selected_tab)

    if ocr is None and scenario != "uaf" and "training" in layout:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if _energy_bar_presence(arr, layout) < 0.15:
            chev_tab = _detect_selected_tab_by_chevron(img, layout["training"])
            if chev_tab is not None:
                return ("training", chev_tab)
    return (gate.page_type, gate.selected_tab)


def _is_training_frame(
    img: Image.Image,
    layout: dict[str, Any],
    ocr: Any | None = None,
    scenario: str | None = None,
) -> bool:
    """Fast check for training frames via ``FastPageGate`` + scenario plugin."""
    scen = str(scenario or layout.get("scenario") or "ura")
    page_type, _sel = _classify_extract_frame(img, layout, scen, ocr=ocr)
    return page_type == "training"


def _is_uaf_detail_modal_frame(img: Image.Image, layout: dict[str, Any], ocr: Any | None = None) -> bool:
    """Return True only when ``FastPageGate`` / ``modal_anchor`` matches a UAF sport-levels modal."""
    import cv2
    from client.vision.core.page_gate import FastPageGate
    from client.vision.scenarios import get_scenario_plugin

    if not bool(layout.get("calibrated", False)) or "uaf_detail_grid" not in layout:
        return False
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gate = FastPageGate().classify(arr, layout, ocr=ocr, plugin=get_scenario_plugin("uaf"))
    if gate.page_type == "uaf_detail":
        return True
    # Only fall through to bare modal_anchor check on uniform synthetic mock frames (never real detail/formation/consult).
    is_synthetic_modal = (
        gate.page_type == "transition"
        or (ocr is None and gate.page_type == "detail" and arr.shape[0] >= 1100 and float(arr[120:1100, :].std()) < 5.0)
    )
    if not is_synthetic_modal:
        return False

    anchor = (layout.get("uaf_detail_grid") or {}).get("modal_anchor")
    if not anchor or len(anchor) != 4:
        return False
    x0, y0, x1, y1 = [int(v) for v in anchor]
    patch = arr[max(0, y0) : min(arr.shape[0], y1), max(0, x0) : min(arr.shape[1], x1)]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    green_hdr = float(((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 78) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 100)).mean())
    white_hdr = float(((hsv[:, :, 1] < 35) & (hsv[:, :, 2] >= 225)).mean())
    if green_hdr < 0.40 and white_hdr < 0.50:
        return False
    if ocr is not None:
        try:
            title = str(ocr.read_line(Image.fromarray(patch)) or "").replace(" ", "")
        except Exception:
            return False
        if any(bad in title for bad in ("编成", "协助卡", "支援卡", "优俊少女详情", "商量")):
            return False
        return any(k in title for k in ("竞技", "运动", "等级", "UAF", "项目"))
    return green_hdr >= 0.45


def _slot_column_signature(img: Image.Image, layout: dict[str, Any]) -> tuple[np.ndarray, float, list[np.ndarray]] | None:
    """Compute a compact ``54x280`` grayscale signature over the right-side 5-slot column."""
    import cv2

    pcfg = (layout.get("training") or {}).get("portraits")
    if not isinstance(pcfg, dict):
        return None
    cx = int(pcfg["cx"])
    cy_start = int(pcfg["cy_start"])
    cy_step = int(pcfg["cy_step"])
    max_slots = max(1, int(pcfg.get("max_slots", 5)))
    dx0, dy0, dx1, dy1 = (int(v) for v in _sn.SLOT_ENVELOPE_OFFSET)
    x0 = max(0, cx + dx0)
    y0 = max(0, cy_start + dy0)
    x1 = min(img.width, cx + dx1)
    y1 = min(img.height, cy_start + (max_slots - 1) * cy_step + dy1)
    if x1 <= x0 or y1 <= y0:
        return None
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    col_gray = cv2.cvtColor(arr[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    sig = cv2.resize(col_gray, (54, 280), interpolation=cv2.INTER_AREA)
    p95_val = float(np.percentile(sig, 95))
    bands = [b for b in np.array_split(sig, max_slots, axis=0) if b.size > 0]
    return (sig, p95_val, bands)


def _is_duplicate_slot_column(
    sig: tuple[np.ndarray, float, list[np.ndarray]],
    history: Sequence[tuple[np.ndarray, float, list[np.ndarray]]],
    dedupe_slot_mad: float,
    *,
    flash_p95_delta: float = 6.0,
    flash_patch_mad: float = 3.5,
) -> bool:
    """Return True only for genuinely static repeat slot columns (preserves rainbow flashes)."""
    cur_img, cur_p95, cur_bands = sig
    cur_f = cur_img.astype(np.float32)
    cur_bands_f = [b.astype(np.float32) for b in cur_bands]
    for prev_img, prev_p95, prev_bands in history:
        slot_mad = float(np.abs(cur_f - prev_img.astype(np.float32)).mean())
        if slot_mad >= dedupe_slot_mad:
            continue
        if abs(cur_p95 - prev_p95) >= flash_p95_delta:
            continue
        max_patch_mad = max(
            (float(np.abs(cb - pb.astype(np.float32)).mean()) for cb, pb in zip(cur_bands_f, prev_bands)),
            default=0.0,
        )
        if max_patch_mad >= flash_patch_mad:
            continue
        return True
    return False


def _run_split_preview(records: Sequence[dict[str, Any]], val_frac: float = 0.25) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for r in records:
        rid = str(r.get("run_id") or "run_default")
        counts[rid] = counts.get(rid, 0) + 1
    run_ids = sorted(counts)
    if len(run_ids) >= 2:
        n_val = max(1, min(len(run_ids) - 1, int(round(len(run_ids) * val_frac))))
        val_runs = run_ids[-n_val:]
        train_runs = run_ids[:-n_val]
    else:
        train_runs = run_ids
        val_runs = []
    return {
        "run_counts": counts,
        "train_runs": train_runs,
        "val_runs": val_runs,
        "train_slots": sum(counts[r] for r in train_runs),
        "val_slots": sum(counts[r] for r in val_runs),
    }


def extract_slots_dataset(
    scenario: str,
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    *,
    layout: dict[str, Any] | None = None,
    use_ocr_filter: bool = False,
    val_frac: float = 0.25,
    dedupe_slot_mad: float = 1.8,
    dedupe_window: int = 32,
) -> dict[str, Any]:
    """Headlessly crop 5 slots/frame from raw frames and write pre-labeled ``labels.json``."""
    from client.device.capture import normalize_to_canvas
    from client.vision.common_parser import load_layout_for_scenario
    from client.vision.ocr import OcrEngine
    from client.vision.portrait_matcher import PortraitMatcher

    raw_root = Path(raw_dir) if raw_dir is not None else (RAW_DEFAULT_ROOT / scenario)
    out_root = Path(out_dir) if out_dir is not None else (SLOTS_DEFAULT_ROOT / scenario)
    crops_dir = out_root / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    cfg = layout if layout is not None else load_layout_for_scenario(scenario)
    matcher = PortraitMatcher(cache_enabled=False)
    ocr = OcrEngine() if use_ocr_filter else None

    records: list[dict[str, Any]] = []
    page_type_counts: dict[str, int] = {}
    seen_by_run: dict[str, deque[tuple[np.ndarray, float, list[np.ndarray]]]] = {}
    raw_frames = 0
    training_frames = 0
    skipped_duplicates = 0
    frames_used = 0
    for run_id, fpath in _iter_raw_images(raw_root):
        raw_frames += 1
        img = normalize_to_canvas(Image.open(fpath).convert("RGB"))
        page_type, _sel = _classify_extract_frame(img, cfg, scenario, ocr=ocr)
        page_type_counts[page_type] = page_type_counts.get(page_type, 0) + 1
        if page_type != "training":
            continue
        training_frames += 1
        if float(dedupe_slot_mad) > 0.0:
            sig = _slot_column_signature(img, cfg)
            if sig is not None:
                hist = seen_by_run.setdefault(run_id, deque(maxlen=max(1, int(dedupe_window))))
                if _is_duplicate_slot_column(sig, hist, float(dedupe_slot_mad)):
                    skipped_duplicates += 1
                    continue
                hist.append(sig)
        frames_used += 1
        extracted = extract_slot_crops(img, cfg)
        heuristic = {s.slot_index: s for s in matcher.analyze_slots(img, cfg, update_cache=False)}
        for slot_idx, bbox, crop_96 in extracted:
            rel_name = f"crops/{run_id}_{fpath.stem}_s{slot_idx}.png"
            Image.fromarray(crop_96).save(out_root / rel_name)
            hs = heuristic.get(slot_idx)
            if hs is not None and hs.occupied:
                ent = hs.npc_role if hs.is_npc else (hs.card_type or "speed")
                if ent not in ENTITY_TYPES:
                    ent = "rival_npc" if hs.is_npc else "speed"
                rec = {
                    "image": rel_name,
                    "run_id": run_id,
                    "frame_name": fpath.name,
                    "slot_index": int(slot_idx),
                    "bbox": list(bbox),
                    "occupied": True,
                    "entity_type": ent,
                    "has_rainbow": bool(hs.has_rainbow) and (ent not in NPC_ENTITY_TYPES),
                    "bond_level": int(max(0, min(5, hs.bond_bars))),
                    "has_hint": bool(hs.has_hint),
                    "is_hard_flash": False,
                    "reviewed": False,
                }
            else:
                rec = {
                    "image": rel_name,
                    "run_id": run_id,
                    "frame_name": fpath.name,
                    "slot_index": int(slot_idx),
                    "bbox": list(bbox),
                    "occupied": False,
                    "entity_type": "speed",
                    "has_rainbow": False,
                    "bond_level": 0,
                    "has_hint": False,
                    "is_hard_flash": False,
                    "reviewed": False,
                }
            records.append(rec)

    split_info = _run_split_preview(records, val_frac=val_frac)
    payload = {
        "schema_version": "1.0",
        "scenario": scenario,
        "raw_frames": raw_frames,
        "training_frames": training_frames,
        "skipped_duplicates": skipped_duplicates,
        "frames_used": frames_used,
        "slots_written": len(records),
        "page_type_counts": page_type_counts,
        "dedupe_slot_mad": float(dedupe_slot_mad),
        "split_preview": split_info,
        "records": records,
    }
    labels_path = out_root / "labels.json"
    labels_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "labels_path": str(labels_path),
        "raw_frames": raw_frames,
        "training_frames": training_frames,
        "skipped_duplicates": skipped_duplicates,
        "frames_used": frames_used,
        "slots_written": len(records),
        "page_type_counts": page_type_counts,
        "split_preview": split_info,
    }


def _collect_digit_boxes(
    cfg: dict[str, Any],
    scenario: str,
    *,
    selected_tab: str | None = None,
    include_stats: bool = True,
    include_training: bool = True,
    include_uaf_detail: bool = False,
) -> list[tuple[str, str, list[int]]]:
    boxes: list[tuple[str, str, list[int]]] = []
    if include_stats:
        sb = cfg.get("stats_bar", {})
        for i, b in enumerate(sb.get("stat_values", [])):
            boxes.append((f"stat{i}", "stat", [int(v) for v in b]))
        for i, b in enumerate(sb.get("stat_caps", [])):
            boxes.append((f"cap{i}", "cap", [int(v) for v in b]))
        if "skill_pt" in sb:
            boxes.append(("skill_pt", "skill_pt", [int(v) for v in sb["skill_pt"]]))
    if include_training:
        t = cfg.get("training", {})
        for i, b in enumerate(t.get("deltas", [])):
            boxes.append((f"delta{i}", "delta", [int(v) for v in b]))
        for i, b in enumerate(t.get("bonus_deltas", [])):
            boxes.append((f"bonus{i}", "delta", [int(v) for v in b]))
        for i, b in enumerate(t.get("star_deltas", [])):
            boxes.append((f"star{i}", "delta", [int(v) for v in b]))
        by_tab = t.get("fail_rate_by_tab")
        if selected_tab and isinstance(by_tab, dict) and selected_tab in by_tab:
            boxes.append(("fail_rate", "fail_rate", [int(v) for v in by_tab[selected_tab]]))
        elif "fail_rate" in t:
            boxes.append(("fail_rate", "fail_rate", [int(v) for v in t["fail_rate"]]))
        if scenario == "uaf" and bool(cfg.get("calibrated", False)):
            ut = cfg.get("uaf_training", {})
            btn_boxes = ut.get("button_level_boxes")
            if isinstance(btn_boxes, list) and len(btn_boxes) == 5:
                for idx, bdict in enumerate(btn_boxes):
                    if not isinstance(bdict, dict):
                        continue
                    key = "raised" if (selected_tab == _TRAINING_NAMES[idx] and "raised" in bdict) else "normal"
                    box = bdict.get(key) or bdict.get("normal") or bdict.get("raised")
                    if box and len(box) == 4:
                        boxes.append((f"uaf_btn_lv{idx}", "uaf_level", [int(v) for v in box]))
            elif "sport_level_badge" in ut:
                boxes.append(("uaf_lv", "uaf_level", [int(v) for v in ut["sport_level_badge"]]))
            if "consultations_left_box" in ut:
                boxes.append(("uaf_consult", "uaf_consult", [int(v) for v in ut["consultations_left_box"]]))
    if include_uaf_detail and scenario == "uaf" and bool(cfg.get("calibrated", False)):
        mat = cfg.get("uaf_detail_grid", {}).get("sport_levels_matrix", {})
        for color, row in mat.items():
            for idx, b in enumerate(row):
                boxes.append((f"uaf_{color}_{idx}", "uaf_level", [int(v) for v in b]))
    return boxes


def _clean_digit_label(text: str, field_kind: str) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    s = s.replace(",", "").replace("，", "").replace("＋", "+").replace("％", "%").replace("／", "/").strip()
    if field_kind == "uaf_level":
        s = re.sub(r"^(?:lv|等级)\s*", "", s, flags=re.IGNORECASE).strip()
        m = re.search(r"\d{1,3}", s)
    elif field_kind == "uaf_consult":
        m = re.search(r"\d{1,2}", s)
    elif field_kind == "delta":
        m = re.search(r"\+?\d{1,3}", s)
    elif field_kind == "fail_rate":
        m = re.search(r"\d{1,3}%?", s)
    elif field_kind == "cap":
        m = re.search(r"/?\d{3,4}", s)
    else:
        m = re.search(r"\d{1,4}", s)
    return m.group(0) if m else ""


def extract_digits_dataset(
    scenario: str,
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    *,
    layout: dict[str, Any] | None = None,
    ocr: Any | None = None,
    min_ocr_conf: float = 0.95,
    use_ocr_filter: bool = False,
    include_uaf_detail: bool = False,
) -> dict[str, Any]:
    """Slice real digit crops from training frames and pre-label high-conf boxes into ``labels.jsonl``.

    Non-training frames (home/event/transition/detail) are skipped for ``training.*`` boxes so
    mixed raw capture directories never pollute ``real_digits`` or waste RapidOCR calls.
    ``uaf_detail_grid`` boxes are only sliced when ``include_uaf_detail=True`` AND the frame is
    classified as ``uaf_detail``.
    """
    import cv2
    from client.device.capture import normalize_to_canvas
    from client.vision.common_parser import _has_uaf_bonus_pill, load_layout_for_scenario
    from client.vision.core.digit_net import is_empty_digit_crop, is_max_label_crop, validate_digit_value
    from client.vision.core.pipeline import _has_active_base_delta
    from client.vision.ocr import OcrEngine
    from client.vision.scenarios.uaf_plugin import _prepare_consult_badge_crops

    raw_root = Path(raw_dir) if raw_dir is not None else (RAW_DEFAULT_ROOT / scenario)
    out_root = Path(out_dir) if out_dir is not None else (REAL_DIGITS_DEFAULT_ROOT / scenario)
    crops_dir = out_root / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    cfg = layout if layout is not None else load_layout_for_scenario(scenario)
    engine = ocr if ocr is not None else OcrEngine()
    detail_boxes = (
        _collect_digit_boxes(cfg, scenario, include_stats=False, include_training=False, include_uaf_detail=True)
        if include_uaf_detail
        else []
    )
    has_uaf_pink_consult = (
        scenario == "uaf"
        and bool(cfg.get("calibrated", False))
        and isinstance((cfg.get("uaf_training") or {}).get("button_level_boxes"), list)
    )
    btn_boxes_cfg = (cfg.get("uaf_training") or {}).get("button_level_boxes") if has_uaf_pink_consult else None

    kept_records: list[dict[str, Any]] = []
    review_records: list[dict[str, Any]] = []
    page_type_counts: dict[str, int] = {}
    frames_used = 0
    lv_strict_re = re.compile(r"Lv\s*\d+")
    for run_id, fpath in _iter_raw_images(raw_root):
        img = normalize_to_canvas(Image.open(fpath).convert("RGB"))
        arr_rgb = np.asarray(img, dtype=np.uint8)
        page_type, selected_tab = _classify_extract_frame(
            img, cfg, scenario, ocr=engine if use_ocr_filter else None
        )
        page_type_counts[page_type] = page_type_counts.get(page_type, 0) + 1
        linked_map: dict[str, list[int]] = {}
        if page_type == "training":
            box_defs = _collect_digit_boxes(
                cfg,
                scenario,
                selected_tab=selected_tab,
                include_stats=True,
                include_training=True,
                include_uaf_detail=False,
            )
            if isinstance(btn_boxes_cfg, list) and len(btn_boxes_cfg) == 5:
                for idx, bdict in enumerate(btn_boxes_cfg):
                    if (
                        isinstance(bdict, dict)
                        and selected_tab != _TRAINING_NAMES[idx]
                        and isinstance(bdict.get("linked"), list)
                        and len(bdict["linked"]) == 4
                    ):
                        linked_map[f"uaf_btn_lv{idx}"] = [int(v) for v in bdict["linked"]]
        elif detail_boxes and (
            page_type == "uaf_detail"
            or (
                page_type == "transition"
                and _is_uaf_detail_modal_frame(img, cfg, ocr=engine if use_ocr_filter else None)
            )
        ):
            box_defs = detail_boxes
        else:
            continue
        frames_used += 1
        for bname, kind, box in box_defs:
            x0, y0, x1, y1 = box
            crop = img.crop((max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1)))
            save_crop = crop
            ocr_upscale = 2.0
            consult_raw_fallback: Image.Image | None = None
            if bname.startswith("delta"):
                if not _has_active_base_delta(arr_rgb, box):
                    continue
            elif bname.startswith("bonus"):
                if not _has_uaf_bonus_pill(crop):
                    continue
            elif bname == "uaf_consult" and has_uaf_pink_consult:
                c_arr = np.asarray(crop, dtype=np.uint8)
                prepared = _prepare_consult_badge_crops(c_arr)
                if prepared is None:
                    continue
                raw_crop, ocr_crop = prepared
                crop = ocr_crop
                save_crop = raw_crop
                ocr_upscale = 3.0
                if ocr_crop is not raw_crop:
                    consult_raw_fallback = raw_crop
            elif is_empty_digit_crop(crop) or is_max_label_crop(crop):
                continue

            raw_txt, conf = engine.read_line_with_score(crop, upscale=ocr_upscale, min_score=0.0)
            cleaned = _clean_digit_label(str(raw_txt), kind)
            val = validate_digit_value(cleaned, kind)

            if consult_raw_fallback is not None and (val is None or not cleaned):
                raw_txt, conf = engine.read_line_with_score(consult_raw_fallback, upscale=3.0, min_score=0.0)
                cleaned = _clean_digit_label(str(raw_txt), kind)
                val = validate_digit_value(cleaned, kind)

            # Retry linked (连携) card box (~18px higher) when normal fails strict "Lv N" check.
            if bname in linked_map and lv_strict_re.search(unicodedata.normalize("NFKC", str(raw_txt or ""))) is None:
                lx0, ly0, lx1, ly1 = linked_map[bname]
                lcrop = img.crop((max(0, lx0), max(0, ly0), min(img.width, lx1), min(img.height, ly1)))
                if not (is_empty_digit_crop(lcrop) or is_max_label_crop(lcrop)):
                    lraw, lconf = engine.read_line_with_score(lcrop, upscale=2.0, min_score=0.0)
                    lclean = _clean_digit_label(str(lraw), kind)
                    lval = validate_digit_value(lclean, kind)
                    l_strict = lv_strict_re.search(unicodedata.normalize("NFKC", str(lraw or ""))) is not None
                    if l_strict or (val is None and lval is not None):
                        crop = lcrop
                        save_crop = lcrop
                        raw_txt, conf, cleaned, val = lraw, lconf, lclean, lval

            # Save digits-only right slice (x0+38..x1) for wide uaf_detail cells to match runtime uaf_plugin.py.
            if (
                bname.startswith("uaf_")
                and not bname.startswith("uaf_btn_")
                and kind == "uaf_level"
                and (x1 - x0) >= 55
                and (x1 - (x0 + 38)) >= 16
            ):
                save_crop = img.crop((max(0, x0 + 38), max(0, y0), min(img.width, x1), min(img.height, y1)))

            rel_name = f"crops/{run_id}_{fpath.stem}_{bname}.png"
            save_crop.save(out_root / rel_name)
            entry = {
                "image": rel_name,
                "label": cleaned,
                "field_kind": kind,
                "ocr_conf": round(float(conf), 4),
                "run_id": run_id,
                "reviewed": False,
            }
            if float(conf) >= float(min_ocr_conf) and val is not None and cleaned:
                kept_records.append(entry)
            else:
                review_records.append(entry)

    labels_path = out_root / "labels.jsonl"
    labels_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept_records) + ("\n" if kept_records else ""),
        encoding="utf-8",
    )
    review_path = out_root / "needs_review.jsonl"
    review_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in review_records) + ("\n" if review_records else ""),
        encoding="utf-8",
    )
    return {
        "labels_path": str(labels_path),
        "review_path": str(review_path),
        "frames_used": frames_used,
        "accepted_count": len(kept_records),
        "needs_review_count": len(review_records),
        "page_type_counts": page_type_counts,
    }


# --------------------------------------------------------------------------------------
# Filter & save helpers (shared by UI and tests)
# --------------------------------------------------------------------------------------


FILTERS: tuple[str, ...] = ("all", "unreviewed", "rainbow", "no_rainbow", "npc", "hint", "bond")


def filter_slot_records(records: Sequence[dict[str, Any]], mode: str) -> list[int]:
    """Return indices matching a UI filter tab."""
    out: list[int] = []
    for i, r in enumerate(records):
        occ = bool(r.get("occupied", False))
        ent = str(r.get("entity_type") or "")
        is_npc = ent in NPC_ENTITY_TYPES
        if mode == "all":
            out.append(i)
        elif mode == "unreviewed" and not bool(r.get("reviewed", False)):
            out.append(i)
        elif mode == "rainbow" and occ and not is_npc and bool(r.get("has_rainbow", False)):
            out.append(i)
        elif mode == "no_rainbow" and occ and not is_npc and not bool(r.get("has_rainbow", False)):
            out.append(i)
        elif mode == "npc" and occ and is_npc:
            out.append(i)
        elif mode == "hint" and occ and bool(r.get("has_hint", False)):
            out.append(i)
        elif mode == "bond" and occ and int(r.get("bond_level", 0) or 0) > 0:
            out.append(i)
    return out


def save_labels_json(path: Path, payload: dict[str, Any]) -> None:
    payload["split_preview"] = _run_split_preview(payload.get("records", []))
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------------------
# PySide6 Tiled Grid Reviewer UI
# --------------------------------------------------------------------------------------


def build_grid_reviewer_window(labels_path: Path, page_size: int = 200) -> Any:
    """Create and return the PySide6 ``SlotGridReviewer`` main window."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
    from PySide6.QtWidgets import (
        QCheckBox,
        QComboBox,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QScrollArea,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )

    path = Path(labels_path)
    root_dir = path.parent
    raw_data = json.loads(path.read_text(encoding="utf-8"))
    payload = raw_data if isinstance(raw_data, dict) else {"schema_version": "1.0", "records": raw_data}
    records: list[dict[str, Any]] = payload.setdefault("records", [])

    class SlotGridReviewer(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle(f"Core SlotNet Grid Reviewer - {path.name}")
            self.resize(1120, 760)
            self.payload = payload
            self.records = records
            self.labels_path = path
            self.selected_idx: int = 0 if records else -1
            self.filter_mode: str = "all"
            self.page_size: int = max(1, int(page_size))
            self.page_idx: int = 0
            self.total_pages: int = 1
            self.tile_buttons: dict[int, QPushButton] = {}

            central = QWidget()
            self.setCentralWidget(central)
            root = QVBoxLayout(central)

            # Top toolbar: filters + pagination + split summary + save
            top = QHBoxLayout()
            self.filter_combo = QComboBox()
            self.filter_combo.addItems(list(FILTERS))
            self.filter_combo.currentTextChanged.connect(self._on_filter_changed)
            top.addWidget(QLabel("Filter:"))
            top.addWidget(self.filter_combo)
            self.prev_btn = QPushButton("Prev")
            self.prev_btn.clicked.connect(self.prev_page)
            top.addWidget(self.prev_btn)
            self.page_label = QLabel("Page 1/1")
            top.addWidget(self.page_label)
            self.next_btn = QPushButton("Next")
            self.next_btn.clicked.connect(self.next_page)
            top.addWidget(self.next_btn)
            self.summary_label = QLabel()
            top.addWidget(self.summary_label, stretch=1)
            self.save_btn = QPushButton("Save (Ctrl+S)")
            self.save_btn.clicked.connect(self.save)
            top.addWidget(self.save_btn)
            root.addLayout(top)

            # Tiled grid inside scroll area
            self.scroll = QScrollArea()
            self.scroll.setWidgetResizable(True)
            self.grid_host = QWidget()
            self.grid = QGridLayout(self.grid_host)
            self.grid.setSpacing(6)
            self.scroll.setWidget(self.grid_host)
            root.addWidget(self.scroll, stretch=1)

            # Bottom editor bar for selected tile
            edit = QHBoxLayout()
            self.chk_occ = QCheckBox("Occupied (O)")
            self.chk_occ.toggled.connect(lambda v: self._mutate("occupied", bool(v)))
            edit.addWidget(self.chk_occ)

            edit.addWidget(QLabel("Type:"))
            self.cmb_ent = QComboBox()
            self.cmb_ent.addItems(list(ENTITY_TYPES))
            self.cmb_ent.currentTextChanged.connect(lambda v: self._mutate("entity_type", v))
            edit.addWidget(self.cmb_ent)

            self.chk_rbw = QCheckBox("Rainbow (R)")
            self.chk_rbw.toggled.connect(lambda v: self._mutate("has_rainbow", bool(v)))
            edit.addWidget(self.chk_rbw)

            edit.addWidget(QLabel("Bond (0-5):"))
            self.spn_bond = QSpinBox()
            self.spn_bond.setRange(0, 5)
            self.spn_bond.valueChanged.connect(lambda v: self._mutate("bond_level", int(v)))
            edit.addWidget(self.spn_bond)

            self.chk_hint = QCheckBox("Hint ! (H)")
            self.chk_hint.toggled.connect(lambda v: self._mutate("has_hint", bool(v)))
            edit.addWidget(self.chk_hint)

            self.chk_flash = QCheckBox("Hard Flash (F)")
            self.chk_flash.toggled.connect(lambda v: self._mutate("is_hard_flash", bool(v)))
            edit.addWidget(self.chk_flash)

            self.btn_rev = QPushButton("Mark Reviewed (Space)")
            self.btn_rev.clicked.connect(lambda: self._mutate("reviewed", True))
            edit.addWidget(self.btn_rev)
            root.addLayout(edit)

            # Hotkeys
            QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save)
            QShortcut(QKeySequence("O"), self, activated=lambda: self.chk_occ.toggle())
            QShortcut(QKeySequence("R"), self, activated=lambda: self.chk_rbw.toggle())
            QShortcut(QKeySequence("H"), self, activated=lambda: self.chk_hint.toggle())
            QShortcut(QKeySequence("F"), self, activated=lambda: self.chk_flash.toggle())
            QShortcut(QKeySequence("Space"), self, activated=lambda: self._mutate("reviewed", True))
            QShortcut(QKeySequence("PgUp"), self, activated=self.prev_page)
            QShortcut(QKeySequence("PgDown"), self, activated=self.next_page)
            for d in range(6):
                QShortcut(QKeySequence(str(d)), self, activated=lambda v=d: self.spn_bond.setValue(v))

            self._refresh_summary()
            self._rebuild_grid()
            self._sync_editor()

        def _refresh_summary(self) -> None:
            info = _run_split_preview(self.records)
            reviewed = sum(1 for r in self.records if r.get("reviewed", False))
            self.summary_label.setText(
                f"Slots: {len(self.records)} (reviewed {reviewed}) | Runs: {len(info['run_counts'])} "
                f"| Train runs={info['train_runs']} ({info['train_slots']}) "
                f"| Val runs={info['val_runs']} ({info['val_slots']})"
            )

        def _on_filter_changed(self, mode: str) -> None:
            self.filter_mode = mode
            self.page_idx = 0
            self._rebuild_grid()

        def prev_page(self) -> None:
            if self.page_idx > 0:
                self.page_idx -= 1
                self._rebuild_grid()

        def next_page(self) -> None:
            if self.page_idx + 1 < self.total_pages:
                self.page_idx += 1
                self._rebuild_grid()

        def _tile_style(self, idx: int) -> str:
            r = self.records[idx]
            border = "#2563eb" if idx == self.selected_idx else ("#16a34a" if r.get("reviewed") else "#64748b")
            bg = "#fef3c7" if r.get("has_rainbow") else ("#e2e8f0" if not r.get("occupied") else "#ffffff")
            return f"QPushButton {{ border: 2px solid {border}; background: {bg}; font-size: 10px; padding: 2px; }}"

        def _tile_caption(self, idx: int) -> str:
            r = self.records[idx]
            if not r.get("occupied"):
                return f"#{idx} EMPTY"
            flags = ("R" if r.get("has_rainbow") else "") + ("!" if r.get("has_hint") else "") + ("*" if r.get("is_hard_flash") else "")
            return f"#{idx} {r.get('entity_type', '')[:3]} b{r.get('bond_level', 0)} {flags}"

        def _rebuild_grid(self) -> None:
            while self.grid.count():
                item = self.grid.takeAt(0)
                if item.widget() is not None:
                    item.widget().deleteLater()
            self.tile_buttons.clear()
            indices = filter_slot_records(self.records, self.filter_mode)
            self.total_pages = max(1, (len(indices) + self.page_size - 1) // self.page_size)
            self.page_idx = max(0, min(self.page_idx, self.total_pages - 1))
            start = self.page_idx * self.page_size
            page_indices = indices[start : start + self.page_size]
            self.page_label.setText(f"Page {self.page_idx + 1}/{self.total_pages}")
            self.prev_btn.setEnabled(self.page_idx > 0)
            self.next_btn.setEnabled(self.page_idx + 1 < self.total_pages)
            cols = 8
            for pos, idx in enumerate(page_indices):
                rec = self.records[idx]
                btn = QPushButton(self._tile_caption(idx))
                btn.setFixedSize(124, 122)
                img_path = Path(str(rec["image"]))
                if not img_path.is_absolute():
                    img_path = root_dir / img_path
                if img_path.is_file():
                    pix = QPixmap(str(img_path))
                    if not pix.isNull():
                        btn.setIcon(pix.scaled(92, 92, Qt.AspectRatioMode.KeepAspectRatio))
                        btn.setIconSize(pix.scaled(92, 92, Qt.AspectRatioMode.KeepAspectRatio).size())
                btn.setStyleSheet(self._tile_style(idx))
                btn.clicked.connect(lambda _checked=False, k=idx: self.select(k))
                self.tile_buttons[idx] = btn
                self.grid.addWidget(btn, pos // cols, pos % cols)

        def select(self, idx: int) -> None:
            if not (0 <= idx < len(self.records)):
                return
            old = self.selected_idx
            self.selected_idx = idx
            if old in self.tile_buttons:
                self.tile_buttons[old].setStyleSheet(self._tile_style(old))
            if idx in self.tile_buttons:
                self.tile_buttons[idx].setStyleSheet(self._tile_style(idx))
            self._sync_editor()

        def _sync_editor(self) -> None:
            if not (0 <= self.selected_idx < len(self.records)):
                return
            r = self.records[self.selected_idx]
            widgets = (self.chk_occ, self.cmb_ent, self.chk_rbw, self.spn_bond, self.chk_hint, self.chk_flash)
            for w in widgets:
                w.blockSignals(True)
            self.chk_occ.setChecked(bool(r.get("occupied", False)))
            ent = str(r.get("entity_type") or "speed")
            if ent in ENTITY_TYPES:
                self.cmb_ent.setCurrentText(ent)
            self.chk_rbw.setChecked(bool(r.get("has_rainbow", False)))
            self.spn_bond.setValue(int(r.get("bond_level", 0) or 0))
            self.chk_hint.setChecked(bool(r.get("has_hint", False)))
            self.chk_flash.setChecked(bool(r.get("is_hard_flash", False)))
            for w in widgets:
                w.blockSignals(False)

        def _mutate(self, key: str, value: Any) -> None:
            if not (0 <= self.selected_idx < len(self.records)):
                return
            r = self.records[self.selected_idx]
            ent = str(r.get("entity_type") or "")
            if key == "has_rainbow" and bool(value) and ent in NPC_ENTITY_TYPES:
                r["has_rainbow"] = False
                self._sync_editor()
            elif key == "bond_level" and int(value) > 0 and ent == "rival_npc":
                r["bond_level"] = 0
                self._sync_editor()
            else:
                r[key] = value
                if key == "entity_type" and value in NPC_ENTITY_TYPES:
                    r["has_rainbow"] = False
                    if value == "rival_npc":
                        r["bond_level"] = 0
                    self._sync_editor()
            if self.selected_idx in self.tile_buttons:
                btn = self.tile_buttons[self.selected_idx]
                btn.setText(self._tile_caption(self.selected_idx))
                btn.setStyleSheet(self._tile_style(self.selected_idx))
            self._refresh_summary()

        def save(self) -> None:
            save_labels_json(self.labels_path, self.payload)
            self._refresh_summary()

    return SlotGridReviewer()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true", help="Headlessly extract 96x96 slot crops + labels.json")
    ap.add_argument("--extract-digits", action="store_true", help="Headlessly extract real digit boxes + labels.jsonl")
    ap.add_argument("--scenario", type=str, default="uaf")
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--use-ocr-filter", action="store_true")
    ap.add_argument("--include-uaf-detail", action="store_true")
    ap.add_argument("--page-size", type=int, default=200)
    ap.add_argument("--min-ocr-conf", type=float, default=0.95)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--dedupe-slot-mad", type=float, default=1.8, help="Slot-column grayscale MAD threshold (0 disables)")
    ap.add_argument("--dedupe-window", type=int, default=32, help="Per-run sliding window size for slot dedupe")
    args = ap.parse_args()

    if args.extract:
        res = extract_slots_dataset(
            args.scenario,
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            use_ocr_filter=args.use_ocr_filter,
            val_frac=args.val_frac,
            dedupe_slot_mad=args.dedupe_slot_mad,
            dedupe_window=args.dedupe_window,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.extract_digits:
        res = extract_digits_dataset(
            args.scenario,
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            min_ocr_conf=args.min_ocr_conf,
            use_ocr_filter=args.use_ocr_filter,
            include_uaf_detail=args.include_uaf_detail,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    labels_path = args.labels or (SLOTS_DEFAULT_ROOT / args.scenario / "labels.json")
    if not labels_path.is_file():
        ap.error(f"labels file not found: {labels_path} (run --extract first)")

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    win = build_grid_reviewer_window(labels_path, page_size=args.page_size)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
