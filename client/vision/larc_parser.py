"""Calibrated Project L'Arc (凯旋门) visual overlay parser.

Reads ``client/layouts/720x1280_larc.json`` and extracts L'Arc-specific state from
live CN 720x1280 training / SS Match / SSS Match / overseas screens:
- ``is_abroad`` (purple abroad banner + ``海外适应性`` badge vs domestic blue banner)
- ``aptitude_pt`` & ``abroad_aptitude_gain`` (overseas ``Pt 530`` / ``+190``)
- ``ss_persons_count`` & ``is_sss`` (``VS 3人 / VS 5人`` + ``群星赛`` vs ``超星赛``)
- ``support_pt_all`` & ``expectation_pct`` (SS/SSS tab ``协助Pt 3,330积分``)
- ``portrait_charges`` (3-segment vertical star charge bar 0..3 per domestic portrait slot)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

from client.device.capture import normalize_to_canvas

from .common_parser import load_layout
from .ocr import OcrEngine


@dataclass
class LarcTrainingState:
    calibrated: bool = False
    is_abroad: bool = False
    is_ss_tab: bool = False
    expectation_pct: float | None = None
    support_pt_all: int | None = None
    ss_full_win_pt: int | None = None
    aptitude_pt: int | None = None
    abroad_aptitude_gain: int | None = None
    potential_levels: list[int] = field(default_factory=lambda: [0] * 10)
    ss_persons_count: int | None = None
    is_sss: bool = False
    ss_win_total: int | None = None
    portrait_charges: list[int | None] = field(default_factory=list)
    turn_static_skipped: bool = False

    def to_scenario_extra(self) -> dict[str, Any]:
        if self.turn_static_skipped:
            return {}
        out: dict[str, Any] = {
            "is_abroad": bool(self.is_abroad),
            "is_sss": bool(self.is_sss),
        }
        if self.support_pt_all is not None:
            out["support_pt_all"] = int(max(0, self.support_pt_all))
        if self.expectation_pct is not None:
            out["expectation_pct"] = float(max(0.0, self.expectation_pct))
        if self.aptitude_pt is not None:
            out["aptitude_pt"] = int(max(0, self.aptitude_pt))
        if self.ss_persons_count is not None:
            out["ss_persons_count"] = int(max(0, min(5, self.ss_persons_count)))
        if self.ss_win_total is not None:
            out["ss_win_total"] = int(max(0, self.ss_win_total))
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_larc_layout() -> dict[str, Any]:
    return load_layout("720x1280_larc.json")


def _crop(img: Image.Image, box: list[int] | tuple[int, int, int, int]) -> Image.Image:
    x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    return img.crop((max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1)))


def _parse_int(text: str) -> int | None:
    cleaned = text.replace(",", "").replace("，", "").strip()
    m = re.search(r"\d+", cleaned)
    return int(m.group()) if m else None


def _measure_portrait_star_charges(arr: np.ndarray, cfg: dict[str, Any]) -> list[int | None]:
    """Measure the 3-segment vertical star charge bar (0..3) left of each domestic portrait slot."""
    pcfg = cfg["training"]["portraits"]
    lcfg = cfg["larc_training"]
    cy_start = int(pcfg["cy_start"])
    cy_step = int(pcfg["cy_step"])
    max_slots = int(pcfg.get("max_slots", 5))
    gx0, gx1 = [int(v) for v in lcfg["star_gauge_x"]]
    dy0, dy1 = [int(v) for v in lcfg["star_gauge_dy"]]

    charges: list[int | None] = []
    for idx in range(max_slots):
        cy = cy_start + idx * cy_step
        patch = arr[max(0, cy + dy0) : min(arr.shape[0], cy + dy1), gx0:gx1]
        if patch.size == 0:
            charges.append(None)
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        gold_rows = ((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 160)).mean(axis=1) > 0.30
        dark_rows = ((hsv[:, :, 1] < 60) & (hsv[:, :, 2] >= 45) & (hsv[:, :, 2] <= 125)).mean(axis=1) > 0.30
        n_gold = int(gold_rows.sum())
        n_dark = int(dark_rows.sum())
        total = n_gold + n_dark
        if total < 16:
            # Friend card (Mei) / Director / empty slot has no 3-bar star charge gauge
            charges.append(None)
            continue
        frac = float(n_gold) / float(max(1, total))
        if frac < 0.15:
            charges.append(0)
        elif frac < 0.50:
            charges.append(1)
        elif frac < 0.85:
            charges.append(2)
        else:
            charges.append(3)
    return charges


def parse_larc_overlay(
    image: Image.Image,
    ocr: OcrEngine | None = None,
    larc_layout: dict[str, Any] | None = None,
    selected_training: str | None = None,
    skip_turn_static: bool = False,
) -> LarcTrainingState:
    """Parse L'Arc-specific overlay fields from a 720x1280 training / SS Match / overseas screen."""
    img = normalize_to_canvas(image)
    cfg = larc_layout if larc_layout is not None else load_larc_layout()
    calibrated = bool(cfg.get("calibrated", False))
    state = LarcTrainingState(calibrated=calibrated, turn_static_skipped=skip_turn_static)
    if not calibrated or "larc_training" not in cfg:
        return state

    engine = ocr if ocr is not None else OcrEngine()
    lcfg = cfg["larc_training"]
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)

    is_ss_tab = selected_training == "ss_match"
    skip_hdr = skip_turn_static and selected_training in ("speed", "stamina", "power", "guts", "wit")
    if not is_ss_tab and not skip_hdr and "page_anchors" in cfg and "header_badge" in cfg["page_anchors"]:
        hdr = engine.read_line(_crop(img, cfg["page_anchors"]["header_badge"]))
        if "群星赛" in hdr or "超星赛" in hdr:
            is_ss_tab = True
    state.is_ss_tab = is_ss_tab

    # 1. Abroad detection (purple training banner HSV + "海外适应性" label)
    if not is_ss_tab:
        bx0, by0, bx1, by1 = [int(v) for v in lcfg["banner_color_roi"]]
        bpatch = arr[by0:by1, bx0:bx1]
        if bpatch.size > 0:
            bhsv = cv2.cvtColor(bpatch, cv2.COLOR_RGB2HSV)
            sat = bhsv[:, :, 1] > 80
            if sat.any():
                med_h = float(np.median(bhsv[:, :, 0][sat]))
                if 120.0 <= med_h <= 158.0:
                    state.is_abroad = True

    if skip_turn_static:
        if not is_ss_tab and not state.is_abroad:
            state.portrait_charges = _measure_portrait_star_charges(arr, cfg)
        return state

    if not is_ss_tab:
        ab_lbl = engine.read_line(_crop(img, lcfg["abroad_aptitude_label_roi"]))
        if "海外" in ab_lbl or "适应" in ab_lbl:
            state.is_abroad = True

        if state.is_abroad:
            pt_txt = engine.read_line(_crop(img, lcfg["abroad_aptitude_pt_roi"]))
            state.aptitude_pt = _parse_int(pt_txt)
            gain_txt = engine.read_line(_crop(img, lcfg["abroad_aptitude_gain_roi"]))
            state.abroad_aptitude_gain = _parse_int(gain_txt)
            state.ss_persons_count = 0
            state.is_sss = False
            return state

    # 2. Domestic / SS Match: read 6th button label ("群星赛" vs "超星赛") & "VS X人" badge
    lbl_roi = lcfg["ss_button_label_selected_roi"] if is_ss_tab else lcfg["ss_button_label_unselected_roi"]
    vs_roi = lcfg["ss_vs_badge_selected_roi"] if is_ss_tab else lcfg["ss_vs_badge_unselected_roi"]

    ss_lbl = engine.read_line(_crop(img, lbl_roi))
    if "超星" in ss_lbl:
        state.is_sss = True

    vs_crop = _crop(img, vs_roi)
    vs_txt = engine.read_line(vs_crop)
    vs_norm = re.sub(r"[Oo]", "0", vs_txt)
    m_vs = re.search(r"(\d)\s*人|[Vv][Ss]\s*(\d)", vs_norm)
    if not m_vs and vs_txt.strip() and ("群星" in ss_lbl or "超星" in ss_lbl):
        vs_det = engine.read_text(vs_crop)
        vs_det_norm = re.sub(r"[Oo]", "0", vs_det)
        m_vs = re.search(r"(\d)\s*人|[Vv][Ss]\s*(\d)", vs_det_norm)
    if m_vs:
        digit = m_vs.group(1) or (m_vs.group(2) if m_vs.lastindex and m_vs.lastindex >= 2 else None)
        if digit:
            state.ss_persons_count = max(0, min(5, int(digit)))
    elif state.is_sss:
        state.ss_persons_count = 5
    elif not is_ss_tab:
        # Locked ("?"), or 0-ready SS button has no "VS X人" badge: explicitly clear stale counts
        state.ss_persons_count = 0

    # 3. SS / SSS Match detail panel: read current 协助Pt (support_pt_all) & full-win gain
    if is_ss_tab:
        sp_txt = engine.read_line(_crop(img, lcfg["ss_support_pt_roi"]))
        sp_val = _parse_int(sp_txt)
        if sp_val is not None:
            state.support_pt_all = sp_val
            state.expectation_pct = round(min(200.0, float(sp_val) / 1700.0), 1)
        fw_txt = engine.read_line(_crop(img, lcfg["ss_full_win_pt_roi"]))
        state.ss_full_win_pt = _parse_int(fw_txt)
    else:
        state.portrait_charges = _measure_portrait_star_charges(arr, cfg)

    return state
