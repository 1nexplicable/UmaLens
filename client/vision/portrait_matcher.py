"""Training screen portrait slot analysis and local user_data crop caching.

Detects occupied portrait slots (0..4), distinguishes support cards from NPCs
(Director / Reporter) via card-type badge edge/color detection, detects rainbow
friendship rings, estimates 5-segment bond meter bars, detects red ``!`` hint
badges, and matches/caches inner portrait crops under ``user_data/portraits/``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from client.paths import get_portraits_dir

CARD_TYPES: tuple[str, ...] = ("speed", "stamina", "power", "guts", "wit", "friend", "group")


@dataclass
class PortraitSlot:
    slot_index: int
    occupied: bool
    bbox: tuple[int, int, int, int]
    is_npc: bool
    npc_role: str | None = None
    card_type: str | None = None
    has_rainbow: bool = False
    bond_bars: int = 0
    bond_color: str = "gray"
    bond_est: int = 0
    has_hint: bool = False
    portrait_id: str | None = None
    match_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _crop_box(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    h, w = arr.shape[:2]
    x0 = max(0, min(w, int(box[0])))
    y0 = max(0, min(h, int(box[1])))
    x1 = max(x0, min(w, int(box[2])))
    y1 = max(y0, min(h, int(box[3])))
    return arr[y0:y1, x0:x1]


def _classify_badge_color(badge_rgb: np.ndarray) -> str:
    hsv = cv2.cvtColor(badge_rgb, cv2.COLOR_RGB2HSV)
    sat_mask = (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 80)
    if int(sat_mask.sum()) < 25:
        return "friend"

    sat_hsv = hsv[sat_mask]
    sat_rgb = badge_rgb[sat_mask]
    h_vals = sat_hsv[:, 0]
    med_h = float(np.median(h_vals))
    mean_r, mean_g, mean_b = sat_rgb.mean(axis=0)

    # Pink/magenta flame (Guts) has H in [138..179] and noticeably higher B than G.
    if 138 <= med_h <= 179 and mean_b > mean_g + 12:
        return "guts"
    # Red heart (Stamina) wraps around H=0..11 or H>=170 with warm red R >> B.
    if med_h <= 11 or (med_h >= 170 and mean_r > mean_b + 35):
        return "stamina"
    # Yellow/amber fist (Power) vs yellow smiley circle (Friend)
    if 12 <= med_h <= 34:
        p25_h = float(np.percentile(h_vals, 25))
        orange_frac = float((h_vals <= 18).mean())
        if med_h >= 19.5 and p25_h > 18.5 and orange_frac < 0.28:
            return "friend"
        return "power"
    # Green grad cap (Wit)
    if 38 <= med_h <= 86:
        return "wit"
    # Blue shoe (Speed)
    if 90 <= med_h <= 128:
        return "speed"
    return "friend"


def _guess_npc_role(portrait_rgb: np.ndarray) -> str:
    """Heuristically differentiate Director (blue/white hat + pink/peach tones) vs Reporter."""
    if portrait_rgb.size == 0:
        return "director"
    h, w = portrait_rgb.shape[:2]
    top_band = portrait_rgb[: max(1, h // 3), w // 6 : (5 * w) // 6]
    hsv = cv2.cvtColor(top_band, cv2.COLOR_RGB2HSV)
    # Director wears a prominent blue-trimmed white/light-blue hat in the upper third.
    blue_white = (
        ((hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 128) & (hsv[:, :, 1] >= 70))
        | ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 215))
    )
    if float(blue_white.mean()) >= 0.22:
        return "director"
    return "reporter"


class PortraitMatcher:
    """Analyzes training portrait slots and caches inner crops to ``user_data/portraits/``."""

    def __init__(self, cache_dir: Path | None = None, cache_enabled: bool = True):
        self.cache_dir = cache_dir if cache_dir is not None else get_portraits_dir()
        self.cache_enabled = bool(cache_enabled)
        self._templates: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._index: dict[str, dict[str, Any]] = {}
        self._loaded = False

    def _ensure_cache_loaded(self) -> None:
        if self._loaded or not self.cache_enabled:
            self._loaded = True
            return
        self._loaded = True
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        idx_path = self.cache_dir / "index.json"
        if idx_path.is_file():
            try:
                self._index = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception:
                self._index = {}
        for pid, meta in list(self._index.items()):
            img_path = self.cache_dir / str(meta.get("file", f"{pid}.png"))
            if not img_path.is_file():
                continue
            try:
                im = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
                self._templates[pid] = self._compute_features(im)
            except Exception:
                continue

    @staticmethod
    def _extract_inner_crop(arr: np.ndarray, cx: int, cy: int, radius: int) -> np.ndarray:
        """Crop the inner circular core (excluding outer ring, top-left badge, and top-right hint)."""
        r_inner = max(16, int(round(radius * 0.68)))
        patch = _crop_box(arr, (cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner))
        if patch.size == 0:
            return np.zeros((48, 48, 3), dtype=np.uint8)
        resized = cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA)
        return resized

    @staticmethod
    def _compute_features(crop_48: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        small = cv2.resize(crop_48, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        norm = float(np.linalg.norm(small))
        if norm > 1e-6:
            small /= norm
        hsv = cv2.cvtColor(crop_48, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
        hnorm = float(np.linalg.norm(hist))
        if hnorm > 1e-6:
            hist /= hnorm
        return (small, hist)

    def match_or_register(self, crop_48: np.ndarray, hint_meta: dict[str, Any]) -> tuple[str | None, float]:
        """Match an inner portrait crop against ``user_data/portraits/`` or cache a new entry."""
        if not self.cache_enabled:
            return (None, 0.0)
        self._ensure_cache_loaded()
        vec, hist = self._compute_features(crop_48)

        best_id: str | None = None
        best_score = 0.0
        for pid, (t_vec, t_hist) in self._templates.items():
            sim_vec = float(np.dot(vec, t_vec))
            sim_hist = float(np.dot(hist, t_hist))
            score = 0.6 * sim_vec + 0.4 * sim_hist
            if score > best_score:
                best_score = score
                best_id = pid

        if best_id is not None and best_score >= 0.90:
            return (best_id, round(best_score, 4))

        digest = hashlib.sha1(crop_48.tobytes()).hexdigest()[:12]
        prefix = "npc" if hint_meta.get("is_npc") else (hint_meta.get("card_type") or "card")
        new_id = f"{prefix}_{digest}"
        filename = f"{new_id}.png"
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop_48).save(self.cache_dir / filename)
            self._templates[new_id] = (vec, hist)
            self._index[new_id] = {
                "file": filename,
                "is_npc": bool(hint_meta.get("is_npc")),
                "npc_role": hint_meta.get("npc_role"),
                "card_type": hint_meta.get("card_type"),
            }
            (self.cache_dir / "index.json").write_text(
                json.dumps(self._index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            return (None, 0.0)
        return (new_id, 1.0)

    @staticmethod
    def _is_max_bond_pill(arr: np.ndarray, cy: int, pcfg: dict[str, Any]) -> bool:
        if not pcfg.get("allow_max_bond_pill", False):
            return False
        bx0, bx1 = [int(v) for v in pcfg["bond_border_x"]]
        top_y = cy + int(pcfg["bond_bar_top_dy"])
        bot_y = cy + int(pcfg["bond_bar_bot_dy"])
        if bot_y + 3 >= arr.shape[0] or bx1 >= arr.shape[1]:
            return False
        # Normal bond bar has a dark top border near top_y (+-1px rounding tolerance) and dark dividers;
        # MAX ("最大") pill is bright gold/cream across the top edge with no 5-segment divider frame.
        top_min = float(min(arr[y, bx0 + 4 : bx1 - 4].mean() for y in range(max(0, top_y - 1), min(arr.shape[0], top_y + 2))))
        bot_min = float(min(arr[y, bx0 + 4 : bx1 - 4].mean() for y in range(max(0, bot_y - 2), min(arr.shape[0], bot_y + 4))))
        if top_min <= 132.0 or bot_min >= 155.0:
            return False
        if PortraitMatcher._is_slot_occupied(arr, cy, pcfg):
            return False
        pill = arr[max(0, top_y - 2) : min(arr.shape[0], bot_y + 3), bx0:bx1]
        if pill.size == 0:
            return False
        if float(cv2.cvtColor(pill, cv2.COLOR_RGB2GRAY).std()) < 40.0:
            return False
        hsv = cv2.cvtColor(pill, cv2.COLOR_RGB2HSV)
        gold_ratio = float(((hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 180)).mean())
        return gold_ratio >= 0.22

    @staticmethod
    def _is_npc_white_ring(arr: np.ndarray, cx: int, cy: int, pcfg: dict[str, Any]) -> bool:
        if not pcfg.get("allow_npc_white_ring", False):
            return False
        radius = int(pcfg.get("circle_radius", 42))
        r_lo = max(16, radius - 2)
        r_hi = radius + 5
        pad = r_hi + 2
        patch = _crop_box(arr, (cx - pad, cy - pad, cx + pad + 1, cy + pad + 1))
        if patch.shape[0] < 2 * r_hi or patch.shape[1] < 2 * r_hi:
            return False
        ph, pw = patch.shape[:2]
        lcx = min(pad, cx)
        lcy = min(pad, cy)
        yy, xx = np.ogrid[:ph, :pw]
        dist2 = (xx - lcx) ** 2 + (yy - lcy) ** 2
        ring_pts = patch[(dist2 >= r_lo * r_lo) & (dist2 <= r_hi * r_hi)]
        if len(ring_pts) < 80:
            return False
        ring_hsv = cv2.cvtColor(ring_pts.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        white_ring = float(((ring_hsv[:, 1] < 48) & (ring_hsv[:, 2] > 210)).mean())
        if white_ring < 0.38:
            return False
        r_in = max(12, int(round(radius * 0.65)))
        inner_pts = patch[dist2 <= r_in * r_in]
        if len(inner_pts) < 40:
            return False
        gray_std = float(cv2.cvtColor(inner_pts.reshape(-1, 1, 3), cv2.COLOR_RGB2GRAY).std())
        return gray_std >= 18.0

    @staticmethod
    def _is_slot_occupied(arr: np.ndarray, cy: int, pcfg: dict[str, Any]) -> bool:
        bx0, bx1 = pcfg["bond_border_x"]
        top_y = cy + int(pcfg["bond_bar_top_dy"])
        bot_y = cy + int(pcfg["bond_bar_bot_dy"])
        mid_y0, mid_y1 = [cy + int(d) for d in pcfg["bond_bar_mid_dy"]]
        div_xs = [int(x) for x in pcfg["bond_dividers_x"]]
        if bot_y + 1 >= arr.shape[0] or bx1 >= arr.shape[1]:
            return False

        # Allow +-1px vertical tolerance for slight non-integer slot step rounding across 5 slots.
        top_mean = float(min(arr[y, bx0:bx1].mean() for y in range(max(0, top_y - 1), min(arr.shape[0], top_y + 2))))
        bot_mean = float(min(arr[y, bx0:bx1].mean() for y in range(max(0, bot_y - 1), min(arr.shape[0], bot_y + 2))))
        div_mean = float(arr[mid_y0:mid_y1, div_xs].mean())
        if top_mean > 118.0 or bot_mean > 118.0 or div_mean > 112.0:
            return False

        # Segment cells are smooth (partially-filled single segment may hit std ~34..42) and
        # brighter than the dark bond-bar dividers/borders (rejects dark fences/trees/vending machines).
        gray = cv2.cvtColor(arr[mid_y0:mid_y1, bx0:bx1], cv2.COLOR_RGB2GRAY)
        seg_stds: list[float] = []
        seg_means: list[float] = []
        for sx0, sx1 in pcfg["bond_segments_x"]:
            seg = gray[:, int(sx0) - bx0 : int(sx1) - bx0]
            if seg.size > 0:
                seg_stds.append(float(seg.std()))
                seg_means.append(float(seg.mean()))
        if seg_stds and (float(np.median(seg_stds)) > 26.0 or max(seg_stds) > 52.0):
            return False
        if len(seg_means) < 5:
            return False
        min_seg = min(seg_means)
        if min_seg < 95.0 or (min_seg - div_mean) < 15.0 or (min_seg - bot_mean) < 8.0:
            return False
        return True

    @staticmethod
    def _parse_bond(arr: np.ndarray, cy: int, pcfg: dict[str, Any]) -> tuple[int, str, int]:
        mid_y0, mid_y1 = [cy + int(d) for d in pcfg["bond_bar_mid_dy"]]
        filled_bars = 0
        filled_hues: list[float] = []
        for seg_idx, (sx0, sx1) in enumerate(pcfg["bond_segments_x"]):
            seg = arr[mid_y0:mid_y1, int(sx0) : int(sx1)]
            if seg.size == 0:
                continue
            hsv = cv2.cvtColor(seg, cv2.COLOR_RGB2HSV)
            filled_mask = (hsv[:, :, 1] >= 65.0) & (hsv[:, :, 2] >= 130.0)
            fill_frac = float(filled_mask.mean())
            if seg_idx == 4:
                # Guard the 5th segment (100% MAX bond) against ~55% partially filled bars.
                tail = filled_mask[:, -2:] if filled_mask.shape[1] >= 2 else filled_mask
                is_filled = fill_frac >= 0.85 and float(tail.mean()) >= 0.60
            else:
                is_filled = fill_frac >= 0.55
            if is_filled:
                filled_bars += 1
                filled_hues.append(float(np.median(hsv[filled_mask, 0])))

        if filled_bars == 0:
            return (0, "gray", 0)

        avg_h = float(np.mean(filled_hues))
        if 8 <= avg_h <= 28:
            color = "orange"
        elif 29 <= avg_h <= 85:
            color = "green"
        elif 86 <= avg_h <= 135:
            color = "blue"
        else:
            color = "unknown"

        est_table = {0: 0, 1: 25, 2: 45, 3: 65, 4: 85, 5: 100}
        return (filled_bars, color, est_table.get(filled_bars, 85))

    @staticmethod
    def _detect_rainbow_ring(arr: np.ndarray, cx: int, cy: int, pcfg: dict[str, Any]) -> bool:
        r_min = int(pcfg.get("rainbow_ring_r_min", 39))
        r_max = int(pcfg.get("rainbow_ring_r_max", 48))
        pad = r_max + 2
        patch = _crop_box(arr, (cx - pad, cy - pad, cx + pad + 1, cy + pad + 1))
        if patch.size == 0:
            return False
        ph, pw = patch.shape[:2]
        local_cx = min(pad, cx)
        local_cy = min(pad, cy)
        yy, xx = np.ogrid[:ph, :pw]
        dx = xx - local_cx
        dy = yy - local_cy
        dist = np.sqrt(dx * dx + dy * dy)
        angles = np.degrees(np.arctan2(dy, dx))
        # Exclude top-left badge (-165..-105 deg) and top-right hint (-75..-15 deg) sectors.
        ring = (
            (dist >= r_min)
            & (dist <= r_max)
            & ~((angles >= -165.0) & (angles <= -105.0))
            & ~((angles >= -75.0) & (angles <= -15.0))
        )
        pts = patch[ring]
        if len(pts) < 40:
            return False
        hsv = cv2.cvtColor(pts.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        sat = hsv[hsv[:, 1] >= 100]
        if len(sat) / float(len(pts)) < 0.20:
            return False
        hue_bins = len(set((sat[:, 0] // 15).tolist()))
        return hue_bins >= 6

    @staticmethod
    def _detect_hint_badge(arr: np.ndarray, cx: int, cy: int, pcfg: dict[str, Any]) -> bool:
        dx0, dy0, dx1, dy1 = [int(v) for v in pcfg["hint_box_offset"]]
        patch = _crop_box(arr, (cx + dx0, cy + dy0, cx + dx1, cy + dy1))
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        crimson = (
            ((hsv[:, :, 0] >= 164) | (hsv[:, :, 0] <= 4))
            & (hsv[:, :, 1] >= 145)
            & (hsv[:, :, 2] >= 195)
            & (patch[:, :, 0] >= 200)
            & (patch[:, :, 2] >= 75)
        )
        white = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 230)
        return float(crimson.mean()) >= 0.16 and int(white.sum()) >= 20

    @staticmethod
    def _detect_card_badge(arr: np.ndarray, cx: int, cy: int, pcfg: dict[str, Any]) -> tuple[bool, str | None]:
        dx0, dy0, dx1, dy1 = [int(v) for v in pcfg["badge_box_offset"]]
        badge = _crop_box(arr, (cx + dx0, cy + dy0, cx + dx1, cy + dy1))
        if badge.shape[0] < 16 or badge.shape[1] < 16:
            return (False, None)
        gray = cv2.cvtColor(badge, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx * gx + gy * gy)
        # Support card badges have crisp outer corner edges at top-left [0:16, 0:16] AND a
        # saturated colored badge body; NPCs over sharp wall/wood trim can hit tl_edge~0.20 with sat_px=0.
        tl_edge = float((gmag[:16, :16] > 60.0).mean())
        if tl_edge < 0.15:
            return (False, None)
        hsv = cv2.cvtColor(badge, cv2.COLOR_RGB2HSV)
        sat_px = int(((hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 80)).sum())
        if sat_px < 60:
            return (False, None)
        return (True, _classify_badge_color(badge))

    def analyze_slots(
        self,
        image: Image.Image,
        layout: dict[str, Any],
        update_cache: bool = True,
    ) -> list[PortraitSlot]:
        """Detect and analyze all occupied portrait slots (0..4) on a training screen."""
        pcfg = layout["training"]["portraits"]
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        cx = int(pcfg["cx"])
        cy_start = int(pcfg["cy_start"])
        cy_step = int(pcfg["cy_step"])
        max_slots = int(pcfg.get("max_slots", 5))
        radius = int(pcfg.get("circle_radius", 38))
        cdx0, cdy0, cdx1, cdy1 = [int(v) for v in pcfg["crop_box_offset"]]

        slots: list[PortraitSlot] = []
        for idx in range(max_slots):
            cy = cy_start + idx * cy_step
            has_bond_bar = self._is_slot_occupied(arr, cy, pcfg)
            has_max_pill = (not has_bond_bar) and self._is_max_bond_pill(arr, cy, pcfg)
            has_white_npc_ring = (not has_bond_bar) and (not has_max_pill) and self._is_npc_white_ring(arr, cx, cy, pcfg)
            if not (has_bond_bar or has_max_pill or has_white_npc_ring):
                continue

            bbox = (cx + cdx0, cy + cdy0, cx + cdx1, cy + cdy1)
            if has_max_pill:
                bond_bars, bond_color, bond_est = (5, "max", 100)
            elif has_bond_bar:
                bond_bars, bond_color, bond_est = self._parse_bond(arr, cy, pcfg)
            else:
                bond_bars, bond_color, bond_est = (0, "none", 0)

            if has_white_npc_ring:
                has_badge, card_type = (False, None)
                is_npc = True
            else:
                has_badge, card_type = self._detect_card_badge(arr, cx, cy, pcfg)
                is_npc = not has_badge
            has_rainbow = False if is_npc else self._detect_rainbow_ring(arr, cx, cy, pcfg)
            has_hint = self._detect_hint_badge(arr, cx, cy, pcfg)

            inner_crop = self._extract_inner_crop(arr, cx, cy, radius)
            if has_white_npc_ring:
                npc_role = "larc_rival"
            else:
                npc_role = _guess_npc_role(inner_crop) if is_npc else None

            portrait_id: str | None = None
            match_score = 0.0
            if update_cache and self.cache_enabled:
                portrait_id, match_score = self.match_or_register(
                    inner_crop,
                    {
                        "is_npc": is_npc,
                        "npc_role": npc_role,
                        "card_type": card_type,
                    },
                )

            slots.append(
                PortraitSlot(
                    slot_index=idx,
                    occupied=True,
                    bbox=bbox,
                    is_npc=is_npc,
                    npc_role=npc_role,
                    card_type=card_type,
                    has_rainbow=has_rainbow,
                    bond_bars=bond_bars,
                    bond_color=bond_color,
                    bond_est=bond_est,
                    has_hint=has_hint,
                    portrait_id=portrait_id,
                    match_score=match_score,
                )
            )
        return slots
