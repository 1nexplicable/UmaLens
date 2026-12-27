"""UAF Ready! GO! ScenarioVisionPlugin with batched CoreDigitNet readiness."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import cv2
import numpy as np
from PIL import Image

from client.device.capture import normalize_to_canvas
from client.vision.uaf_parser import (
    UafTrainingState,
    classify_uaf_color,
    load_uaf_layout,
    normalize_uaf_int,
)

from .base import ScenarioVisionPlugin

_UAF_COLORS: tuple[str, ...] = ("blue", "red", "yellow")
_TRAINING_NAMES: tuple[str, ...] = ("speed", "stamina", "power", "guts", "wit")
_UAF_COMP_TURNS: tuple[int, ...] = (23, 35, 47, 59, 71)
_UAF_COMP_REQ_LV: tuple[int, ...] = (10, 20, 30, 40, 50)
_UAF_PRE_COMP_TURNS: frozenset[int] = frozenset({22, 34, 46, 58, 70})
_UAF_FINALE_RACE_TURNS: frozenset[int] = frozenset({73, 75, 77})
_LV_STRICT_RE = re.compile(r"Lv\s*(\d+)")
_LV_LOOSE_RE = re.compile(r"(?i)lv\s*(\d+)")
_HEAT_RE = re.compile(r"剩余\s*(\d+)\s*次?")


def should_sync_uaf_detail(state: Any, *, interval_turns: int = 2) -> bool:
    """Return True when the UAF 15-sport detail modal should be synced on this turn."""
    if getattr(state, "scenario", "") != "uaf":
        return False
    ux = getattr(state, "uaf_extra", None) or {}
    last_sync = ux.get("_last_detail_sync_turn")
    if not isinstance(last_sync, int):
        return True
    cur_turn = int(getattr(state, "turn", 0))
    if cur_turn < last_sync:
        return True
    if cur_turn in _UAF_PRE_COMP_TURNS and last_sync != cur_turn:
        return True
    return (cur_turn - last_sync) >= max(1, int(interval_turns))


def _crop(img: Image.Image, box: list[int] | tuple[int, int, int, int]) -> Image.Image:
    x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    return img.crop((max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1)))


def _parse_int_text(text: str) -> int | None:
    return normalize_uaf_int(text)


def _pink_badge_mask(arr_rgb: np.ndarray) -> np.ndarray:
    """Detect vivid crimson/magenta UAF heat pills (``剩余N次``) and consultation badge."""
    if arr_rgb.size == 0:
        return np.zeros((0, 0), dtype=bool)
    hsv = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2HSV)
    return (
        (hsv[:, :, 0] >= 158)
        & (hsv[:, :, 0] <= 178)
        & (hsv[:, :, 1] >= 140)
        & (hsv[:, :, 2] >= 180)
    )


def _parse_button_lv(text: str, *, strict: bool) -> int | None:
    norm = unicodedata.normalize("NFKC", text or "").strip()
    m = _LV_STRICT_RE.search(norm) if strict else _LV_LOOSE_RE.search(norm)
    if m is None:
        return None
    val = int(m.group(1))
    return val if 1 <= val <= 100 else None


def _has_uaf_training_chrome(arr_rgb: np.ndarray) -> bool:
    """Verify opaque UAF training chrome (bottom-left white ``返回`` button + white stats bar)."""
    if arr_rgb.ndim != 3 or arr_rgb.shape[0] < 1236 or arr_rgb.shape[1] < 690:
        return False
    back = arr_rgb[1184:1236, 18:142]
    bhsv = cv2.cvtColor(back, cv2.COLOR_RGB2HSV)
    back_white = float(((bhsv[:, :, 1] < 35) & (bhsv[:, :, 2] > 225)).mean())
    if back_white < 0.35:
        return False
    sb = arr_rgb[850:908, 30:690]
    shsv = cv2.cvtColor(sb, cv2.COLOR_RGB2HSV)
    sb_white = float(((shsv[:, :, 1] < 35) & (shsv[:, :, 2] > 225)).mean())
    return sb_white >= 0.30


def _prepare_consult_badge_crops(c_arr: np.ndarray) -> tuple[Image.Image, Image.Image] | None:
    """Tight-crop pink consultation badge and build inner-circle black-on-white OCR image."""
    pm = _pink_badge_mask(c_arr)
    if pm.size == 0 or (float(pm.mean()) < 0.08 and int(pm.sum()) < 200):
        return None
    ys, xs = np.where(pm)
    tight = c_arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    tight_pad = cv2.copyMakeBorder(tight, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(240, 40, 120))
    raw_img = Image.fromarray(tight_pad)

    hsv = cv2.cvtColor(tight_pad, cv2.COLOR_RGB2HSV)
    h, w = tight_pad.shape[:2]
    cy, cx = h / 2.0, w / 2.0
    r_in = max(1.0, min(h - 16, w - 16) * 0.36)
    yy, xx = np.ogrid[:h, :w]
    inner = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_in * r_in)
    white = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 200) & inner
    if int(white.sum()) >= 8:
        bw = np.full((h, w, 3), 255, dtype=np.uint8)
        bw[white] = (20, 20, 20)
        ocr_img = Image.fromarray(bw)
    else:
        ocr_img = raw_img
    return (raw_img, ocr_img)


def _color_panel_fracs(arr_rgb: np.ndarray) -> tuple[float, float, float]:
    """Return ``(blue, red, yellow)`` vivid panel pixel fractions for modal disambiguation."""
    if arr_rgb.size == 0:
        return (0.0, 0.0, 0.0)
    hsv = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2HSV)
    blue = float(((hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 150)).mean())
    red = float((((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 166)) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 150)).mean())
    yellow = float(((hsv[:, :, 0] >= 16) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 170)).mean())
    return (blue, red, yellow)


class UafVisionPlugin(ScenarioVisionPlugin):
    """UAF overlay plugin calibrated against live CN 720x1280 screenshots."""

    scenario_name = "uaf"

    def classify_page_override(
        self,
        image_rgb: Any,
        layout: dict[str, Any],
    ) -> str | None:
        """Detect calibrated UAF ``training``, ``uaf_detail``, and ``uaf_consult`` screens (0 OCR)."""
        if not isinstance(layout, dict) or not bool(layout.get("calibrated", False)):
            return None
        ucfg = layout.get("uaf_training")
        if not isinstance(ucfg, dict):
            return None

        arr = np.asarray(image_rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[0] < 100 or arr.shape[1] < 100:
            return None

        # Green modal popups: disambiguate uaf_detail & uaf_consult purely via CV; leave others to FastPageGate.
        modal_box = (layout.get("page_anchors") or {}).get("detail_modal_title")
        if modal_box:
            x0, y0, x1, y1 = (int(v) for v in modal_box)
            mp = arr[max(0, y0) : min(arr.shape[0], y1), max(0, x0) : min(arr.shape[1], x1)]
            if mp.size > 0:
                mhsv = cv2.cvtColor(mp, cv2.COLOR_RGB2HSV)
                green_hdr = float(((mhsv[:, :, 0] >= 35) & (mhsv[:, :, 0] <= 78) & (mhsv[:, :, 1] >= 75) & (mhsv[:, :, 2] >= 100)).mean())
                if green_hdr >= 0.45:
                    h, w = arr.shape[:2]
                    if h >= 920 and w >= 690:
                        # uaf_detail: 3 stacked vertical left panels (blue/red/yellow)
                        b_v = _color_panel_fracs(arr[130:395, 28:220])[0]
                        r_v = _color_panel_fracs(arr[425:690, 28:220])[1]
                        y_v = _color_panel_fracs(arr[720:920, 28:220])[2]
                        if b_v >= 0.45 and r_v >= 0.45 and y_v >= 0.45:
                            return "uaf_detail"
                        # uaf_consult: 3 side-by-side swap category header bars (blue/red/yellow)
                        b_c = _color_panel_fracs(arr[830:865, 30:235])[0]
                        r_c = _color_panel_fracs(arr[830:865, 255:465])[1]
                        y_c = _color_panel_fracs(arr[830:865, 485:690])[2]
                        if b_c >= 0.45 and r_c >= 0.45 and y_c >= 0.45:
                            return "uaf_consult"
                    return None

        # Require visible energy bar
        ecfg = (layout.get("header") or {}).get("energy_bar")
        if not ecfg:
            return None
        strip = arr[int(ecfg["y0"]) : int(ecfg["y1"]), int(ecfg["x0"]) : int(ecfg["x1"])]
        if strip.size == 0:
            return None
        ehsv = cv2.cvtColor(strip, cv2.COLOR_RGB2HSV)
        eb_presence = float((((ehsv[:, :, 1] >= 80) & (ehsv[:, :, 2] >= 130)) | ((ehsv[:, :, 1] < 35) & (ehsv[:, :, 2] >= 75) & (ehsv[:, :, 2] <= 155))).mean())
        if eb_presence < 0.50:
            return None

        # Do not steal event popups (colored category banner + >=2 near-white option pills)
        ev_box = (layout.get("page_anchors") or {}).get("event_category")
        if ev_box:
            ex0, ey0, ex1, ey1 = (int(v) for v in ev_box)
            ep = arr[max(0, ey0) : min(arr.shape[0], ey1), max(0, ex0) : min(arr.shape[1], ex1)]
            if ep.size > 0:
                ev_hsv = cv2.cvtColor(ep, cv2.COLOR_RGB2HSV)
                ev_sat = float(((ev_hsv[:, :, 1] >= 90) & (ev_hsv[:, :, 2] >= 120)).mean())
                if ev_sat >= 0.45:
                    ev_pills = 0
                    for sbox in (layout.get("event") or {}).get("option_slots") or []:
                        sx0, sy0, sx1, sy1 = (int(v) for v in sbox)
                        sp = arr[max(0, sy0) : min(arr.shape[0], sy1), max(0, sx0) : min(arr.shape[1], sx1)]
                        if sp.size > 0 and float(((sp[:, :, 0] > 242) & (sp[:, :, 1] > 242) & (sp[:, :, 2] > 242)).mean()) >= 0.52:
                            ev_pills += 1
                    if ev_pills >= 2:
                        return None

        # Require >=3 UAF blue/red/yellow facility pills (guards against golden home Outing button in decide_chevron_y).
        pills = ucfg.get("facility_color_pills") or []
        hits = 0
        for box in pills[:5]:
            px0, py0, px1, py1 = (int(v) for v in box)
            patch = arr[max(0, py0) : min(arr.shape[0], py1), max(0, px0) : min(arr.shape[1], px1)]
            if patch.size > 0 and classify_uaf_color(patch, layout) is not None:
                hits += 1
        if hits >= 3 and _has_uaf_training_chrome(arr):
            return "training"
        return None

    def parse_training_overlay(
        self,
        image: Image.Image,
        layout: dict[str, Any],
        *,
        digit_net: Any | None = None,
        ocr: Any | None = None,
        selected_training: str | None = None,
        skip_turn_static: bool = False,
    ) -> UafTrainingState:
        img = normalize_to_canvas(image)
        cfg = layout if (isinstance(layout, dict) and "uaf_training" in layout) else load_uaf_layout()
        calibrated = bool(cfg.get("calibrated", False))
        state = UafTrainingState(calibrated=calibrated, selected_training=selected_training)
        setattr(state, "_turn_static_skipped", bool(skip_turn_static))
        if not calibrated or "uaf_training" not in cfg:
            return state

        ucfg = cfg["uaf_training"]

        # 1) Facility color pills (pure HSV CV, 0 OCR / 0 NN)
        colors: list[str | None] = []
        for box in ucfg.get("facility_color_pills") or []:
            colors.append(classify_uaf_color(_crop(img, box), cfg))
        if len(colors) == 5:
            state.turn_facility_colors = colors

        # 2) Sport name banner (Chinese text -> OCR only when not skipping static)
        if not skip_turn_static and ocr is not None and "sport_name_banner" in ucfg:
            state.selected_sport_name = str(ocr.read_line(_crop(img, ucfg["sport_name_banner"])) or "")

        # 3) Bottom 5 button sport levels (calibrated button_level_boxes with normal/linked/raised handling)
        has_level_boxes = isinstance(ucfg.get("button_level_boxes"), list) and len(ucfg["button_level_boxes"]) == 5
        if has_level_boxes and ocr is not None:
            sel_idx = _TRAINING_NAMES.index(selected_training) if selected_training in _TRAINING_NAMES else None
            tab_levels: list[int | None] = [None] * 5
            for idx, bdict in enumerate(ucfg["button_level_boxes"]):
                if not isinstance(bdict, dict):
                    continue
                if skip_turn_static and idx != sel_idx:
                    continue
                if sel_idx is not None and idx == sel_idx and "raised" in bdict:
                    raw = str(ocr.read_line(_crop(img, bdict["raised"]), upscale=2.0) or "")
                    lv = _parse_button_lv(raw, strict=False)
                    if lv is None:
                        lv = normalize_uaf_int(raw)
                        if lv is not None and not (1 <= lv <= 100):
                            lv = None
                    tab_levels[idx] = lv
                else:
                    raw_n = str(ocr.read_line(_crop(img, bdict["normal"]), upscale=2.0) or "") if "normal" in bdict else ""
                    lv = _parse_button_lv(raw_n, strict=True)
                    raw_l = ""
                    if lv is None and "linked" in bdict:
                        # Linked (连携) cards sit ~18px higher than normal cards.
                        raw_l = str(ocr.read_line(_crop(img, bdict["linked"]), upscale=2.0) or "")
                        lv = _parse_button_lv(raw_l, strict=True)
                    raw_r = ""
                    if lv is None and sel_idx is None and "raised" in bdict:
                        # When selected_training is unknown (e.g. standalone parse_uaf_overlay), also probe raised.
                        raw_r = str(ocr.read_line(_crop(img, bdict["raised"]), upscale=2.0) or "")
                        lv = _parse_button_lv(raw_r, strict=True)
                    if lv is None:
                        lv = (
                            _parse_button_lv(raw_n, strict=False)
                            or _parse_button_lv(raw_l, strict=False)
                            or _parse_button_lv(raw_r, strict=False)
                        )
                    tab_levels[idx] = lv
            state.tab_sport_levels = tab_levels
            if sel_idx is not None:
                state.selected_sport_level = tab_levels[sel_idx]

        # 4) Consultations badge (calibrated bobbing pink circle -> 0 OCR when absent, NFKC OCR when present)
        use_pink_consult = has_level_boxes and "consultations_left_box" in ucfg
        if use_pink_consult and not skip_turn_static:
            c_arr = np.asarray(_crop(img, ucfg["consultations_left_box"]), dtype=np.uint8)
            prepared = _prepare_consult_badge_crops(c_arr)
            if prepared is None:
                state.consultations_left = 0
            elif ocr is not None:
                raw_img, ocr_img = prepared
                raw_c = str(ocr.read_line(ocr_img, upscale=3.0) or "")
                val_c = normalize_uaf_int(raw_c)
                if val_c is None and ocr_img is not raw_img:
                    raw_c = str(ocr.read_line(raw_img, upscale=3.0) or "")
                    val_c = normalize_uaf_int(raw_c)
                if val_c is not None:
                    state.consultations_left = max(0, min(3, int(val_c)))

        # 5) Heat charge pills (calibrated crimson pills above left circles -> 0 OCR when absent)
        use_heat_pills = isinstance(ucfg.get("heat_pill_boxes"), dict)
        if use_heat_pills and not skip_turn_static:
            for c_name in _UAF_COLORS:
                hbox = ucfg["heat_pill_boxes"].get(c_name)
                if not hbox:
                    continue
                h_crop = _crop(img, hbox)
                h_arr = np.asarray(h_crop, dtype=np.uint8)
                pm = _pink_badge_mask(h_arr)
                if pm.size == 0 or float(pm.mean()) < 0.08:
                    state.heat_counters[c_name] = 0
                    if c_name not in state.parsed_heat_colors:
                        state.parsed_heat_colors.append(c_name)
                elif ocr is not None:
                    raw_h = unicodedata.normalize("NFKC", str(ocr.read_line(h_crop, upscale=2.5) or ""))
                    mh = _HEAT_RE.search(raw_h)
                    val_h = int(mh.group(1)) if mh else normalize_uaf_int(raw_h)
                    if val_h is not None:
                        state.heat_counters[c_name] = max(0, min(4, int(val_h)))
                        if c_name not in state.parsed_heat_colors:
                            state.parsed_heat_colors.append(c_name)

        # 5b) Left-side color total levels ("等级18" / "等级46" / "等级79") for exact Heat countdown & deficit tracking
        if not skip_turn_static and ocr is not None and isinstance(ucfg.get("color_total_level_boxes"), dict):
            for c_name in _UAF_COLORS:
                tbox = ucfg["color_total_level_boxes"].get(c_name)
                if not tbox:
                    continue
                raw_t = str(ocr.read_line(_crop(img, tbox), upscale=2.0) or "")
                val_t = normalize_uaf_int(raw_t)
                if val_t is not None and 5 <= val_t <= 500:
                    state.color_level_totals[c_name] = int(val_t)

        # 6) Batched numeric ROIs for legacy/synthetic stub layouts (sport_level_badge / heat_indicators)
        crops: list[Image.Image] = []
        kinds: list[str] = []
        keys: list[tuple[str, str]] = []

        if not has_level_boxes and "sport_level_badge" in ucfg:
            crops.append(_crop(img, ucfg["sport_level_badge"]))
            kinds.append("uaf_level")
            keys.append(("sport_level", ""))
        if not use_pink_consult and not skip_turn_static and "consultations_left_box" in ucfg:
            crops.append(_crop(img, ucfg["consultations_left_box"]))
            kinds.append("uaf_consult")
            keys.append(("consultations", ""))
        if not use_heat_pills and not skip_turn_static and isinstance(ucfg.get("heat_indicators"), dict):
            for c_name in _UAF_COLORS:
                if c_name in ucfg["heat_indicators"]:
                    crops.append(_crop(img, ucfg["heat_indicators"][c_name]))
                    kinds.append("uaf_heat")
                    keys.append(("heat", c_name))

        values = self._read_numeric_boxes(crops, kinds, digit_net=digit_net, ocr=ocr)
        for (tag, sub), val in zip(keys, values):
            if val is None:
                continue
            if tag == "sport_level":
                state.selected_sport_level = int(val)
            elif tag == "consultations":
                state.consultations_left = max(0, min(3, int(val)))
            elif tag == "heat":
                state.heat_counters[sub] = max(0, min(4, int(val)))
                if sub not in state.parsed_heat_colors:
                    state.parsed_heat_colors.append(sub)

        return state

    def parse_detail_grid(
        self,
        image: Image.Image,
        layout: dict[str, Any] | None = None,
        *,
        digit_net: Any | None = None,
        ocr: Any | None = None,
    ) -> dict[str, list[int]]:
        """Batch-read the 15-sport ``uaf_detail_grid.sport_levels_matrix`` via ``CoreDigitNet``."""
        img = normalize_to_canvas(image)
        cfg = layout if (isinstance(layout, dict) and "uaf_detail_grid" in layout) else load_uaf_layout()
        levels: dict[str, list[int]] = {c: [0, 0, 0, 0, 0] for c in _UAF_COLORS}
        if not cfg.get("calibrated", False):
            return levels

        matrix = (cfg.get("uaf_detail_grid") or {}).get("sport_levels_matrix") or {}
        full_crops: list[Image.Image] = []
        dnet_crops: list[Image.Image] = []
        kinds: list[str] = []
        coords: list[tuple[str, int]] = []
        for c_name in _UAF_COLORS:
            boxes = matrix.get(c_name) or []
            for idx, box in enumerate(boxes[:5]):
                x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                full_crops.append(_crop(img, (x0, y0, x1, y1)))
                # Strip the left "等级" prefix (~38px) on calibrated wide cells when feeding CoreDigitNet.
                if (x1 - x0) >= 55 and (x1 - (x0 + 38)) >= 16:
                    dnet_crops.append(_crop(img, (x0 + 38, y0, x1, y1)))
                else:
                    dnet_crops.append(_crop(img, (x0, y0, x1, y1)))
                kinds.append("uaf_level")
                coords.append((c_name, idx))

        if digit_net is not None and getattr(digit_net, "available", False):
            readings = digit_net.read_batch(dnet_crops, field_kinds=kinds, ocr_fallback=None)
            values: list[int | None] = [r.value for r in readings]
            for i, val in enumerate(values):
                if (val is None or val < 1 or val > 100) and ocr is not None:
                    raw = str(ocr.read_line(full_crops[i], upscale=2.5) or "")
                    values[i] = _parse_int_text(raw)
        elif ocr is not None:
            values = [_parse_int_text(str(ocr.read_line(c, upscale=2.5) or "")) for c in full_crops]
        else:
            values = [None] * len(full_crops)

        for (c_name, idx), val in zip(coords, values):
            if val is not None:
                levels[c_name][idx] = max(0, min(100, int(val)))
        return levels

    @staticmethod
    def _read_numeric_boxes(
        crops: list[Image.Image],
        kinds: list[str],
        *,
        digit_net: Any | None,
        ocr: Any | None,
    ) -> list[int | None]:
        if not crops:
            return []
        if digit_net is not None and getattr(digit_net, "available", False):
            readings = digit_net.read_batch(crops, field_kinds=kinds, ocr_fallback=ocr)
            return [r.value for r in readings]
        if ocr is None:
            return [None] * len(crops)
        out: list[int | None] = []
        for crop in crops:
            raw = str(ocr.read_line(crop) or "")
            out.append(_parse_int_text(raw))
        return out

    def apply_to_tracker(self, tracker: Any, overlay_state: Any) -> None:
        if overlay_state is None or not getattr(overlay_state, "calibrated", False):
            return
        skip_static = bool(getattr(overlay_state, "_turn_static_skipped", False))
        detail_parsed = bool(getattr(overlay_state, "detail_grid_parsed", False))
        prev = tracker.state.uaf_extra if isinstance(tracker.state.uaf_extra, dict) else {}
        cur: dict[str, Any] = dict(prev)

        # Preserve previously known non-zero 15-sport levels unless new non-zero values exist.
        prev_levels = {
            c_name: list((prev.get("uaf_levels") or {}).get(c_name) or [0, 0, 0, 0, 0])
            for c_name in _UAF_COLORS
        }
        raw_levels = getattr(overlay_state, "uaf_levels", None) or {}
        for c_name in _UAF_COLORS:
            row = raw_levels.get(c_name)
            if isinstance(row, list) and any(int(v or 0) > 0 for v in row):
                prev_levels[c_name] = [max(0, int(v or 0)) for v in row[:5]]

        if detail_parsed:
            has_nonzero = any(int(v or 0) > 0 for row in prev_levels.values() for v in row)
            if has_nonzero:
                cur_turn = int(getattr(tracker.state, "turn", 0))
                cur["uaf_levels"] = prev_levels
                cur["_last_detail_sync_turn"] = cur_turn
                cur["_detail_synced_turn"] = cur_turn
                if not isinstance(cur.get("_observed_color_totals"), dict):
                    cur["_observed_color_totals"] = {
                        c_name: sum(int(v or 0) for v in prev_levels[c_name][:5])
                        for c_name in _UAF_COLORS
                    }
            cur.setdefault("turn_facility_colors", list(prev.get("turn_facility_colors") or ["blue"] * 5)[:5])
            cur.setdefault("consultations_left", int(prev.get("consultations_left", 0) or 0))
            cur.setdefault("heat_counters", dict(prev.get("heat_counters") or {"blue": 0, "red": 0, "yellow": 0}))
            tracker.state.uaf_extra = cur
            return

        # Merge turn_facility_colors selectively (keep prior entries when current is None).
        prev_colors = list(prev.get("turn_facility_colors") or ["blue"] * 5)
        while len(prev_colors) < 5:
            prev_colors.append("blue")
        raw_colors = getattr(overlay_state, "turn_facility_colors", None) or []
        for i in range(min(5, len(raw_colors))):
            if raw_colors[i] is not None:
                prev_colors[i] = str(raw_colors[i])
        cur["turn_facility_colors"] = prev_colors[:5]

        cur_turn = int(getattr(tracker.state, "turn", 0))
        synced_same_turn = prev.get("_detail_synced_turn") == cur_turn
        cur_totals = getattr(overlay_state, "color_level_totals", None) or {}

        if not synced_same_turn:
            # Write all 5 observed tab_sport_levels into (turn_facility_colors[idx], idx) slots.
            observed_slots_by_color: dict[str, set[int]] = {c_name: set() for c_name in _UAF_COLORS}
            raw_tab_lvs = getattr(overlay_state, "tab_sport_levels", None) or []
            for idx in range(min(5, len(raw_tab_lvs))):
                lv_val = raw_tab_lvs[idx]
                tab_color = cur["turn_facility_colors"][idx]
                if lv_val is not None and tab_color in _UAF_COLORS:
                    prev_levels[tab_color][idx] = max(1, min(100, int(lv_val)))
                    observed_slots_by_color[tab_color].add(idx)

            # Backfill observed sport_level_badge into the matching (color, tab_idx) slot.
            sel_tab = getattr(overlay_state, "selected_training", None)
            sel_lv = getattr(overlay_state, "selected_sport_level", None)
            if sel_tab in _TRAINING_NAMES and sel_lv is not None:
                t_idx = _TRAINING_NAMES.index(sel_tab)
                tab_color = cur["turn_facility_colors"][t_idx]
                if tab_color in _UAF_COLORS:
                    prev_levels[tab_color][t_idx] = max(1, min(100, int(sel_lv)))
                    observed_slots_by_color[tab_color].add(t_idx)

            # Reconcile unseen sport level slots against observed left-side color totals
            # so Heat countdown and competition deficit match the live game exactly.
            if not skip_static:
                for c_name in _UAF_COLORS:
                    total_val = cur_totals.get(c_name)
                    if total_val is None:
                        continue
                    target_total = max(5, min(500, int(total_val)))
                    row = [max(1, min(100, int(v or 1))) for v in prev_levels[c_name][:5]]
                    while len(row) < 5:
                        row.append(1)
                    adjustable = [i for i in range(5) if i not in observed_slots_by_color[c_name]]
                    while adjustable:
                        cur_sum = sum(row)
                        if cur_sum == target_total:
                            break
                        if cur_sum < target_total:
                            cands = [i for i in adjustable if row[i] < 100]
                            if not cands:
                                break
                            best_i = min(cands, key=lambda i: (row[i], i))
                            row[best_i] += 1
                        else:
                            cands = [i for i in adjustable if row[i] > 1]
                            if not cands:
                                break
                            best_i = max(cands, key=lambda i: (row[i], -i))
                            row[best_i] -= 1
                    prev_levels[c_name] = row
        cur["uaf_levels"] = prev_levels

        # Track last_turn_not_train (+3 level bonus on next training) via total-level deltas,
        # mandatory/finale race turns, Ryoka capped outings, and mood/pt checks.
        cur_energy = int(getattr(tracker.state, "energy", 0))
        cur_mood = int(getattr(tracker.state, "mood", 3))
        cur_pt = int(getattr(tracker.state, "skill_pt", 0))
        mandatory_races = set(int(t) for t in (getattr(tracker.state, "mandatory_race_turns", None) or ()))
        race_turns = mandatory_races | _UAF_FINALE_RACE_TURNS

        if not skip_static and all(cur_totals.get(c_name) is not None for c_name in _UAF_COLORS):
            clean_totals = {c_name: int(cur_totals[c_name]) for c_name in _UAF_COLORS}
            prev_turn = prev.get("_last_uaf_turn")
            prev_totals = prev.get("_observed_color_totals")
            prev_energy = prev.get("_observed_energy")
            prev_mood = prev.get("_observed_mood")
            prev_pt = prev.get("_observed_pt")

            # Record competition pass bitmasks when scanning on/crossing a competition turn.
            # Competitions resolve AFTER the turn's training level gain, so use post-comp prev_levels.
            recorded_comps = dict(prev.get("_recorded_comp_masks") or {})
            for comp_idx, comp_turn in enumerate(_UAF_COMP_TURNS):
                if isinstance(prev_turn, int) and prev_turn <= comp_turn < cur_turn:
                    req_lv = _UAF_COMP_REQ_LV[comp_idx]
                    mask = 0
                    for c_idx, c_name in enumerate(_UAF_COLORS):
                        row = (prev_levels.get(c_name) or [0] * 5)[:5]
                        for t_idx, lv_v in enumerate(row):
                            if int(lv_v or 0) >= req_lv:
                                mask |= 1 << (c_idx * 5 + t_idx)
                    recorded_comps[str(comp_idx)] = int(mask)
            if recorded_comps:
                cur["_recorded_comp_masks"] = recorded_comps
                # Only publish win_history_mask when every completed comp (< cur_turn) is known,
                # so mid-run scans omit it and let C++ infer safely from sport_levels.
                needed = [i for i, ct in enumerate(_UAF_COMP_TURNS) if ct < cur_turn]
                if all(str(i) in recorded_comps for i in needed):
                    cur["win_history_mask"] = [int(recorded_comps.get(str(i), 0)) for i in range(5)]

            if (cur_turn - 1) in race_turns and (not isinstance(prev_turn, int) or prev_turn != cur_turn):
                cur["last_turn_not_train"] = True
            elif (
                isinstance(prev_turn, int)
                and isinstance(prev_totals, dict)
                and all(prev_totals.get(c_name) is not None for c_name in _UAF_COLORS)
            ):
                if cur_turn == prev_turn + 1:
                    deltas = [clean_totals[c_name] - int(prev_totals[c_name]) for c_name in _UAF_COLORS]

                    def _ok_ryoka_color(c_name: str, d: int) -> bool:
                        if d == 5:
                            return True
                        if 0 <= d < 5:
                            row_c = prev_levels.get(c_name) or []
                            return clean_totals[c_name] >= 496 or (
                                bool(row_c) and max(int(v or 0) for v in row_c) >= 100
                            )
                        return False

                    is_ryoka_outing = any(d > 0 for d in deltas) and all(
                        _ok_ryoka_color(c_name, d) for c_name, d in zip(_UAF_COLORS, deltas)
                    )
                    if all(d == 0 for d in deltas):
                        # Small fail drops mood -1 (energy unchanged); big fail drops mood -3, energy -10; neither gains Pt.
                        # Optional races drop energy -15, keep fans stale on training screen, keep mood >= prev, and add +30..70 Pt.
                        likely_train_fail = (
                            isinstance(prev_mood, int)
                            and cur_mood < prev_mood
                            and (not isinstance(prev_pt, int) or cur_pt <= prev_pt + 5)
                        )
                        cur["last_turn_not_train"] = not likely_train_fail
                        if isinstance(prev_energy, int) and cur_energy >= prev_energy + 20:
                            tracker.state.consecutive_races = 0
                    elif is_ryoka_outing:
                        cur["last_turn_not_train"] = True
                        tracker.state.consecutive_races = 0
                    elif any(d > 0 for d in deltas):
                        cur["last_turn_not_train"] = False
                        tracker.state.consecutive_races = 0
                elif cur_turn != prev_turn:
                    cur["last_turn_not_train"] = False
            cur["_last_uaf_turn"] = cur_turn
            cur["_observed_color_totals"] = clean_totals
            cur["_observed_energy"] = cur_energy
            cur["_observed_mood"] = cur_mood
            cur["_observed_pt"] = cur_pt

        # Preserve prior consultations_left when omitted or skipped on tabs 2..5.
        cons = getattr(overlay_state, "consultations_left", None)
        if cons is not None:
            cur["consultations_left"] = max(0, min(3, int(cons)))
        else:
            cur.setdefault("consultations_left", 0)

        # Only overwrite heat_counters for colors actually parsed (never zero prior charges on None).
        prev_heat = dict(prev.get("heat_counters") or {"blue": 0, "red": 0, "yellow": 0})
        if not skip_static:
            raw_heat = getattr(overlay_state, "heat_counters", None) or {}
            parsed_colors = getattr(overlay_state, "parsed_heat_colors", None)
            if parsed_colors:
                for c_name in parsed_colors:
                    if c_name in _UAF_COLORS and c_name in raw_heat:
                        prev_heat[c_name] = max(0, min(4, int(raw_heat[c_name])))
            elif isinstance(raw_heat, dict) and parsed_colors is None:
                for c_name in _UAF_COLORS:
                    if c_name in raw_heat:
                        prev_heat[c_name] = max(0, min(4, int(raw_heat[c_name])))
        cur["heat_counters"] = prev_heat

        tracker.state.uaf_extra = cur


__all__ = ["UafVisionPlugin", "should_sync_uaf_detail"]
