"""Ultra-fast CV page gate (< 0.5 ms) and HSV 5-level CN mood classifier (< 0.1 ms).

Replaces blocking RapidOCR calls on every frame with deterministic color/geometry
gates calibrated against CN URA calibration samples and live L'Arc recordings.
Falls back cleanly to legacy ``classify_page`` / RapidOCR whenever ambiguous.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from client.device.capture import normalize_to_canvas

TRAINING_NAMES: tuple[str, ...] = ("speed", "stamina", "power", "guts", "wit")

# Calibrated CN 5-level mood pill HSV hue ranges (OpenCV H in [0..179]) measured on
# the opaque pill body (left 75% of header.mood, excluding x>=652 sky/border bg).
# 1=极差(purple), 2=不佳(blue), 3=普通(yellow), 4=上佳/良好(orange), 5=极佳(pink/magenta)
_MOOD_HSV_SPECS: tuple[tuple[str, int, tuple[tuple[int, int], ...], int, int], ...] = (
    ("极佳", 5, ((158, 179), (0, 5)), 110, 190),
    ("上佳", 4, ((6, 16),), 125, 190),
    ("普通", 3, ((17, 40),), 115, 190),
    ("不佳", 2, ((92, 122),), 105, 175),
    ("极差", 1, ((124, 157),), 90, 155),
)


@dataclass(frozen=True)
class PageGateResult:
    page_type: str
    selected_tab: str | None = None
    used_ocr: bool = False
    reason: str = ""
    elapsed_ms: float = 0.0


def _to_canvas_rgb(image_or_arr: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image_or_arr, np.ndarray):
        arr = image_or_arr
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.shape[1] != 720 or arr.shape[0] != 1280:
            arr = cv2.resize(arr, (720, 1280), interpolation=cv2.INTER_AREA)
        return arr.astype(np.uint8, copy=False)
    img = normalize_to_canvas(image_or_arr)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _crop_arr(arr: np.ndarray, box: list[int] | tuple[int, int, int, int]) -> np.ndarray:
    h, w = arr.shape[:2]
    x0 = max(0, min(w, int(box[0])))
    y0 = max(0, min(h, int(box[1])))
    x1 = max(x0, min(w, int(box[2])))
    y1 = max(y0, min(h, int(box[3])))
    return arr[y0:y1, x0:x1]


def classify_mood_hsv(
    image_or_arr: Image.Image | np.ndarray,
    layout: dict[str, Any],
    *,
    pill_width_ratio: float = 0.74,
) -> tuple[str, int | None, float]:
    """Classify the CN 5-level mood pill via HSV in < 0.1 ms.

    Samples only the left ``pill_width_ratio`` of ``header.mood`` (``x=538..650``)
    so the bright blue background/sky visible at ``x=652..690`` on training screens
    never masquerades as mood 2 (不佳).
    """
    hcfg = layout.get("header") or {}
    mood_box = hcfg.get("mood")
    if not mood_box:
        return ("", None, 0.0)

    arr = _to_canvas_rgb(image_or_arr)
    x0, y0, x1, y1 = (int(v) for v in mood_box)
    # Trim the right quarter (x >= 652) where sky/energy backdrop leaks behind the badge.
    eff_x1 = x0 + max(16, int(round((x1 - x0) * float(pill_width_ratio))))
    patch = _crop_arr(arr, (x0, y0, eff_x1, y1))
    if patch.size == 0:
        return ("", None, 0.0)

    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Saturated bright pill body pixels; dark outline/white text are naturally excluded.
    valid_mask = (s_ch >= 90) & (v_ch >= 155)
    valid_ratio = float(valid_mask.mean())
    if valid_ratio < 0.25:
        return ("", None, 0.0)

    best_label = ""
    best_val: int | None = None
    best_count = 0
    total_valid = max(1, int(valid_mask.sum()))
    for label, mood_int, h_ranges, s_min, v_min in _MOOD_HSV_SPECS:
        h_ok = np.zeros_like(valid_mask)
        for lo, hi in h_ranges:
            h_ok |= (h_ch >= lo) & (h_ch <= hi)
        matched = int((h_ok & (s_ch >= s_min) & (v_ch >= v_min)).sum())
        if matched > best_count:
            best_count = matched
            best_label = label
            best_val = mood_int

    if best_val is None or best_count == 0:
        return ("", None, 0.0)

    purity = float(best_count) / float(total_valid)
    # Combine pixel coverage and hue purity for a calibrated [0..1] confidence score.
    conf = min(1.0, purity * min(1.0, valid_ratio / 0.55))
    return (best_label, best_val, round(conf, 4))


def detect_chevron_tab_from_rgb(arr: np.ndarray, tcfg: dict[str, Any]) -> str | None:
    """Return the training tab key (or ``ss_match``) displaying the golden ``决定`` chevron."""
    if "decide_chevron_y" not in tcfg or "button_centers_x" not in tcfg:
        return None
    y0, y1 = (int(v) for v in tcfg["decide_chevron_y"])
    candidates: list[tuple[str, int]] = list(zip(TRAINING_NAMES, (int(x) for x in tcfg["button_centers_x"])))
    if "ss_button_center_x" in tcfg:
        candidates.append(("ss_match", int(tcfg["ss_button_center_x"])))

    best_key: str | None = None
    best_ratio = 0.0
    for key, cx in candidates:
        patch = _crop_arr(arr, (cx - 35, y0, cx + 35, y1))
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        gold_ratio = float(
            ((hsv[:, :, 0] >= 22) & (hsv[:, :, 0] <= 31) & (hsv[:, :, 1] >= 165) & (hsv[:, :, 2] >= 225)).mean()
        )
        if gold_ratio > best_ratio:
            best_ratio = gold_ratio
            best_key = key
    return best_key if best_ratio >= 0.16 else None


def _detect_chevron_fast(arr: np.ndarray, tcfg: dict[str, Any]) -> str | None:
    return detect_chevron_tab_from_rgb(arr, tcfg)


def _energy_bar_presence(arr: np.ndarray, layout: dict[str, Any]) -> float:
    ecfg = (layout.get("header") or {}).get("energy_bar")
    if not ecfg:
        return 0.0
    strip = _crop_arr(arr, (ecfg["x0"], ecfg["y0"], ecfg["x1"], ecfg["y1"]))
    if strip.size == 0:
        return 0.0
    hsv = cv2.cvtColor(strip, cv2.COLOR_RGB2HSV)
    filled = (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 130)
    empty = (hsv[:, :, 1] < 35) & (hsv[:, :, 2] >= 75) & (hsv[:, :, 2] <= 155)
    return float((filled | empty).mean())


def _is_transition_frame(arr: np.ndarray) -> tuple[bool, str]:
    small = arr[::16, ::16]
    if small.size == 0:
        return (True, "empty")
    lum = 0.299 * small[:, :, 0].astype(np.float32) + 0.587 * small[:, :, 1].astype(np.float32) + 0.114 * small[:, :, 2].astype(np.float32)
    mean_lum = float(lum.mean())
    std_lum = float(lum.std())
    if mean_lum < 18.0:
        return (True, f"dark_fade(lum={mean_lum:.1f})")
    if mean_lum > 244.0 and std_lum < 14.0:
        return (True, f"white_flash(lum={mean_lum:.1f},std={std_lum:.1f})")
    if std_lum < 8.0:
        return (True, f"flat_transition(std={std_lum:.1f})")
    return (False, "")


class FastPageGate:
    """Deterministic sub-millisecond page classifier with zero OCR on happy paths."""

    def __init__(self, *, mood_conf_threshold: float = 0.65) -> None:
        self.mood_conf_threshold = float(mood_conf_threshold)

    def classify(
        self,
        image: Image.Image | np.ndarray,
        layout: dict[str, Any],
        ocr: Any | None = None,
        plugin: Any | None = None,
    ) -> PageGateResult:
        """Classify a 720x1280 frame into ``transition | training | event | home | detail | formation | card_detail | unknown``."""
        t0 = time.perf_counter()
        arr = _to_canvas_rgb(image)
        pa = layout.get("page_anchors") or {}
        tcfg = layout.get("training") or {}

        def _ret(page_type: str, reason: str, *, selected_tab: str | None = None, used_ocr: bool = False) -> PageGateResult:
            return PageGateResult(
                page_type=page_type,
                selected_tab=selected_tab,
                used_ocr=used_ocr,
                reason=reason,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 1) Transition / dark-fade / blank frame (0 OCR, never tap or mutate state)
        is_trans, trans_reason = _is_transition_frame(arr)
        if is_trans:
            return _ret("transition", trans_reason)

        # 2) Scenario plugin override hook (e.g. L'Arc SS/SSS or future UAF popups)
        if plugin is not None and hasattr(plugin, "classify_page_override"):
            override = plugin.classify_page_override(arr, layout)
            if override:
                sel = _detect_chevron_fast(arr, tcfg) if override == "training" else None
                return _ret(str(override), "plugin_override", selected_tab=sel)

        # 3) Modal popup framework (green/teal top header bar) -> 1x OCR title check
        modal_box = pa.get("detail_modal_title")
        if modal_box:
            m_patch = _crop_arr(arr, modal_box)
            if m_patch.size > 0:
                m_hsv = cv2.cvtColor(m_patch, cv2.COLOR_RGB2HSV)
                green_hdr = float(
                    ((m_hsv[:, :, 0] >= 35) & (m_hsv[:, :, 0] <= 78) & (m_hsv[:, :, 1] >= 75) & (m_hsv[:, :, 2] >= 100)).mean()
                )
                if green_hdr >= 0.45:
                    if ocr is not None:
                        title_pil = Image.fromarray(m_patch)
                        raw_title = str(ocr.read_line(title_pil) or "").replace(" ", "")
                        if "编成信息" in raw_title or ("编成" in raw_title and "信息" in raw_title):
                            return _ret("formation", f"modal_header({green_hdr:.2f})", used_ocr=True)
                        if "协助卡" in raw_title or "支援卡" in raw_title:
                            return _ret("card_detail", f"modal_header({green_hdr:.2f})", used_ocr=True)
                        if "商量" in raw_title:
                            return _ret("uaf_consult", f"modal_header({green_hdr:.2f})", used_ocr=True)
                        if any(k in raw_title for k in ("竞技", "运动等级", "UAF")):
                            return _ret("uaf_detail", f"modal_header({green_hdr:.2f})", used_ocr=True)
                        if "优俊少女详情" in raw_title or "详情" in raw_title:
                            return _ret("detail", f"modal_header({green_hdr:.2f})", used_ocr=True)
                    return _ret("detail", f"modal_header_cv({green_hdr:.2f})")

        # Bottom strip stats shared by training / home / event gates (4x stride -> <0.3 ms)
        strip_box = pa.get("home_actions_strip", (20, 960, 700, 1190))
        strip_patch = _crop_arr(arr, strip_box)[::4, ::4]
        bottom_green = 0.0
        bottom_white = 0.0
        if strip_patch.size > 0:
            s_hsv = cv2.cvtColor(strip_patch, cv2.COLOR_RGB2HSV)
            bottom_green = float(
                ((s_hsv[:, :, 0] >= 35) & (s_hsv[:, :, 0] <= 85) & (s_hsv[:, :, 1] >= 90) & (s_hsv[:, :, 2] >= 120)).mean()
            )
            bottom_white = float(((s_hsv[:, :, 1] < 40) & (s_hsv[:, :, 2] > 225)).mean())

        ebar_presence = _energy_bar_presence(arr, layout)

        # 4) Training screen: golden chevron OR strong green training bottom bar + energy bar
        is_uaf_cal = (layout.get("scenario") == "uaf") and bool(layout.get("calibrated", False))
        chev_tab = _detect_chevron_fast(arr, tcfg)
        if layout.get("scenario") == "uaf" and bottom_white >= 0.24 and bottom_green >= 0.05:
            # UAF home screen's golden 外出 button overlaps decide_chevron_y (gold=0.27);
            # avoid misclassifying bright white/green home action rows as training.
            chev_tab = None
        if is_uaf_cal and plugin is not None and chev_tab is not None:
            # Require bottom-left white 返回 button so race-day home golden 赛事 button never hijacks training.
            back = _crop_arr(arr, (18, 1184, 142, 1236))
            if back.size == 0:
                chev_tab = None
            else:
                bhsv = cv2.cvtColor(back, cv2.COLOR_RGB2HSV)
                if float(((bhsv[:, :, 1] < 35) & (bhsv[:, :, 2] > 225)).mean()) < 0.35:
                    chev_tab = None
        if chev_tab is not None and ebar_presence >= 0.50:
            return _ret("training", f"chevron({chev_tab})", selected_tab=chev_tab)
        if not is_uaf_cal and bottom_green >= 0.22 and ebar_presence >= 0.60:
            return _ret("training", f"green_bar({bottom_green:.2f})", selected_tab=chev_tab)

        # 5) Event popup: colored category banner + >= 2 bright near-white option pills
        ev_box = pa.get("event_category")
        ev_sat = 0.0
        if ev_box:
            ev_patch = _crop_arr(arr, ev_box)[::2, ::2]
            if ev_patch.size > 0:
                ev_hsv = cv2.cvtColor(ev_patch, cv2.COLOR_RGB2HSV)
                ev_sat = float(((ev_hsv[:, :, 1] >= 90) & (ev_hsv[:, :, 2] >= 120)).mean())
        ev_slots = (layout.get("event") or {}).get("option_slots") or []
        ev_pills = 0
        for sbox in ev_slots:
            sp = _crop_arr(arr, sbox)[::4, ::4]
            if sp.size == 0:
                continue
            nw = float(((sp[:, :, 0] > 230) & (sp[:, :, 1] > 230) & (sp[:, :, 2] > 230)).mean())
            if nw >= 0.35:
                ev_pills += 1
        # Real event popups dim/hide the green training buttons (bottom_green ~ 0.001);
        # mid-switch training bounce frames stay >= 0.12.
        if ev_sat >= 0.45 and ev_pills >= 2 and bottom_green < 0.08:
            return _ret("event", f"event_banner({ev_sat:.2f})+pills({ev_pills})")

        # 6) Home screen: visible energy bar + bright white action buttons + no event banner / training bar
        if ebar_presence >= 0.65 and bottom_white >= 0.14 and bottom_green < 0.18 and ev_pills < 2:
            return _ret("home", f"home_strip(w={bottom_white:.2f},eb={ebar_presence:.2f})")

        # 7) Safe OCR fallback on ambiguous frames so accuracy never regresses
        if ocr is not None:
            from client.vision.common_parser import classify_page as legacy_classify_page

            pil = image if isinstance(image, Image.Image) else Image.fromarray(arr)
            legacy_page = legacy_classify_page(pil, ocr, layout)
            return _ret(legacy_page, "legacy_ocr_fallback", used_ocr=True)

        return _ret("unknown", "ambiguous_no_ocr")


__all__ = [
    "FastPageGate",
    "PageGateResult",
    "classify_mood_hsv",
    "detect_chevron_tab_from_rgb",
]
