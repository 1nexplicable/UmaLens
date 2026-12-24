"""UAF Ready! GO! scenario visual overlay parser calibrated for CN 720x1280.

Reads ``client/layouts/720x1280_uaf.json`` and extracts UAF facility colors
(``blue | red | yellow``), all 5 bottom button sport levels, remaining
consultations badge, and heat charge pills into the C++ ``scenario_extra``
schema defined in ``design_doc_v2.md`` Section 4.2.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

from client.device.capture import normalize_to_canvas

from .common_parser import load_layout
from .ocr import OcrEngine


@dataclass
class UafTrainingState:
    calibrated: bool = False
    turn_facility_colors: list[str | None] = field(default_factory=lambda: [None, None, None, None, None])
    selected_sport_name: str = ""
    selected_sport_level: int | None = None
    selected_training: str | None = None
    tab_sport_levels: list[int | None] = field(default_factory=lambda: [None, None, None, None, None])
    consultations_left: int | None = None
    parsed_heat_colors: list[str] = field(default_factory=list)
    color_level_totals: dict[str, int | None] = field(
        default_factory=lambda: {"blue": None, "red": None, "yellow": None}
    )
    detail_grid_parsed: bool = False
    heat_counters: dict[str, int] = field(default_factory=lambda: {"blue": 0, "red": 0, "yellow": 0})
    uaf_levels: dict[str, list[int]] = field(
        default_factory=lambda: {
            "blue": [0, 0, 0, 0, 0],
            "red": [0, 0, 0, 0, 0],
            "yellow": [0, 0, 0, 0, 0],
        }
    )

    def to_scenario_extra(self) -> dict[str, Any]:
        """Convert to C++ ``state.scenario_extra`` payload format."""
        return {
            "turn_facility_colors": [c or "blue" for c in self.turn_facility_colors],
            "uaf_levels": self.uaf_levels,
            "consultations_left": 0 if self.consultations_left is None else self.consultations_left,
            "heat_counters": self.heat_counters,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_uaf_int(text: str) -> int | None:
    """Parse an integer after NFKC normalization (handles circled digits like ``③``)."""
    norm = unicodedata.normalize("NFKC", text or "")
    m = re.search(r"\d+", norm)
    return int(m.group()) if m else None


def load_uaf_layout() -> dict[str, Any]:
    return load_layout("720x1280_uaf.json")


def classify_uaf_color(patch: Image.Image | np.ndarray, uaf_layout: dict[str, Any]) -> str | None:
    """Classify a UAF facility color pill into ``blue | red | yellow | None``."""
    arr = np.asarray(patch.convert("RGB") if isinstance(patch, Image.Image) else patch, dtype=np.uint8)
    if arr.size == 0:
        return None
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    cfg = uaf_layout["uaf_color_hsv"]

    scores: dict[str, float] = {}
    bcfg = cfg["blue"]
    bh0, bh1 = bcfg["h_range"]
    bmask = (
        (hsv[:, :, 0] >= bh0)
        & (hsv[:, :, 0] <= bh1)
        & (hsv[:, :, 1] >= bcfg["s_min"])
        & (hsv[:, :, 2] >= bcfg["v_min"])
    )
    scores["blue"] = float(bmask.mean())

    rcfg = cfg["red"]
    rmask = np.zeros(hsv.shape[:2], dtype=bool)
    for rh0, rh1 in rcfg["h_ranges"]:
        rmask |= (hsv[:, :, 0] >= rh0) & (hsv[:, :, 0] <= rh1)
    rmask &= (hsv[:, :, 1] >= rcfg["s_min"]) & (hsv[:, :, 2] >= rcfg["v_min"])
    scores["red"] = float(rmask.mean())

    ycfg = cfg["yellow"]
    yh0, yh1 = ycfg["h_range"]
    ymask = (
        (hsv[:, :, 0] >= yh0)
        & (hsv[:, :, 0] <= yh1)
        & (hsv[:, :, 1] >= ycfg["s_min"])
        & (hsv[:, :, 2] >= ycfg["v_min"])
    )
    scores["yellow"] = float(ymask.mean())

    best_color = max(scores, key=lambda k: scores[k])
    return best_color if scores[best_color] >= 0.12 else None


def parse_uaf_overlay(
    image: Image.Image,
    ocr: OcrEngine | None = None,
    uaf_layout: dict[str, Any] | None = None,
) -> UafTrainingState:
    """Parse UAF training overlay elements using ``720x1280_uaf.json``."""
    img = normalize_to_canvas(image)
    cfg = uaf_layout if uaf_layout is not None else load_uaf_layout()
    calibrated = bool(cfg.get("calibrated", False))
    state = UafTrainingState(calibrated=calibrated)

    if not calibrated:
        return state

    engine = ocr if ocr is not None else OcrEngine()
    ucfg = cfg["uaf_training"]

    if "button_level_boxes" in ucfg:
        from .scenarios.uaf_plugin import UafVisionPlugin

        return UafVisionPlugin().parse_training_overlay(img, cfg, ocr=engine)

    colors: list[str | None] = []
    for box in ucfg["facility_color_pills"]:
        crop = img.crop(tuple(int(v) for v in box))
        colors.append(classify_uaf_color(crop, cfg))
    state.turn_facility_colors = colors

    if "sport_name_banner" in ucfg:
        sport_box = tuple(int(v) for v in ucfg["sport_name_banner"])
        state.selected_sport_name = engine.read_line(img.crop(sport_box))

    if "sport_level_badge" in ucfg:
        lv_box = tuple(int(v) for v in ucfg["sport_level_badge"])
        lv_txt = engine.read_line(img.crop(lv_box))
        state.selected_sport_level = normalize_uaf_int(lv_txt)

    if "consultations_left_box" in ucfg:
        c_box = tuple(int(v) for v in ucfg["consultations_left_box"])
        c_txt = engine.read_line(img.crop(c_box))
        state.consultations_left = normalize_uaf_int(c_txt)

    return state
