"""Common CN Uma Musume UI parsers, page classifier, CN date-to-turn mapping, and DB matchers.

All layout ROIs operate in ``720x1280`` pixel coordinates. Input images of any
9:16 portrait resolution are normalized cleanly to ``720x1280`` RGB before parsing.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from client.device.capture import CANVAS_SIZE, normalize_to_canvas
from client.paths import get_data_dir, get_layouts_dir

from .ocr import OcrEngine
from .portrait_matcher import PortraitMatcher, PortraitSlot

TRAINING_NAMES: tuple[str, ...] = ("speed", "stamina", "power", "guts", "wit")
TRAINING_CN_TO_KEY: dict[str, str] = {
    "速度": "speed",
    "耐力": "stamina",
    "力量": "power",
    "毅力": "guts",
    "智力": "wit",
}

APTITUDE_KEYS: tuple[str, ...] = (
    "turf",
    "dirt",
    "short",
    "mile",
    "medium",
    "long",
    "runner",
    "leader",
    "betweener",
    "chaser",
)
VALID_APTITUDE_GRADES: tuple[str, ...] = ("S", "A", "B", "C", "D", "E", "F", "G")

# CN server mood labels mapped to C++ engine scale 1..5.
MOOD_MAP: dict[str, int] = {
    "极差": 1,
    "绝不调": 1,
    "不佳": 2,
    "不调": 2,
    "普通": 3,
    "上佳": 4,
    "良好": 4,
    "好调": 4,
    "极佳": 5,
    "绝好调": 5,
}

STATUS_CN_MAP: dict[str, str] = {
    "幸运体质": "lucky_constitution",
    "正向思考": "positive_thinking",
    "爱娇": "charming",
    "爱娇○": "charming",
    "备受瞩目": "hot_topic",
    "擅长练习": "practice_perfect",
    "擅长练习○": "practice_perfect",
    "聪颖": "fast_learner",
    "熬夜": "night_owl",
    "偷懒癖": "slacker",
    "不擅长练习": "practice_poor",
    "偏头痛": "migraine",
    "发胖倾向": "slow_metabolism",
    "皮肤粗糙": "skin_outbreak",
}


@dataclass
class ParsedDate:
    raw_text: str
    normalized_text: str
    year_index: int | None  # 0=初级, 1=经典级, 2=高级, 3=终盘/总决赛
    month: int | None
    half: int | None  # 1=上半月, 2=下半月
    turn: int | None
    turns_left: int | None
    is_pre_debut: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EventMatch:
    event_id: str
    cn_title: str
    category: str
    owner_id: int
    option_count: int
    score: float
    matched_by: str
    options: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommonFrameParse:
    page_type: str  # "home" | "training" | "event" | "detail" | "unknown"
    canvas_size: tuple[int, int] = CANVAS_SIZE
    header: dict[str, Any] = field(default_factory=dict)
    home: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    event: dict[str, Any] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def _json_safe(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, dict):
                return {k: _json_safe(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_json_safe(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_json_safe(v) for v in obj)
            return obj

        return _json_safe(asdict(self))


def load_layout(name: str = "720x1280_common.json") -> dict[str, Any]:
    path = get_layouts_dir() / name
    if not path.is_file():
        raise FileNotFoundError(f"Layout file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_layout_for_scenario(scenario: str) -> dict[str, Any]:
    """Load the scenario-specific calibrated 720x1280 layout when available."""
    def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        merged = dict(base)
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = _deep_merge(merged[k], v)
            else:
                merged[k] = v
        return merged

    key = (scenario or "").strip().lower()
    if key in ("larc", "uaf"):
        scenario_path = get_layouts_dir() / f"720x1280_{key}.json"
        if scenario_path.is_file():
            cfg = json.loads(scenario_path.read_text(encoding="utf-8"))
            if cfg.get("calibrated"):
                inherits = cfg.get("inherits")
                if isinstance(inherits, str) and inherits:
                    base = load_layout(inherits)
                    merged = _deep_merge(base, cfg)
                    if "training" in merged and "header" in merged:
                        return merged
                elif "training" in cfg and "header" in cfg:
                    return cfg
    return load_layout("720x1280_common.json")


def _crop_box(image: Image.Image, box: list[int] | tuple[int, int, int, int]) -> Image.Image:
    x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    return image.crop((max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1)))


def _normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = re.sub(r"\s+", "", s)
    return s.strip()


def _parse_int_from_text(text: str, default: int | None = None) -> int | None:
    cleaned = text.replace(",", "").replace("，", "").strip()
    m = re.search(r"\d+", cleaned)
    return int(m.group()) if m else default


def parse_cn_date(date_text: str, turns_left: int | None = None) -> ParsedDate:
    """Parse CN date string (``初级 出道前``, ``初级 7月上半月``, etc.) into 0-based turn index (0..77)."""
    compact = _normalize_text(date_text)

    if "出道前" in compact:
        turn = None
        if turns_left is not None and 0 <= turns_left <= 11:
            turn = 11 - turns_left
        return ParsedDate(
            raw_text=date_text,
            normalized_text="初级 出道前",
            year_index=0,
            month=None,
            half=None,
            turn=turn,
            turns_left=turns_left,
            is_pre_debut=True,
        )

    if "出道战" in compact:
        return ParsedDate(
            raw_text=date_text,
            normalized_text="初级 出道战",
            year_index=0,
            month=6,
            half=2,
            turn=11,
            turns_left=turns_left,
            is_pre_debut=False,
        )

    # Match <year> <month>月<上/下>半月 (with tolerant regex for OCR punctuation)
    m = re.search(r"(初级|经典级?|高级|资深级?)\s*(\d{1,2})\s*月?\s*(上半月|下半月|上|下)", compact)
    if m:
        year_str, month_str, half_str = m.group(1), m.group(2), m.group(3)
        year_idx = 0 if year_str.startswith("初级") else (1 if year_str.startswith("经典") else 2)
        year_canon = ("初级", "经典级", "高级")[year_idx]
        month = max(1, min(12, int(month_str)))
        half = 1 if half_str.startswith("上") else 2
        turn = year_idx * 24 + (month - 1) * 2 + (half - 1)
        half_canon = "上半月" if half == 1 else "下半月"
        return ParsedDate(
            raw_text=date_text,
            normalized_text=f"{year_canon} {month}月{half_canon}",
            year_index=year_idx,
            month=month,
            half=half,
            turn=turn,
            turns_left=turns_left,
            is_pre_debut=False,
        )

    # Finale / URA / post-72 turns
    if any(k in compact for k in ("总决赛", "预选", "半决", "决赛", "终盘", "URA")):
        if "预选" in compact:
            turn = 72 if (turns_left is not None and turns_left > 0) else 73
        elif "半决" in compact:
            turn = 74 if (turns_left is not None and turns_left > 0) else 75
        elif "决赛" in compact:
            turn = 76 if (turns_left is not None and turns_left > 0) else 77
        else:
            turn = 72
        return ParsedDate(
            raw_text=date_text,
            normalized_text=date_text.strip(),
            year_index=3,
            month=None,
            half=None,
            turn=turn,
            turns_left=turns_left,
            is_pre_debut=False,
        )

    return ParsedDate(
        raw_text=date_text,
        normalized_text=date_text.strip(),
        year_index=None,
        month=None,
        half=None,
        turn=None,
        turns_left=turns_left,
        is_pre_debut=False,
    )


def turn_to_cn_date(turn: int) -> str:
    """Format a 0-based turn index (0..77) to CN date text."""
    if turn < 0:
        return "未知"
    if turn < 11:
        return "初级 出道前"
    if turn == 11:
        return "初级 6月下半月"
    if turn < 72:
        year_idx = turn // 24
        rem = turn % 24
        month = rem // 2 + 1
        half = "上半月" if (rem % 2 == 0) else "下半月"
        year_name = ("初级", "经典级", "高级")[year_idx]
        return f"{year_name} {month}月{half}"
    finale_names = {
        72: "总决赛预选赛前",
        73: "总决赛预选赛",
        74: "总决赛半决赛前",
        75: "总决赛半决赛",
        76: "总决赛前",
        77: "总决赛",
    }
    return finale_names.get(turn, "育成结束")


class EventIndex:
    """Fuzzy + exact CN event lookup index backed by ``data/events.json``."""

    def __init__(self, events: dict[str, dict[str, Any]]):
        self.events = events
        self._by_norm: dict[str, list[dict[str, Any]]] = {}
        for ev in events.values():
            for field_name in ("cn_title", "zh_alt_title"):
                title = ev.get(field_name)
                if not title:
                    continue
                norm = self._norm_title(str(title))
                if norm:
                    self._by_norm.setdefault(norm, []).append(ev)

    @staticmethod
    def _norm_title(title: str) -> str:
        s = unicodedata.normalize("NFKC", title)
        # Strip punctuation / whitespace for resilient OCR title matching
        s = re.sub(r"[\s·・!！?？,，。.~～…—\-_:：\"'“”‘’()（）\[\]【】]+", "", s)
        return s.lower()

    @classmethod
    def load(cls, path: Path | None = None) -> "EventIndex":
        target = path or (get_data_dir() / "events.json")
        if not target.is_file():
            return cls({})
        return cls(json.loads(target.read_text(encoding="utf-8")))

    def match(self, title_text: str, option_count: int | None = None, min_ratio: float = 0.65) -> EventMatch | None:
        q = self._norm_title(title_text)
        if not q or not self._by_norm:
            return None

        def _pick_best(cands: list[dict[str, Any]], base_score: float, method: str) -> EventMatch:
            def _rank(ev: dict[str, Any]) -> tuple[int, int, int]:
                opts = ev.get("options") or []
                opt_exact = 1 if (option_count is not None and len(opts) == option_count) else 0
                cn_live = 1 if ev.get("is_cn_live") else 0
                is_choice = 1 if ev.get("event_type") == "choice" else 0
                return (opt_exact, cn_live, is_choice)

            best = max(cands, key=_rank)
            return EventMatch(
                event_id=str(best.get("event_id", "")),
                cn_title=str(best.get("cn_title", "")),
                category=str(best.get("category", "")),
                owner_id=int(best.get("owner_id", 0) or 0),
                option_count=len(best.get("options") or []),
                score=round(base_score, 4),
                matched_by=method,
                options=list(best.get("options") or []),
            )

        if q in self._by_norm:
            return _pick_best(self._by_norm[q], 1.0, "exact")

        best_score = 0.0
        best_cands: list[dict[str, Any]] = []
        for norm_key, evs in self._by_norm.items():
            ratio = SequenceMatcher(None, q, norm_key).ratio()
            # Bonus if option_count matches so 3-opt events beat 2-opt lookalikes
            if option_count is not None and any(len(e.get("options") or []) == option_count for e in evs):
                eff = ratio + 0.04
            else:
                eff = ratio
            if ratio >= min_ratio and eff > best_score:
                best_score = eff
                best_cands = evs
        if best_cands:
            return _pick_best(best_cands, min(0.99, best_score), "fuzzy")
        return None


class UmaIndex:
    """CN Uma Musume lookup index backed by ``data/umas.json``."""

    def __init__(self, umas: dict[str, dict[str, Any]]):
        self.umas = umas
        self._by_norm: dict[str, dict[str, Any]] = {}
        for u in umas.values():
            name = u.get("cn_name")
            if name:
                self._by_norm[self._norm_name(str(name))] = u

    @staticmethod
    def _norm_name(name: str) -> str:
        s = unicodedata.normalize("NFKC", name)
        return re.sub(r"\s+", "", s).lower()

    @classmethod
    def load(cls, path: Path | None = None) -> "UmaIndex":
        target = path or (get_data_dir() / "umas.json")
        if not target.is_file():
            return cls({})
        return cls(json.loads(target.read_text(encoding="utf-8")))

    def match(self, name_text: str, min_ratio: float = 0.7) -> dict[str, Any] | None:
        q = self._norm_name(name_text)
        if not q or not self._by_norm:
            return None
        if q in self._by_norm:
            return self._by_norm[q]
        best_u: dict[str, Any] | None = None
        best_r = 0.0
        for norm_k, u in self._by_norm.items():
            r = SequenceMatcher(None, q, norm_k).ratio()
            if r >= min_ratio and r > best_r:
                best_r = r
                best_u = u
        return best_u


def _measure_energy_pct(image: Image.Image, layout: dict[str, Any]) -> tuple[float, float]:
    """Measure ``(current_energy_pct, post_training_energy_pct)`` from the top energy gauge."""
    ecfg = layout["header"]["energy_bar"]
    x0, x1 = int(ecfg["x0"]), int(ecfg["x1"])
    y0, y1 = int(ecfg["y0"]), int(ecfg["y1"])
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    strip = arr[y0:y1, x0:x1]
    if strip.size == 0:
        return (0.0, 0.0)
    hsv = cv2.cvtColor(strip, cv2.COLOR_RGB2HSV)
    # Filled gauge pixels (both bright and darkened cost-preview) are strongly saturated (S>=80, V>=130),
    # whereas empty gauge is neutral gray (RGB ~117,117,117, S~0).
    col_colored = ((hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 130)).mean(axis=0) >= 0.4
    col_bright = ((hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 195)).mean(axis=0) >= 0.4
    width = max(1, x1 - x0)
    cur_pct = round(100.0 * float(col_colored.sum()) / width, 1)
    bright_pct = round(100.0 * float(col_bright.sum()) / width, 1)
    return (cur_pct, bright_pct)


def _match_mood(mood_text: str) -> tuple[str, int | None]:
    norm = _normalize_text(mood_text)
    for cn_label, val in MOOD_MAP.items():
        if cn_label in norm:
            return (cn_label, val)
    return (mood_text.strip(), None)


def classify_page(
    image: Image.Image,
    ocr: OcrEngine,
    layout: dict[str, Any],
) -> str:
    """Classify a 720x1280 frame into ``home | training | event | detail | unknown``."""
    img = normalize_to_canvas(image)
    pa = layout["page_anchors"]

    detail_title = _normalize_text(ocr.read_line(_crop_box(img, pa["detail_modal_title"])))
    if "编成信息" in detail_title or ("编成" in detail_title and "信息" in detail_title):
        return "formation"
    if "商量" in detail_title:
        return "uaf_consult"
    if any(k in detail_title for k in ("竞技", "运动等级", "UAF")):
        return "uaf_detail"
    if "优俊少女详情" in detail_title or ("详情" in detail_title and len(detail_title) >= 4):
        return "detail"

    badge = _normalize_text(ocr.read_line(_crop_box(img, pa["header_badge"])))
    if "训练" in badge or "群星赛" in badge or "超星赛" in badge:
        return "training"

    if "养成" in badge:
        ev_cat = _normalize_text(ocr.read_line(_crop_box(img, pa["event_category"])))
        if "事件" in ev_cat:
            return "event"
        return "home"

    # Fallbacks when top-left badge is partially obscured
    fail_lbl = _normalize_text(ocr.read_line(_crop_box(img, pa["training_fail_rate_label"])))
    if "失败率" in fail_lbl:
        return "training"

    ev_cat = _normalize_text(ocr.read_line(_crop_box(img, pa["event_category"])))
    if "事件" in ev_cat:
        return "event"

    skill_pt_txt = _normalize_text(ocr.read_line(_crop_box(img, layout["stats_bar"]["skill_pt"])))
    if skill_pt_txt.isdigit():
        return "home"

    return "unknown"


def parse_header(
    image: Image.Image,
    ocr: OcrEngine,
    layout: dict[str, Any],
) -> dict[str, Any]:
    """Parse date, remaining turns, goal/fans remaining, energy percentage, and mood."""
    img = normalize_to_canvas(image)
    hcfg = layout["header"]

    date_raw = ocr.read_line(_crop_box(img, hcfg["date"]))
    turns_raw = ocr.read_line(_crop_box(img, hcfg["turns_left"]))
    turns_left = _parse_int_from_text(turns_raw)
    parsed_date = parse_cn_date(date_raw, turns_left=turns_left)

    goal_lines = [b.text for b in sorted(ocr.read(_crop_box(img, hcfg["goal_box"])), key=lambda b: (b.y0, b.x0))]
    goal_text = " ".join(goal_lines)
    fans_remaining = None
    for line in goal_lines:
        m_fans = re.search(r"([\d,]+)\s*人?", line)
        if ("剩余" in goal_text or "人" in line) and m_fans and ("获得" not in line):
            fans_remaining = int(m_fans.group(1).replace(",", ""))
    if fans_remaining is None:
        m_rem = re.search(r"剩余[^\d]*([\d,]+)", goal_text)
        if m_rem:
            fans_remaining = int(m_rem.group(1).replace(",", ""))

    energy_pct, energy_after_pct = _measure_energy_pct(img, layout)
    mood_raw = ocr.read_line(_crop_box(img, hcfg["mood"]))
    mood_cn, mood_val = _match_mood(mood_raw)

    return {
        "date_text": parsed_date.normalized_text,
        "date_raw": date_raw,
        "turn": parsed_date.turn,
        "turns_left": turns_left,
        "is_pre_debut": parsed_date.is_pre_debut,
        "goal_text": goal_text,
        "fans_remaining": fans_remaining,
        "energy_pct": energy_pct,
        "energy_after_training_pct": energy_after_pct,
        "mood_text": mood_cn,
        "mood": mood_val,
    }


def _parse_stats_strip(image: Image.Image, ocr: OcrEngine, stats_cfg: dict[str, Any]) -> dict[str, Any]:
    stats: list[int | None] = []
    caps: list[int | None] = []
    for box in stats_cfg["stat_values"]:
        txt = ocr.read_line(_crop_box(image, box))
        stats.append(_parse_int_from_text(txt))
    for box in stats_cfg["stat_caps"]:
        txt = ocr.read_line(_crop_box(image, box))
        caps.append(_parse_int_from_text(txt))

    skill_pt = None
    if "skill_pt" in stats_cfg:
        pt_txt = ocr.read_line(_crop_box(image, stats_cfg["skill_pt"]))
        skill_pt = _parse_int_from_text(pt_txt)
    return {"stats": stats, "stat_caps": caps, "skill_pt": skill_pt}


def parse_home(
    image: Image.Image,
    ocr: OcrEngine,
    layout: dict[str, Any],
) -> dict[str, Any]:
    """Parse career home screen stats, caps, and skill_pt (plus header)."""
    img = normalize_to_canvas(image)
    out = _parse_stats_strip(img, ocr, layout["stats_bar"])
    return out


def _parse_training_delta_col(crop: Image.Image, ocr: OcrEngine) -> int:
    """Detect and OCR an orange-outlined white ``+N`` training gain in a stat/pt delta ROI."""
    arr = np.asarray(crop.convert("RGB"), dtype=np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    white = (hsv[:, :, 1] < 50) & (hsv[:, :, 2] > 230)
    orange = ((hsv[:, :, 0] <= 22) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 145) & (hsv[:, :, 2] >= 155)
    dilated = cv2.dilate(orange.astype(np.uint8), np.ones((9, 9), np.uint8))
    core_px = int((white & (dilated > 0)).sum())
    if core_px < 120:
        return 0

    text = ocr.read_line(crop, upscale=2.0)
    val = _parse_int_from_text(text)
    if val is None:
        boxes = ocr.read(crop, upscale=2.0)
        text = "".join(b.text for b in boxes) if boxes else text
        val = _parse_int_from_text(text, default=0)
    return int(val or 0)


def _detect_training_button_hints(image: Image.Image, tcfg: dict[str, Any]) -> list[bool]:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    dx0, dx1 = [int(v) for v in tcfg["button_hint_dx"]]
    yr_raised = tcfg["button_hint_y_ranges"]["raised"]
    yr_normal = tcfg["button_hint_y_ranges"]["normal"]
    hints: list[bool] = []
    for cx in tcfg["button_centers_x"]:
        found = False
        for y0, y1 in (yr_raised, yr_normal):
            patch = arr[int(y0) : int(y1), int(cx) + dx0 : int(cx) + dx1]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
            crimson_px = int(((hsv[:, :, 0] >= 165) & (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 200)).sum())
            white_px = int(((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 235)).sum())
            if crimson_px >= 180 and white_px >= 25:
                found = True
                break
        hints.append(found)
    return hints


def _parse_star_delta_col(crop: Image.Image, ocr: OcrEngine) -> int:
    """Detect and OCR a blue-star-outlined white ``+N`` L'Arc expectation bonus in a delta ROI."""
    arr = np.asarray(crop.convert("RGB"), dtype=np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    white = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 225)
    blue_outline = (hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 122) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 140)
    orange_text = ((hsv[:, :, 0] <= 22) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 150)
    if int(blue_outline.sum()) < 140 or int(white.sum()) < 180 or int(orange_text.sum()) < 90:
        return 0
    text = ocr.read_line(crop, upscale=2.0)
    val = _parse_int_from_text(text)
    if val is None:
        boxes = ocr.read(crop, upscale=2.0)
        text = "".join(b.text for b in boxes) if boxes else text
        val = _parse_int_from_text(text, default=0)
    return int(val or 0)


def _has_uaf_bonus_pill(image_or_arr: Image.Image | np.ndarray) -> bool:
    """Return True if a UAF ``bonus_deltas`` crop contains a glowing gold/blue-flame ``+N`` pill.

    Runs independently of ``base_deltas[i]`` because UAF Blue Heat grants bonus pills
    even on stats whose orange base gain is ``0`` (e.g. Stamina/Wit ``+3``).
    Requires white pill body, warm orange ``+N`` text core, and gold pill border so
    white/red tracksuit sleeves or arena lights never trigger false positives.
    """
    arr = (
        image_or_arr
        if isinstance(image_or_arr, np.ndarray)
        else np.asarray(image_or_arr.convert("RGB"), dtype=np.uint8)
    )
    if arr.size == 0:
        return False
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    white = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 230)
    orange = ((hsv[:, :, 0] <= 22) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 155)
    gold = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 190)
    w_sum = int(white.sum())
    o_sum = int(orange.sum())
    g_sum = int(gold.sum())
    if w_sum < 200 or o_sum < 180 or g_sum < 220:
        return False
    dilated = cv2.dilate(orange.astype(np.uint8), np.ones((7, 7), np.uint8))
    ovl = int((white & (dilated > 0)).sum())
    if ovl < 100:
        return False
    # Standard white-body pill OR golden-pulsing Blue Heat pill (white core shrinks during glow cycle).
    return w_sum >= 450 or (g_sum >= 1000 and o_sum >= 500 and ovl >= 150)


def _parse_uaf_bonus_delta_col(crop: Image.Image, ocr: OcrEngine) -> int:
    """Detect and OCR a glowing white/gold or blue-flame UAF bonus ``+N`` pill."""
    if not _has_uaf_bonus_pill(crop):
        return 0
    text = ocr.read_line(crop, upscale=2.0)
    if "+" in text:
        val = _parse_int_from_text(text)
        if val is not None:
            return int(val)
    boxes = ocr.read(crop, upscale=2.0)
    joined = "".join(b.text for b in boxes) if boxes else text
    if "+" in joined:
        val = _parse_int_from_text(joined, default=0)
        return int(val or 0)
    val = _parse_int_from_text(text)
    return int(val or 0) if val is not None else 0


def _detect_selected_tab_by_chevron(image: Image.Image, tcfg: dict[str, Any]) -> str | None:
    """Detect which training tab (or ``ss_match``) currently displays the golden ``决定`` chevron."""
    if "decide_chevron_y" not in tcfg:
        return None
    y0, y1 = [int(v) for v in tcfg["decide_chevron_y"]]
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    candidates: list[tuple[str, int]] = list(zip(TRAINING_NAMES, [int(x) for x in tcfg["button_centers_x"]]))
    if "ss_button_center_x" in tcfg:
        candidates.append(("ss_match", int(tcfg["ss_button_center_x"])))
    best_key: str | None = None
    best_ratio = 0.0
    for key, cx in candidates:
        patch = arr[y0:y1, max(0, cx - 35) : min(arr.shape[1], cx + 35)]
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        gold_ratio = float(
            ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 200)).mean()
        )
        if gold_ratio > best_ratio:
            best_ratio = gold_ratio
            best_key = key
    return best_key if best_ratio >= 0.16 else None


def parse_training(
    image: Image.Image,
    ocr: OcrEngine,
    layout: dict[str, Any],
    portrait_matcher: PortraitMatcher | None = None,
    update_portrait_cache: bool = True,
    skip_stats: bool = False,
    known_selected_training: str | None = None,
) -> dict[str, Any]:
    """Parse training screen: selected facility/level, deltas, fail rate, stats, hints, and portraits."""
    img = normalize_to_canvas(image)
    tcfg = layout["training"]
    pa = layout.get("page_anchors", {})

    is_uaf = str(layout.get("scenario") or "") == "uaf"
    if is_uaf:
        # UAF banners show sport category/name (e.g. 格斗项目 / 神速空手道), not stat names;
        # lock selected_training directly to the golden 决定 chevron.
        is_ss_tab = False
        banner_txt = ""
        sub_banner_txt = ""
        selected_training: str | None = (
            known_selected_training
            if known_selected_training in TRAINING_NAMES
            else _detect_selected_tab_by_chevron(img, tcfg)
        )
    elif known_selected_training in TRAINING_NAMES:
        is_ss_tab = False
        banner_txt = ocr.read_line(_crop_box(img, tcfg["facility_banner"]))
        sub_banner_txt = ""
        selected_training = known_selected_training
        for cn_name, key in TRAINING_CN_TO_KEY.items():
            if cn_name in banner_txt:
                selected_training = key
                break
    else:
        header_badge = _normalize_text(ocr.read_line(_crop_box(img, pa["header_badge"]))) if "header_badge" in pa else ""
        is_ss_tab = ("群星赛" in header_badge) or ("超星赛" in header_badge)

        banner_txt = "" if is_ss_tab else ocr.read_line(_crop_box(img, tcfg["facility_banner"]))
        sub_banner_txt = "" if is_ss_tab else ocr.read_line(_crop_box(img, tcfg["sub_banner"]))
        selected_training = "ss_match" if is_ss_tab else None
        if selected_training is None:
            for cn_name, key in TRAINING_CN_TO_KEY.items():
                if cn_name in banner_txt:
                    selected_training = key
                    break
        if selected_training is None:
            selected_training = _detect_selected_tab_by_chevron(img, tcfg)
            if selected_training == "ss_match":
                is_ss_tab = True

    lv_match = re.search(r"等级\s*(\d+)|[Ll][Vv]\.?\s*(\d+)", banner_txt)
    facility_level = int(lv_match.group(1) or lv_match.group(2)) if lv_match else None

    base_deltas = [_parse_training_delta_col(_crop_box(img, box), ocr) for box in tcfg["deltas"]]
    has_bonus = "bonus_deltas" in tcfg
    bonus_deltas = (
        [_parse_uaf_bonus_delta_col(_crop_box(img, box), ocr) for box in tcfg["bonus_deltas"]]
        if has_bonus
        else [0] * len(base_deltas)
    )
    star_deltas = (
        [
            (_parse_star_delta_col(_crop_box(img, box), ocr) if (is_ss_tab or base_deltas[i] > 0) else 0)
            for i, box in enumerate(tcfg["star_deltas"])
        ]
        if "star_deltas" in tcfg
        else [0] * len(base_deltas)
    )
    # On L'Arc tabs add blue star bonus; on UAF tabs add top bonus pills (independent of base_deltas).
    if has_bonus and not is_ss_tab:
        deltas = [b + u for b, u in zip(base_deltas, bonus_deltas)]
    elif "star_deltas" in tcfg and not is_ss_tab:
        deltas = [b + s for b, s in zip(base_deltas, star_deltas)]
    else:
        deltas = base_deltas

    fail_box = tcfg["fail_rate"]
    if selected_training and isinstance(tcfg.get("fail_rate_by_tab"), dict) and selected_training in tcfg["fail_rate_by_tab"]:
        fail_box = tcfg["fail_rate_by_tab"][selected_training]
    fail_rate_pct = None if is_ss_tab else _parse_int_from_text(ocr.read_line(_crop_box(img, fail_box)))

    stats_data = (
        {"stats": [], "stat_caps": [], "skill_pt": None}
        if skip_stats
        else _parse_stats_strip(img, ocr, layout["stats_bar"])
    )
    button_hints = _detect_training_button_hints(img, tcfg)

    portraits: list[PortraitSlot] = []
    if not is_ss_tab:
        matcher = portrait_matcher or PortraitMatcher(cache_enabled=update_portrait_cache)
        portraits = matcher.analyze_slots(img, layout, update_cache=update_portrait_cache)

    out_training: dict[str, Any] = {
        "selected_training": selected_training,
        "facility_level": facility_level,
        "facility_banner": banner_txt,
        "sub_banner": sub_banner_txt,
        "deltas": deltas,
        "fail_rate_pct": fail_rate_pct,
        "stats": stats_data["stats"],
        "stat_caps": stats_data["stat_caps"],
        "skill_pt": stats_data["skill_pt"],
        "button_hints": button_hints,
        "portraits": [p.to_dict() for p in portraits],
    }
    if has_bonus:
        out_training["base_deltas"] = base_deltas
        out_training["bonus_deltas"] = bonus_deltas
    if "star_deltas" in tcfg:
        out_training["base_deltas"] = base_deltas
        out_training["star_deltas"] = star_deltas
    return out_training


def is_event_option_slot(crop: Image.Image) -> bool:
    """Return True if an option slot crop contains a bright near-white/pastel event option pill."""
    arr = np.asarray(crop.convert("RGB"), dtype=np.uint8)
    if arr.size == 0:
        return False
    near_white_ratio = float(((arr[:, :, 0] > 230) & (arr[:, :, 1] > 230) & (arr[:, :, 2] > 230)).mean())
    return near_white_ratio >= 0.35


def _detect_event_options(image: Image.Image, ocr: OcrEngine, ecfg: dict[str, Any]) -> list[str]:
    """Extract option texts from the event options region (supports 2..5 options)."""
    options: list[str] = []
    for slot_box in ecfg["option_slots"]:
        crop = _crop_box(image, slot_box)
        if not is_event_option_slot(crop):
            continue
        txt = ocr.read_text(crop, upscale=2.0)
        if txt:
            options.append(txt)
    if options:
        return options

    # Fallback: scan entire options_region and return detected boxes top-to-bottom
    reg = _crop_box(image, ecfg["options_region"])
    boxes = sorted(ocr.read(reg, upscale=2.0), key=lambda b: (b.y0, b.x0))
    return [b.text for b in boxes if b.text]


def _count_event_option_slots_cv(image: Image.Image, ecfg: dict[str, Any]) -> int:
    """Count visible bright near-white/pastel event option pills using pure CV (< 0.5 ms)."""
    count = 0
    for slot_box in ecfg.get("option_slots", []):
        if is_event_option_slot(_crop_box(image, slot_box)):
            count += 1
    return count


def parse_event(
    image: Image.Image,
    ocr: OcrEngine,
    layout: dict[str, Any],
    event_index: EventIndex | None = None,
    fast_skip_option_ocr: bool = False,
) -> dict[str, Any]:
    """Parse event popup category, title, options, and match against ``data/events.json``."""
    img = normalize_to_canvas(image)
    ecfg = layout["event"]
    idx = event_index if event_index is not None else EventIndex.load()
    title = ocr.read_line(_crop_box(img, ecfg["title"]))

    if fast_skip_option_ocr:
        cv_opt_count = _count_event_option_slots_cv(img, ecfg)
        matched = idx.match(title, option_count=cv_opt_count if cv_opt_count > 0 else None)
        if matched is not None and matched.score >= 0.85 and matched.options:
            options = [str(o.get("label") or f"选项{i + 1}") for i, o in enumerate(matched.options)]
            return {
                "event_category": matched.category,
                "event_title": title,
                "options": options,
                "matched_event": matched.to_dict(),
            }

    category = ocr.read_line(_crop_box(img, ecfg["category"]))
    options = _detect_event_options(img, ocr, ecfg)
    matched = idx.match(title, option_count=len(options) if options else None)

    return {
        "event_category": category,
        "event_title": title,
        "options": options,
        "matched_event": matched.to_dict() if matched else None,
    }


def _count_uma_stars(image: Image.Image, dcfg: dict[str, Any]) -> int:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    y0, y1 = [int(v) for v in dcfg["stars_y"]]
    stars = 0
    for sx0, sx1 in dcfg["stars_x"]:
        patch = arr[y0:y1, int(sx0) : int(sx1)]
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        gold = (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 190)
        if float(gold.mean()) >= 0.25:
            stars += 1
    return stars


def _parse_aptitude_grade(crop: Image.Image, ocr: OcrEngine) -> str | None:
    txt = ocr.read_line(crop, upscale=2.0, min_score=0.25).upper().strip()
    for ch in txt:
        if ch in VALID_APTITUDE_GRADES:
            return ch
    return None


def _parse_growth_rate(crop: Image.Image, ocr: OcrEngine) -> int | None:
    txt = ocr.read_line(crop, upscale=2.0)
    m = re.search(r"(\d{1,2})\s*%?", txt)
    return int(m.group(1)) if m else None


def parse_uma_detail(
    image: Image.Image,
    ocr: OcrEngine,
    layout: dict[str, Any],
    uma_index: UmaIndex | None = None,
) -> dict[str, Any]:
    """Parse Uma detail popup: name/id, stars, awakening, stats/caps, aptitudes, growth, statuses."""
    img = normalize_to_canvas(image)
    dcfg = layout["detail"]

    name_boxes = sorted(ocr.read(_crop_box(img, dcfg["uma_name"])), key=lambda b: (b.y0, b.x0))
    uma_name = " ".join(b.text for b in name_boxes).strip()
    # Normalize `[星光跃动] 小栗帽` -> keep space between costume and name
    uma_name = re.sub(r"\]\s*", "] ", uma_name).strip()

    idx = uma_index if uma_index is not None else UmaIndex.load()
    matched_uma = idx.match(uma_name)

    awakening_txt = ocr.read_line(_crop_box(img, dcfg["awakening"]))
    awakening_level = _parse_int_from_text(awakening_txt)
    uma_stars = _count_uma_stars(img, dcfg)

    stats_data = _parse_stats_strip(img, ocr, dcfg)
    aptitudes = {key: _parse_aptitude_grade(_crop_box(img, box), ocr) for key, box in dcfg["aptitudes"].items()}
    growth_rates = [_parse_growth_rate(_crop_box(img, box), ocr) for box in dcfg["growth_rates"]]

    status_boxes = sorted(ocr.read(_crop_box(img, dcfg["status_area"])), key=lambda b: (b.y0, b.x0))
    statuses: list[dict[str, str]] = []
    seen_cn: set[str] = set()
    for box in status_boxes:
        clean = _normalize_text(box.text)
        for cn_key, canonical in STATUS_CN_MAP.items():
            if cn_key in clean and cn_key not in seen_cn:
                seen_cn.add(cn_key)
                statuses.append({"cn_name": cn_key, "canonical_key": canonical})
    # If status card title wasn't in our fixed dictionary yet, keep first high-confidence status line
    if not statuses and status_boxes:
        first = status_boxes[0].text.strip()
        if first:
            statuses.append({"cn_name": first, "canonical_key": "unknown"})

    return {
        "uma_name": uma_name,
        "matched_uma_id": int(matched_uma["uma_id"]) if matched_uma else None,
        "uma_stars": uma_stars,
        "awakening_level": awakening_level,
        "stats": stats_data["stats"],
        "stat_caps": stats_data["stat_caps"],
        "aptitudes": aptitudes,
        "growth_rates": growth_rates,
        "statuses": statuses,
    }


def parse_frame(
    image: Image.Image,
    ocr: OcrEngine | None = None,
    layout: dict[str, Any] | None = None,
    portrait_matcher: PortraitMatcher | None = None,
    event_index: EventIndex | None = None,
    uma_index: UmaIndex | None = None,
    update_portrait_cache: bool = True,
    known_page_type: str | None = None,
    skip_header: bool = False,
    skip_stats: bool = False,
    known_selected_training: str | None = None,
    core_pipeline: Any | None = None,
) -> CommonFrameParse:
    """Normalize any 9:16 frame to 720x1280, classify the screen, and run the appropriate parser."""
    if core_pipeline is not None:
        cfg = layout if layout is not None else load_layout("720x1280_common.json")
        parsed, _ = core_pipeline.parse_frame_with_overlay(
            image,
            scenario=str(cfg.get("scenario", "common")),
            ocr=ocr,
            layout=cfg,
            portrait_matcher=portrait_matcher,
            event_index=event_index,
            uma_index=uma_index,
            update_portrait_cache=update_portrait_cache,
            known_page_type=known_page_type,
            skip_header=skip_header,
            skip_stats=skip_stats,
            known_selected_training=known_selected_training,
            run_scenario_plugin=False,
        )
        return parsed

    img = normalize_to_canvas(image)
    cfg = layout if layout is not None else load_layout("720x1280_common.json")
    engine = ocr if ocr is not None else OcrEngine()

    page = known_page_type if known_page_type else classify_page(img, engine, cfg)
    result = CommonFrameParse(page_type=page, canvas_size=img.size)

    if not skip_header and page in ("home", "training", "event"):
        result.header = parse_header(img, engine, cfg)

    if page == "home":
        result.home = parse_home(img, engine, cfg)
    elif page == "training":
        result.training = parse_training(
            img,
            engine,
            cfg,
            portrait_matcher=portrait_matcher,
            update_portrait_cache=update_portrait_cache,
            skip_stats=skip_stats,
            known_selected_training=known_selected_training,
        )
    elif page == "event":
        result.event = parse_event(img, engine, cfg, event_index=event_index)
    elif page == "detail":
        result.detail = parse_uma_detail(img, engine, cfg, uma_index=uma_index)

    return result
