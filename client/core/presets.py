"""Goal templates, catalog lookups (cards/umas/skills/courses), and persistent user presets."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from client.paths import get_data_dir, get_session_config_file, get_user_presets_file

_LOG = logging.getLogger(__name__)
SUPPORTED_UI_SCENARIOS: tuple[str, ...] = ("uaf", "ura")
DEFAULT_INHERITANCE_BLUE: tuple[int, int, int, int, int] = (0, 0, 18, 0, 0)
MAX_INHERITANCE_BLUE_TOTAL: int = 18
BLUE_FACTOR_PRESETS: tuple[tuple[str, tuple[int, int, int, int, int]], ...] = (
    ("18力", (0, 0, 18, 0, 0)),
    ("9速9力", (9, 0, 9, 0, 0)),
    ("9耐9力", (0, 9, 9, 0, 0)),
    ("清零", (0, 0, 0, 0, 0)),
)


def validate_inheritance_blue(raw: Any) -> list[int]:
    """Validate 5 blue-factor star counts: each int in ``0..18`` and sum ``<= 18``."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 5:
        raise ValueError(f"inheritance_blue must be a list of 5 ints, got {raw!r}")
    out: list[int] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"inheritance_blue entries must be ints, got {v!r} in {raw!r}")
        if v < 0 or v > MAX_INHERITANCE_BLUE_TOTAL:
            raise ValueError(f"inheritance_blue entry out of range 0..{MAX_INHERITANCE_BLUE_TOTAL}: {v}")
        out.append(int(v))
    if sum(out) > MAX_INHERITANCE_BLUE_TOTAL:
        raise ValueError(f"inheritance_blue sum {sum(out)} exceeds {MAX_INHERITANCE_BLUE_TOTAL}: {out}")
    return out


def normalize_inheritance_blue(
    raw: Any,
    *,
    default: tuple[int, ...] = DEFAULT_INHERITANCE_BLUE,
) -> list[int]:
    """Safely normalize saved/legacy blue-factor values to 5 ints in ``0..18`` with sum ``<= 18``."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 5:
        return [int(x) for x in default]
    clamped: list[int] = []
    remaining = MAX_INHERITANCE_BLUE_TOTAL
    for v in raw:
        if isinstance(v, bool):
            return [int(x) for x in default]
        try:
            iv = int(v)
        except (TypeError, ValueError):
            return [int(x) for x in default]
        iv = max(0, min(MAX_INHERITANCE_BLUE_TOTAL, iv))
        take = min(iv, remaining)
        clamped.append(take)
        remaining -= take
    return clamped


def _migrate_scenario(raw: Any) -> tuple[str, bool]:
    """Normalize persisted scenario; migrate legacy ``larc`` (or invalid) values to ``uaf``."""
    val = str(raw or "uaf").strip().lower()
    if val in SUPPORTED_UI_SCENARIOS:
        return (val, False)
    return ("uaf", True)


def _sanitize_model_path(raw: Any) -> tuple[str, bool]:
    """Clear legacy L'Arc model path overrides so default UAF weights auto-load."""
    s = str(raw or "").strip()
    if not s:
        return ("", False)
    lowered = s.lower()
    if "larc" in Path(s).name.lower() or "larc_standard" in lowered:
        return ("", True)
    return (s, False)


@dataclass(frozen=True)
class GoalTemplate:
    key: str
    label: str
    mode: str  # "rating" | "custom_weights"
    stat_targets: list[int]
    weights_below_target: list[float]
    weights_above_target: list[float]
    skill_pt_weight: float
    default_course: str

    def to_goal_dict(self, skill_values: dict[str, float] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "stat_targets": list(self.stat_targets),
            "weights_below_target": list(self.weights_below_target),
            "weights_above_target": list(self.weights_above_target),
            "skill_pt_weight": float(self.skill_pt_weight),
            "allow_optional_race": True,
            "optional_race_bias": 10.0,
        }
        if skill_values:
            out["skill_values"] = dict(skill_values)
        return out


BUILTIN_GOAL_TEMPLATES: dict[str, GoalTemplate] = {
    "rating": GoalTemplate(
        key="rating",
        label="模式A · 纯评价点最大化",
        mode="rating",
        stat_targets=[1600, 1400, 1400, 1300, 1300],
        weights_below_target=[1.0, 1.0, 1.0, 1.0, 1.0],
        weights_above_target=[0.5, 0.5, 0.5, 0.5, 0.5],
        skill_pt_weight=0.5,
        default_course="东京 草 2400m",
    ),
    "cm_short": GoalTemplate(
        key="cm_short",
        label="模式B · 短距离大赛 (1200~1400m)",
        mode="custom_weights",
        stat_targets=[1650, 750, 1300, 1100, 1200],
        weights_below_target=[1.15, 0.85, 1.05, 0.85, 0.90],
        weights_above_target=[0.25, 0.10, 0.22, 0.15, 0.15],
        skill_pt_weight=0.45,
        default_course="阪神 草 1200m",
    ),
    "cm_mile": GoalTemplate(
        key="cm_mile",
        label="模式B · 英里大赛 (1600~1800m)",
        mode="custom_weights",
        stat_targets=[1650, 900, 1280, 1100, 1200],
        weights_below_target=[1.10, 1.00, 1.05, 0.85, 0.90],
        weights_above_target=[0.25, 0.12, 0.20, 0.15, 0.15],
        skill_pt_weight=0.45,
        default_course="东京 草 1600m",
    ),
    "cm_medium": GoalTemplate(
        key="cm_medium",
        label="模式B · 中距离大赛 (2000~2400m)",
        mode="custom_weights",
        stat_targets=[1650, 1150, 1250, 1100, 1200],
        weights_below_target=[1.05, 1.15, 1.00, 0.85, 0.90],
        weights_above_target=[0.25, 0.15, 0.20, 0.15, 0.15],
        skill_pt_weight=0.45,
        default_course="东京 草 2400m",
    ),
    "cm_long": GoalTemplate(
        key="cm_long",
        label="模式B · 长距离大赛 (2500~3600m)",
        mode="custom_weights",
        stat_targets=[1650, 1400, 1200, 1150, 1200],
        weights_below_target=[1.00, 1.25, 0.95, 0.90, 0.90],
        weights_above_target=[0.25, 0.20, 0.18, 0.15, 0.15],
        skill_pt_weight=0.45,
        default_course="中山 草 2500m",
    ),
}


def _norm_query(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", "", s).lower()


class SupportCardCatalog:
    """Lookup helper over ``data/support_cards.json``."""

    def __init__(self, cards: dict[str, dict[str, Any]]):
        self.cards: dict[int, dict[str, Any]] = {}
        for k, v in cards.items():
            cid = int(v.get("card_id") or k)
            self.cards[cid] = v

    @classmethod
    def load(cls, path: Path | None = None) -> "SupportCardCatalog":
        target = path or (get_data_dir() / "support_cards.json")
        if not target.is_file():
            return cls({})
        return cls(json.loads(target.read_text(encoding="utf-8")))

    def get(self, card_id: int) -> dict[str, Any] | None:
        return self.cards.get(int(card_id))

    def search(self, query: str, card_type: int | None = None, limit: int = 20) -> list[dict[str, Any]]:
        q = _norm_query(query)
        out: list[tuple[float, dict[str, Any]]] = []
        for cid, card in self.cards.items():
            if card_type is not None and int(card.get("card_type", -1)) != card_type:
                continue
            names = [str(card.get("cn_name", "")), str(card.get("cn_full_name", "")), str(cid)]
            if not q:
                out.append((1.0, card))
                continue
            best = 0.0
            for nm in names:
                nn = _norm_query(nm)
                if not nn:
                    continue
                if q == nn:
                    best = 2.0
                    break
                if q in nn:
                    best = max(best, 1.5)
                else:
                    best = max(best, SequenceMatcher(None, q, nn).ratio())
            if best >= 0.55:
                out.append((best, card))
        out.sort(key=lambda item: (-item[0], int(item[1].get("card_id", 0))))
        return [item[1] for item in out[:limit]]


class UmaCatalog:
    """Lookup helper over ``data/umas.json``."""

    def __init__(self, umas: dict[str, dict[str, Any]]):
        self.umas: dict[int, dict[str, Any]] = {}
        for k, v in umas.items():
            uid = int(v.get("uma_id") or k)
            self.umas[uid] = v

    @classmethod
    def load(cls, path: Path | None = None) -> "UmaCatalog":
        target = path or (get_data_dir() / "umas.json")
        if not target.is_file():
            return cls({})
        return cls(json.loads(target.read_text(encoding="utf-8")))

    def get(self, uma_id: int) -> dict[str, Any] | None:
        return self.umas.get(int(uma_id))

    def search(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        q = _norm_query(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        for uid, u in self.umas.items():
            name = str(u.get("cn_name", ""))
            nn = _norm_query(name)
            if not q:
                scored.append((1.0, u))
                continue
            if q == nn or q == str(uid):
                score = 2.0
            elif q in nn:
                score = 1.5
            else:
                score = SequenceMatcher(None, q, nn).ratio()
            if score >= 0.55:
                scored.append((score, u))
        scored.sort(key=lambda item: (-item[0], int(item[1].get("uma_id", 0))))
        return [item[1] for item in scored[:limit]]


class SkillCatalog:
    """Lookup helper over ``data/skills_cn.json``."""

    def __init__(self, skills: dict[str, dict[str, Any]]):
        self.skills: dict[int, dict[str, Any]] = {}
        self._by_norm: dict[str, dict[str, Any]] = {}
        for k, v in skills.items():
            sid = int(v.get("skill_id") or k)
            self.skills[sid] = v
            cn = str(v.get("cn_name", ""))
            if cn:
                self._by_norm.setdefault(_norm_query(cn), v)

    @classmethod
    def load(cls, path: Path | None = None) -> "SkillCatalog":
        target = path or (get_data_dir() / "skills_cn.json")
        if not target.is_file():
            return cls({})
        return cls(json.loads(target.read_text(encoding="utf-8")))

    def get(self, skill_id: int) -> dict[str, Any] | None:
        return self.skills.get(int(skill_id))

    def find_by_name(self, name: str) -> dict[str, Any] | None:
        return self._by_norm.get(_norm_query(name))


class CourseCatalog:
    """Course list derived from ``data/races.json`` plus popular CM presets."""

    DEFAULT_COURSES: tuple[str, ...] = (
        "东京 草 2400m",
        "东京 草 1600m",
        "中山 草 2500m",
        "中山 草 2000m",
        "京都 草 3200m",
        "阪神 草 1200m",
        "阪神 草 2200m",
        "东京 泥 1600m",
    )

    def __init__(self, courses: list[str]):
        self.courses = courses

    @classmethod
    def load(cls, path: Path | None = None) -> "CourseCatalog":
        seen: dict[str, None] = {c: None for c in cls.DEFAULT_COURSES}
        target = path or (get_data_dir() / "races.json")
        if target.is_file():
            try:
                rows = json.loads(target.read_text(encoding="utf-8"))
                for r in rows:
                    oc = str(r.get("optimizer_course", "")).strip()
                    if oc:
                        seen.setdefault(oc, None)
            except Exception:
                pass
        return cls(list(seen.keys()))


@dataclass
class DeckSlotPreset:
    card_id: int
    lb: int = 4

    def to_dict(self) -> dict[str, int]:
        return {"card_id": int(self.card_id), "lb": int(self.lb)}


@dataclass
class DeckPreset:
    name: str
    scenario: str = "uaf"
    cards: list[DeckSlotPreset] = field(default_factory=list)
    goal_key: str = "cm_medium"
    course: str = "东京 草 2400m"
    uma_id: int = 100101
    uma_stars: int = 3
    inheritance_blue: list[int] = field(default_factory=lambda: list(DEFAULT_INHERITANCE_BLUE))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "scenario": self.scenario,
            "cards": [c.to_dict() for c in self.cards],
            "goal_key": self.goal_key,
            "course": self.course,
            "uma_id": int(self.uma_id),
            "uma_stars": int(self.uma_stars),
            "inheritance_blue": normalize_inheritance_blue(self.inheritance_blue),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeckPreset":
        cards = [
            DeckSlotPreset(card_id=int(c["card_id"]), lb=int(c.get("lb", 4)))
            for c in (data.get("cards") or [])[:6]
        ]
        scenario, _ = _migrate_scenario(data.get("scenario", "uaf"))
        return cls(
            name=str(data.get("name", "Default")),
            scenario=scenario,
            cards=cards,
            goal_key=str(data.get("goal_key", "cm_medium")),
            course=str(data.get("course", "东京 草 2400m")),
            uma_id=int(data.get("uma_id", 100101)),
            uma_stars=int(data.get("uma_stars", 3)),
            inheritance_blue=normalize_inheritance_blue(data.get("inheritance_blue")),
        )


@dataclass
class SessionConfig:
    scenario: str = "uaf"
    goal_key: str = "cm_medium"
    custom_goal: dict[str, Any] | None = None
    course: str = "东京 草 2400m"
    uma_id: int = 100601
    uma_stars: int = 3
    inheritance_blue: list[int] = field(default_factory=lambda: list(DEFAULT_INHERITANCE_BLUE))
    deck: list[DeckSlotPreset] = field(
        default_factory=lambda: [
            DeckSlotPreset(30161, 4),
            DeckSlotPreset(30186, 4),
            DeckSlotPreset(30183, 4),
            DeckSlotPreset(30187, 4),
            DeckSlotPreset(30172, 4),
            DeckSlotPreset(30188, 4),
        ]
    )
    risk_lambda: float = 0.0
    performance_profile: str = "auto"  # "auto" | "high" | "balanced"
    zero_search: bool = False
    capture_backend: str = "auto"  # "auto" | "ldopengl" | "wgc" | "ldplayer" | "mumu_ipc" | "adb"
    scan_mode: str = "auto_5tab"  # "auto_5tab" | "single_frame"
    use_core_vision: bool = True
    always_on_top: bool = False
    window_geometry: str = ""
    engine_executable: str = ""
    model_high: str = ""
    model_balanced: str = ""
    active_preset_name: str = ""

    def resolved_goal(self) -> dict[str, Any]:
        if self.custom_goal:
            return dict(self.custom_goal)
        tpl = BUILTIN_GOAL_TEMPLATES.get(self.goal_key, BUILTIN_GOAL_TEMPLATES["cm_medium"])
        return tpl.to_goal_dict()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["deck"] = [c.to_dict() for c in self.deck]
        d["inheritance_blue"] = normalize_inheritance_blue(self.inheritance_blue)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionConfig":
        raw_deck = data.get("deck")
        deck = (
            [DeckSlotPreset(card_id=int(c["card_id"]), lb=int(c.get("lb", 4))) for c in raw_deck[:6]]
            if isinstance(raw_deck, list) and raw_deck
            else cls().deck
        )
        scenario, _ = _migrate_scenario(data.get("scenario", "uaf"))
        model_high, _ = _sanitize_model_path(data.get("model_high", ""))
        model_balanced, _ = _sanitize_model_path(data.get("model_balanced", ""))
        return cls(
            scenario=scenario,
            goal_key=str(data.get("goal_key", "cm_medium")),
            custom_goal=data.get("custom_goal"),
            course=str(data.get("course", "东京 草 2400m")),
            uma_id=int(data.get("uma_id", 100601)),
            uma_stars=int(data.get("uma_stars", 3)),
            inheritance_blue=normalize_inheritance_blue(data.get("inheritance_blue")),
            deck=deck,
            risk_lambda=float(data.get("risk_lambda", 0.0)),
            performance_profile=str(data.get("performance_profile", "auto")),
            zero_search=bool(data.get("zero_search", False)),
            capture_backend=str(data.get("capture_backend", "auto")),
            scan_mode=str(data.get("scan_mode", "auto_5tab")),
            use_core_vision=bool(data.get("use_core_vision", True)),
            always_on_top=bool(data.get("always_on_top", False)),
            window_geometry=str(data.get("window_geometry", "")),
            engine_executable=str(data.get("engine_executable", "")),
            model_high=model_high,
            model_balanced=model_balanced,
            active_preset_name=str(data.get("active_preset_name", "")),
        )


class PresetStore:
    """Manages persistent ``user_data/presets.json`` and ``user_data/session_config.json``."""

    def __init__(
        self,
        presets_path: Path | None = None,
        session_path: Path | None = None,
    ):
        self.presets_path = presets_path if presets_path is not None else get_user_presets_file()
        self.session_path = session_path if session_path is not None else get_session_config_file()
        self.last_migration_notices: list[str] = []

    def load_presets(self) -> dict[str, DeckPreset]:
        if not self.presets_path.is_file():
            return {}
        try:
            raw = json.loads(self.presets_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        items = raw.get("presets", raw) if isinstance(raw, dict) else {}
        out: dict[str, DeckPreset] = {}
        if isinstance(items, dict):
            for name, entry in items.items():
                if isinstance(entry, dict):
                    p = DeckPreset.from_dict({**entry, "name": entry.get("name", name)})
                    out[p.name] = p
        return out

    def save_preset(self, preset: DeckPreset) -> None:
        presets = self.load_presets()
        presets[preset.name] = preset
        self.presets_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"presets": {name: p.to_dict() for name, p in presets.items()}}
        self.presets_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def delete_preset(self, name: str) -> bool:
        presets = self.load_presets()
        if name not in presets:
            return False
        del presets[name]
        self.presets_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"presets": {n: p.to_dict() for n, p in presets.items()}}
        self.presets_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return True

    def load_session_config(self) -> SessionConfig:
        self.last_migration_notices = []
        if not self.session_path.is_file():
            return SessionConfig()
        try:
            raw = json.loads(self.session_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                _, scen_migrated = _migrate_scenario(raw.get("scenario", "uaf"))
                _, hi_cleared = _sanitize_model_path(raw.get("model_high", ""))
                _, bal_cleared = _sanitize_model_path(raw.get("model_balanced", ""))
                cfg = SessionConfig.from_dict(raw)
                notices: list[str] = []
                if scen_migrated:
                    notices.append("已移除凯旋门（L'Arc）剧本支持，旧会话已自动迁移至 UAF。")
                if hi_cleared or bal_cleared:
                    notices.append("已清理旧版凯旋门模型路径配置，将自动加载默认 UAF 模型。")
                if notices:
                    self.last_migration_notices = notices
                    _LOG.warning("Session config migrated from legacy L'Arc settings: %s", " ".join(notices))
                    try:
                        self.save_session_config(cfg)
                    except Exception:
                        pass
                return cfg
        except Exception:
            pass
        return SessionConfig()

    def save_session_config(self, cfg: SessionConfig) -> None:
        self.session_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_path.write_text(
            json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
