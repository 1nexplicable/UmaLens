"""Anchor-based drift-free RunState tracker, C++ engine payload builder, and safe 5-tab scanner.

Safety invariant:
    ``TurnScanner`` NEVER taps the currently selected training tab (zero risk of
    double-tap confirming training) and NEVER taps confirm, rest, outing,
    infirmary, or race buttons. It only taps unselected training tabs once to
    read their support-card distributions, or enters training from ``home`` once.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image

from client.device.capture import CaptureBackend
from client.vision.common_parser import (
    APTITUDE_KEYS,
    TRAINING_NAMES,
    CommonFrameParse,
    load_layout_for_scenario,
    parse_frame,
)
from client.vision.core.portrait_embed import match_slots_to_deck_soft, update_prototype_ema
from client.vision.larc_parser import LarcTrainingState, parse_larc_overlay
from client.vision.ocr import OcrEngine
from client.vision.portrait_matcher import PortraitMatcher
from client.vision.uaf_parser import UafTrainingState

from .presets import (
    DEFAULT_INHERITANCE_BLUE,
    SupportCardCatalog,
    UmaCatalog,
    normalize_inheritance_blue,
    validate_inheritance_blue,
)

PROTOCOL_VERSION = "2.2"
UAF_COMPETITION_TURNS: tuple[int, ...] = (23, 35, 47, 59, 71)
NPC_BOND_STALE_TURNS: int = 12
NPC_BOND_CAP_KEEP_KNOWN: int = 80
_NPC_BOND_BAR_EST: tuple[int, ...] = (0, 25, 45, 65, 85, 100)

CARD_TYPE_NAME_TO_INT: dict[str, int] = {
    "speed": 0,
    "stamina": 1,
    "power": 2,
    "guts": 3,
    "wit": 4,
    "friend": 5,
    "group": 6,
}

# Status keys accepted by C++ `status_from_name()` in include/uma/core/types.hpp
ENGINE_STATUS_KEYS: frozenset[str] = frozenset(
    {
        "charming",
        "hot_topic",
        "practice_perfect",
        "fast_learner",
        "positive_thinking",
        "night_owl",
        "slacker",
        "practice_poor",
        "migraine",
        "slow_metabolism",
        "skin_outbreak",
    }
)


def _empty_distribution() -> dict[str, dict[str, Any]]:
    return {
        t: {"cards": [], "npcs": [], "hint_cards": []}
        for t in TRAINING_NAMES
    }


def _default_uaf_extra() -> dict[str, Any]:
    return {
        "turn_facility_colors": ["blue", "red", "yellow", "blue", "red"],
        "uaf_levels": {
            "blue": [1, 1, 1, 1, 1],
            "red": [1, 1, 1, 1, 1],
            "yellow": [1, 1, 1, 1, 1],
        },
        "consultations_left": 3,
        "heat_counters": {"blue": 0, "red": 0, "yellow": 0},
    }


def _default_larc_extra() -> dict[str, Any]:
    return {
        "is_abroad": False,
        "expectation_pct": 0.0,
        "aptitude_pt": 0,
        "potential_levels": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "ss_persons_count": 0,
        "is_sss": False,
        "ss_win_total": 0,
    }


@dataclass
class DeckSlotState:
    slot_index: int
    card_id: int
    lb: int = 4
    card_type: int = 0  # 0..4 stat, 5=friend, 6=group
    bond: int = 20
    chain_step: int = 0
    portrait_id: str | None = None
    cn_name: str = ""

    def to_engine_dict(self) -> dict[str, int]:
        return {
            "card_id": int(self.card_id),
            "lb": int(self.lb),
            "bond": int(max(0, min(100, self.bond))),
            "chain_step": int(self.chain_step),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunState:
    scenario: str = "uaf"
    uma_id: int = 100601
    uma_name: str = ""
    uma_stars: int = 3
    default_tactic: str = "sashi"
    unique_skill_id: int | None = None
    growth_rates: list[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    aptitudes: dict[str, str] = field(default_factory=lambda: {k: "A" for k in APTITUDE_KEYS})
    mandatory_race_turns: list[int] = field(default_factory=list)
    inheritance_blue: list[int] = field(default_factory=lambda: list(DEFAULT_INHERITANCE_BLUE))
    inheritance_expectation: dict[str, Any] = field(
        default_factory=lambda: {"stats": [40, 30, 40, 20, 20], "skill_pt": 100}
    )

    turn: int = 0
    turns_left: int | None = None
    date_text: str = "初级 出道前"
    stats: list[int] = field(default_factory=lambda: [100, 100, 100, 100, 100])
    stat_caps: list[int] = field(default_factory=lambda: [1400, 1400, 1400, 1400, 1400])
    skill_pt: int = 120
    energy: int = 100
    max_energy: int = 100
    mood: int = 3
    fans: int = 1
    fans_remaining: int | None = None
    statuses: list[str] = field(default_factory=list)
    facility_levels: list[int] = field(default_factory=lambda: [1, 1, 1, 1, 1])

    friend_stage: int = 0  # 0=未邂逅, 1=已邂逅未解锁外出, 2=已解锁外出
    friend_outing_unlocked: bool = False
    friend_outing_step: int = 0
    consecutive_races: int = 0
    director_bond: int | None = None
    reporter_bond: int | None = None
    director_bond_turn: int | None = None
    reporter_bond_turn: int | None = None
    unique_skill_level: int | None = None
    unique_skill_observed: bool = False
    skill_score: int | None = None
    skill_score_observed: bool = False
    deck: list[DeckSlotState] = field(default_factory=list)
    training_distribution: dict[str, dict[str, Any]] = field(default_factory=_empty_distribution)
    observed_train_deltas: dict[str, list[int]] = field(default_factory=dict)
    observed_train_rainbows: dict[str, int] = field(default_factory=dict)
    observed_tab_charges: dict[str, list[int]] = field(default_factory=dict)
    uaf_extra: dict[str, Any] = field(default_factory=_default_uaf_extra)
    larc_extra: dict[str, Any] = field(default_factory=_default_larc_extra)

    sync_status: str = "stale"  # "synced" | "partial" | "stale"
    turn_epoch: int = 0
    last_page: str = "unknown"
    selected_training: str | None = None
    scanned_tabs: list[str] = field(default_factory=list)
    last_event: dict[str, Any] | None = None
    expected_final_stats: list[int] | None = None
    expected_final_pt: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["deck"] = [c.to_dict() for c in self.deck]
        return d


@dataclass
class ScanResult:
    status: str  # "ok" | "aborted_on_event" | "aborted_on_detail" | "failed_enter_training"
    scanned_tabs: list[str]
    taps_performed: int
    pages_seen: list[str]
    state: RunState


class StateTracker:
    """Maintains anchored ``RunState``, resolves training portraits to deck slots, and builds IPC payloads."""

    def __init__(
        self,
        scenario: str = "uaf",
        uma_id: int = 100601,
        uma_stars: int = 3,
        deck_cards: list[tuple[int, int]] | None = None,
        uma_catalog: UmaCatalog | None = None,
        card_catalog: SupportCardCatalog | None = None,
        inheritance_blue: list[int] | None = None,
    ):
        self.uma_catalog = uma_catalog if uma_catalog is not None else UmaCatalog.load()
        self.card_catalog = card_catalog if card_catalog is not None else SupportCardCatalog.load()
        self.state = RunState(scenario=scenario, uma_id=uma_id, uma_stars=uma_stars)
        self._slot_prototypes: dict[int, np.ndarray] = {}
        self._event_triggered_from_home: bool = False
        if inheritance_blue is not None:
            self.set_inheritance_blue(inheritance_blue)
        self._apply_uma_metadata(uma_id, stars=uma_stars)

        default_deck = deck_cards or (
            [(30161, 4), (30186, 4), (30183, 4), (30187, 4), (30172, 4), (30188, 4)]
            if scenario == "uaf"
            else (
                [(30161, 4), (30134, 4), (30152, 4), (30147, 4), (30160, 4), (30107, 4)]
                if scenario == "larc"
                else [(30028, 4), (30107, 4), (30021, 4), (30016, 4), (30024, 4), (30010, 4)]
            )
        )
        self.set_deck_ids(default_deck)

    def _apply_uma_metadata(self, uma_id: int, stars: int | None = None) -> None:
        self.state.uma_id = int(uma_id)
        if stars is not None:
            self.state.uma_stars = max(1, min(5, int(stars)))
        u = self.uma_catalog.get(uma_id)
        if u:
            self.state.uma_name = str(u.get("cn_name", self.state.uma_name))
            self.state.default_tactic = str(u.get("default_tactic", self.state.default_tactic))
            uid_skill = u.get("unique_skill_id")
            self.state.unique_skill_id = int(uid_skill) if uid_skill else None
            gr = u.get("growth_rates")
            if isinstance(gr, list) and len(gr) == 5:
                self.state.growth_rates = [int(x) for x in gr]
            mrt = u.get("mandatory_race_turns")
            if isinstance(mrt, list):
                self.state.mandatory_race_turns = [int(x) for x in mrt]
            apts = u.get("aptitudes")
            if isinstance(apts, dict):
                for k in APTITUDE_KEYS:
                    if k in apts:
                        self.state.aptitudes[k] = str(apts[k])

    def set_scenario(self, scenario: str) -> None:
        if scenario not in ("ura", "uaf", "larc"):
            raise ValueError(f"Unsupported scenario: {scenario!r}")
        self.state.scenario = scenario

    def override_larc_extra(self, patch: dict[str, Any]) -> None:
        if not isinstance(patch, dict):
            return
        cur = dict(self.state.larc_extra)
        if "expectation_pct" in patch:
            cur["expectation_pct"] = max(0.0, min(250.0, float(patch["expectation_pct"])))
        if "aptitude_pt" in patch:
            cur["aptitude_pt"] = max(0, int(patch["aptitude_pt"]))
        if "ss_persons_count" in patch:
            cur["ss_persons_count"] = max(0, min(5, int(patch["ss_persons_count"])))
        if "is_sss" in patch:
            cur["is_sss"] = bool(patch["is_sss"])
        if "is_abroad" in patch:
            cur["is_abroad"] = bool(patch["is_abroad"])
        if "ss_win_total" in patch:
            cur["ss_win_total"] = max(0, int(patch["ss_win_total"]))
        if "potential_levels" in patch and isinstance(patch["potential_levels"], list):
            cur["potential_levels"] = [max(0, min(3, int(x))) for x in patch["potential_levels"][:10]]
        self.state.larc_extra = cur

    def set_uma(self, uma_id: int, stars: int | None = None) -> None:
        self._apply_uma_metadata(uma_id, stars=stars)

    def set_inheritance_blue(self, values: list[int] | tuple[int, ...]) -> None:
        """Set validated 5-stat blue factor stars (each ``0..18``, sum ``<= 18``)."""
        self.state.inheritance_blue = validate_inheritance_blue(values)

    def override_npc_bond(
        self,
        *,
        director_bond: int | None = None,
        reporter_bond: int | None = None,
        turn: int | None = None,
    ) -> None:
        """Explicitly set director/reporter bond observation and timestamp."""
        obs_turn = int(self.state.turn if turn is None else turn)
        if director_bond is not None:
            self.state.director_bond = max(0, min(100, int(director_bond)))
            self.state.director_bond_turn = obs_turn
        if reporter_bond is not None:
            self.state.reporter_bond = max(0, min(100, int(reporter_bond)))
            self.state.reporter_bond_turn = obs_turn

    def _card_initial_bond(self, card_id: int, lb: int) -> int:
        meta = self.card_catalog.get(int(card_id))
        if meta and isinstance(meta.get("lb_values"), list) and 0 <= lb < len(meta["lb_values"]):
            return int(meta["lb_values"][lb].get("initial_bond", 20))
        return 20

    def _sync_friend_flags(self) -> None:
        self.state.friend_outing_step = max(0, min(5, int(self.state.friend_outing_step)))
        self.state.friend_stage = max(0, min(2, int(self.state.friend_stage)))
        if self.state.friend_outing_step > 0 and self.state.friend_stage < 2:
            self.state.friend_stage = 2
        self.state.friend_outing_unlocked = self.state.friend_stage >= 2

    def _maybe_infer_friend_stage(self) -> None:
        if self.state.friend_stage != 0:
            return
        for slot in self.state.deck:
            if slot.card_type == 5:
                init_bond = self._card_initial_bond(slot.card_id, slot.lb)
                if slot.bond >= init_bond + 10:
                    self.state.friend_stage = 1
                    self._sync_friend_flags()
                    return

    def override_friend_state(
        self,
        *,
        friend_stage: int | None = None,
        friend_outing_step: int | None = None,
        friend_outing_unlocked: bool | None = None,
    ) -> None:
        if friend_stage is not None:
            self.state.friend_stage = max(0, min(2, int(friend_stage)))
        elif friend_outing_unlocked is not None:
            self.state.friend_stage = 2 if bool(friend_outing_unlocked) else min(int(self.state.friend_stage), 1)
        if friend_outing_step is not None:
            self.state.friend_outing_step = max(0, min(5, int(friend_outing_step)))
        self._sync_friend_flags()

    def override_consecutive_races(self, count: int) -> None:
        self.state.consecutive_races = max(0, min(10, int(count)))

    def set_deck_ids(self, cards: list[tuple[int, int]], *, preserve_prototypes: bool = False) -> None:
        """Configure the 6-card deck from ``[(card_id, lb), ...]`` without corrupting retained cards or tabs."""
        old_deck = list(self.state.deck)
        old_by_cid: dict[int, list[tuple[int, DeckSlotState, np.ndarray | None]]] = {}
        for old_slot in old_deck:
            old_proto = self._slot_prototypes.get(old_slot.slot_index)
            old_by_cid.setdefault(int(old_slot.card_id), []).append((old_slot.slot_index, old_slot, old_proto))

        old_to_new: dict[int, int] = {}
        new_prototypes: dict[int, np.ndarray] = {}
        new_deck: list[DeckSlotState] = []
        for idx in range(6):
            if idx < len(cards):
                cid, lb = int(cards[idx][0]), max(0, min(4, int(cards[idx][1])))
            else:
                cid, lb = 30001, 4
            meta = self.card_catalog.get(cid)
            ctype = int(meta.get("card_type", 0)) if meta else 0
            cname = str(meta.get("cn_name", "")) if meta else ""
            init_bond = self._card_initial_bond(cid, lb)
            retained = old_by_cid.get(cid)
            if retained:
                old_idx, old_slot, old_proto = retained.pop(0)
                old_to_new[old_idx] = idx
                bond_val = max(init_bond, int(old_slot.bond))
                chain_val = int(old_slot.chain_step)
                pid_val = old_slot.portrait_id if preserve_prototypes else None
                if preserve_prototypes and old_proto is not None:
                    new_prototypes[idx] = old_proto
            else:
                bond_val = init_bond
                chain_val = 0
                pid_val = None
            new_deck.append(
                DeckSlotState(
                    slot_index=idx,
                    card_id=cid,
                    lb=lb,
                    card_type=ctype,
                    bond=bond_val,
                    chain_step=chain_val,
                    portrait_id=pid_val,
                    cn_name=cname,
                )
            )

        self.state.deck = new_deck
        if preserve_prototypes:
            self._slot_prototypes = new_prototypes
        else:
            self._slot_prototypes.clear()

        if old_deck:
            old_ids = [int(s.card_id) for s in old_deck]
            new_ids = [int(s.card_id) for s in new_deck]
            if old_ids != new_ids:
                # Remap training_distribution indices by card_id; invalidate any tab referencing removed cards.
                removed_friend = any(s.card_type == 5 and s.slot_index not in old_to_new for s in old_deck)
                if removed_friend:
                    self.state.friend_stage = 0
                    self.state.friend_outing_unlocked = False
                    self.state.friend_outing_step = 0

                deck_changed_membership = set(old_ids) != set(new_ids)
                new_dist = _empty_distribution()
                for t_name in TRAINING_NAMES:
                    slot_info = self.state.training_distribution.get(t_name) or {}
                    old_cards = list(slot_info.get("cards") or [])
                    old_hints = list(slot_info.get("hint_cards") or [])
                    old_npcs = list(slot_info.get("npcs") or [])
                    removed_hit = any(int(oi) not in old_to_new for oi in old_cards) or any(
                        int(oi) not in old_to_new for oi in old_hints
                    )
                    remapped_cards: list[int] = []
                    for oi in old_cards:
                        if int(oi) in old_to_new:
                            ni = old_to_new[int(oi)]
                            if ni not in remapped_cards:
                                remapped_cards.append(ni)
                    remapped_hints: list[int] = []
                    for oi in old_hints:
                        if int(oi) in old_to_new:
                            ni = old_to_new[int(oi)]
                            if ni in remapped_cards and ni not in remapped_hints:
                                remapped_hints.append(ni)
                    new_dist[t_name] = {
                        "cards": remapped_cards,
                        "npcs": old_npcs,
                        "hint_cards": remapped_hints,
                    }
                    if removed_hit:
                        self.state.observed_train_deltas.pop(t_name, None)
                        self.state.observed_train_rainbows.pop(t_name, None)
                        self.state.observed_tab_charges.pop(t_name, None)
                        if t_name in self.state.scanned_tabs:
                            self.state.scanned_tabs = [x for x in self.state.scanned_tabs if x != t_name]
                self.state.training_distribution = new_dist
                if deck_changed_membership and self.state.sync_status == "synced":
                    self.state.sync_status = "partial"

    def get_slot_prototype(self, slot_index: int) -> np.ndarray | None:
        """Return a copy of the stored EMA embedding prototype for ``slot_index``."""
        proto = self._slot_prototypes.get(int(slot_index))
        return proto.copy() if proto is not None else None

    def set_slot_prototype(self, slot_index: int, embedding: np.ndarray, *, alpha: float = 1.0) -> None:
        """Set or EMA-update the embedding prototype for a deck slot."""
        idx = int(slot_index)
        if not (0 <= idx < len(self.state.deck)):
            raise ValueError(f"Deck slot index out of range: {slot_index}")
        prev = self._slot_prototypes.get(idx) if alpha < 1.0 else None
        self._slot_prototypes[idx] = update_prototype_ema(prev, embedding, alpha=alpha)

    def swap_deck_slot_prototypes(self, slot_a: int, slot_b: int) -> None:
        """Swap portrait IDs and EMA embedding prototypes between two deck slots."""
        a, b = int(slot_a), int(slot_b)
        if not (0 <= a < len(self.state.deck)) or not (0 <= b < len(self.state.deck)):
            raise ValueError(f"Deck slot index out of range: {slot_a}, {slot_b}")
        if a == b:
            return
        deck_a, deck_b = self.state.deck[a], self.state.deck[b]
        deck_a.portrait_id, deck_b.portrait_id = deck_b.portrait_id, deck_a.portrait_id
        proto_a = self._slot_prototypes.pop(a, None)
        proto_b = self._slot_prototypes.pop(b, None)
        if proto_b is not None:
            self._slot_prototypes[a] = proto_b
        if proto_a is not None:
            self._slot_prototypes[b] = proto_a

    def bind_portrait_to_deck_slot(self, portrait_id: str, slot_index: int) -> None:
        if not (0 <= slot_index < len(self.state.deck)):
            raise ValueError(f"Deck slot index out of range: {slot_index}")
        for slot in self.state.deck:
            if slot.portrait_id == portrait_id and slot.slot_index != slot_index:
                slot.portrait_id = None
        self.state.deck[slot_index].portrait_id = portrait_id

    # ── Manual UI Override Helpers ─────────────────────────────────────────────────────────────

    def override_stats(self, stats: list[int], skill_pt: int | None = None) -> None:
        if len(stats) == 5:
            self.state.stats = [int(v) for v in stats]
        if skill_pt is not None:
            self.state.skill_pt = int(skill_pt)

    def bump_turn_epoch(self, *, clear_event: bool = False) -> int:
        """Increment ``turn_epoch`` and clear per-turn tab caches to prevent stale merges."""
        self.state.turn_epoch += 1
        self.state.training_distribution = _empty_distribution()
        self.state.observed_train_deltas = {}
        self.state.observed_train_rainbows = {}
        self.state.observed_tab_charges = {}
        self.state.scanned_tabs = []
        self._event_triggered_from_home = False
        if clear_event:
            self.state.last_event = None
        if self.state.sync_status == "synced":
            self.state.sync_status = "partial"
        return self.state.turn_epoch

    def override_turn(self, turn: int) -> None:
        new_t = max(0, min(78, int(turn)))
        if new_t != self.state.turn:
            if new_t < self.state.turn:
                self._reset_career_scoped_state()
            self.state.turn = new_t
            self.bump_turn_epoch()
            self.state.sync_status = "partial"
            if new_t < 2:
                self.state.larc_extra["ss_persons_count"] = 0
                self.state.larc_extra["is_sss"] = False

    def _reset_career_scoped_state(self) -> None:
        """Reset per-run accumulators when a new career begins (turn jumps backward)."""
        self.state.larc_extra = _default_larc_extra()
        self.state.uaf_extra = _default_uaf_extra()
        self.state.statuses = []
        self.state.facility_levels = [1, 1, 1, 1, 1]
        self.state.friend_stage = 0
        self.state.friend_outing_unlocked = False
        self.state.friend_outing_step = 0
        self.state.consecutive_races = 0
        self.state.director_bond = None
        self.state.reporter_bond = None
        self.state.director_bond_turn = None
        self.state.reporter_bond_turn = None
        self.state.unique_skill_level = None
        self.state.unique_skill_observed = False
        self.state.skill_score = None
        self.state.skill_score_observed = False
        self._event_triggered_from_home = False
        self.state.expected_final_stats = None
        self.state.expected_final_pt = None

    def override_energy(self, energy: int, max_energy: int | None = None) -> None:
        if max_energy is not None:
            self.state.max_energy = max(100, min(120, int(max_energy)))
        self.state.energy = max(0, min(self.state.max_energy, int(energy)))

    def override_mood(self, mood: int) -> None:
        self.state.mood = max(1, min(5, int(mood)))

    def override_fans(self, fans: int) -> None:
        self.state.fans = max(0, int(fans))

    def override_statuses(self, statuses: list[str]) -> None:
        self.state.statuses = list(statuses)

    def override_facility_levels(self, levels: list[int]) -> None:
        if len(levels) == 5:
            self.state.facility_levels = [max(1, min(5, int(v))) for v in levels]

    # ── Frame Ingestion & Portrait Mapping ─────────────────────────────────────────────────────

    def _ingest_header(self, hdr: dict[str, Any], *, already_bumped_epoch: bool = False) -> bool:
        if not hdr:
            return False
        if hdr.get("date_text"):
            self.state.date_text = str(hdr["date_text"])
        if hdr.get("turns_left") is not None:
            self.state.turns_left = int(hdr["turns_left"])

        bumped = already_bumped_epoch
        parsed_turn = hdr.get("turn")
        if parsed_turn is not None:
            parsed_turn_i = int(parsed_turn)
            if parsed_turn_i != self.state.turn:
                if parsed_turn_i < self.state.turn:
                    # New career started: wipe previous run's L'Arc/UAF/status leftovers
                    self._reset_career_scoped_state()
                # New turn detected: clear previous turn's per-tab distribution & scan tracker
                self.state.turn = parsed_turn_i
                if not bumped:
                    self.bump_turn_epoch(clear_event=True)
                    bumped = True
                else:
                    self.state.last_event = None
            if parsed_turn_i < 2:
                self.state.larc_extra["ss_persons_count"] = 0
                self.state.larc_extra["is_sss"] = False

        if hdr.get("energy_pct") is not None:
            pct = float(hdr["energy_pct"])
            self.state.energy = max(0, min(self.state.max_energy, int(round(pct * self.state.max_energy / 100.0))))
        if hdr.get("mood") is not None:
            self.state.mood = max(1, min(5, int(hdr["mood"])))
        if hdr.get("fans_remaining") is not None:
            self.state.fans_remaining = int(hdr["fans_remaining"])
        return bumped

    def _ingest_stats_block(self, block: dict[str, Any]) -> None:
        raw_stats = block.get("stats")
        if isinstance(raw_stats, list) and len(raw_stats) == 5 and all(v is not None for v in raw_stats):
            self.state.stats = [int(v) for v in raw_stats]
        raw_caps = block.get("stat_caps")
        if isinstance(raw_caps, list) and len(raw_caps) == 5 and all(v is not None for v in raw_caps):
            self.state.stat_caps = [int(v) for v in raw_caps]
        if block.get("skill_pt") is not None:
            self.state.skill_pt = int(block["skill_pt"])

    def _map_portraits_to_tab(self, tab_name: str, portraits: list[dict[str, Any]]) -> None:
        cards: list[int] = []
        npcs: list[str] = []
        hint_cards: list[int] = []
        used_deck_indices: set[int] = set()

        has_embeddings = any(
            not p.get("is_npc") and p.get("embedding") is not None
            for p in portraits
        )
        soft_assignments: dict[int, int] | None = None
        if has_embeddings:
            soft_assignments = match_slots_to_deck_soft(
                portraits,
                self.state.deck,
                tab_name,
                prototypes=self._slot_prototypes,
            )

        for obs_idx, p in enumerate(portraits):
            if p.get("is_npc"):
                role = str(p.get("npc_role") or "director")
                if role in ("larc_rival", "rival_npc") or role not in npcs:
                    npcs.append(role)
                if role in ("director", "reporter"):
                    npc_bond_val: int | None = None
                    if p.get("bond_est") is not None:
                        npc_bond_val = max(0, min(100, int(p["bond_est"])))
                    elif p.get("bond_bars") is not None:
                        bars = max(0, min(5, int(p["bond_bars"])))
                        npc_bond_val = int(_NPC_BOND_BAR_EST[bars])
                    elif str(p.get("bond_color") or "") == "max":
                        npc_bond_val = 100
                    if npc_bond_val is not None:
                        cur_turn = int(self.state.turn)
                        if role == "director":
                            prev_b = self.state.director_bond
                            self.state.director_bond = npc_bond_val if prev_b is None else max(int(prev_b), npc_bond_val)
                            self.state.director_bond_turn = cur_turn
                        else:
                            prev_b = self.state.reporter_bond
                            self.state.reporter_bond = npc_bond_val if prev_b is None else max(int(prev_b), npc_bond_val)
                            self.state.reporter_bond_turn = cur_turn
                continue

            pid = p.get("portrait_id")
            ctype_name = str(p.get("card_type") or "")
            ctype_int = CARD_TYPE_NAME_TO_INT.get(ctype_name)

            matched_idx: int | None = None
            if soft_assignments is not None:
                matched_idx = soft_assignments.get(obs_idx)
                if matched_idx is not None and matched_idx in used_deck_indices:
                    matched_idx = None
                if matched_idx is not None and pid and self.state.deck[matched_idx].portrait_id is None:
                    self.state.deck[matched_idx].portrait_id = str(pid)
            else:
                # 1) Exact previously-bound portrait_id
                if pid:
                    for slot in self.state.deck:
                        if slot.portrait_id == pid and slot.slot_index not in used_deck_indices:
                            matched_idx = slot.slot_index
                            break

                # 2) Card-type constrained match across unbound deck slots
                if matched_idx is None and ctype_int is not None:
                    cands = [
                        slot
                        for slot in self.state.deck
                        if slot.slot_index not in used_deck_indices and slot.card_type == ctype_int
                    ]
                    if not cands and ctype_name in ("friend", "group"):
                        cands = [
                            slot
                            for slot in self.state.deck
                            if slot.slot_index not in used_deck_indices and slot.card_type in (5, 6)
                        ]
                    unbound = [slot for slot in cands if slot.portrait_id is None]
                    chosen = unbound[0] if unbound else (cands[0] if cands else None)
                    if chosen is not None:
                        matched_idx = chosen.slot_index
                        if pid and chosen.portrait_id is None:
                            chosen.portrait_id = str(pid)

            if matched_idx is None:
                continue

            used_deck_indices.add(matched_idx)
            cards.append(matched_idx)
            if p.get("has_hint"):
                hint_cards.append(matched_idx)

            emb = p.get("embedding")
            if emb is not None:
                self._slot_prototypes[matched_idx] = update_prototype_ema(
                    self._slot_prototypes.get(matched_idx),
                    np.asarray(emb, dtype=np.float32),
                )

            # Update bond estimate cleanly when consistent with bar observation
            bond_est = p.get("bond_est")
            if bond_est is not None:
                slot_obj = self.state.deck[matched_idx]
                est = int(bond_est)
                if p.get("bond_bars", 0) >= 4:
                    slot_obj.bond = max(slot_obj.bond, 80 if est < 100 else 100)
                elif p.get("bond_bars", 0) == 0:
                    slot_obj.bond = min(slot_obj.bond, 19)
                else:
                    slot_obj.bond = est
        self._maybe_infer_friend_stage()

        self.state.training_distribution[tab_name] = {
            "cards": cards,
            "npcs": npcs,
            "hint_cards": hint_cards,
        }

    def _is_tab_delta_mismatched(self, tab_name: str, tr: dict[str, Any]) -> bool:
        """Return True if observed deltas contradict ``tab_name``'s primary stat (unless capped)."""
        t_idx = TRAINING_NAMES.index(tab_name)
        check_d: list[int] | None = None
        base_deltas = tr.get("base_deltas")
        if isinstance(base_deltas, list) and len(base_deltas) >= 5:
            cand = [max(0, int(v or 0)) for v in base_deltas[:5]]
            if sum(cand) > 0:
                check_d = cand
        if check_d is None:
            deltas = tr.get("deltas")
            if isinstance(deltas, list) and len(deltas) >= 5:
                cand = [max(0, int(v or 0)) for v in deltas[:5]]
                if sum(cand) > 0:
                    check_d = cand
        if check_d is None:
            return False
        at_cap = (
            len(self.state.stats) == 5
            and len(self.state.stat_caps) == 5
            and self.state.stat_caps[t_idx] > 0
            and self.state.stats[t_idx] >= self.state.stat_caps[t_idx] - 2
        )
        if at_cap:
            return False
        primary_val = check_d[t_idx]
        max_other_val = max(check_d[k] for k in range(5) if k != t_idx)
        return primary_val == 0 and max_other_val >= 8

    def ingest_frame(
        self,
        parsed: CommonFrameParse,
        uaf_state: UafTrainingState | None = None,
        larc_state: LarcTrainingState | None = None,
    ) -> RunState:
        """Anchor-overwrite ``RunState`` from a parsed frame without drifting."""
        if parsed.page_type == "transition":
            # Never mutate state or bump turn metadata on loading/transition frames.
            return self.state

        prev_page = self.state.last_page
        self.state.last_page = parsed.page_type
        already_bumped = False
        if prev_page in ("home", "event", "detail") and parsed.page_type == "training":
            self.bump_turn_epoch(clear_event=(prev_page == "event"))
            already_bumped = True
        elif parsed.page_type == "training":
            self._event_triggered_from_home = False

        if parsed.page_type in ("home", "training", "event"):
            self._ingest_header(parsed.header, already_bumped_epoch=already_bumped)
        if parsed.page_type == "event" and prev_page != "event":
            self._event_triggered_from_home = prev_page in ("home", "detail")

        if parsed.page_type == "home":
            self._ingest_stats_block(parsed.home)
            if len(self.state.scanned_tabs) == 5:
                self.state.sync_status = "synced"
            else:
                self.state.sync_status = "partial"

        elif parsed.page_type == "training":
            tr = parsed.training
            self._ingest_stats_block(tr)
            sel = tr.get("selected_training")
            if sel in TRAINING_NAMES and not self._is_tab_delta_mismatched(sel, tr):
                self.state.selected_training = str(sel)
                t_idx = TRAINING_NAMES.index(sel)
                lv = tr.get("facility_level")
                if lv is not None:
                    self.state.facility_levels[t_idx] = max(1, min(5, int(lv)))
                portraits_raw = tr.get("portraits") or []
                self._map_portraits_to_tab(sel, portraits_raw)
                deltas = tr.get("deltas")
                if isinstance(deltas, list) and len(deltas) >= 6:
                    clean_d = [max(0, int(v or 0)) for v in deltas[:6]]
                    if sum(clean_d) > 0:
                        self.state.observed_train_deltas[sel] = clean_d
                rainbow_n = sum(1 for p in portraits_raw if not p.get("is_npc") and p.get("has_rainbow"))
                self.state.observed_train_rainbows[sel] = int(rainbow_n)
                if larc_state is not None and larc_state.calibrated and larc_state.portrait_charges:
                    charges = [
                        int(c)
                        for c in larc_state.portrait_charges
                        if c is not None
                    ]
                    if charges:
                        self.state.observed_tab_charges[sel] = charges
                if sel not in self.state.scanned_tabs:
                    self.state.scanned_tabs.append(sel)
            self.state.sync_status = "synced" if len(self.state.scanned_tabs) >= 5 else "partial"

        elif parsed.page_type == "event":
            self.state.last_event = dict(parsed.event)
            self.state.sync_status = "partial"

        elif parsed.page_type == "detail":
            dt = parsed.detail
            self._ingest_stats_block(dt)
            if dt.get("matched_uma_id") is not None:
                self._apply_uma_metadata(int(dt["matched_uma_id"]), stars=dt.get("uma_stars"))
            elif dt.get("uma_name"):
                self.state.uma_name = str(dt["uma_name"])
            if dt.get("uma_stars"):
                self.state.uma_stars = max(1, min(5, int(dt["uma_stars"])))
            gr = dt.get("growth_rates")
            if isinstance(gr, list) and len(gr) == 5 and all(v is not None for v in gr):
                self.state.growth_rates = [int(v) for v in gr]
            apts = dt.get("aptitudes")
            if isinstance(apts, dict):
                for k in APTITUDE_KEYS:
                    if apts.get(k):
                        self.state.aptitudes[k] = str(apts[k])
            raw_statuses = dt.get("statuses") or []
            parsed_keys: list[str] = []
            for st in raw_statuses:
                ck = str(st.get("canonical_key") or "")
                cn = str(st.get("cn_name") or "")
                if ck and ck != "unknown":
                    parsed_keys.append(ck)
                elif cn:
                    parsed_keys.append(cn)
            self.state.statuses = parsed_keys
            if self.state.sync_status == "stale":
                self.state.sync_status = "partial"

        if uaf_state is not None and uaf_state.calibrated:
            from client.vision.scenarios.uaf_plugin import UafVisionPlugin

            UafVisionPlugin().apply_to_tracker(self, uaf_state)
        if larc_state is not None and larc_state.calibrated:
            self.override_larc_extra(larc_state.to_scenario_extra())
            if int(self.state.turn) < 2:
                self.state.larc_extra["ss_persons_count"] = 0
                self.state.larc_extra["is_sss"] = False

        return self.state

    def record_inference_result(self, resp: dict[str, Any]) -> None:
        """Store top candidate's expected final stats/pt into ``RunState`` for export/UI."""
        cands = resp.get("candidates")
        if not isinstance(cands, list) or not cands:
            return
        top = cands[0]
        efs = top.get("expected_final_stats")
        if isinstance(efs, list) and len(efs) == 5:
            self.state.expected_final_stats = [int(round(float(x))) for x in efs]
        efp = top.get("expected_final_pt")
        if efp is not None:
            self.state.expected_final_pt = int(round(float(efp)))

    # ── C++ Engine IPC Payload Builders ────────────────────────────────────────────────────────

    def _resolve_npc_bond_for_protocol(self, bond: int | None, obs_turn: int | None) -> tuple[bool, int | None]:
        """Apply anti-stale-low-bond decay (§9.2) before emitting NPC bond to the engine."""
        if bond is None:
            return (False, None)
        b = max(0, min(100, int(bond)))
        if b >= NPC_BOND_CAP_KEEP_KNOWN:
            return (True, b)
        if obs_turn is None:
            return (False, None)
        cur_turn = int(self.state.turn)
        ot = int(obs_turn)
        if cur_turn < ot or cur_turn - ot > NPC_BOND_STALE_TURNS:
            return (False, None)
        race_turns: set[int] = {int(t) for t in (self.state.mandatory_race_turns or ())}
        if self.state.scenario == "uaf":
            race_turns.update(UAF_COMPETITION_TURNS)
        if any(ot <= rt < cur_turn for rt in race_turns):
            return (False, None)
        return (True, b)

    def _infer_event_phase(self) -> str:
        """Return explicit ``pre_deal`` / ``post_deal`` event phase per §9.2.

        Default conservatively to ``pre_deal`` whenever tabs were not scanned,
        the event followed ``home``/``detail``/unconfirmed post-action transitions,
        or pre-action timing is not explicitly confirmed (``before_action is True``).
        """
        ev = self.state.last_event or {}
        if (
            self.state.scanned_tabs
            and self.state.last_page not in ("home", "detail")
            and not self._event_triggered_from_home
            and ev.get("before_action") is True
        ):
            return "post_deal"
        return "pre_deal"

    def _build_base_payload(
        self,
        goal: dict[str, Any],
        search_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        s = self.state
        scfg = {
            "performance_profile": "auto",
            "time_budget_ms": 600,
            "max_simulations": 3072,
            "risk_lambda": 0.0,
        }
        if search_config:
            scfg.update(search_config)

        engine_statuses = [st for st in s.statuses if st in ENGINE_STATUS_KEYS]

        self._sync_friend_flags()
        dir_known, dir_val = self._resolve_npc_bond_for_protocol(s.director_bond, s.director_bond_turn)
        rep_known, rep_val = self._resolve_npc_bond_for_protocol(s.reporter_bond, s.reporter_bond_turn)
        uniq_obs = bool(s.unique_skill_observed and s.unique_skill_level is not None)
        skscore_obs = bool(s.skill_score_observed and s.skill_score is not None)

        state_j: dict[str, Any] = {
            "turn": int(s.turn),
            "stats": [int(x) for x in s.stats],
            "stat_caps": [int(x) for x in s.stat_caps],
            "skill_pt": int(s.skill_pt),
            "energy": int(s.energy),
            "max_energy": int(s.max_energy),
            "mood": int(s.mood),
            "fans": int(s.fans),
            "statuses": engine_statuses,
            "facility_levels": [int(x) for x in s.facility_levels],
            "friend_stage": int(s.friend_stage),
            "friend_outing_unlocked": bool(s.friend_outing_unlocked),
            "friend_outing_step": int(s.friend_outing_step),
            "consecutive_races": int(max(0, min(10, s.consecutive_races))),
            "director_bond_known": bool(dir_known),
            "reporter_bond_known": bool(rep_known),
            "unique_skill_observed": uniq_obs,
            "skill_score_observed": skscore_obs,
            "deck": [c.to_engine_dict() for c in s.deck[:6]],
            "training_distribution": s.training_distribution,
        }
        if dir_known and dir_val is not None:
            state_j["director_bond"] = int(dir_val)
        if rep_known and rep_val is not None:
            state_j["reporter_bond"] = int(rep_val)
        if uniq_obs and s.unique_skill_level is not None:
            state_j["unique_skill_level"] = int(max(1, min(4, s.unique_skill_level)))
        if skscore_obs and s.skill_score is not None:
            state_j["skill_score"] = int(max(0, s.skill_score))
        if s.observed_train_deltas:
            state_j["observed_train_deltas"] = {k: list(v) for k, v in s.observed_train_deltas.items()}
        if s.observed_train_rainbows:
            state_j["observed_train_rainbows"] = dict(s.observed_train_rainbows)
        if s.scenario == "uaf":
            state_j["scenario_extra"] = s.uaf_extra
        elif s.scenario == "larc":
            larc_ex = dict(s.larc_extra)
            if int(s.turn) < 2:
                larc_ex["ss_persons_count"] = 0
                larc_ex["is_sss"] = False
            larc_ex["is_abroad"] = bool(
                larc_ex.get("is_abroad") or (36 <= int(s.turn) <= 42) or (60 <= int(s.turn) <= 66)
            )
            if s.observed_tab_charges:
                larc_ex["observed_tab_charges"] = {k: list(v) for k, v in s.observed_tab_charges.items()}
            state_j["scenario_extra"] = larc_ex

        uma_j: dict[str, Any] = {
            "uma_id": int(s.uma_id),
            "uma_stars": int(s.uma_stars),
            "growth_rates": [int(x) for x in s.growth_rates],
            "inheritance_blue": normalize_inheritance_blue(s.inheritance_blue),
            "inheritance_expectation": s.inheritance_expectation,
        }
        if s.mandatory_race_turns:
            uma_j["mandatory_race_turns"] = [int(t) for t in s.mandatory_race_turns]

        return {
            "protocol_version": PROTOCOL_VERSION,
            "scenario": s.scenario,
            "search_config": scfg,
            "goal": goal,
            "uma": uma_j,
            "state": state_j,
        }

    def build_turn_request(
        self,
        goal: dict[str, Any],
        search_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._build_base_payload(goal=goal, search_config=search_config)

    def build_event_request(
        self,
        goal: dict[str, Any],
        event_context: dict[str, Any] | None = None,
        search_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = self._build_base_payload(goal=goal, search_config=search_config)
        if event_context is not None:
            ec = dict(event_context)
            ec.setdefault("event_phase", self._infer_event_phase())
            payload["event_context"] = ec
            return payload

        ev = self.state.last_event or {}
        matched = ev.get("matched_event") or {}
        if not matched:
            raise ValueError("No matched event in RunState; provide explicit event_context.")

        ec = {
            "event_id": str(matched["event_id"]),
            "cn_title": str(matched.get("cn_title", ev.get("event_title", ""))),
            "category": str(matched.get("category", "")),
            "owner_id": int(matched.get("owner_id", 0)),
            "event_phase": self._infer_event_phase(),
        }
        if matched.get("options"):
            raw_labels = ev.get("options") or []
            opts: list[dict[str, Any]] = []
            for i, opt in enumerate(matched["options"]):
                item = dict(opt)
                item.setdefault("index", i)
                if not item.get("label") and i < len(raw_labels):
                    item["label"] = str(raw_labels[i])
                opts.append(item)
            ec["options"] = opts

        payload["event_context"] = ec
        return payload


class TurnScanner:
    """Safe read-only 5-tab scanner.

    Guarantees:
    - Never taps the already-selected training tab (no double-tap confirm risk).
    - Never taps confirm, rest, outing, infirmary, or race buttons.
    - Aborts immediately if an event or detail popup appears.
    """

    def __init__(
        self,
        grab_fn: Callable[[], Image.Image],
        tap_fn: Callable[[int, int], None] | None,
        ocr: OcrEngine,
        tracker: StateTracker,
        layout: dict[str, Any] | None = None,
        portrait_matcher: PortraitMatcher | None = None,
        settle_s: float = 0.25,
    ):
        self.grab_fn = grab_fn
        self.tap_fn = tap_fn
        self.ocr = ocr
        self.tracker = tracker
        self.layout = layout if layout is not None else load_layout_for_scenario(tracker.state.scenario)
        self.portrait_matcher = portrait_matcher
        self.settle_s = float(settle_s)

    @classmethod
    def from_backend(
        cls,
        capture: CaptureBackend,
        tap_fn: Callable[[int, int], None] | None,
        ocr: OcrEngine,
        tracker: StateTracker,
        **kwargs: Any,
    ) -> "TurnScanner":
        return cls(grab_fn=capture.grab, tap_fn=tap_fn, ocr=ocr, tracker=tracker, **kwargs)

    def _parse_once(self, update_cache: bool = True) -> tuple[CommonFrameParse, LarcTrainingState | None]:
        frame = self.grab_fn()
        parsed = parse_frame(
            frame,
            ocr=self.ocr,
            layout=self.layout,
            portrait_matcher=self.portrait_matcher,
            update_portrait_cache=update_cache,
        )
        larc_state: LarcTrainingState | None = None
        if self.tracker.state.scenario == "larc" and parsed.page_type == "training":
            larc_state = parse_larc_overlay(
                frame,
                ocr=self.ocr,
                larc_layout=self.layout,
                selected_training=parsed.training.get("selected_training"),
            )
        return (parsed, larc_state)

    def scan_turn(
        self,
        allow_home_enter: bool = True,
        update_portrait_cache: bool = True,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> ScanResult:
        wait = sleep_fn if sleep_fn is not None else time.sleep
        taps = 0
        pages_seen: list[str] = []

        parsed, larc_state = self._parse_once(update_cache=update_portrait_cache)
        pages_seen.append(parsed.page_type)
        self.tracker.ingest_frame(parsed, larc_state=larc_state)

        if parsed.page_type == "event":
            return ScanResult("aborted_on_event", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
        if parsed.page_type == "detail":
            return ScanResult("aborted_on_detail", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
        if parsed.page_type == "formation":
            return ScanResult("aborted_on_formation", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

        if parsed.page_type == "home":
            if not allow_home_enter or self.tap_fn is None:
                return ScanResult("failed_enter_training", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
            tx, ty = [int(v) for v in self.layout["home"]["buttons"]["training"]]
            self.tap_fn(tx, ty)
            taps += 1
            for _ in range(3):
                wait(self.settle_s)
                parsed, larc_state = self._parse_once(update_cache=update_portrait_cache)
                pages_seen.append(parsed.page_type)
                self.tracker.ingest_frame(parsed, larc_state=larc_state)
                if parsed.page_type == "training":
                    break
                if parsed.page_type == "event":
                    return ScanResult("aborted_on_event", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                if parsed.page_type == "detail":
                    return ScanResult("aborted_on_detail", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
            if parsed.page_type != "training":
                return ScanResult("failed_enter_training", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

        if parsed.page_type != "training":
            return ScanResult("aborted_unexpected_page", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

        current_tab = parsed.training.get("selected_training")
        if current_tab not in TRAINING_NAMES and current_tab != "ss_match":
            return ScanResult("aborted_unknown_tab", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

        if self.tap_fn is None:
            return ScanResult("ok", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

        centers_x = [int(v) for v in self.layout["training"]["button_centers_x"]]
        tap_y = int(self.layout["training"].get("button_tap_y", 1090))
        tapped_tabs: set[str] = set()

        for idx, target_tab in enumerate(TRAINING_NAMES):
            if current_tab not in TRAINING_NAMES and current_tab != "ss_match":
                return ScanResult("aborted_unknown_tab", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
            # HARD SAFETY INVARIANT: never tap the currently selected tab or tap any tab more than once.
            if target_tab == current_tab or target_tab in self.tracker.state.scanned_tabs or target_tab in tapped_tabs:
                continue

            tapped_tabs.add(target_tab)
            self.tap_fn(centers_x[idx], tap_y)
            taps += 1

            switched = False
            for _ in range(2):
                wait(self.settle_s)
                parsed, larc_state = self._parse_once(update_cache=update_portrait_cache)
                pages_seen.append(parsed.page_type)
                self.tracker.ingest_frame(parsed, larc_state=larc_state)

                if parsed.page_type == "event":
                    return ScanResult("aborted_on_event", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                if parsed.page_type == "detail":
                    return ScanResult("aborted_on_detail", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
                if parsed.page_type != "training":
                    continue

                seen_tab = parsed.training.get("selected_training")
                if seen_tab not in TRAINING_NAMES:
                    continue
                current_tab = seen_tab
                if current_tab == target_tab:
                    switched = True
                    break

            if parsed.page_type != "training":
                return ScanResult("aborted_unexpected_page", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
            if parsed.training.get("selected_training") not in TRAINING_NAMES:
                return ScanResult("aborted_unknown_tab", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
            if not switched:
                return ScanResult("aborted_tab_mismatch", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)

        return ScanResult("ok", list(self.tracker.state.scanned_tabs), taps, pages_seen, self.tracker.state)
