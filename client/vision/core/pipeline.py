"""Layered Core Vision Pipeline (Vision v2.2) with graceful per-model fallback.

Combines:
- :class:`FastPageGate` (``< 0.5 ms`` CV page classification + ``< 0.1 ms`` HSV mood)
- :class:`CoreDigitNet` (single batched ORT call for numeric ROIs with per-box OCR fallback)
- :class:`CoreSlotNet` (multi-head slot analyzer; falls back to ``PortraitMatcher``)
- :class:`PortraitEmbedder` (inner ``0.62*R`` embeddings attached to non-NPC slot dicts so
  ``StateTracker``'s soft 6-card matcher + EMA prototypes run even before ``SlotNet`` is trained)
- :class:`ScenarioVisionPlugin` (``larc`` / ``uaf`` overlays layered cleanly above Core Vision)
"""

from __future__ import annotations

import re
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from client.device.capture import normalize_to_canvas
from client.vision.common_parser import (
    TRAINING_CN_TO_KEY,
    TRAINING_NAMES,
    CommonFrameParse,
    EventIndex,
    UmaIndex,
    _crop_box,
    _detect_selected_tab_by_chevron,
    _detect_training_button_hints,
    _has_uaf_bonus_pill,
    _match_mood,
    _measure_energy_pct,
    _parse_int_from_text,
    _parse_uaf_bonus_delta_col,
    load_layout,
    parse_cn_date,
    parse_event,
    parse_uma_detail,
)
from client.vision.ocr import OcrEngine
from client.vision.portrait_matcher import PortraitMatcher
from client.vision.scenarios import ScenarioVisionPlugin, get_scenario_plugin

from .digit_net import CoreDigitNet, default_digit_model_path
from .page_gate import FastPageGate, classify_mood_hsv
from .portrait_embed import EMBEDDER_MODEL_FILENAME, PortraitEmbedder, extract_inner_portrait_crop
from .slot_net import CoreSlotNet, default_slot_model_path


def _has_active_base_delta(arr: np.ndarray, box: list[int] | tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = (int(v) for v in box)
    patch = arr[max(0, y0) : min(arr.shape[0], y1), max(0, x0) : min(arr.shape[1], x1)]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    white = (hsv[:, :, 1] < 50) & (hsv[:, :, 2] > 230)
    orange = ((hsv[:, :, 0] <= 22) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 145) & (hsv[:, :, 2] >= 155)
    dilated = cv2.dilate(orange.astype(np.uint8), np.ones((9, 9), np.uint8))
    return int((white & (dilated > 0)).sum()) >= 120


def _has_active_star_delta(arr: np.ndarray, box: list[int] | tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = (int(v) for v in box)
    patch = arr[max(0, y0) : min(arr.shape[0], y1), max(0, x0) : min(arr.shape[1], x1)]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    white = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 225)
    blue_outline = (hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 122) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 140)
    orange_text = ((hsv[:, :, 0] <= 22) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 150)
    return int(blue_outline.sum()) >= 140 and int(white.sum()) >= 180 and int(orange_text.sum()) >= 90


def _crop_arr_rgb(arr: np.ndarray, box: list[int] | tuple[int, int, int, int]) -> np.ndarray:
    h, w = arr.shape[:2]
    x0 = max(0, min(w, int(box[0])))
    y0 = max(0, min(h, int(box[1])))
    x1 = max(x0, min(w, int(box[2])))
    y1 = max(y0, min(h, int(box[3])))
    return arr[y0:y1, x0:x1]


class CoreVisionPipeline:
    """Orchestrates v2.2 lightweight vision models with automatic fallback to legacy OCR."""

    def __init__(
        self,
        *,
        slot_net: CoreSlotNet | None = None,
        digit_net: CoreDigitNet | None = None,
        embedder: PortraitEmbedder | None = None,
        page_gate: FastPageGate | None = None,
        lazy_load: bool = True,
    ) -> None:
        self._slot_net = slot_net
        self._digit_net = digit_net
        self._embedder = embedder
        self._page_gate = page_gate if page_gate is not None else FastPageGate()
        self._slot_loaded = slot_net is not None
        self._digit_loaded = digit_net is not None
        self._embedder_loaded = embedder is not None
        self._date_cache: tuple[np.ndarray, str] | None = None
        self._goal_cache: tuple[np.ndarray, str, int | None] | None = None
        self._event_index: EventIndex | None = None
        if not lazy_load:
            _ = self.slot_net
            _ = self.digit_net
            _ = self.embedder

    def clear_header_cache(self) -> None:
        """Invalidate cached header ROI OCR results (date and goal box)."""
        self._date_cache = None
        self._goal_cache = None

    @property
    def page_gate(self) -> FastPageGate:
        return self._page_gate

    @property
    def slot_net(self) -> CoreSlotNet:
        if not self._slot_loaded:
            self._slot_loaded = True
            self._slot_net = CoreSlotNet()
        assert self._slot_net is not None
        return self._slot_net

    @property
    def digit_net(self) -> CoreDigitNet:
        if not self._digit_loaded:
            self._digit_loaded = True
            self._digit_net = CoreDigitNet()
        assert self._digit_net is not None
        return self._digit_net

    @property
    def embedder(self) -> PortraitEmbedder:
        if not self._embedder_loaded:
            self._embedder_loaded = True
            self._embedder = PortraitEmbedder()
        assert self._embedder is not None
        return self._embedder

    def status_summary(self, lazy_load: bool = True) -> dict[str, Any]:
        """Return live model readiness metadata for the UI status card.

        When ``lazy_load=False``, checks already-loaded instances or ONNX file presence on disk
        without synchronously constructing ``InferenceSession`` on the GUI thread.
        """
        if lazy_load:
            slot_ok = bool(self.slot_net.available)
            digit_ok = bool(self.digit_net.available)
            emb_ok = bool(self.embedder.available)
        else:
            from client.paths import get_vision_models_dir

            slot_ok = bool(self._slot_net.available) if self._slot_loaded and self._slot_net is not None else default_slot_model_path().is_file()
            digit_ok = bool(self._digit_net.available) if self._digit_loaded and self._digit_net is not None else default_digit_model_path().is_file()
            emb_ok = bool(self._embedder.available) if self._embedder_loaded and self._embedder is not None else (get_vision_models_dir() / EMBEDDER_MODEL_FILENAME).is_file()
        if slot_ok and digit_ok and emb_ok:
            mode_label = "v2.2 全模型"
        elif digit_ok and emb_ok:
            mode_label = "v2.2 混合 (Digit+Embed)"
        elif slot_ok or digit_ok or emb_ok:
            parts = []
            if slot_ok:
                parts.append("Slot")
            if digit_ok:
                parts.append("Digit")
            if emb_ok:
                parts.append("Embed")
            mode_label = f"v2.2 混合 ({'+'.join(parts)})"
        else:
            mode_label = "Legacy RapidOCR"
        return {
            "slot_net_ready": slot_ok,
            "digit_net_ready": digit_ok,
            "embedder_ready": emb_ok,
            "mode_label": mode_label,
        }

    def _read_header_with_fast_path(
        self,
        img: Image.Image,
        arr: np.ndarray,
        ocr: OcrEngine,
        layout: dict[str, Any],
        *,
        pre_turns_left: int | None = None,
        use_pre_turns_left: bool = False,
        read_goal_box: bool = True,
    ) -> dict[str, Any]:
        hcfg = layout["header"]
        date_arr = _crop_arr_rgb(arr, hcfg["date"])
        date_raw: str | None = None
        if self._date_cache is not None and self._date_cache[0].shape == date_arr.shape:
            diff = cv2.absdiff(self._date_cache[0], date_arr)
            if float(diff.mean()) < 1.0 and float((diff > 20).mean()) < 0.002:
                date_raw = self._date_cache[1]
        if date_raw is None:
            date_raw = ocr.read_line(Image.fromarray(date_arr))
            self._date_cache = (date_arr.copy(), date_raw)

        if use_pre_turns_left:
            turns_left = pre_turns_left
        else:
            turns_raw = ocr.read_line(_crop_box(img, hcfg["turns_left"]))
            turns_left = _parse_int_from_text(turns_raw)
        parsed_date = parse_cn_date(date_raw, turns_left=turns_left)

        if not read_goal_box:
            goal_text = ""
            fans_remaining = None
        else:
            goal_arr = _crop_arr_rgb(arr, hcfg["goal_box"])
            cached_goal_hit = False
            goal_text = ""
            fans_remaining = None
            if self._goal_cache is not None and self._goal_cache[0].shape == goal_arr.shape:
                gdiff = cv2.absdiff(self._goal_cache[0], goal_arr)
                if float(gdiff.mean()) < 1.0 and float((gdiff > 20).mean()) < 0.001:
                    goal_text = self._goal_cache[1]
                    fans_remaining = self._goal_cache[2]
                    cached_goal_hit = True
            if not cached_goal_hit:
                goal_lines = [b.text for b in sorted(ocr.read(Image.fromarray(goal_arr)), key=lambda b: (b.y0, b.x0))]
                goal_text = " ".join(goal_lines)
                for line in goal_lines:
                    m_fans = re.search(r"([\d,]+)\s*人?", line)
                    if ("剩余" in goal_text or "人" in line) and m_fans and ("获得" not in line):
                        fans_remaining = int(m_fans.group(1).replace(",", ""))
                if fans_remaining is None:
                    m_rem = re.search(r"剩余[^\d]*([\d,]+)", goal_text)
                    if m_rem:
                        fans_remaining = int(m_rem.group(1).replace(",", ""))
                self._goal_cache = (goal_arr.copy(), goal_text, fans_remaining)

        energy_pct, energy_after_pct = _measure_energy_pct(img, layout)
        mood_cn, mood_val, mood_conf = classify_mood_hsv(arr, layout)
        if mood_val is None or mood_conf < self._page_gate.mood_conf_threshold:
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

    def _analyze_training_slots(
        self,
        img: Image.Image,
        arr: np.ndarray,
        layout: dict[str, Any],
        *,
        portrait_matcher: PortraitMatcher | None,
        update_portrait_cache: bool,
    ) -> list[dict[str, Any]]:
        emb = self.embedder if self.embedder.available else None
        if self.slot_net.available:
            slot_diags: list[dict[str, Any]] = []
            try:
                slots, vecs = self.slot_net.analyze_slots_with_embeddings(
                    arr, layout, embedder=emb, diag_out=slot_diags
                )
            except TypeError:
                slots, vecs = self.slot_net.analyze_slots_with_embeddings(arr, layout, embedder=emb)
            out: list[dict[str, Any]] = []
            for idx_s, (slot, vec) in enumerate(zip(slots, vecs)):
                d = slot.to_dict()
                if idx_s < len(slot_diags) and isinstance(slot_diags[idx_s], dict):
                    for dk, dv in slot_diags[idx_s].items():
                        d.setdefault(dk, dv)
                if vec is not None:
                    d["embedding"] = vec
                out.append(d)
            return out

        # Graceful fallback: heuristic PortraitMatcher + PortraitEmbedder embeddings for soft matching.
        # Disable legacy portrait/NPC disk caching whenever PortraitEmbedder is active.
        effective_cache = False if emb is not None else update_portrait_cache
        matcher = portrait_matcher or PortraitMatcher(cache_enabled=effective_cache)
        slots = matcher.analyze_slots(img, layout, update_cache=effective_cache)
        out = [s.to_dict() for s in slots]
        if emb is not None and out:
            pcfg = layout["training"]["portraits"]
            cx = float(pcfg["cx"])
            cy_start = float(pcfg["cy_start"])
            cy_step = float(pcfg["cy_step"])
            radius = float(pcfg.get("circle_radius", 42.0))
            card_positions: list[int] = []
            inner_crops: list[np.ndarray] = []
            for pos, d in enumerate(out):
                if d.get("is_npc"):
                    continue
                cy = cy_start + int(d["slot_index"]) * cy_step
                inner_crops.append(extract_inner_portrait_crop(arr, cx, cy, radius))
                card_positions.append(pos)
            if inner_crops:
                vecs = emb.try_embed_batch(inner_crops)
                if vecs is not None and vecs.shape[0] == len(card_positions):
                    for pos, vec in zip(card_positions, vecs):
                        out[pos]["embedding"] = np.asarray(vec, dtype=np.float32)
        return out

    def parse_frame_with_overlay(
        self,
        image: Image.Image,
        *,
        scenario: str = "uaf",
        ocr: OcrEngine | None = None,
        layout: dict[str, Any] | None = None,
        plugin: ScenarioVisionPlugin | None = None,
        portrait_matcher: PortraitMatcher | None = None,
        event_index: EventIndex | None = None,
        uma_index: UmaIndex | None = None,
        update_portrait_cache: bool = True,
        known_page_type: str | None = None,
        skip_header: bool = False,
        skip_stats: bool = False,
        known_selected_training: str | None = None,
        skip_turn_static: bool = False,
        run_scenario_plugin: bool = True,
        read_goal_box: bool = True,
        fast_skip_option_ocr: bool = True,
    ) -> tuple[CommonFrameParse, Any | None]:
        """Parse a frame via Core Vision fast paths + active ``ScenarioVisionPlugin``."""
        img = normalize_to_canvas(image)
        arr = np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
        cfg = layout if layout is not None else load_layout("720x1280_common.json")
        engine = ocr if ocr is not None else OcrEngine()
        active_plugin = plugin if plugin is not None else get_scenario_plugin(scenario)

        gate_tab: str | None = None
        if known_page_type:
            page = str(known_page_type)
        else:
            gate_res = self._page_gate.classify(arr, cfg, ocr=engine, plugin=active_plugin)
            page = gate_res.page_type
            gate_tab = gate_res.selected_tab

        result = CommonFrameParse(page_type=page, canvas_size=img.size)
        if page == "transition":
            return (result, None)

        if page == "home":
            stats_data, turns_val, used_turns = self._read_home_numerics(
                img, arr, engine, cfg, skip_header=skip_header
            )
            if not skip_header:
                result.header = self._read_header_with_fast_path(
                    img, arr, engine, cfg, pre_turns_left=turns_val, use_pre_turns_left=used_turns, read_goal_box=read_goal_box
                )
            result.home = stats_data
            return (result, None)

        if page == "training":
            tcfg = cfg["training"]
            is_uaf = str(cfg.get("scenario") or scenario) == "uaf"
            if is_uaf:
                # UAF banners list sport category/name rather than stat names; lock to golden chevron
                # and skip unnecessary facility_banner OCR (~7-10 ms saved per tab).
                is_ss_tab = False
                banner_txt = ""
                sub_banner_txt = ""
                selected_training: str | None = (
                    known_selected_training
                    if known_selected_training in TRAINING_NAMES
                    else (
                        gate_tab
                        if gate_tab in TRAINING_NAMES
                        else _detect_selected_tab_by_chevron(img, tcfg)
                    )
                )
            elif known_selected_training in TRAINING_NAMES:
                is_ss_tab = False
                selected_training = known_selected_training
                banner_txt = engine.read_line(_crop_box(img, tcfg["facility_banner"]))
                sub_banner_txt = ""
                for cn_name, key in TRAINING_CN_TO_KEY.items():
                    if cn_name in banner_txt:
                        selected_training = key
                        break
            elif gate_tab == "ss_match":
                is_ss_tab = True
                selected_training = "ss_match"
                banner_txt = ""
                sub_banner_txt = ""
            elif gate_tab in TRAINING_NAMES:
                is_ss_tab = False
                selected_training = gate_tab
                banner_txt = engine.read_line(_crop_box(img, tcfg["facility_banner"]))
                sub_banner_txt = ""
                for cn_name, key in TRAINING_CN_TO_KEY.items():
                    if cn_name in banner_txt:
                        selected_training = key
                        break
            else:
                pa = cfg.get("page_anchors", {})
                hdr_badge = engine.read_line(_crop_box(img, pa["header_badge"])).replace(" ", "") if "header_badge" in pa else ""
                is_ss_tab = ("群星赛" in hdr_badge) or ("超星赛" in hdr_badge)
                banner_txt = "" if is_ss_tab else engine.read_line(_crop_box(img, tcfg["facility_banner"]))
                sub_banner_txt = ""
                selected_training = "ss_match" if is_ss_tab else None
                if selected_training is None:
                    for cn_name, key in TRAINING_CN_TO_KEY.items():
                        if cn_name in banner_txt:
                            selected_training = key
                            break

            lv_match = re.search(r"等级\s*(\d+)|[Ll][Vv]\.?\s*(\d+)", banner_txt)
            facility_level = int(lv_match.group(1) or lv_match.group(2)) if lv_match else None

            (
                turns_val,
                used_turns,
                stats_data,
                base_deltas,
                star_deltas,
                bonus_deltas,
                fail_rate_pct,
            ) = self._read_training_numerics(
                img,
                arr,
                engine,
                cfg,
                selected_training=selected_training,
                is_ss_tab=is_ss_tab,
                skip_header=skip_header,
                skip_stats=skip_stats,
            )

            if not skip_header:
                result.header = self._read_header_with_fast_path(
                    img, arr, engine, cfg, pre_turns_left=turns_val, use_pre_turns_left=used_turns, read_goal_box=read_goal_box
                )

            has_bonus = "bonus_deltas" in tcfg
            if has_bonus and not is_ss_tab:
                deltas = [b + u for b, u in zip(base_deltas, bonus_deltas)]
            elif "star_deltas" in tcfg and not is_ss_tab:
                deltas = [b + s for b, s in zip(base_deltas, star_deltas)]
            else:
                deltas = base_deltas
            button_hints = _detect_training_button_hints(img, tcfg)
            portraits_dicts = (
                []
                if is_ss_tab
                else self._analyze_training_slots(
                    img,
                    arr,
                    cfg,
                    portrait_matcher=portrait_matcher,
                    update_portrait_cache=update_portrait_cache,
                )
            )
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
                "portraits": portraits_dicts,
            }
            if has_bonus:
                out_training["base_deltas"] = base_deltas
                out_training["bonus_deltas"] = bonus_deltas
            if "star_deltas" in tcfg:
                out_training["base_deltas"] = base_deltas
                out_training["star_deltas"] = star_deltas
            result.training = out_training

            overlay_state = None
            if run_scenario_plugin and active_plugin is not None:
                overlay_state = active_plugin.parse_training_overlay(
                    img,
                    cfg,
                    digit_net=self.digit_net if self.digit_net.available else None,
                    ocr=engine,
                    selected_training=selected_training,
                    skip_turn_static=skip_turn_static,
                )
            return (result, overlay_state)

        if page == "uaf_detail" and run_scenario_plugin and active_plugin is not None and hasattr(active_plugin, "parse_detail_grid"):
            from client.vision.uaf_parser import UafTrainingState

            levels = active_plugin.parse_detail_grid(
                img,
                cfg,
                digit_net=self.digit_net if self.digit_net.available else None,
                ocr=engine,
            )
            state = UafTrainingState(
                calibrated=bool(cfg.get("calibrated", False)),
                uaf_levels=levels,
                detail_grid_parsed=True,
            )
            return (result, state)

        if page == "event":
            if not skip_header:
                result.header = self._read_header_with_fast_path(img, arr, engine, cfg, read_goal_box=read_goal_box)
            if event_index is not None:
                ev_idx = event_index
            else:
                if self._event_index is None:
                    self._event_index = EventIndex.load()
                ev_idx = self._event_index
            result.event = parse_event(
                img,
                engine,
                cfg,
                event_index=ev_idx,
                fast_skip_option_ocr=fast_skip_option_ocr,
            )
            return (result, None)

        if page == "detail":
            result.detail = parse_uma_detail(img, engine, cfg, uma_index=uma_index)
            return (result, None)

        return (result, None)

    def _read_home_numerics(
        self,
        img: Image.Image,
        arr: np.ndarray,
        ocr: OcrEngine,
        cfg: dict[str, Any],
        *,
        skip_header: bool,
    ) -> tuple[dict[str, Any], int | None, bool]:
        sbar = cfg["stats_bar"]
        if not self.digit_net.available:
            stats = [_parse_int_from_text(ocr.read_line(_crop_box(img, b))) for b in sbar["stat_values"]]
            caps = [_parse_int_from_text(ocr.read_line(_crop_box(img, b))) for b in sbar["stat_caps"]]
            pt = _parse_int_from_text(ocr.read_line(_crop_box(img, sbar["skill_pt"]))) if "skill_pt" in sbar else None
            return ({"stats": stats, "stat_caps": caps, "skill_pt": pt}, None, False)

        crops: list[np.ndarray] = []
        kinds: list[str] = []
        tags: list[tuple[str, int]] = []
        if not skip_header:
            crops.append(_crop_arr_rgb(arr, cfg["header"]["turns_left"]))
            kinds.append("turn")
            tags.append(("turns_left", 0))
        for i, b in enumerate(sbar["stat_values"]):
            crops.append(_crop_arr_rgb(arr, b))
            kinds.append("stat")
            tags.append(("stat", i))
        for i, b in enumerate(sbar["stat_caps"]):
            crops.append(_crop_arr_rgb(arr, b))
            kinds.append("cap")
            tags.append(("cap", i))
        if "skill_pt" in sbar:
            crops.append(_crop_arr_rgb(arr, sbar["skill_pt"]))
            kinds.append("skill_pt")
            tags.append(("skill_pt", 0))

        readings = self.digit_net.read_batch(crops, field_kinds=kinds, ocr_fallback=ocr)
        stats: list[int | None] = [None] * len(sbar["stat_values"])
        caps: list[int | None] = [None] * len(sbar["stat_caps"])
        skill_pt: int | None = None
        turns_left: int | None = None
        used_turns = False
        for (tag, idx), r in zip(tags, readings):
            if tag == "turns_left":
                turns_left = r.value
                used_turns = True
            elif tag == "stat":
                stats[idx] = r.value
            elif tag == "cap":
                caps[idx] = r.value
            elif tag == "skill_pt":
                skill_pt = r.value
        return ({"stats": stats, "stat_caps": caps, "skill_pt": skill_pt}, turns_left, used_turns)

    def _read_training_numerics(
        self,
        img: Image.Image,
        arr: np.ndarray,
        ocr: OcrEngine,
        cfg: dict[str, Any],
        *,
        selected_training: str | None,
        is_ss_tab: bool,
        skip_header: bool,
        skip_stats: bool,
    ) -> tuple[int | None, bool, dict[str, Any], list[int], list[int], list[int], int | None]:
        tcfg = cfg["training"]
        sbar = cfg["stats_bar"]
        n_deltas = len(tcfg["deltas"])
        fail_box = tcfg["fail_rate"]
        if selected_training and isinstance(tcfg.get("fail_rate_by_tab"), dict) and selected_training in tcfg["fail_rate_by_tab"]:
            fail_box = tcfg["fail_rate_by_tab"][selected_training]

        # Pre-filter active delta columns in pure HSV (< 0.1 ms total)
        active_base = [i for i, b in enumerate(tcfg["deltas"]) if _has_active_base_delta(arr, b)]
        has_star = "star_deltas" in tcfg
        active_star = (
            [i for i, b in enumerate(tcfg["star_deltas"]) if _has_active_star_delta(arr, b)]
            if has_star
            else []
        )
        has_bonus = "bonus_deltas" in tcfg
        # UAF Blue Heat grants bonus pills even when base_deltas[i] == 0: never gate on base_deltas!
        active_bonus = (
            [i for i, b in enumerate(tcfg["bonus_deltas"]) if _has_uaf_bonus_pill(_crop_arr_rgb(arr, b))]
            if has_bonus
            else []
        )

        if not self.digit_net.available:
            stats_data = (
                {"stats": [], "stat_caps": [], "skill_pt": None}
                if skip_stats
                else {
                    "stats": [_parse_int_from_text(ocr.read_line(_crop_box(img, b))) for b in sbar["stat_values"]],
                    "stat_caps": [_parse_int_from_text(ocr.read_line(_crop_box(img, b))) for b in sbar["stat_caps"]],
                    "skill_pt": _parse_int_from_text(ocr.read_line(_crop_box(img, sbar["skill_pt"]))) if "skill_pt" in sbar else None,
                }
            )
            base_deltas = [0] * n_deltas
            for i in active_base:
                crop = _crop_box(img, tcfg["deltas"][i])
                txt = ocr.read_line(crop, upscale=2.0)
                val = _parse_int_from_text(txt)
                if val is None:
                    boxes = ocr.read(crop, upscale=2.0)
                    val = _parse_int_from_text("".join(b.text for b in boxes) if boxes else txt, default=0)
                base_deltas[i] = int(val or 0)
            star_deltas = [0] * n_deltas
            if has_star:
                for i in active_star:
                    if not is_ss_tab and base_deltas[i] == 0:
                        continue
                    crop = _crop_box(img, tcfg["star_deltas"][i])
                    txt = ocr.read_line(crop, upscale=2.0)
                    val = _parse_int_from_text(txt)
                    if val is None:
                        boxes = ocr.read(crop, upscale=2.0)
                        val = _parse_int_from_text("".join(b.text for b in boxes) if boxes else txt, default=0)
                    star_deltas[i] = int(val or 0)
            bonus_deltas = [0] * n_deltas
            if has_bonus and not is_ss_tab:
                for i in active_bonus:
                    bonus_deltas[i] = _parse_uaf_bonus_delta_col(_crop_box(img, tcfg["bonus_deltas"][i]), ocr)
            fail_rate = None if is_ss_tab else _parse_int_from_text(ocr.read_line(_crop_box(img, fail_box)))
            return (None, False, stats_data, base_deltas, star_deltas, bonus_deltas, fail_rate)

        # Build ONE single batched CoreDigitNet call for EVERY numeric ROI on the frame!
        crops: list[np.ndarray] = []
        kinds: list[str] = []
        tags: list[tuple[str, int]] = []

        if not skip_header:
            crops.append(_crop_arr_rgb(arr, cfg["header"]["turns_left"]))
            kinds.append("turn")
            tags.append(("turns_left", 0))
        if not skip_stats:
            for i, b in enumerate(sbar["stat_values"]):
                crops.append(_crop_arr_rgb(arr, b))
                kinds.append("stat")
                tags.append(("stat", i))
            for i, b in enumerate(sbar["stat_caps"]):
                crops.append(_crop_arr_rgb(arr, b))
                kinds.append("cap")
                tags.append(("cap", i))
            if "skill_pt" in sbar:
                crops.append(_crop_arr_rgb(arr, sbar["skill_pt"]))
                kinds.append("skill_pt")
                tags.append(("skill_pt", 0))
        for i in active_base:
            crops.append(_crop_arr_rgb(arr, tcfg["deltas"][i]))
            kinds.append("delta")
            tags.append(("base_delta", i))
        # Prefer explicit layout flag; fall back to width heuristic (>=100px implies CJK prefix).
        fail_box_has_cjk = (
            bool(tcfg["fail_rate_has_cjk"])
            if "fail_rate_has_cjk" in tcfg
            else ((int(fail_box[2]) - int(fail_box[0])) >= 100)
        )
        if not is_ss_tab and not fail_box_has_cjk:
            crops.append(_crop_arr_rgb(arr, fail_box))
            kinds.append("fail_rate")
            tags.append(("fail_rate", 0))

        readings = self.digit_net.read_batch(crops, field_kinds=kinds, ocr_fallback=None) if crops else []

        turns_left: int | None = None
        used_turns = False
        stats: list[int | None] = [] if skip_stats else [None] * len(sbar["stat_values"])
        caps: list[int | None] = [] if skip_stats else [None] * len(sbar["stat_caps"])
        skill_pt: int | None = None
        base_deltas = [0] * n_deltas
        star_deltas = [0] * n_deltas
        bonus_deltas = [0] * n_deltas
        fail_rate_pct: int | None = None

        if not is_ss_tab and fail_box_has_cjk:
            fail_rate_pct = _parse_int_from_text(ocr.read_line(_crop_box(img, fail_box)))

        for idx_pos, ((tag, idx), r) in enumerate(zip(tags, readings)):
            val = r.value
            # Training +N deltas ALWAYS carry a leading '+'; reject stray un-prefixed hits (e.g. track dust).
            needs_fallback = r.source in ("net_lowconf", "invalid", "unavailable")
            if tag == "base_delta" and r.source == "net" and not str(r.text).startswith("+"):
                needs_fallback = True
            # Per-box fallback strictly on low-conf/invalid (never MAX or empty).
            if needs_fallback:
                if tag == "fail_rate":
                    raw = ocr.read_line(_crop_box(img, fail_box))
                    val = _parse_int_from_text(raw)
                elif tag == "base_delta":
                    dcrop = _crop_box(img, tcfg["deltas"][idx])
                    raw = ocr.read_line(dcrop, upscale=2.0)
                    if not raw.strip() and not str(r.text).strip():
                        val = 0
                    elif "+" in raw:
                        val = _parse_int_from_text(raw)
                        if val is None:
                            boxes = ocr.read(dcrop, upscale=2.0)
                            val = _parse_int_from_text("".join(b.text for b in boxes) if boxes else raw, default=0)
                    elif raw.strip() and (
                        r.source in ("net_lowconf", "invalid", "unavailable")
                        or (tag == "base_delta" and r.source == "net")
                    ):
                        boxes = ocr.read(dcrop, upscale=2.0)
                        joined = "".join(b.text for b in boxes) if boxes else raw
                        val = _parse_int_from_text(joined, default=0) if ("+" in joined) else 0
                    else:
                        val = 0
                else:
                    raw = ocr.read_line(Image.fromarray(crops[idx_pos]))
                    val = _parse_int_from_text(raw)

            if tag == "turns_left":
                turns_left = val
                used_turns = True
            elif tag == "stat":
                stats[idx] = val
            elif tag == "cap":
                caps[idx] = val if r.source != "max" else None
            elif tag == "skill_pt":
                skill_pt = val
            elif tag == "base_delta":
                base_deltas[idx] = int(val or 0)
            elif tag == "fail_rate":
                fail_rate_pct = val

        # L'Arc star_deltas carry glowing blue 6-point star stickers on corners that cause
        # DigitNet v0 hallucinations (+31/+13/+313 vs +1); route active boxes (0..2) to read_line.
        if has_star:
            for i in active_star:
                if not is_ss_tab and base_deltas[i] == 0:
                    continue
                scrop = _crop_box(img, tcfg["star_deltas"][i])
                raw = ocr.read_line(scrop, upscale=2.0)
                if not raw.strip():
                    star_deltas[i] = 0
                    continue
                val = _parse_int_from_text(raw)
                if val is None:
                    boxes = ocr.read(scrop, upscale=2.0)
                    val = _parse_int_from_text("".join(b.text for b in boxes) if boxes else raw, default=0)
                star_deltas[i] = int(val or 0)

        # UAF bonus_deltas carry glowing white/gold or blue-flame pills that can cause DigitNet v0
        # hallucinations before fine-tuning; route active pills directly to read_line (~4ms each).
        if has_bonus and not is_ss_tab:
            for i in active_bonus:
                bonus_deltas[i] = _parse_uaf_bonus_delta_col(_crop_box(img, tcfg["bonus_deltas"][i]), ocr)

        stats_data = {"stats": stats, "stat_caps": caps, "skill_pt": skill_pt}
        return (turns_left, used_turns, stats_data, base_deltas, star_deltas, bonus_deltas, fail_rate_pct)


__all__ = ["CoreVisionPipeline"]
