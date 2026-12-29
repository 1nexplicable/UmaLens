"""Core SlotNet: local-ROI-pooled multi-head training slot analyzer (Vision Pipeline v2.2).

Wraps ``models/vision/core_slot_net.onnx`` (FP32, dynamic batch):

- input ``images`` ``float32[B, 3, 96, 96]`` RGB in ``[0, 1]`` cropped using the explicit
  asymmetric envelope :data:`SLOT_ENVELOPE_OFFSET` ``(-50, -54, +58, +54)`` around each
  portrait center ``(cx, cy)``. At L'Arc ``cx=642`` this spans ``x=592..700`` (strictly
  avoiding the left ``star_gauge_x: [545, 592]`` bar), while covering the outer rainbow
  ring, top-left card-type badge, top-right red ``!`` hint, and bottom 5-segment/MAX bond
  bar within ``108 < cy_step (115)`` so neighbouring slots never overlap.
- 5 dynamic-batch output logit heads:
  - ``occupied_logits``    ``[B, 2]``   (empty / occupied)
  - ``entity_type_logits`` ``[B, 10]``  (:data:`ENTITY_TYPES`)
  - ``rainbow_logits``     ``[B, 2]``   (no rainbow / rainbow)
  - ``bond_logits``        ``[B, 6]``   (0..4 bars, 5 = MAX gold bar)
  - ``hint_logits``        ``[B, 2]``   (no red ``!`` / red ``!``)

Runtime safety rules:
- ``is_npc`` (``director`` / ``reporter`` / ``rival_npc``) forces ``has_rainbow = False``.
- ``director`` and ``reporter`` keep real bond meter bars; ``rival_npc`` forces ``0``.
- Never writes NPC or portrait images to ``user_data/portraits/``.
- Graceful ``available = False`` when ``models/vision/core_slot_net.onnx`` or
  ``onnxruntime`` is missing so the client falls back smoothly to ``PortraitMatcher``.

This module is intentionally self-contained (``numpy`` / ``Pillow`` / ``cv2`` only, lazy
``onnxruntime`` / ``client.paths`` / ``portrait_embed`` imports) so offline training and
labeling scripts can load it by file path without side effects.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

SLOT_ENVELOPE_OFFSET: tuple[int, int, int, int] = (-50, -54, 58, 54)
SLOT_INPUT_SIZE: int = 96
SLOT_MODEL_FILENAME: str = "core_slot_net.onnx"

ENTITY_TYPES: tuple[str, ...] = (
    "speed",
    "stamina",
    "power",
    "guts",
    "wit",
    "friend",
    "group",
    "director",
    "reporter",
    "rival_npc",
)
ENTITY_TYPE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ENTITY_TYPES)}
NPC_ENTITY_TYPES: frozenset[str] = frozenset({"director", "reporter", "rival_npc"})
BOND_BAR_EST: tuple[int, ...] = (0, 25, 45, 65, 85, 100)
BOND_BAR_COLORS: tuple[str, ...] = ("gray", "blue", "blue", "green", "orange", "max")
SLOT_OUTPUT_NAMES: tuple[str, ...] = (
    "occupied_logits",
    "entity_type_logits",
    "rainbow_logits",
    "bond_logits",
    "hint_logits",
)


@dataclass
class SlotPrediction:
    slot_index: int
    occupied: bool
    occupied_conf: float
    bbox: tuple[int, int, int, int]
    entity_type: str | None = None
    entity_conf: float = 0.0
    is_npc: bool = False
    npc_role: str | None = None
    card_type: str | None = None
    has_rainbow: bool = False
    rainbow_conf: float = 0.0
    bond_bars: int = 0
    bond_conf: float = 0.0
    bond_est: int = 0
    has_hint: bool = False
    hint_conf: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_rgb_uint8(image_or_arr: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image_or_arr, Image.Image):
        return np.asarray(image_or_arr.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image_or_arr)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and float(arr.max()) <= 1.0 + 1e-6:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    z = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def _get_envelope_offset(pcfg: dict[str, Any]) -> tuple[int, int, int, int]:
    raw = pcfg.get("slot_envelope_offset", SLOT_ENVELOPE_OFFSET)
    if len(raw) != 4:
        raise ValueError(f"slot_envelope_offset must have 4 ints, got {raw!r}")
    return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))


def extract_slot_crops(
    image_or_arr: Image.Image | np.ndarray,
    layout: dict[str, Any],
    out_size: int = SLOT_INPUT_SIZE,
) -> list[tuple[int, tuple[int, int, int, int], np.ndarray]]:
    """Extract ``(slot_index, bbox, crop_96x96_rgb_uint8)`` for all configured training slots.

    Always uses ``pcfg.get("slot_envelope_offset", SLOT_ENVELOPE_OFFSET)`` — never the legacy
    ``crop_box_offset`` which clips the top-right red ``!`` hint and bottom bond bar.
    """
    arr = _to_rgb_uint8(image_or_arr)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    pcfg = layout["training"]["portraits"]
    cx = int(pcfg["cx"])
    cy_start = int(pcfg["cy_start"])
    cy_step = int(pcfg["cy_step"])
    max_slots = int(pcfg.get("max_slots", 5))
    dx0, dy0, dx1, dy1 = _get_envelope_offset(pcfg)
    env_w = max(1, dx1 - dx0)
    env_h = max(1, dy1 - dy0)
    target = max(16, int(out_size))

    results: list[tuple[int, tuple[int, int, int, int], np.ndarray]] = []
    for slot_idx in range(max_slots):
        cy = cy_start + slot_idx * cy_step
        x0, y0, x1, y1 = cx + dx0, cy + dy0, cx + dx1, cy + dy1
        # Preserve exact relative geometry even near frame borders via neutral gray padding.
        patch = np.full((env_h, env_w, 3), 128, dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x1), min(h, y1)
        if sx1 > sx0 and sy1 > sy0:
            patch[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = arr[sy0:sy1, sx0:sx1]
        interp = cv2.INTER_AREA if (env_h > target or env_w > target) else cv2.INTER_LINEAR
        crop = cv2.resize(patch, (target, target), interpolation=interp)
        bbox = (sx0, sy0, sx1, sy1)
        results.append((slot_idx, bbox, np.ascontiguousarray(crop, dtype=np.uint8)))
    return results


def preprocess_slot_batch(crops_96: Sequence[np.ndarray]) -> np.ndarray:
    """Convert ``uint8[H, W, 3]`` crops into ``float32[B, 3, 96, 96]`` RGB in ``[0, 1]``."""
    if not crops_96:
        return np.zeros((0, 3, SLOT_INPUT_SIZE, SLOT_INPUT_SIZE), dtype=np.float32)
    items: list[np.ndarray] = []
    for raw in crops_96:
        arr = _to_rgb_uint8(raw)
        if arr.shape[0] != SLOT_INPUT_SIZE or arr.shape[1] != SLOT_INPUT_SIZE:
            interp = cv2.INTER_AREA if (arr.shape[0] > SLOT_INPUT_SIZE or arr.shape[1] > SLOT_INPUT_SIZE) else cv2.INTER_LINEAR
            arr = cv2.resize(arr, (SLOT_INPUT_SIZE, SLOT_INPUT_SIZE), interpolation=interp)
        items.append(arr.transpose(2, 0, 1))
    return np.ascontiguousarray(np.stack(items, axis=0), dtype=np.float32) / np.float32(255.0)


def decode_slot_outputs(
    outputs: Sequence[np.ndarray],
    bboxes: Sequence[tuple[int, int, int, int]] | None = None,
    slot_indices: Sequence[int] | None = None,
) -> list[SlotPrediction]:
    """Decode the 5 SlotNet logit tensors into safe :class:`SlotPrediction` records."""
    if len(outputs) != 5:
        raise ValueError(f"expected 5 output tensors from SlotNet, got {len(outputs)}")
    occ_l, ent_l, rbw_l, bnd_l, hnt_l = [np.asarray(t, dtype=np.float32) for t in outputs]
    b = int(occ_l.shape[0])
    if b == 0:
        return []

    occ_p = _softmax(occ_l, axis=-1)
    ent_p = _softmax(ent_l, axis=-1)
    rbw_p = _softmax(rbw_l, axis=-1)
    bnd_p = _softmax(bnd_l, axis=-1)
    hnt_p = _softmax(hnt_l, axis=-1)

    preds: list[SlotPrediction] = []
    for i in range(b):
        s_idx = int(slot_indices[i]) if slot_indices is not None else i
        bbox = tuple(int(v) for v in bboxes[i]) if bboxes is not None else (0, 0, SLOT_INPUT_SIZE, SLOT_INPUT_SIZE)
        occ_cls = int(occ_p[i].argmax())
        occupied = occ_cls == 1
        occ_conf = float(occ_p[i, occ_cls])
        if not occupied:
            preds.append(
                SlotPrediction(
                    slot_index=s_idx,
                    occupied=False,
                    occupied_conf=occ_conf,
                    bbox=bbox,  # type: ignore[arg-type]
                )
            )
            continue

        ent_cls = int(ent_p[i].argmax())
        entity_type = ENTITY_TYPES[ent_cls] if 0 <= ent_cls < len(ENTITY_TYPES) else "rival_npc"
        entity_conf = float(ent_p[i, ent_cls])
        is_npc = entity_type in NPC_ENTITY_TYPES
        npc_role = entity_type if is_npc else None
        card_type = None if is_npc else entity_type

        if is_npc:
            has_rainbow = False
            rainbow_conf = float(rbw_p[i, 0])
        else:
            rbw_cls = int(rbw_p[i].argmax())
            has_rainbow = rbw_cls == 1
            rainbow_conf = float(rbw_p[i, rbw_cls])

        if entity_type == "rival_npc":
            bond_bars = 0
            bond_conf = 1.0
            bond_est = 0
        else:
            bnd_cls = int(bnd_p[i].argmax())
            bond_bars = max(0, min(len(BOND_BAR_EST) - 1, bnd_cls))
            bond_conf = float(bnd_p[i, bnd_cls])
            bond_est = int(BOND_BAR_EST[bond_bars])

        hnt_cls = int(hnt_p[i].argmax())
        has_hint = hnt_cls == 1
        hint_conf = float(hnt_p[i, hnt_cls])

        preds.append(
            SlotPrediction(
                slot_index=s_idx,
                occupied=True,
                occupied_conf=occ_conf,
                bbox=bbox,  # type: ignore[arg-type]
                entity_type=entity_type,
                entity_conf=entity_conf,
                is_npc=is_npc,
                npc_role=npc_role,
                card_type=card_type,
                has_rainbow=has_rainbow,
                rainbow_conf=rainbow_conf,
                bond_bars=bond_bars,
                bond_conf=bond_conf,
                bond_est=bond_est,
                has_hint=has_hint,
                hint_conf=hint_conf,
            )
        )
    return preds


def default_slot_model_path() -> Path:
    """Resolve ``models/vision/core_slot_net.onnx`` (frozen-aware via ``client.paths``)."""
    try:
        from client.paths import get_vision_models_dir

        return get_vision_models_dir() / SLOT_MODEL_FILENAME
    except Exception:  # pragma: no cover - standalone load outside client package
        return Path(__file__).resolve().parents[3] / "models" / "vision" / SLOT_MODEL_FILENAME


class CoreSlotNet:
    """FP32 ONNX Runtime wrapper for Core SlotNet with thread-limited CPU execution."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        intra_threads: int = 2,
        inter_threads: int = 1,
        session: Any | None = None,
    ):
        self.model_path = Path(model_path) if model_path is not None else default_slot_model_path()
        self.intra_threads = int(intra_threads)
        self.inter_threads = int(inter_threads)
        self.load_error: str | None = None
        self._session: Any | None = session
        self._input_name = "images"
        self._output_names: list[str] = list(SLOT_OUTPUT_NAMES)
        if self._session is None:
            self._load()
        else:
            self._resolve_io_names(self._session)

    def _resolve_io_names(self, session: Any) -> None:
        try:
            inps = session.get_inputs()
            if inps:
                self._input_name = str(inps[0].name)
        except Exception:
            self._input_name = "images"
        try:
            outs = session.get_outputs()
            if outs and len(outs) == 5:
                self._output_names = [str(o.name) for o in outs]
        except Exception:
            self._output_names = list(SLOT_OUTPUT_NAMES)

    def _load(self) -> None:
        if not self.model_path.is_file():
            self.load_error = f"model not found: {self.model_path}"
            return
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover
            self.load_error = f"onnxruntime unavailable: {exc}"
            return
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_threads
            opts.inter_op_num_threads = self.inter_threads
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._resolve_io_names(self._session)
        except Exception as exc:
            self._session = None
            self.load_error = f"failed to load {self.model_path.name}: {exc}"

    @property
    def available(self) -> bool:
        return self._session is not None

    @property
    def session(self) -> Any | None:
        return self._session

    def infer_logits(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run ONE ORT call on ``float32[B, 3, 96, 96]`` returning the 5 raw logit tensors."""
        if self._session is None:
            raise RuntimeError(self.load_error or "CoreSlotNet is not available")
        x = np.ascontiguousarray(batch, dtype=np.float32)
        if x.shape[0] == 0:
            return (
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0, len(ENTITY_TYPES)), dtype=np.float32),
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0, len(BOND_BAR_EST)), dtype=np.float32),
                np.zeros((0, 2), dtype=np.float32),
            )
        outs = self._session.run(self._output_names, {self._input_name: x})
        if len(outs) != 5:
            raise RuntimeError(f"expected 5 SlotNet outputs, got {len(outs)}")
        return tuple(np.asarray(t, dtype=np.float32) for t in outs)  # type: ignore[return-value]

    def predict_batch(
        self,
        crops_96: Sequence[np.ndarray],
        bboxes: Sequence[tuple[int, int, int, int]] | None = None,
        slot_indices: Sequence[int] | None = None,
    ) -> list[SlotPrediction]:
        """Batch-predict slot attributes from ``96x96`` RGB crops in ONE ORT call."""
        if not crops_96:
            return []
        batch = preprocess_slot_batch(crops_96)
        outputs = self.infer_logits(batch)
        return decode_slot_outputs(outputs, bboxes=bboxes, slot_indices=slot_indices)

    def analyze_slots_with_embeddings(
        self,
        image: Image.Image | np.ndarray,
        layout: dict[str, Any],
        embedder: Any | None = None,
        diag_out: list[dict[str, Any]] | None = None,
    ) -> tuple[list[Any], list[np.ndarray | None]]:
        """Analyze occupied slots and optionally attach inner-circle support card embeddings.

        Returns ``(slots, embeddings)`` where ``slots`` is a list of occupied
        :class:`client.vision.portrait_matcher.PortraitSlot` objects (compatible with
        ``PortraitMatcher.analyze_slots()``) and ``embeddings`` is an aligned list containing
        L2-normalized embeddings for non-NPC support cards (``None`` for NPCs or when no
        embedder is available). Never writes anything to ``user_data/portraits/``.
        """
        from client.vision.portrait_matcher import PortraitSlot

        arr = _to_rgb_uint8(image)
        extracted = extract_slot_crops(arr, layout)
        if not extracted:
            return ([], [])
        slot_indices = [item[0] for item in extracted]
        bboxes = [item[1] for item in extracted]
        crops = [item[2] for item in extracted]

        preds = self.predict_batch(crops, bboxes=bboxes, slot_indices=slot_indices)
        occupied_preds = [p for p in preds if p.occupied]

        pcfg_bond = ((layout.get("training") or {}).get("portraits") or {})
        slots: list[PortraitSlot] = []
        for p in occupied_preds:
            raw_bond_bars = int(p.bond_bars)
            raw_bond_est = int(p.bond_est)
            bond_bars = raw_bond_bars
            bond_est = raw_bond_est
            max_guard_checked = False
            max_guard_is_pill: bool | None = None
            max_guard_downgraded = False
            max_guard_fill_frac: float | None = None
            max_guard_tail_frac: float | None = None
            # Guard SlotNet's 5-bar/MAX prediction against ~55% partially filled 5th bond segments
            # for both support cards and NPCs (director/reporter; rival_npc is already forced to 0).
            if (
                bond_bars == 5
                and "bond_segments_x" in pcfg_bond
                and "bond_bar_mid_dy" in pcfg_bond
                and "bond_border_x" in pcfg_bond
                and len(pcfg_bond["bond_segments_x"]) >= 5
            ):
                from client.vision.portrait_matcher import PortraitMatcher

                max_guard_checked = True
                cy_p = int(pcfg_bond["cy_start"]) + int(p.slot_index) * int(pcfg_bond["cy_step"])
                max_guard_is_pill = bool(PortraitMatcher._is_max_bond_pill(arr, cy_p, pcfg_bond))
                if not max_guard_is_pill and PortraitMatcher._is_slot_occupied(arr, cy_p, pcfg_bond):
                    mid_y0, mid_y1 = [cy_p + int(d) for d in pcfg_bond["bond_bar_mid_dy"]]
                    sx0, sx1 = [int(v) for v in pcfg_bond["bond_segments_x"][4]]
                    seg = arr[max(0, mid_y0) : min(arr.shape[0], mid_y1), max(0, sx0) : min(arr.shape[1], sx1)]
                    if seg.size > 0:
                        shsv = cv2.cvtColor(seg, cv2.COLOR_RGB2HSV)
                        fmask = (shsv[:, :, 1] >= 65.0) & (shsv[:, :, 2] >= 130.0)
                        tail = fmask[:, -2:] if fmask.shape[1] >= 2 else fmask
                        max_guard_fill_frac = float(fmask.mean())
                        max_guard_tail_frac = float(tail.mean())
                        if max_guard_fill_frac < 0.85 or max_guard_tail_frac < 0.60:
                            bond_bars = 4
                            bond_est = int(BOND_BAR_EST[4])
                            max_guard_downgraded = True
            bond_color = BOND_BAR_COLORS[max(0, min(len(BOND_BAR_COLORS) - 1, bond_bars))]
            slots.append(
                PortraitSlot(
                    slot_index=p.slot_index,
                    occupied=True,
                    bbox=p.bbox,
                    is_npc=p.is_npc,
                    npc_role=p.npc_role,
                    card_type=p.card_type,
                    has_rainbow=p.has_rainbow,
                    bond_bars=bond_bars,
                    bond_color=bond_color,
                    bond_est=bond_est,
                    has_hint=p.has_hint,
                    portrait_id=None,
                    match_score=float(p.entity_conf),
                )
            )
            if diag_out is not None:
                diag_out.append(
                    {
                        "raw_bond_bars": raw_bond_bars,
                        "raw_bond_est": raw_bond_est,
                        "adopted_bond_bars": int(bond_bars),
                        "adopted_bond_est": int(bond_est),
                        "max_guard_checked": max_guard_checked,
                        "max_guard_is_pill": max_guard_is_pill,
                        "max_guard_downgraded": max_guard_downgraded,
                        "max_guard_fill_frac": max_guard_fill_frac,
                        "max_guard_tail_frac": max_guard_tail_frac,
                        "occupied_conf": float(p.occupied_conf),
                        "entity_conf": float(p.entity_conf),
                        "bond_conf": float(p.bond_conf),
                        "rainbow_conf": float(p.rainbow_conf),
                        "hint_conf": float(p.hint_conf),
                    }
                )

        embeddings: list[np.ndarray | None] = [None] * len(slots)
        if embedder is not None and getattr(embedder, "available", False) and slots:
            from .portrait_embed import extract_inner_portrait_crop

            pcfg = layout["training"]["portraits"]
            cx = float(pcfg["cx"])
            cy_start = float(pcfg["cy_start"])
            cy_step = float(pcfg["cy_step"])
            radius = float(pcfg.get("circle_radius", 42.0))

            card_positions: list[int] = []
            inner_crops: list[np.ndarray] = []
            for pos, s in enumerate(slots):
                if s.is_npc:
                    continue
                cy = cy_start + s.slot_index * cy_step
                inner_crops.append(extract_inner_portrait_crop(arr, cx, cy, radius))
                card_positions.append(pos)

            if inner_crops:
                vecs = embedder.embed_batch(inner_crops)
                for pos, vec in zip(card_positions, vecs):
                    embeddings[pos] = np.asarray(vec, dtype=np.float32)

        return (slots, embeddings)

    def analyze_slots(
        self,
        image: Image.Image | np.ndarray,
        layout: dict[str, Any],
        embedder: Any | None = None,
    ) -> list[Any]:
        """Return occupied ``PortraitSlot`` entries compatible with ``PortraitMatcher.analyze_slots``."""
        slots, _ = self.analyze_slots_with_embeddings(image, layout, embedder=embedder)
        return slots


__all__ = [
    "BOND_BAR_COLORS",
    "BOND_BAR_EST",
    "ENTITY_TYPES",
    "ENTITY_TYPE_TO_ID",
    "NPC_ENTITY_TYPES",
    "SLOT_ENVELOPE_OFFSET",
    "SLOT_INPUT_SIZE",
    "SLOT_MODEL_FILENAME",
    "SLOT_OUTPUT_NAMES",
    "CoreSlotNet",
    "SlotPrediction",
    "decode_slot_outputs",
    "default_slot_model_path",
    "extract_slot_crops",
    "preprocess_slot_batch",
]
