"""Zero-shot MobileNetV3-Small portrait embeddings, soft 6-card matcher, and NPC cleanup.

Provides:
- ``extract_inner_portrait_crop``: inner circular ``0.62 * R`` crop with neutral gray
  ``(128, 128, 128)`` outer mask excluding rainbow ring, type badge, ``!``, and bond bar.
- ``PortraitEmbedder``: CPU ONNX Runtime wrapper (``intra_op_num_threads=2``,
  ``inter_op_num_threads=1``) with graceful fallback when the model file or ORT is absent.
- ``update_prototype_ema``: L2-normalized EMA prototype update for per-deck-slot tracking.
- ``build_slot_cost_matrix`` / ``match_slots_to_deck_soft``: exact global 1-to-1
  assignment for <= 6 deck slots (no ``scipy`` dependency), calibrated soft rainbow
  penalty with ``group`` card (``card_type == 6``) exemption, and weak bond continuity.
- ``cleanup_legacy_npc_portraits``: removes legacy ``npc_*.png`` files and prunes them
  from ``user_data/portraits/index.json`` without touching support card entries.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from client.paths import get_portraits_dir, get_vision_models_dir

EMBEDDER_MODEL_FILENAME = "portrait_embed_mnv3.onnx"
NEUTRAL_GRAY_RGB: tuple[int, int, int] = (128, 128, 128)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CARD_TYPE_NAME_TO_ID: dict[str, int] = {
    "speed": 0,
    "stamina": 1,
    "power": 2,
    "guts": 3,
    "wit": 4,
    "friend": 5,
    "group": 6,
}
TRAINING_TAB_TO_ID: dict[str, int] = {
    "speed": 0,
    "stamina": 1,
    "power": 2,
    "guts": 3,
    "wit": 4,
}


def _to_rgb_uint8(image_or_arr: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image_or_arr, Image.Image):
        return np.asarray(image_or_arr.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image_or_arr)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _l2_normalize_rows(vecs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def extract_inner_portrait_crop(
    image_or_arr: Image.Image | np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    inner_ratio: float = 0.62,
    out_size: int = 96,
) -> np.ndarray:
    """Crop the inner circular portrait core and mask outer corners to neutral gray.

    Parameters
    ----------
    image_or_arr:
        Full frame or patch as a PIL Image or RGB ``uint8`` array.
    cx, cy:
        Portrait circle center in pixel coordinates.
    radius:
        Outer portrait circle radius in pixels.
    inner_ratio:
        Fraction of ``radius`` to keep (default ``0.62`` excludes rainbow ring,
        top-left card-type badge, top-right ``!`` hint, and bottom bond bar).
    out_size:
        Square output resolution (default ``96`` for MobileNetV3-Small).
    """
    out_size = max(16, int(out_size))
    arr = _to_rgb_uint8(image_or_arr)
    h, w = arr.shape[:2]
    r_in = max(4.0, float(radius) * float(inner_ratio))

    x0 = int(round(float(cx) - r_in))
    y0 = int(round(float(cy) - r_in))
    x1 = int(round(float(cx) + r_in))
    y1 = int(round(float(cy) + r_in))

    side = max(1, x1 - x0, y1 - y0)
    patch = np.full((side, side, 3), NEUTRAL_GRAY_RGB, dtype=np.uint8)

    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        dx0 = sx0 - x0
        dy0 = sy0 - y0
        patch[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = arr[sy0:sy1, sx0:sx1]

    resized = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_AREA)

    yy, xx = np.ogrid[:out_size, :out_size]
    center = (out_size - 1) * 0.5
    # Slight 2 px inset keeps resized edge pixels cleanly inside inner_ratio * radius.
    mask_r = max(1.0, (out_size * 0.5) - 2.0)
    mask = ((xx - center) ** 2 + (yy - center) ** 2) <= (mask_r * mask_r)

    masked = np.full((out_size, out_size, 3), NEUTRAL_GRAY_RGB, dtype=np.uint8)
    masked[mask] = resized[mask]
    return masked


class PortraitEmbedder:
    """CPU ONNX Runtime wrapper for MobileNetV3-Small portrait embeddings."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        intra_op_num_threads: int = 2,
        inter_op_num_threads: int = 1,
    ) -> None:
        self.model_path = (
            Path(model_path)
            if model_path is not None
            else get_vision_models_dir() / EMBEDDER_MODEL_FILENAME
        )
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.inter_op_num_threads = int(inter_op_num_threads)
        self._session: Any | None = None
        self._input_name: str = "input"
        self.embed_dim: int | None = None
        self.available: bool = False
        self.load_error: str | None = None
        self._load_session()

    def _load_session(self) -> None:
        if not self.model_path.is_file():
            self.load_error = f"Model not found: {self.model_path}"
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:
            self.load_error = f"onnxruntime unavailable: {exc}"
            return
        try:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = self.intra_op_num_threads
            sess_opts.inter_op_num_threads = self.inter_op_num_threads
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            if inputs:
                self._input_name = str(inputs[0].name)
            outputs = session.get_outputs()
            if outputs and len(outputs[0].shape) >= 2 and isinstance(outputs[0].shape[-1], int):
                self.embed_dim = int(outputs[0].shape[-1])
            self._session = session
            self.available = True
            self.load_error = None
        except Exception as exc:
            self.load_error = str(exc)
            self._session = None
            self.available = False

    def _preprocess(self, images: Sequence[Image.Image | np.ndarray] | np.ndarray) -> np.ndarray:
        if isinstance(images, np.ndarray) and images.ndim == 4:
            batch_list = [images[i] for i in range(images.shape[0])]
        else:
            batch_list = list(images)
        prepared: list[np.ndarray] = []
        for item in batch_list:
            rgb = _to_rgb_uint8(item)
            if rgb.shape[0] != 96 or rgb.shape[1] != 96:
                rgb = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA)
            prepared.append(rgb)
        arr = np.stack(prepared, axis=0).astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN[None, None, None, :]) / IMAGENET_STD[None, None, None, :]
        return np.transpose(arr, (0, 3, 1, 2)).astype(np.float32)

    def embed_batch(self, images: Sequence[Image.Image | np.ndarray] | np.ndarray) -> np.ndarray:
        """Embed a batch of RGB crops into L2-normalized float32 vectors ``[B, D]``."""
        count = int(images.shape[0]) if isinstance(images, np.ndarray) and images.ndim == 4 else len(images)
        if count == 0:
            dim = self.embed_dim or 0
            return np.zeros((0, dim), dtype=np.float32)
        if not self.available or self._session is None:
            raise RuntimeError(self.load_error or "PortraitEmbedder session is unavailable.")
        inp = self._preprocess(images)
        out = self._session.run(None, {self._input_name: inp})[0]
        normed = _l2_normalize_rows(out)
        if self.embed_dim is None and normed.ndim == 2:
            self.embed_dim = int(normed.shape[1])
        return normed.astype(np.float32, copy=False)

    def try_embed_batch(self, images: Sequence[Image.Image | np.ndarray] | np.ndarray) -> np.ndarray | None:
        """Return ``embed_batch(images)`` when available, otherwise ``None``."""
        if not self.available:
            return None
        try:
            return self.embed_batch(images)
        except Exception:
            return None

    def embed_one(self, image: Image.Image | np.ndarray) -> np.ndarray | None:
        """Embed a single crop, returning ``[D]`` float32 or ``None`` if unavailable."""
        batch = self.try_embed_batch([image])
        if batch is None or batch.shape[0] == 0:
            return None
        return batch[0]


def update_prototype_ema(
    proto: np.ndarray | None,
    new_emb: np.ndarray,
    alpha: float = 0.25,
) -> np.ndarray:
    """Update a unit-normalized embedding prototype with an exponential moving average."""
    new_vec = _l2_normalize_rows(np.asarray(new_emb, dtype=np.float32).reshape(-1))
    if proto is None:
        return new_vec.astype(np.float32, copy=True)
    old_vec = np.asarray(proto, dtype=np.float32).reshape(-1)
    if old_vec.shape != new_vec.shape or float(np.linalg.norm(old_vec)) < 1e-6:
        return new_vec.astype(np.float32, copy=True)
    a = float(np.clip(alpha, 0.0, 1.0))
    old_norm = _l2_normalize_rows(old_vec)
    blended = (1.0 - a) * old_norm + a * new_vec
    return _l2_normalize_rows(blended).astype(np.float32, copy=False)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _parse_card_type_id(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value if 0 <= value <= 6 else None
    text = str(value).strip().lower()
    if text in CARD_TYPE_NAME_TO_ID:
        return CARD_TYPE_NAME_TO_ID[text]
    if text.isdigit():
        val = int(text)
        return val if 0 <= val <= 6 else None
    return None


def _to_unit_vec(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 0 or float(np.linalg.norm(arr)) < 1e-6:
        return None
    return _l2_normalize_rows(arr)


def build_slot_cost_matrix(
    observed_slots: Sequence[Any],
    deck_slots: Sequence[Any],
    tab_name: str,
    prototypes: dict[int, np.ndarray] | None = None,
    *,
    type_mismatch_penalty: float = 2.5,
    friend_group_tolerance_penalty: float = 0.35,
    rainbow_mismatch_penalty: float = 0.12,
    bond_mismatch_penalty: float = 0.04,
    bond_match_bonus: float = 0.02,
    portrait_id_bonus: float = 0.08,
    unbound_bonus: float = 0.015,
) -> np.ndarray:
    """Compute the ``[M, N]`` assignment cost matrix for non-NPC observed slots vs deck slots.

    Cost terms:
    - Primary similarity: ``-cos(e_i, proto_j)`` when both unit vectors exist.
    - Card-type consistency: heavy penalty on mismatch, tolerant penalty for ``friend(5)``
      vs ``group(6)``.
    - Soft rainbow constraint: **exempts ``group`` cards (``card_type == 6``)**; for normal
      stat cards (``0..4``), applies ``rainbow_mismatch_penalty`` when ``has_rainbow=True``
      on a training tab other than the card's own stat type.
    - Bond continuity: weak tie-breaker only so a single misread never locks out matching.
    - Portrait ID & cold-start anchoring: slight bonus for exact bound ID or unbound slot.
    """
    m = len(observed_slots)
    n = len(deck_slots)
    cost = np.zeros((m, n), dtype=np.float64)
    if m == 0 or n == 0:
        return cost

    tab_id = TRAINING_TAB_TO_ID.get(str(tab_name or "").strip().lower())
    proto_map = prototypes or {}

    any_emb_pair = False
    obs_embs = [_to_unit_vec(_get_field(obs, "embedding")) for obs in observed_slots]
    deck_embs: list[np.ndarray | None] = []
    for slot in deck_slots:
        s_idx = int(_get_field(slot, "slot_index", 0))
        p_vec = proto_map.get(s_idx)
        if p_vec is None:
            p_vec = _to_unit_vec(_get_field(slot, "embedding"))
        else:
            p_vec = _to_unit_vec(p_vec)
        deck_embs.append(p_vec)
    for oe in obs_embs:
        if oe is not None:
            for de in deck_embs:
                if de is not None and de.shape == oe.shape:
                    any_emb_pair = True
                    break
        if any_emb_pair:
            break

    eff_pid_bonus = portrait_id_bonus if any_emb_pair else max(portrait_id_bonus, 2.0)

    for i, obs in enumerate(observed_slots):
        o_emb = obs_embs[i]
        o_type = _parse_card_type_id(_get_field(obs, "card_type"))
        o_pid = _get_field(obs, "portrait_id")
        o_rainbow = bool(_get_field(obs, "has_rainbow", False))
        o_bars = _get_field(obs, "bond_bars")
        o_bond_est = _get_field(obs, "bond_est")

        for j, deck in enumerate(deck_slots):
            c = 0.0
            d_type = _parse_card_type_id(_get_field(deck, "card_type"))
            d_pid = _get_field(deck, "portrait_id")
            d_bond = _get_field(deck, "bond")
            d_emb = deck_embs[j]

            # 1) Primary cosine similarity term
            if o_emb is not None and d_emb is not None and o_emb.shape == d_emb.shape:
                c -= float(np.dot(o_emb, d_emb))

            # 2) Portrait ID hint (strong when no embeddings, mild tie-breaker with embeddings)
            if o_pid and d_pid and str(o_pid) == str(d_pid):
                c -= eff_pid_bonus

            # 3) Card-type consistency with friend/group tolerance
            if o_type is not None and d_type is not None:
                if o_type != d_type:
                    if {o_type, d_type} == {5, 6}:
                        c += friend_group_tolerance_penalty
                    else:
                        c += type_mismatch_penalty

            # 4) Calibrated soft rainbow constraint (group cards card_type==6 are EXEMPT)
            if o_rainbow and tab_id is not None and d_type is not None:
                if d_type != 6 and 0 <= d_type <= 4 and d_type != tab_id:
                    c += rainbow_mismatch_penalty

            # 5) Bond continuity weak tie-breaker (skip on cold start without prototypes so
            #    mid-run grown bond like 85 never penalizes lower initial_bond=20 vs 30).
            if d_bond is not None and any_emb_pair:
                d_b = float(d_bond)
                if o_bars is not None:
                    bars = int(o_bars)
                    if (bars == 0 and d_b >= 80.0) or (bars >= 4 and d_b <= 25.0):
                        c += bond_mismatch_penalty
                if o_bond_est is not None:
                    diff = abs(float(o_bond_est) - d_b)
                    if diff <= 20.0:
                        c -= bond_match_bonus * (1.0 - diff / 20.0)

            # 6) Cold-start preference for unbound deck slots (stable deterministic tie-break)
            if d_pid is None and d_emb is None:
                c -= unbound_bonus
            # Tiny index tie-break for determinism across identical costs
            c += j * 1e-6
            cost[i, j] = c

    return cost


def _solve_min_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    """Exact global minimum-weight injective assignment without ``scipy``."""
    m, n = cost.shape
    if m == 0 or n == 0:
        return []

    transposed = False
    mat = cost
    if m > n:
        mat = cost.T
        m, n = mat.shape
        transposed = True

    if m <= 6 and n <= 8:
        best_score = float("inf")
        best_perm: tuple[int, ...] = tuple(range(m))
        for perm in itertools.permutations(range(n), m):
            score = 0.0
            for i in range(m):
                score += float(mat[i, perm[i]])
            if score < best_score:
                best_score = score
                best_perm = perm
        pairs = [(i, best_perm[i]) for i in range(m)]
    else:
        # Pure-Python deterministic greedy fallback for unexpectedly large matrices.
        used_rows: set[int] = set()
        used_cols: set[int] = set()
        entries = sorted(
            ((float(mat[i, j]), i, j) for i in range(m) for j in range(n)),
            key=lambda item: item[0],
        )
        pairs = []
        for _, i, j in entries:
            if i not in used_rows and j not in used_cols:
                used_rows.add(i)
                used_cols.add(j)
                pairs.append((i, j))
            if len(pairs) == m:
                break

    if transposed:
        return [(col, row) for (row, col) in pairs]
    return pairs


def match_slots_to_deck_soft(
    observed_slots: Sequence[Any],
    deck_slots: Sequence[Any],
    tab_name: str,
    prototypes: dict[int, np.ndarray] | None = None,
    *,
    max_mismatch_cost: float | None = None,
    type_mismatch_penalty: float = 2.5,
    friend_group_tolerance_penalty: float = 0.35,
    rainbow_mismatch_penalty: float = 0.12,
    bond_mismatch_penalty: float = 0.04,
    bond_match_bonus: float = 0.02,
    portrait_id_bonus: float = 0.08,
    unbound_bonus: float = 0.015,
) -> dict[int, int]:
    """Globally assign non-NPC observed slots to deck slots using soft constraints.

    Returns a dict mapping ``observed_slots`` index -> ``deck_slot.slot_index``.
    NPC slots (``is_npc=True``) are skipped automatically.
    """
    non_npc_indices: list[int] = []
    non_npc_slots: list[Any] = []
    for idx, obs in enumerate(observed_slots):
        if _get_field(obs, "is_npc", False):
            continue
        non_npc_indices.append(idx)
        non_npc_slots.append(obs)

    if not non_npc_slots or not deck_slots:
        return {}

    cost = build_slot_cost_matrix(
        non_npc_slots,
        deck_slots,
        tab_name,
        prototypes=prototypes,
        type_mismatch_penalty=type_mismatch_penalty,
        friend_group_tolerance_penalty=friend_group_tolerance_penalty,
        rainbow_mismatch_penalty=rainbow_mismatch_penalty,
        bond_mismatch_penalty=bond_mismatch_penalty,
        bond_match_bonus=bond_match_bonus,
        portrait_id_bonus=portrait_id_bonus,
        unbound_bonus=unbound_bonus,
    )
    pairs = _solve_min_assignment(cost)

    result: dict[int, int] = {}
    for row, col in pairs:
        if max_mismatch_cost is not None and float(cost[row, col]) > max_mismatch_cost:
            continue
        obs_idx = non_npc_indices[row]
        deck_slot_idx = int(_get_field(deck_slots[col], "slot_index", col))
        result[obs_idx] = deck_slot_idx
    return result


def cleanup_legacy_npc_portraits(portraits_dir: Path | None = None) -> dict[str, int]:
    """Delete legacy ``npc_*.png`` files and prune NPC entries from ``index.json``.

    Support card crops and metadata entries are never modified or deleted.
    """
    target_dir = Path(portraits_dir) if portraits_dir is not None else get_portraits_dir()
    removed_files = 0
    removed_index_entries = 0

    if not target_dir.is_dir():
        return {"removed_files": 0, "removed_index_entries": 0}

    idx_path = target_dir / "index.json"
    if idx_path.is_file():
        try:
            raw = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            raw = None
        if isinstance(raw, dict):
            kept: dict[str, Any] = {}
            for key, meta in raw.items():
                is_npc_entry = str(key).startswith("npc_") or (
                    isinstance(meta, dict) and bool(meta.get("is_npc"))
                )
                if is_npc_entry:
                    removed_index_entries += 1
                    if isinstance(meta, dict) and meta.get("file"):
                        fpath = target_dir / str(meta["file"])
                        if fpath.is_file():
                            try:
                                fpath.unlink()
                                removed_files += 1
                            except OSError:
                                pass
                else:
                    kept[key] = meta
            if removed_index_entries > 0:
                idx_path.write_text(
                    json.dumps(kept, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    for png in list(target_dir.glob("npc_*.png")):
        try:
            png.unlink()
            removed_files += 1
        except OSError:
            pass

    return {
        "removed_files": removed_files,
        "removed_index_entries": removed_index_entries,
    }


__all__ = [
    "EMBEDDER_MODEL_FILENAME",
    "NEUTRAL_GRAY_RGB",
    "PortraitEmbedder",
    "build_slot_cost_matrix",
    "cleanup_legacy_npc_portraits",
    "extract_inner_portrait_crop",
    "match_slots_to_deck_soft",
    "update_prototype_ema",
]
