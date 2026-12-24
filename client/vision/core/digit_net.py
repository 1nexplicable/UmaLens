"""Core DigitNet: hue-invariant batched CN game digit reader (Vision Pipeline v2.2).

Wraps ``models/vision/core_digit_net.onnx`` (FP32, dynamic batch):

- input  ``crops``  ``float32[B, 3, 32, 96]`` RGB in ``[0, 1]`` (height-preserving resize to
  ``H=32``, right-edge replicate padding to ``W=96``; crops wider than 96 px after the resize
  are squashed horizontally to exactly 96 px).
- output ``logits`` ``float32[B, 24, 14]`` raw CTC logits over :data:`DIGIT_VOCAB`.

The runtime path batches every non-empty, non-``MAX`` box of a frame into ONE ORT call and
only falls back to ``RapidOCR.read_line`` for individual boxes whose CTC confidence is below
``conf_threshold`` (default ``0.75``) or whose value fails the business-range validator.
When the ONNX file is missing (or ``onnxruntime`` is unavailable) ``available`` is ``False``
and :meth:`CoreDigitNet.read_batch` degrades gracefully to the OCR fallback.

This module is intentionally self-contained (``numpy`` / ``Pillow`` / ``cv2`` only, with a lazy
``onnxruntime`` import) so offline training scripts can load it by file path without importing
the rest of the client package.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
from PIL import Image

DIGIT_VOCAB: tuple[str, ...] = ("", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "%", "/")
BLANK_INDEX = 0
NUM_CLASSES = len(DIGIT_VOCAB)
CHAR_TO_INDEX: dict[str, int] = {ch: i for i, ch in enumerate(DIGIT_VOCAB) if ch}

INPUT_HEIGHT = 32
INPUT_WIDTH = 96
OUTPUT_STEPS = 24
MODEL_FILENAME = "core_digit_net.onnx"

MIN_DECODE_CONF = 0.55
DEFAULT_CONF_THRESHOLD = 0.75

# Business-range validation per field kind (inclusive).
FIELD_RANGES: dict[str, tuple[int, int]] = {
    "stat": (0, 2500),
    "cap": (1000, 2500),
    "skill_pt": (0, 9999),
    "delta": (0, 250),
    "fail_rate": (0, 100),
    "facility_level": (1, 5),
    "uaf_level": (0, 100),
    "uaf_consult": (0, 3),
    "uaf_heat": (0, 4),
    "turn": (0, 78),
}

# Which non-digit symbols each field kind may legally carry (and where).
_FIELD_PATTERNS: dict[str, re.Pattern[str]] = {
    "stat": re.compile(r"^(\d{1,4})$"),
    "cap": re.compile(r"^/?(\d{1,4})$"),
    "skill_pt": re.compile(r"^(\d{1,4})$"),
    "delta": re.compile(r"^\+?(\d{1,3})$"),
    "fail_rate": re.compile(r"^(\d{1,3})%?$"),
    "facility_level": re.compile(r"^(\d)$"),
    "uaf_level": re.compile(r"^\+?(\d{1,3})$"),
    "uaf_consult": re.compile(r"^(\d)$"),
    "uaf_heat": re.compile(r"^(\d)$"),
    "turn": re.compile(r"^(\d{1,2})$"),
}
_GENERIC_PATTERN = re.compile(r"^[+/]?(\d{1,5})%?$")

_OCR_CHAR_FIXES = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "D": "0",
        "Q": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "!": "1",
        "S": "5",
        "s": "5",
        "B": "8",
        "Z": "2",
        "z": "2",
        "＋": "+",
        "％": "%",
        "／": "/",
        "十": "+",
    }
)


# --------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------


def _to_rgb_array(image_or_arr: Image.Image | np.ndarray) -> np.ndarray:
    """Return a contiguous ``uint8[H, W, 3]`` RGB array from a PIL image or ndarray."""
    if isinstance(image_or_arr, Image.Image):
        return np.asarray(image_or_arr.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image_or_arr)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and float(arr.max()) <= 1.0 + 1e-6:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxW, HxWx1, HxWx3 or HxWx4 image, got shape {arr.shape}")
    return np.ascontiguousarray(arr)


def resize_pad_digit_crop_u8(image_or_arr: Image.Image | np.ndarray) -> np.ndarray:
    """Height-preserving resize to ``H=32`` + right-edge replicate pad to ``W=96`` (``uint8[32, 96, 3]``)."""
    arr = _to_rgb_array(image_or_arr)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h < 1 or w < 1:
        return np.zeros((INPUT_HEIGHT, INPUT_WIDTH, 3), dtype=np.uint8)
    new_w = max(1, int(round(w * INPUT_HEIGHT / float(h))))
    new_w = min(new_w, INPUT_WIDTH)
    interp = cv2.INTER_AREA if (h > INPUT_HEIGHT or w > new_w) else cv2.INTER_LINEAR
    resized = cv2.resize(arr, (new_w, INPUT_HEIGHT), interpolation=interp)
    if new_w < INPUT_WIDTH:
        resized = cv2.copyMakeBorder(resized, 0, 0, 0, INPUT_WIDTH - new_w, cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def preprocess_digit_crop(image_or_arr: Image.Image | np.ndarray) -> np.ndarray:
    """Return a ``float32[3, 32, 96]`` CHW tensor in ``[0, 1]`` ready for DigitNet."""
    u8 = resize_pad_digit_crop_u8(image_or_arr)
    return np.ascontiguousarray(u8.transpose(2, 0, 1), dtype=np.float32) / np.float32(255.0)


def preprocess_digit_batch(crops: Sequence[Image.Image | np.ndarray]) -> np.ndarray:
    """Stack crops into a ``float32[B, 3, 32, 96]`` batch."""
    if not crops:
        return np.zeros((0, 3, INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)
    return np.stack([preprocess_digit_crop(c) for c in crops], axis=0).astype(np.float32, copy=False)


# --------------------------------------------------------------------------------------
# Empty-box and MAX interceptors
# --------------------------------------------------------------------------------------


def _luminance(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    return 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]


def is_empty_digit_crop(
    crop: Image.Image | np.ndarray,
    min_contrast: float = 48.0,
    min_edge_ratio: float = 0.004,
    min_fg_pixels: int = 12,
) -> bool:
    """Return True for pure-background boxes that contain no high-contrast glyph strokes.

    Uses robust 0.5 / 99.5 percentiles (plus a minimum high-contrast pixel count) so a thin
    single ``"1"`` occupying < 1% of a wide box is never falsely dropped as empty.
    """
    arr = _to_rgb_array(crop)
    if arr.shape[0] < 4 or arr.shape[1] < 4:
        return True
    flat = arr.reshape(-1, 3).astype(np.float32)
    lo = np.percentile(flat, 0.5, axis=0)
    hi = np.percentile(flat, 99.5, axis=0)
    if float(np.max(hi - lo)) < float(min_contrast):
        return True
    lum = _luminance(arr)
    med = float(np.median(lum))
    if int((np.abs(lum - med) >= float(min_contrast) * 0.65).sum()) < int(min_fg_pixels):
        return True
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_ratio = float((mag > 120.0).mean())
    return edge_ratio < float(min_edge_ratio)


_TEMPLATE_FONT_FILES: tuple[str, ...] = (
    "ARLRDBD.TTF",
    "arialbd.ttf",
    "seguibl.ttf",
    "ariblk.ttf",
    "bahnschrift.ttf",
    "msyhbd.ttc",
    "segoeuib.ttf",
    "verdanab.ttf",
)
_MASK_W = 48
_MASK_H = 20
_max_templates_cache: tuple[list[np.ndarray], list[np.ndarray]] | None = None


def _template_fonts(size: int) -> list[Any]:
    from PIL import ImageFont

    fonts: list[Any] = []
    font_dir = Path("C:/Windows/Fonts")
    for name in _TEMPLATE_FONT_FILES:
        path = font_dir / name
        if path.is_file():
            try:
                fonts.append(ImageFont.truetype(str(path), size))
            except OSError:
                continue
    if not fonts:
        try:
            fonts.append(ImageFont.load_default(size=size))
        except TypeError:  # Pillow < 10.1
            fonts.append(ImageFont.load_default())
    return fonts


def _render_text_mask(text: str, font: Any) -> np.ndarray:
    from PIL import ImageDraw

    probe = ImageDraw.Draw(Image.new("L", (4, 4)))
    x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=font)
    w, h = max(1, x1 - x0 + 8), max(1, y1 - y0 + 8)
    canvas = Image.new("L", (w, h), 0)
    ImageDraw.Draw(canvas).text((4 - x0, 4 - y0), text, font=font, fill=255)
    return np.asarray(canvas, dtype=np.uint8) > 127


def _normalize_mask(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if ys.size < 12:
        return None
    sub = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8) * 255
    out = cv2.resize(sub, (_MASK_W, _MASK_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return out


def _max_templates() -> tuple[list[np.ndarray], list[np.ndarray]]:
    global _max_templates_cache
    if _max_templates_cache is None:
        pos: list[np.ndarray] = []
        neg: list[np.ndarray] = []
        negatives = ("100", "1200", "/1400", "888", "2500", "000", "+100", "100%", "1609", "77")
        for font in _template_fonts(48):
            for text in ("MAX", "Max"):
                m = _normalize_mask(_render_text_mask(text, font))
                if m is not None:
                    pos.append(m)
            for text in negatives:
                m = _normalize_mask(_render_text_mask(text, font))
                if m is not None:
                    neg.append(m)
        _max_templates_cache = (pos, neg)
    return _max_templates_cache


def _glyph_mask(arr: np.ndarray) -> np.ndarray | None:
    """Binarize a crop into a foreground glyph mask (minority-polarity Otsu on luminance)."""
    lum = _luminance(arr)
    lum_u8 = np.clip(lum, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(lum_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = bw > 0
    # Glyph strokes cover the minority of a tight text box; flip polarity otherwise.
    if float(fg.mean()) > 0.5:
        fg = ~fg
    # Drop components touching the left/right border that are tall bars (box frames).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(fg)
    h, w = fg.shape
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < max(6, int(0.002 * h * w)):
            continue
        if ch < 0.30 * h:
            continue
        if cw > 0.95 * w and ch > 0.95 * h:
            continue
        keep[labels == i] = True
    return keep if keep.any() else None


def _mask_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
    if denom <= 1e-6:
        return 0.0
    return float((a0 * b0).sum() / denom)


def is_max_label_crop(crop: Image.Image | np.ndarray, min_score: float = 0.62, margin: float = 0.04) -> bool:
    """Return True when the crop shows a ``MAX`` label (stat cap / level maxed out).

    Uses glyph-mask template correlation against ``MAX`` renders and requires the ``MAX``
    score to beat the best digit-string template by ``margin`` so numeric boxes such as
    ``1200`` or ``/1400`` are never intercepted. ``MAX`` boxes are never fed to DigitNet.
    """
    arr = _to_rgb_array(crop)
    if arr.shape[0] < 6 or arr.shape[1] < 10:
        return False
    if arr.shape[0] != 48:
        scale = 48.0 / float(arr.shape[0])
        arr = cv2.resize(arr, (max(10, int(round(arr.shape[1] * scale))), 48), interpolation=cv2.INTER_LINEAR)
    fg = _glyph_mask(arr)
    if fg is None:
        return False
    ys, xs = np.nonzero(fg)
    bw = float(xs.max() - xs.min() + 1)
    bh = float(ys.max() - ys.min() + 1)
    aspect = bw / max(1.0, bh)
    if not (1.3 <= aspect <= 4.2):
        return False
    norm = _normalize_mask(fg)
    if norm is None:
        return False
    pos, neg = _max_templates()
    if not pos:
        return False
    best_pos = max(_mask_similarity(norm, t) for t in pos)
    best_neg = max((_mask_similarity(norm, t) for t in neg), default=0.0)
    return best_pos >= float(min_score) and best_pos >= best_neg + float(margin)


# --------------------------------------------------------------------------------------
# CTC decoding & validation
# --------------------------------------------------------------------------------------


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    z = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def ctc_greedy_decode(logits: np.ndarray, min_conf: float = MIN_DECODE_CONF) -> list[tuple[str, float]]:
    """Greedy CTC decode ``[B, T, C]`` (or ``[T, C]``) raw logits into ``(text, confidence)``.

    Confidence is the mean softmax probability over the non-blank argmax steps. Returns
    ``("", 0.0)`` for all-blank sequences or when the confidence is below ``min_conf``.
    """
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"expected logits [B, T, C] or [T, C], got shape {arr.shape}")
    probs = _softmax(arr, axis=-1)
    best = probs.argmax(axis=-1)
    best_p = probs.max(axis=-1)
    out: list[tuple[str, float]] = []
    for b in range(arr.shape[0]):
        chars: list[str] = []
        step_probs: list[float] = []
        prev = BLANK_INDEX
        for t in range(arr.shape[1]):
            k = int(best[b, t])
            if k != BLANK_INDEX:
                step_probs.append(float(best_p[b, t]))
                if k != prev:
                    chars.append(DIGIT_VOCAB[k])
            prev = k
        if not chars:
            out.append(("", 0.0))
            continue
        conf = float(np.mean(step_probs)) if step_probs else 0.0
        if conf < float(min_conf):
            out.append(("", 0.0))
            continue
        out.append(("".join(chars), conf))
    return out


def validate_digit_value(text: str, field_kind: str | None) -> int | None:
    """Validate a decoded string against the field's symbol grammar and business range."""
    if text is None:
        return None
    s = str(text).strip().replace(" ", "").replace(",", "")
    if not s:
        return None
    kind = (field_kind or "").strip()
    pattern = _FIELD_PATTERNS.get(kind, _GENERIC_PATTERN)
    m = pattern.match(s)
    if not m:
        return None
    value = int(m.group(1))
    rng = FIELD_RANGES.get(kind)
    if rng is not None and not (rng[0] <= value <= rng[1]):
        return None
    return value


def _clean_ocr_text(text: str, field_kind: str | None) -> str:
    """Normalize RapidOCR output into the DigitNet grammar for a field kind."""
    s = (text or "").translate(_OCR_CHAR_FIXES)
    s = re.sub(r"[\s,，.。]", "", s)
    kind = (field_kind or "").strip()
    if kind == "delta" or kind == "uaf_level":
        m = re.search(r"\+?\d+", s)
    elif kind == "fail_rate":
        m = re.search(r"\d+%?", s)
    elif kind == "cap":
        m = re.search(r"/?\d+", s)
    else:
        m = re.search(r"\d+", s)
    return m.group(0) if m else ""


# --------------------------------------------------------------------------------------
# ONNX runtime wrapper
# --------------------------------------------------------------------------------------


def default_digit_model_path() -> Path:
    """Resolve ``models/vision/core_digit_net.onnx`` (frozen-aware via ``client.paths``)."""
    try:
        from client.paths import get_vision_models_dir

        return get_vision_models_dir() / MODEL_FILENAME
    except Exception:  # pragma: no cover - training venv loading this file by path
        return Path(__file__).resolve().parents[3] / "models" / "vision" / MODEL_FILENAME


@dataclass
class DigitReading:
    text: str
    value: int | None
    conf: float
    source: str  # "net" | "ocr" | "net_lowconf" | "empty" | "max" | "invalid" | "unavailable"
    field_kind: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CoreDigitNet:
    """FP32 ONNX DigitNet with thread-limited CPU session, batched reads, and OCR fallback."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        intra_op_num_threads: int = 2,
        inter_op_num_threads: int = 1,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        session: Any | None = None,
    ):
        self.model_path = Path(model_path) if model_path is not None else default_digit_model_path()
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.inter_op_num_threads = int(inter_op_num_threads)
        self.conf_threshold = float(conf_threshold)
        self.load_error: str | None = None
        self._session: Any | None = session
        self._input_name = "crops"
        if self._session is None:
            self._load()
        else:
            self._input_name = self._resolve_input_name(self._session)

    @staticmethod
    def _resolve_input_name(session: Any) -> str:
        try:
            return str(session.get_inputs()[0].name)
        except Exception:
            return "crops"

    def _load(self) -> None:
        if not self.model_path.is_file():
            self.load_error = f"model not found: {self.model_path}"
            return
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - onnxruntime is a client dependency
            self.load_error = f"onnxruntime unavailable: {exc}"
            return
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_op_num_threads
            opts.inter_op_num_threads = self.inter_op_num_threads
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._resolve_input_name(self._session)
        except Exception as exc:
            self._session = None
            self.load_error = f"failed to load {self.model_path.name}: {exc}"

    @property
    def available(self) -> bool:
        return self._session is not None

    @property
    def session(self) -> Any | None:
        return self._session

    def infer_logits(self, batch: np.ndarray) -> np.ndarray:
        """Run ONE ORT call on a ``float32[B, 3, 32, 96]`` batch and return ``[B, T, C]`` logits."""
        if self._session is None:
            raise RuntimeError(self.load_error or "CoreDigitNet is not available")
        x = np.ascontiguousarray(batch, dtype=np.float32)
        if x.shape[0] == 0:
            return np.zeros((0, OUTPUT_STEPS, NUM_CLASSES), dtype=np.float32)
        return np.asarray(self._session.run(None, {self._input_name: x})[0], dtype=np.float32)

    def read_texts(self, crops: Sequence[Image.Image | np.ndarray]) -> list[tuple[str, float]]:
        """Decode raw strings for crops (no interceptors / validation / fallback)."""
        if not crops:
            return []
        return ctc_greedy_decode(self.infer_logits(preprocess_digit_batch(crops)))

    def read_batch(
        self,
        crops: Sequence[Image.Image | np.ndarray],
        field_kinds: str | Iterable[str | None] | None = None,
        ocr_fallback: Any | None = None,
        conf_threshold: float | None = None,
    ) -> list[DigitReading]:
        """Read all digit boxes of a frame with one batched ORT call.

        - Empty boxes -> ``source="empty"`` (no inference, no OCR).
        - ``MAX`` labels -> ``source="max"`` (never fed to DigitNet).
        - Remaining boxes are inferred together; boxes with ``conf < conf_threshold`` or an
          out-of-range value fall back individually to ``ocr_fallback.read_line(crop)``.
        """
        n = len(crops)
        if field_kinds is None or isinstance(field_kinds, str):
            kinds: list[str | None] = [field_kinds] * n  # type: ignore[list-item]
        else:
            kinds = list(field_kinds)
            if len(kinds) != n:
                raise ValueError(f"field_kinds has {len(kinds)} entries for {n} crops")
        thresh = self.conf_threshold if conf_threshold is None else float(conf_threshold)

        results: list[DigitReading | None] = [None] * n
        pending: list[int] = []
        for i, crop in enumerate(crops):
            if is_empty_digit_crop(crop):
                results[i] = DigitReading(text="", value=None, conf=0.0, source="empty", field_kind=kinds[i])
            elif is_max_label_crop(crop):
                results[i] = DigitReading(text="MAX", value=None, conf=1.0, source="max", field_kind=kinds[i])
            else:
                pending.append(i)

        if pending and self.available:
            decoded = ctc_greedy_decode(self.infer_logits(preprocess_digit_batch([crops[i] for i in pending])))
            for idx, (text, conf) in zip(pending, decoded):
                value = validate_digit_value(text, kinds[idx])
                if value is not None and conf >= thresh:
                    results[idx] = DigitReading(text=text, value=value, conf=conf, source="net", field_kind=kinds[idx])
                    continue
                results[idx] = self._fallback(crops[idx], kinds[idx], text, value, conf, ocr_fallback)
        else:
            for idx in pending:
                results[idx] = self._fallback(crops[idx], kinds[idx], "", None, 0.0, ocr_fallback, unavailable=True)

        return [r for r in results if r is not None]

    @staticmethod
    def _fallback(
        crop: Image.Image | np.ndarray,
        kind: str | None,
        net_text: str,
        net_value: int | None,
        net_conf: float,
        ocr_fallback: Any | None,
        unavailable: bool = False,
    ) -> DigitReading:
        if ocr_fallback is not None:
            pil = crop if isinstance(crop, Image.Image) else Image.fromarray(_to_rgb_array(crop))
            try:
                raw = ocr_fallback.read_line(pil)
            except Exception:
                raw = ""
            text = _clean_ocr_text(str(raw or ""), kind)
            value = validate_digit_value(text, kind)
            if value is not None:
                return DigitReading(text=text, value=value, conf=net_conf, source="ocr", field_kind=kind)
        if net_value is not None:
            return DigitReading(text=net_text, value=net_value, conf=net_conf, source="net_lowconf", field_kind=kind)
        return DigitReading(
            text=net_text,
            value=None,
            conf=net_conf,
            source="unavailable" if unavailable else "invalid",
            field_kind=kind,
        )


__all__ = [
    "BLANK_INDEX",
    "CHAR_TO_INDEX",
    "DEFAULT_CONF_THRESHOLD",
    "DIGIT_VOCAB",
    "FIELD_RANGES",
    "INPUT_HEIGHT",
    "INPUT_WIDTH",
    "MIN_DECODE_CONF",
    "MODEL_FILENAME",
    "NUM_CLASSES",
    "OUTPUT_STEPS",
    "CoreDigitNet",
    "DigitReading",
    "ctc_greedy_decode",
    "default_digit_model_path",
    "is_empty_digit_crop",
    "is_max_label_crop",
    "preprocess_digit_batch",
    "preprocess_digit_crop",
    "resize_pad_digit_crop_u8",
    "validate_digit_value",
]
