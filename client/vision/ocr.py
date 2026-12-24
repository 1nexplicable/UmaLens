"""RapidOCR wrapper using separate det and rec-only engine instances with 2x upscaling.

Separating ``det`` and ``rec-only`` RapidOCR instances avoids RapidOCR's internal
input-shape cache bug where running ``use_det=False, use_rec=True`` on one instance
causes subsequent ``det`` calls on larger regions to return empty results.
Disabling PP-OCR's angle classifier (``Global.use_cls=False``) prevents short upright
tokens such as ``+7`` or ``+0%`` from being erroneously rotated 180 degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class TextBox:
    text: str
    score: float
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


class OcrEngine:
    """Lazy-loading dual RapidOCR wrapper (dedicated det engine + dedicated rec-only engine)."""

    def __init__(self, upscale: float = 2.0, min_score: float = 0.45):
        self.upscale = float(upscale)
        self.min_score = float(min_score)
        self._det_engine = None
        self._rec_engine = None

    @property
    def det_engine(self):
        if self._det_engine is None:
            from rapidocr import RapidOCR

            self._det_engine = RapidOCR(params={"Global.use_cls": False, "Global.log_level": "error"})
        return self._det_engine

    @property
    def rec_engine(self):
        if self._rec_engine is None:
            from rapidocr import RapidOCR

            self._rec_engine = RapidOCR(params={"Global.use_cls": False, "Global.log_level": "error"})
        return self._rec_engine

    def warmup(self) -> None:
        """Warm up both det and rec-only ONNX sessions before timing-sensitive parsing."""
        blank = Image.new("RGB", (64, 32), (255, 255, 255))
        self.read(blank)
        self.read_line(blank)

    @staticmethod
    def _prepare_bgr(image: Image.Image, scale: float) -> np.ndarray:
        work = image.convert("RGB")
        if scale != 1.0:
            w = max(8, int(round(work.width * scale)))
            h = max(8, int(round(work.height * scale)))
            work = work.resize((w, h), Image.Resampling.LANCZOS)
        return np.asarray(work, dtype=np.uint8)[:, :, ::-1]

    def read(
        self,
        image: Image.Image,
        upscale: float | None = None,
        min_score: float | None = None,
    ) -> list[TextBox]:
        """Detect + recognize text boxes in an image crop (uses dedicated ``det_engine``)."""
        if image.width < 4 or image.height < 4:
            return []
        scale = self.upscale if upscale is None else float(upscale)
        thresh = self.min_score if min_score is None else float(min_score)
        arr = self._prepare_bgr(image, scale)
        res = self.det_engine(arr, use_det=True, use_cls=False, use_rec=True)
        txts = list(getattr(res, "txts", None) or [])
        scores = list(getattr(res, "scores", None) or [])
        boxes = getattr(res, "boxes", None)
        out: list[TextBox] = []
        for idx, (text, score) in enumerate(zip(txts, scores)):
            if not text or float(score) < thresh:
                continue
            if boxes is None or idx >= len(boxes):
                x0, y0, x1, y1 = 0, 0, image.width, image.height
            else:
                xs = [float(pt[0]) / scale for pt in boxes[idx]]
                ys = [float(pt[1]) / scale for pt in boxes[idx]]
                x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            out.append(TextBox(text=str(text).strip(), score=float(score), x0=x0, y0=y0, x1=x1, y1=y1))
        return out

    def read_line_with_score(
        self,
        image: Image.Image,
        upscale: float | None = None,
        min_score: float | None = None,
    ) -> tuple[str, float]:
        """Single-line crop recognition skipping text detection (uses dedicated ``rec_engine``)."""
        if image.width < 4 or image.height < 4:
            return ("", 0.0)
        scale = self.upscale if upscale is None else float(upscale)
        thresh = self.min_score if min_score is None else float(min_score)
        arr = self._prepare_bgr(image, scale)
        res = self.rec_engine(arr, use_det=False, use_cls=False, use_rec=True)
        txts = list(getattr(res, "txts", None) or [])
        scores = list(getattr(res, "scores", None) or [])
        kept: list[str] = []
        best_score = 0.0
        for text, score in zip(txts, scores):
            sc = float(score)
            if text and sc >= thresh:
                kept.append(str(text).strip())
                best_score = max(best_score, sc)
        return (" ".join(kept), best_score)

    def read_line(
        self,
        image: Image.Image,
        upscale: float | None = None,
        min_score: float | None = None,
    ) -> str:
        """Return recognized text string for a tight single-line crop."""
        text, _ = self.read_line_with_score(image, upscale=upscale, min_score=min_score)
        return text

    def read_text(
        self,
        image: Image.Image,
        upscale: float | None = None,
        min_score: float | None = None,
    ) -> str:
        """Detect and join all lines sorted top-to-bottom, left-to-right."""
        boxes = self.read(image, upscale=upscale, min_score=min_score)
        boxes.sort(key=lambda b: (b.y0, b.x0))
        return " ".join(b.text for b in boxes)
