"""Multi-style, hue-invariant CN Uma Musume game digit synthesizer for Core DigitNet.

Generates labelled ``uint8[32, 96, 3]`` crops (already passed through the exact runtime
``preprocess`` geometry of ``client/vision/core/digit_net.py``: height-preserving resize to
``H=32`` + right-edge replicate padding to ``W=96``) over the 14-class CTC vocabulary
``[blank, '0'..'9', '+', '%', '/']``.

Styles (Vision v2.2 plan, Section 3.4):

1. ``orange_plus``  - training ``+N`` gains: orange/yellow gradient fill + thick white stroke +
   thin dark-orange outer stroke (plus the literal "white text + thick orange outline" variant).
2. ``star_plus``    - L'Arc blue-star ``+N`` bonus: red-orange fill + white stroke on a white
   pill with a blue border and star decorations (plus "white text + blue outline").
3. ``hue_plus``     - white/colored text + random vivid colored outline (UAF / future scenarios).
4. ``brown_digits`` - dark-brown bold rounded digits (stats ``0..2500``, ``skill_pt`` ``0..9999``,
   golden-brown caps ``/1200..2500``, levels ``1..99``) on near-white boxes.
5. ``pill_white``   - white text on a dark/colored pill (``0%..100%``, caps, ``Lv`` numbers,
   UAF sport levels), optionally preceded by unlabeled CJK prefixes (``失败率``, ``等级``...).
6. ``colored_bold`` - large colored digits on light background (``turns_left`` ``1..78``).
7. ``negative``     - empty label: pure backgrounds, ``MAX`` labels, CJK-only text, digit fragments.

Every colored sample goes through a brightness-contrast-constrained full hue rotation: text layer
colors are rotated across the full hue circle (OpenCV ``0~180``) while enforcing a minimum
luminance delta between the outermost glyph layer and the local background, and between adjacent
glyph layers, so digits never dissolve into the background.

All generated datasets, caches and previews are written under ``.gemini/vision_data/synth_digits/``
(gitignored). Real game screenshots in ``.gemini/calibration_samples/cn_ura_ui/`` are only read in
memory (heavily blurred) as natural background texture sources and are never written anywhere.

Usage::

    .gemini\\venv_train\\python.exe training/vision/synth_digits.py --train 50000 --val 3000 --preview
"""

from __future__ import annotations

import argparse
import colorsys
import importlib.util
import math
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / ".gemini" / "vision_data" / "synth_digits"
CALIB_DIR = REPO_ROOT / ".gemini" / "calibration_samples" / "cn_ura_ui"
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
GEN_VERSION = 2


def _load_digit_net_module() -> Any:
    """Load ``client/vision/core/digit_net.py`` by path (no client package side effects)."""
    name = "_uma_core_digit_net"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO_ROOT / "client" / "vision" / "core" / "digit_net.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_dn = _load_digit_net_module()
DIGIT_VOCAB: tuple[str, ...] = _dn.DIGIT_VOCAB
CHAR_TO_INDEX: dict[str, int] = _dn.CHAR_TO_INDEX
resize_pad_digit_crop_u8 = _dn.resize_pad_digit_crop_u8

STYLES: tuple[str, ...] = (
    "orange_plus",
    "star_plus",
    "hue_plus",
    "brown_digits",
    "pill_white",
    "colored_bold",
    "negative",
)
STYLE_WEIGHTS = np.array([0.19, 0.10, 0.17, 0.23, 0.18, 0.07, 0.06], dtype=np.float64)
STYLE_WEIGHTS /= STYLE_WEIGHTS.sum()

# (font file, sampling weight). ARLRDBD (Arial Rounded MT Bold) is closest to the game's rounded
# gothic digits; the rest add stroke-weight / width diversity.
DIGIT_FONTS: tuple[tuple[str, float], ...] = (
    ("ARLRDBD.TTF", 5.0),
    ("seguibl.ttf", 2.0),
    ("ariblk.ttf", 1.5),
    ("arialbd.ttf", 1.5),
    ("msyhbd.ttc", 2.0),
    ("Dengb.ttf", 1.0),
    ("SIMYOU.TTF", 1.0),
    ("bahnschrift.ttf", 1.0),
    ("FRAHV.TTF", 1.0),
    ("verdanab.ttf", 1.0),
    ("tahomabd.ttf", 0.8),
    ("segoeuib.ttf", 1.0),
    ("calibrib.ttf", 0.6),
    ("trebucbd.ttf", 0.6),
    ("GOTHICB.TTF", 0.6),
    ("ERASBD.TTF", 0.5),
    ("YuGothB.ttc", 0.8),
    ("malgunbd.ttf", 0.6),
)
CJK_FONTS: tuple[str, ...] = ("msyhbd.ttc", "simhei.ttf", "SIMYOU.TTF", "Dengb.ttf", "msyh.ttc")
CJK_PREFIXES: tuple[str, ...] = (
    "失败率",
    "失败率",
    "等级",
    "速度 等级",
    "耐力 等级",
    "力量 等级",
    "毅力 等级",
    "智力 等级",
    "技能点数",
    "回合",
    "剩余",
    "Lv",
    "Lv.",
    "Pt",
)
CJK_LABELS: tuple[str, ...] = ("速度", "耐力", "力量", "毅力", "智力", "技能点数", "失败率", "等级", "回")

# --------------------------------------------------------------------------------------
# Per-process caches
# --------------------------------------------------------------------------------------

_font_cache: dict[tuple[str, int], Any] = {}
_available_digit_fonts: list[tuple[str, float]] | None = None
_available_cjk_fonts: list[str] | None = None
_bg_pool: list[np.ndarray] | None = None


def _font(name: str, size: int) -> Any:
    key = (name, int(size))
    f = _font_cache.get(key)
    if f is None:
        path = FONT_DIR / name
        try:
            f = ImageFont.truetype(str(path), int(size))
        except OSError:
            try:
                f = ImageFont.load_default(size=int(size))
            except TypeError:  # pragma: no cover - Pillow < 10.1
                f = ImageFont.load_default()
        _font_cache[key] = f
    return f


def available_digit_fonts() -> list[tuple[str, float]]:
    global _available_digit_fonts
    if _available_digit_fonts is None:
        _available_digit_fonts = [(n, w) for n, w in DIGIT_FONTS if (FONT_DIR / n).is_file()]
        if not _available_digit_fonts:
            _available_digit_fonts = [("__default__", 1.0)]
    return _available_digit_fonts


def available_cjk_fonts() -> list[str]:
    global _available_cjk_fonts
    if _available_cjk_fonts is None:
        _available_cjk_fonts = [n for n in CJK_FONTS if (FONT_DIR / n).is_file()]
    return _available_cjk_fonts


def _bg_images() -> list[np.ndarray]:
    global _bg_pool
    if _bg_pool is None:
        pool: list[np.ndarray] = []
        if CALIB_DIR.is_dir():
            for p in sorted(CALIB_DIR.glob("*.jpg")):
                try:
                    pool.append(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))
                except OSError:
                    continue
        _bg_pool = pool
    return _bg_pool


def _pick_digit_font(rng: np.random.Generator, size: int) -> Any:
    fonts = available_digit_fonts()
    w = np.array([x[1] for x in fonts], dtype=np.float64)
    name = fonts[int(rng.choice(len(fonts), p=w / w.sum()))][0]
    return _font(name, size)


def _pick_cjk_font(rng: np.random.Generator, size: int) -> Any | None:
    fonts = available_cjk_fonts()
    if not fonts:
        return None
    return _font(fonts[int(rng.integers(len(fonts)))], size)


# --------------------------------------------------------------------------------------
# Color helpers
# --------------------------------------------------------------------------------------


def hsv(h_deg: float, s: float, v: float) -> np.ndarray:
    r, g, b = colorsys.hsv_to_rgb((h_deg % 360.0) / 360.0, float(np.clip(s, 0, 1)), float(np.clip(v, 0, 1)))
    return np.array([r * 255.0, g * 255.0, b * 255.0], dtype=np.float32)


def lum(rgb: np.ndarray) -> float:
    c = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    return float((0.299 * c[:, 0] + 0.587 * c[:, 1] + 0.114 * c[:, 2]).mean() / 255.0)


def rotate_hue(rgb: np.ndarray, deg: float) -> np.ndarray:
    r, g, b = [float(x) / 255.0 for x in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return hsv(h * 360.0 + deg, s, v)


# --------------------------------------------------------------------------------------
# Text sampling
# --------------------------------------------------------------------------------------


def _plus_value(rng: np.random.Generator, hi: int = 250) -> int:
    hi = max(1, int(hi))
    r = rng.random()
    if r < 0.38 or hi < 10:
        return int(rng.integers(1, min(10, hi + 1)))
    if r < 0.72 or hi < 40:
        return int(rng.integers(10, min(40, hi) + 1))
    if r < 0.90 or hi < 100:
        return int(rng.integers(40, min(100, hi) + 1))
    return int(rng.integers(100, hi + 1))


def _stat_value(rng: np.random.Generator) -> int:
    r = rng.random()
    if r < 0.12:
        return int(rng.integers(0, 100))
    if r < 0.40:
        return int(rng.integers(100, 400))
    if r < 0.80:
        return int(rng.integers(400, 1300))
    return int(rng.integers(1300, 2501))


def _pct_value(rng: np.random.Generator) -> int:
    r = rng.random()
    if r < 0.16:
        return 0
    if r < 0.24:
        return 100
    if r < 0.62:
        return int(rng.integers(1, 31))
    return int(rng.integers(0, 101))


# --------------------------------------------------------------------------------------
# Glyph rendering (layered masks; colors applied later so contrast search is cheap)
# --------------------------------------------------------------------------------------


def render_layer_masks(
    text: str,
    font: Any,
    stroke_in: int,
    stroke_out: int,
    spacing: float,
    prefix: str = "",
    prefix_font: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Render ``(outer, inner, fill)`` float masks (0..1) for ``prefix + text`` on a tight canvas.

    Characters are drawn one by one (all outer strokes first, then inner strokes, then fills) so
    neighbouring outlines merge exactly like the game's rendered labels. Returns the masks and
    the x coordinate (in canvas pixels) where the labelled ``text`` starts.
    """
    ascent, descent = font.getmetrics()
    total = int(stroke_in + stroke_out)
    pad = total + 6
    items: list[tuple[str, Any]] = []
    if prefix and prefix_font is not None:
        items.extend((ch, prefix_font) for ch in prefix)
        items.append((" ", prefix_font))
    items.extend((ch, font) for ch in text)

    xs: list[float] = []
    x = float(pad)
    text_x0 = pad
    n_prefix = len(items) - len(text)
    for idx, (ch, f) in enumerate(items):
        if idx == n_prefix:
            text_x0 = int(x)
        xs.append(x)
        adv = float(f.getlength(ch))
        x += adv + (spacing if f is font else 0.0)
    width = int(math.ceil(x + pad))
    height = int(ascent + descent + 2 * pad)
    baseline = pad + ascent

    def draw_mask(sw: int) -> np.ndarray:
        img = Image.new("L", (max(8, width), max(8, height)), 0)
        d = ImageDraw.Draw(img)
        for (ch, f), cx in zip(items, xs):
            if ch == " ":
                continue
            d.text((cx, baseline), ch, font=f, fill=255, anchor="ls", stroke_width=int(sw), stroke_fill=255)
        return np.asarray(img, dtype=np.float32) / 255.0

    fill = draw_mask(0)
    inner = draw_mask(stroke_in) if stroke_in > 0 else np.zeros_like(fill)
    outer = draw_mask(total) if stroke_out > 0 else np.zeros_like(fill)
    return outer, inner, fill, text_x0


def _tight_bbox(mask: np.ndarray, thresh: float = 0.08) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask > thresh)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# --------------------------------------------------------------------------------------
# Backgrounds & distractors
# --------------------------------------------------------------------------------------


def _bg_gradient(rng: np.random.Generator, h: int, w: int, c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
    ang = rng.uniform(0, math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx * math.cos(ang) + yy * math.sin(ang))
    t = (t - t.min()) / max(1e-6, float(t.max() - t.min()))
    return (c0[None, None, :] * (1 - t[..., None]) + c1[None, None, :] * t[..., None]).astype(np.float32)


def _random_vivid(rng: np.random.Generator) -> np.ndarray:
    return hsv(rng.uniform(0, 360), rng.uniform(0.3, 1.0), rng.uniform(0.35, 1.0))


def make_background(rng: np.random.Generator, h: int, w: int, mode: str) -> np.ndarray:
    """Return a float32 ``[h, w, 3]`` background in ``0..255``."""
    h = max(4, int(h))
    w = max(4, int(w))
    if mode == "white":
        base = hsv(rng.uniform(0, 360), rng.uniform(0.0, 0.07), rng.uniform(0.92, 1.0))
        bg = np.broadcast_to(base, (h, w, 3)).astype(np.float32).copy()
        if rng.random() < 0.4:
            bg = _bg_gradient(rng, h, w, base, hsv(rng.uniform(180, 240), rng.uniform(0.0, 0.12), rng.uniform(0.88, 1.0)))
    elif mode == "natural" and _bg_images():
        src = _bg_images()[int(rng.integers(len(_bg_images())))]
        sh, sw = src.shape[:2]
        ch = int(rng.integers(max(8, h // 2), max(9, min(sh, h * 3))))
        cw = int(min(sw, max(8, ch * w / max(1, h))))
        ch = int(min(sh, ch))
        y0 = int(rng.integers(0, max(1, sh - ch)))
        x0 = int(rng.integers(0, max(1, sw - cw)))
        patch = src[y0 : y0 + ch, x0 : x0 + cw]
        patch = cv2.resize(patch, (w, h), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            patch = patch[:, ::-1]
        if rng.random() < 0.5:
            patch = patch[::-1, :]
        sigma = rng.uniform(1.2, 3.5) * max(1.0, h / 40.0)
        bg = cv2.GaussianBlur(patch.astype(np.float32), (0, 0), sigma)
        if rng.random() < 0.3:
            hsv_img = cv2.cvtColor(np.clip(bg, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
            hsv_img[:, :, 0] = ((hsv_img[:, :, 0].astype(np.int32) + int(rng.integers(0, 180))) % 180).astype(np.uint8)
            bg = cv2.cvtColor(hsv_img, cv2.COLOR_HSV2RGB).astype(np.float32)
    elif mode == "gradient":
        bg = _bg_gradient(rng, h, w, _random_vivid(rng), _random_vivid(rng))
    elif mode == "flat":
        bg = np.broadcast_to(_random_vivid(rng), (h, w, 3)).astype(np.float32).copy()
    else:  # "blobs" (anime clothing / skin / hair patches)
        palette = [
            hsv(rng.uniform(345, 365), rng.uniform(0.6, 0.9), rng.uniform(0.45, 0.85)),  # crimson uniform
            hsv(rng.uniform(0, 360), rng.uniform(0.0, 0.1), rng.uniform(0.85, 1.0)),  # white
            hsv(rng.uniform(90, 130), rng.uniform(0.4, 0.8), rng.uniform(0.5, 0.9)),  # turf green
            hsv(rng.uniform(15, 35), rng.uniform(0.15, 0.35), rng.uniform(0.85, 1.0)),  # skin
            _random_vivid(rng),
        ]
        base = palette[int(rng.integers(len(palette)))]
        img = Image.new("RGB", (w, h), tuple(int(c) for c in base))
        d = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(2, 8))):
            col = tuple(int(c) for c in palette[int(rng.integers(len(palette)))])
            x0, y0 = rng.uniform(-0.3, 1.0) * w, rng.uniform(-0.3, 1.0) * h
            x1, y1 = x0 + rng.uniform(0.2, 1.2) * w, y0 + rng.uniform(0.2, 1.2) * h
            if rng.random() < 0.5:
                d.ellipse([x0, y0, x1, y1], fill=col)
            else:
                pts = [(rng.uniform(-0.2, 1.2) * w, rng.uniform(-0.2, 1.2) * h) for _ in range(int(rng.integers(3, 6)))]
                d.polygon(pts, fill=col)
        for _ in range(int(rng.integers(0, 3))):
            col = tuple(int(c) for c in hsv(rng.uniform(0, 360), rng.uniform(0, 0.5), rng.uniform(0.1, 0.4)))
            d.line(
                [(rng.uniform(0, w), rng.uniform(0, h)), (rng.uniform(0, w), rng.uniform(0, h))],
                fill=col,
                width=int(max(1, h * rng.uniform(0.01, 0.04))),
            )
        bg = cv2.GaussianBlur(np.asarray(img, dtype=np.float32), (0, 0), rng.uniform(0.4, 1.6))
    if rng.random() < 0.5:
        bg = bg + rng.normal(0.0, rng.uniform(1.0, 6.0), size=bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.float32)


def _paste_alpha(dst: np.ndarray, color: np.ndarray, alpha: np.ndarray, x: int, y: int) -> None:
    """Alpha-blend a constant color (or color image) into ``dst`` at offset (x, y), clipping edges."""
    H, W = dst.shape[:2]
    h, w = alpha.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - y : y1 - y, x0 - x : x1 - x][..., None]
    if color.ndim == 1:
        c = color[None, None, :]
    else:
        c = color[y0 - y : y1 - y, x0 - x : x1 - x]
    dst[y0:y1, x0:x1] = dst[y0:y1, x0:x1] * (1.0 - a) + c * a


def _add_bottom_label_bar(rng: np.random.Generator, bg: np.ndarray, text_h: int) -> None:
    """Blue stat label bar (``速度`` / ``技能点数``) peeking in from the bottom edge (unlabeled)."""
    H, W = bg.shape[:2]
    bar_h = int(text_h * rng.uniform(0.35, 0.7))
    vis = int(bar_h * rng.uniform(0.3, 1.0))
    y = H - vis
    col = hsv(rng.uniform(200, 225), rng.uniform(0.45, 0.8), rng.uniform(0.75, 0.95))
    img = Image.new("L", (W, bar_h), 0)
    ImageDraw.Draw(img).rounded_rectangle([int(W * rng.uniform(-0.1, 0.15)), 0, int(W * rng.uniform(0.85, 1.1)), bar_h * 2], radius=max(2, bar_h // 3), fill=255)
    _paste_alpha(bg, col, np.asarray(img, dtype=np.float32) / 255.0, 0, y)
    font = _pick_cjk_font(rng, max(10, int(bar_h * 0.8)))
    if font is not None:
        lbl = CJK_LABELS[int(rng.integers(len(CJK_LABELS)))]
        timg = Image.new("L", (W, bar_h), 0)
        ImageDraw.Draw(timg).text((int(W * rng.uniform(0.15, 0.4)), int(bar_h * 0.1)), lbl, font=font, fill=255)
        _paste_alpha(bg, hsv(0, 0, rng.uniform(0.92, 1.0)), np.asarray(timg, dtype=np.float32) / 255.0, 0, y)


def _add_top_fragments(rng: np.random.Generator, bg: np.ndarray, font_size: int) -> None:
    """Bottom slivers (<= 35%) of neighbouring digits peeking in from the top edge (unlabeled)."""
    H, W = bg.shape[:2]
    font = _pick_digit_font(rng, font_size)
    txt = "".join(str(int(rng.integers(0, 10))) for _ in range(int(rng.integers(2, 5))))
    _, _, fill, _ = render_layer_masks(txt, font, 0, 0, 0.0)
    bb = _tight_bbox(fill)
    if bb is None:
        return
    fill = fill[bb[1] : bb[3], bb[0] : bb[2]]
    fh = fill.shape[0]
    vis = int(fh * rng.uniform(0.08, 0.35))
    col = hsv(rng.uniform(15, 40), rng.uniform(0.5, 0.9), rng.uniform(0.35, 0.75))
    _paste_alpha(bg, col, fill[fh - vis :, :], int(rng.uniform(0.0, 0.5) * W), 0)


def _add_left_icon(rng: np.random.Generator, bg: np.ndarray, text_h: int) -> None:
    """Light-blue/purple round plus icon partially visible at the left edge (stats boxes)."""
    H, W = bg.shape[:2]
    r = int(text_h * rng.uniform(0.25, 0.45))
    cx = int(rng.uniform(-0.6, 0.4) * r)
    cy = int(H * rng.uniform(0.3, 0.7))
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    _paste_alpha(bg, hsv(rng.uniform(200, 280), rng.uniform(0.3, 0.6), rng.uniform(0.75, 0.95)), np.asarray(img, dtype=np.float32) / 255.0, 0, 0)
    img2 = Image.new("L", (W, H), 0)
    d2 = ImageDraw.Draw(img2)
    t = max(1, r // 3)
    d2.rectangle([cx - r // 2, cy - t // 2, cx + r // 2, cy + t // 2], fill=255)
    d2.rectangle([cx - t // 2, cy - r // 2, cx + t // 2, cy + r // 2], fill=255)
    _paste_alpha(bg, hsv(0, 0, 1.0), np.asarray(img2, dtype=np.float32) / 255.0, 0, 0)


def _add_frame_lines(rng: np.random.Generator, bg: np.ndarray) -> None:
    H, W = bg.shape[:2]
    col = hsv(rng.uniform(190, 230), rng.uniform(0.2, 0.7), rng.uniform(0.6, 0.95))
    t = max(1, int(H * rng.uniform(0.02, 0.06)))
    if rng.random() < 0.6:
        bg[:t, :] = col
    if rng.random() < 0.4:
        bg[:, W - t :] = col
    if rng.random() < 0.3:
        bg[:, :t] = col


def _add_pill(rng: np.random.Generator, bg: np.ndarray, col: np.ndarray, border: np.ndarray | None, x0: int, y0: int, x1: int, y1: int) -> None:
    H, W = bg.shape[:2]
    rad = max(2, int((y1 - y0) * rng.uniform(0.25, 0.5)))
    img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(img).rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=255)
    m = np.asarray(img, dtype=np.float32) / 255.0
    if border is not None:
        _paste_alpha(bg, border, m, 0, 0)
        bw = max(2, int((y1 - y0) * rng.uniform(0.06, 0.12)))
        img2 = Image.new("L", (W, H), 0)
        ImageDraw.Draw(img2).rounded_rectangle([x0 + bw, y0 + bw, x1 - bw, y1 - bw], radius=max(1, rad - bw), fill=255)
        m = np.asarray(img2, dtype=np.float32) / 255.0
    _paste_alpha(bg, col, m, 0, 0)


def _add_stars(rng: np.random.Generator, bg: np.ndarray, n: int) -> None:
    H, W = bg.shape[:2]
    for _ in range(n):
        r = H * rng.uniform(0.12, 0.25)
        cx = rng.choice([rng.uniform(0, 0.15), rng.uniform(0.85, 1.0)]) * W
        cy = rng.choice([rng.uniform(0, 0.25), rng.uniform(0.75, 1.0)]) * H
        pts = []
        for k in range(10):
            ang = -math.pi / 2 + k * math.pi / 5
            rr = r if k % 2 == 0 else r * 0.45
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
        img = Image.new("L", (W, H), 0)
        ImageDraw.Draw(img).polygon(pts, fill=255)
        _paste_alpha(bg, hsv(rng.uniform(185, 215), rng.uniform(0.2, 0.6), 1.0), np.asarray(img, dtype=np.float32) / 255.0, 0, 0)


# --------------------------------------------------------------------------------------
# Palettes per style + brightness-contrast-constrained hue rotation
# --------------------------------------------------------------------------------------


def _vertical_gradient(h: int, w: int, top: np.ndarray, bot: np.ndarray) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(1, h), dtype=np.float32)[:, None, None]
    return (top[None, None, :] * (1 - t) + bot[None, None, :] * t).repeat(max(1, w), axis=1)


def _contrast_ok(layers: list[np.ndarray], bg_l: float, min_bg: float, min_adj: float) -> bool:
    """layers ordered outermost -> innermost (fill mean color).

    For double-stroked text (e.g. white outer + dark-orange inner), allow placing the badge on
    light backgrounds as long as the inner stroke contrasts strongly with the local background.
    """
    bg_contrast = abs(lum(layers[0]) - bg_l)
    if len(layers) >= 3:
        bg_contrast = max(bg_contrast, abs(lum(layers[1]) - bg_l))
    if bg_contrast < min_bg:
        return False
    for a, b in zip(layers[:-1], layers[1:]):
        if abs(lum(a) - lum(b)) < min_adj:
            return False
    return True


def _choose_palette(style: str, rng: np.random.Generator, bg_l: float, has_inner: bool, has_outer: bool) -> dict[str, np.ndarray]:
    """Pick (fill_top, fill_bot, inner, outer) colors satisfying luminance contrast constraints."""

    def base() -> dict[str, np.ndarray]:
        if style == "orange_plus":
            mode = rng.random()
            if mode < 0.55:  # exact CN game style: yellow-orange fill + dark-orange inner + thick white outer
                return {
                    "top": hsv(rng.uniform(38, 52), rng.uniform(0.45, 0.80), rng.uniform(0.96, 1.0)),
                    "bot": hsv(rng.uniform(12, 28), rng.uniform(0.75, 0.96), rng.uniform(0.90, 1.0)),
                    "inner": hsv(rng.uniform(6, 20), rng.uniform(0.75, 0.98), rng.uniform(0.55, 0.82)),
                    "outer": hsv(rng.uniform(25, 45), rng.uniform(0.0, 0.08), rng.uniform(0.96, 1.0)),
                }
            if mode < 0.80:  # white text + thick orange outline
                return {
                    "top": hsv(rng.uniform(30, 50), rng.uniform(0.0, 0.1), rng.uniform(0.95, 1.0)),
                    "bot": hsv(rng.uniform(30, 50), rng.uniform(0.0, 0.15), rng.uniform(0.92, 1.0)),
                    "inner": hsv(rng.uniform(15, 30), rng.uniform(0.8, 1.0), rng.uniform(0.85, 1.0)),
                    "outer": hsv(rng.uniform(5, 20), rng.uniform(0.7, 1.0), rng.uniform(0.4, 0.65)),
                }
            return {  # yellow-orange fill + white inner + orange outer
                "top": hsv(rng.uniform(38, 52), rng.uniform(0.55, 0.85), rng.uniform(0.95, 1.0)),
                "bot": hsv(rng.uniform(12, 28), rng.uniform(0.75, 0.95), rng.uniform(0.88, 1.0)),
                "inner": hsv(rng.uniform(30, 50), rng.uniform(0.0, 0.08), rng.uniform(0.95, 1.0)),
                "outer": hsv(rng.uniform(10, 25), rng.uniform(0.7, 1.0), rng.uniform(0.5, 0.8)),
            }
        if style == "star_plus":
            mode = rng.random()
            if mode < 0.55:  # exact CN L'Arc style: orange-yellow fill + dark red-orange outline + white outer
                return {
                    "top": hsv(rng.uniform(26, 44), rng.uniform(0.65, 0.92), rng.uniform(0.96, 1.0)),
                    "bot": hsv(rng.uniform(6, 20), rng.uniform(0.78, 0.98), rng.uniform(0.90, 1.0)),
                    "inner": hsv(rng.uniform(2, 14), rng.uniform(0.78, 1.0), rng.uniform(0.50, 0.78)),
                    "outer": hsv(0, 0, rng.uniform(0.96, 1.0)),
                }
            if mode < 0.80:  # white text + blue star outline
                return {
                    "top": hsv(0, 0, rng.uniform(0.95, 1.0)),
                    "bot": hsv(0, 0, rng.uniform(0.92, 1.0)),
                    "inner": hsv(rng.uniform(195, 220), rng.uniform(0.6, 0.95), rng.uniform(0.75, 1.0)),
                    "outer": hsv(rng.uniform(210, 230), rng.uniform(0.6, 1.0), rng.uniform(0.35, 0.6)),
                }
            return {
                "top": hsv(rng.uniform(22, 40), rng.uniform(0.75, 0.95), rng.uniform(0.95, 1.0)),
                "bot": hsv(rng.uniform(0, 15), rng.uniform(0.8, 1.0), rng.uniform(0.85, 1.0)),
                "inner": hsv(0, 0, rng.uniform(0.95, 1.0)),
                "outer": hsv(rng.uniform(0, 15), rng.uniform(0.7, 1.0), rng.uniform(0.45, 0.7)),
            }
        if style == "hue_plus":
            hh = rng.uniform(0, 360)
            mode = rng.random()
            if mode < 0.4:  # white fill + vivid colored outline
                return {
                    "top": hsv(0, 0, rng.uniform(0.95, 1.0)),
                    "bot": hsv(0, 0, rng.uniform(0.9, 1.0)),
                    "inner": hsv(hh, rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0)),
                    "outer": hsv(hh, rng.uniform(0.6, 1.0), rng.uniform(0.2, 0.5)),
                }
            return {  # vivid gradient fill + white stroke + dark outer
                "top": hsv(hh + rng.uniform(5, 25), rng.uniform(0.5, 0.9), rng.uniform(0.85, 1.0)),
                "bot": hsv(hh - rng.uniform(0, 20), rng.uniform(0.7, 1.0), rng.uniform(0.7, 1.0)),
                "inner": hsv(hh, rng.uniform(0.0, 0.1), rng.uniform(0.93, 1.0)),
                "outer": hsv(hh, rng.uniform(0.6, 1.0), rng.uniform(0.25, 0.6)),
            }
        if style == "brown_digits":
            if rng.random() < 0.35:  # golden-brown caps
                c = hsv(rng.uniform(28, 40), rng.uniform(0.65, 0.92), rng.uniform(0.55, 0.8))
            else:
                c = hsv(rng.uniform(15, 32), rng.uniform(0.5, 0.85), rng.uniform(0.3, 0.6))
            return {"top": c, "bot": c * rng.uniform(0.9, 1.0), "inner": hsv(0, 0, 1.0), "outer": c * 0.6}
        if style == "pill_white":
            w = hsv(rng.uniform(0, 360), rng.uniform(0.0, 0.08), rng.uniform(0.94, 1.0))
            return {"top": w, "bot": w, "inner": hsv(rng.uniform(0, 360), rng.uniform(0.3, 0.9), rng.uniform(0.15, 0.45)), "outer": hsv(0, 0, 0.1)}
        if style == "colored_bold":
            c = hsv(rng.uniform(205, 225), rng.uniform(0.6, 0.9), rng.uniform(0.55, 0.85))
            return {"top": c * 1.05, "bot": c * 0.9, "inner": hsv(0, 0, 1.0), "outer": hsv(210, 0.3, 0.95)}
        # negative / fallback
        c = _random_vivid(rng)
        return {"top": c, "bot": c, "inner": hsv(0, 0, 1.0), "outer": hsv(0, 0, 0.15)}

    def layers_of(p: dict[str, np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        if has_outer:
            out.append(p["outer"])
        if has_inner:
            out.append(p["inner"])
        out.append((p["top"] + p["bot"]) * 0.5)
        return out

    min_bg, min_adj = 0.16, 0.12
    pal = base()
    rotate_prob = {"orange_plus": 0.45, "star_plus": 0.4, "hue_plus": 0.8, "brown_digits": 0.25, "pill_white": 0.0, "colored_bold": 0.5}.get(style, 0.5)
    if rng.random() < rotate_prob:
        for _ in range(6):
            deg = rng.uniform(0, 360)
            cand = {k: np.clip(rotate_hue(v, deg), 0, 255) for k, v in pal.items()}
            if _contrast_ok(layers_of(cand), bg_l, min_bg, min_adj):
                return cand
    if _contrast_ok(layers_of(pal), bg_l, min_bg, min_adj):
        return pal
    # Force contrast: push the outermost layer's brightness away from the background.
    for _ in range(8):
        pal = base()
        if _contrast_ok(layers_of(pal), bg_l, min_bg, min_adj):
            return pal
    key = "outer" if has_outer else ("inner" if has_inner else None)
    if key is not None:
        pal[key] = hsv(0, 0, 0.12) if bg_l > 0.5 else hsv(0, 0, 0.98)
    else:
        dark = bg_l > 0.5
        pal["top"] = pal["top"] * 0.35 if dark else np.clip(pal["top"] * 0.2 + 204, 0, 255)
        pal["bot"] = pal["bot"] * 0.35 if dark else np.clip(pal["bot"] * 0.2 + 204, 0, 255)
    return pal


# --------------------------------------------------------------------------------------
# Sample synthesis
# --------------------------------------------------------------------------------------


def _degrade_and_finalize(rng: np.random.Generator, img: np.ndarray, out_h: int) -> np.ndarray:
    """Downscale to a realistic ROI height, apply capture/codec degradations, then preprocess."""
    img = np.clip(img, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    # Optional slight rotation / shear
    if rng.random() < 0.45:
        ang = rng.uniform(-1.8, 1.8)
        shear = rng.uniform(-0.07, 0.07)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        M[0, 1] += shear
        M[0, 2] -= shear * h / 2.0
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # Horizontal aspect jitter
    sx = rng.uniform(0.82, 1.15) if rng.random() < 0.35 else 1.0
    out_w = max(6, int(round(w * (out_h / float(h)) * sx)))
    img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
    # Low-res capture (e.g. 480x853 DPI-scaled window) upsampled back to the 720 canvas
    if rng.random() < 0.25:
        f = rng.uniform(0.65, 0.9)
        small = cv2.resize(img, (max(4, int(out_w * f)), max(4, int(out_h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.25, 0.65))
    if rng.random() < 0.45:
        q = int(rng.integers(58, 96))
        ok, enc = cv2.imencode(".jpg", img[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1]
    if rng.random() < 0.3:
        img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(1.0, 5.0), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.25:  # brightness / contrast / gamma
        a = rng.uniform(0.8, 1.2)
        b = rng.uniform(-20, 20)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255)
        g = rng.uniform(0.8, 1.25)
        img = (255.0 * (img / 255.0) ** g).astype(np.uint8)
    return resize_pad_digit_crop_u8(np.ascontiguousarray(img))


def synth_one(rng: np.random.Generator, style: str | None = None) -> tuple[np.ndarray, str, int]:
    """Generate one ``(uint8[32, 96, 3], label, style_index)`` sample."""
    if style is None:
        style = STYLES[int(rng.choice(len(STYLES), p=STYLE_WEIGHTS))]
    sidx = STYLES.index(style)

    size = int(rng.choice([48, 56, 64])) if style != "colored_bold" else int(rng.choice([64, 72]))
    font = _pick_digit_font(rng, size)
    prefix = ""
    prefix_font = None
    stroke_in = stroke_out = 0
    label = ""
    render_text = ""
    bg_mode = str(rng.choice(["natural", "blobs", "gradient", "flat", "white"], p=[0.35, 0.3, 0.12, 0.08, 0.15]))
    out_h_range = (24, 60)

    if style in ("orange_plus", "star_plus", "hue_plus"):
        if style == "hue_plus" and rng.random() < 0.3:
            v = _plus_value(rng, 100) if rng.random() < 0.7 else int(rng.integers(0, 101))
            label = str(v)
        else:
            label = "+" + str(_plus_value(rng, 250 if style != "star_plus" else 80))
        render_text = label
        if style in ("orange_plus", "star_plus"):
            # CN game double-stroke proportions: thin crisp dark-orange inner + thick white outer
            stroke_in = int(round(size * rng.uniform(0.035, 0.065)))
            stroke_out = int(round(size * rng.uniform(0.045, 0.085)))
        else:
            stroke_in = int(round(size * rng.uniform(0.05, 0.095)))
            stroke_out = int(round(size * rng.uniform(0.02, 0.045))) if rng.random() < 0.85 else 0
        if style == "star_plus":
            bg_mode = str(rng.choice(["natural", "blobs", "gradient"], p=[0.4, 0.4, 0.2]))
    elif style == "brown_digits":
        r = rng.random()
        if r < 0.45:
            label = str(_stat_value(rng))
        elif r < 0.62:
            label = str(int(rng.integers(0, 10000)) if rng.random() < 0.6 else int(rng.integers(0, 1000)))
        elif r < 0.85:
            label = "/" + str(int(rng.integers(1100, 2501)))
        elif r < 0.93:
            label = str(int(rng.integers(1, 100)))
        else:
            label = str(int(rng.integers(0, 10)))
        render_text = label
        bg_mode = "white" if rng.random() < 0.85 else str(rng.choice(["gradient", "flat"]))
        if rng.random() < 0.12:
            stroke_in = int(round(size * rng.uniform(0.03, 0.06)))
        out_h_range = (20, 46)
    elif style == "pill_white":
        r = rng.random()
        if r < 0.5:
            label = f"{_pct_value(rng)}%"
        elif r < 0.65:
            label = str(int(rng.integers(1, 6)))
        elif r < 0.8:
            label = str(int(rng.integers(0, 101)))
        elif r < 0.9:
            label = "/" + str(int(rng.integers(1100, 2501)))
        else:
            label = str(int(rng.integers(100, 2501)))
        render_text = label
        if rng.random() < 0.35:
            prefix = CJK_PREFIXES[int(rng.integers(len(CJK_PREFIXES)))]
            prefix_font = _pick_cjk_font(rng, int(size * rng.uniform(0.75, 1.0)))
            if prefix_font is None:
                prefix = ""
        if rng.random() < 0.3:
            stroke_in = int(round(size * rng.uniform(0.03, 0.07)))
        out_h_range = (20, 46)
    elif style == "colored_bold":
        label = str(int(rng.integers(1, 79)) if rng.random() < 0.8 else int(rng.integers(0, 100)))
        render_text = label
        bg_mode = "white" if rng.random() < 0.8 else bg_mode
        out_h_range = (34, 72)
    else:  # negative
        kind = rng.random()
        label = ""
        if kind < 0.35:
            render_text = ""
        elif kind < 0.6:
            render_text = str(rng.choice(["MAX", "MAX", "Max"]))
            stroke_in = int(round(size * rng.uniform(0.0, 0.08)))
        elif kind < 0.85:
            render_text = CJK_LABELS[int(rng.integers(len(CJK_LABELS)))]
            cf = _pick_cjk_font(rng, size)
            if cf is not None:
                font = cf
            else:
                render_text = ""
        else:
            render_text = ""  # digit fragments only (added as distractors below)

    spacing = size * rng.uniform(-0.04, 0.07)
    if render_text:
        outer, inner, fill, text_x0 = render_layer_masks(render_text, font, stroke_in, stroke_out, spacing, prefix, prefix_font)
        union = np.maximum(np.maximum(outer, inner), fill)
        bb = _tight_bbox(union)
    else:
        bb = None
    if bb is None:
        th = int(size * 0.75)
        tw = int(th * rng.uniform(1.0, 3.0))
        outer = inner = fill = np.zeros((th, tw), dtype=np.float32)
        bb = (0, 0, tw, th)
        text_x0 = 0
    bx0, by0, bx1, by1 = bb
    outer, inner, fill = (m[by0:by1, bx0:bx1] for m in (outer, inner, fill))
    th, tw = fill.shape[:2]

    # Margins (relative to glyph height); match wide CN ROIs (118x50 deltas, 118x59 star pills, right-aligned stats).
    big_v = prefix != ""
    if style in ("orange_plus", "star_plus"):
        ml = int(th * rng.uniform(0.18, 1.05))
        mr = int(th * rng.uniform(0.18, 1.05))
        mt = int(th * rng.uniform(0.08, 0.48))
        mb = int(th * rng.uniform(0.08, 0.48))
    elif style == "brown_digits":
        ml = int(th * rng.uniform(0.06, 0.95))
        mr = int(th * rng.uniform(0.04, 0.45))
        mt = int(th * rng.uniform(0.02, 0.24))
        mb = int(th * rng.uniform(0.02, 0.24))
    else:
        ml = int(th * rng.uniform(0.04, 0.48))
        mr = int(th * rng.uniform(0.04, 0.6))
        mt = int(th * (rng.uniform(0.12, 0.45) if big_v else rng.uniform(0.01, 0.28)))
        mb = int(th * (rng.uniform(0.12, 0.45) if big_v else rng.uniform(0.01, 0.35)))
    H = max(8, th + mt + mb)
    W = max(8, tw + ml + mr)
    bg = make_background(rng, H, W, bg_mode)

    # Scenario chrome behind the glyphs
    if style == "star_plus":
        _add_pill(
            rng,
            bg,
            hsv(rng.uniform(190, 230), rng.uniform(0.0, 0.06), rng.uniform(0.96, 1.0)),
            hsv(rng.uniform(195, 215), rng.uniform(0.65, 0.95), rng.uniform(0.85, 1.0)),
            int(rng.uniform(0.02, 0.12) * W),
            int(rng.uniform(0.08, 0.24) * H),
            int(rng.uniform(0.88, 0.98) * W),
            int(rng.uniform(0.80, 0.95) * H),
        )
        if rng.random() < 0.85:
            _add_stars(rng, bg, int(rng.integers(1, 3)))
    if style == "pill_white" or (style == "negative" and rng.random() < 0.2):
        hh = 210.0 if rng.random() < 0.5 else rng.uniform(0, 360)
        pill = hsv(hh, rng.uniform(0.55, 0.95), rng.uniform(0.35, 0.85)) if rng.random() < 0.8 else hsv(0, 0, rng.uniform(0.1, 0.4))
        _add_pill(rng, bg, pill, None, int(rng.uniform(-0.2, 0.05) * W), int(rng.uniform(-0.1, 0.12) * H), int(rng.uniform(0.9, 1.2) * W), int(rng.uniform(0.88, 1.1) * H))
    if style in ("orange_plus", "hue_plus") and rng.random() < (0.65 if style == "orange_plus" else 0.3):
        _add_bottom_label_bar(rng, bg, th)
    if style in ("brown_digits", "pill_white") or style == "negative":
        if rng.random() < (0.35 if style != "negative" else 0.4):
            _add_top_fragments(rng, bg, size)
    if style == "brown_digits":
        if rng.random() < 0.35:
            _add_left_icon(rng, bg, th)
        if rng.random() < 0.35:
            _add_frame_lines(rng, bg)
    if style == "colored_bold" and rng.random() < 0.3:
        cf = _pick_cjk_font(rng, int(size * 0.4))
        if cf is not None:
            timg = Image.new("L", (W, H), 0)
            ImageDraw.Draw(timg).text((int(W * rng.uniform(0.75, 0.9)), int(H * rng.uniform(0.5, 0.7))), "回", font=cf, fill=255)
            _paste_alpha(bg, hsv(210, 0.7, 0.7), np.asarray(timg, dtype=np.float32) / 255.0, 0, 0)

    # Glyph colors under the luminance-contrast constraint (vs. local background under the text)
    region = bg[max(0, mt) : max(0, mt) + th, max(0, ml) : max(0, ml) + tw]
    bg_l = lum(region.reshape(-1, 3).mean(axis=0)) if region.size else 0.5
    pal = _choose_palette(style, rng, bg_l, has_inner=stroke_in > 0, has_outer=stroke_out > 0)

    if render_text:
        if rng.random() < 0.2:  # soft drop shadow
            sh = cv2.GaussianBlur(np.maximum(outer, np.maximum(inner, fill)), (0, 0), max(0.8, th * 0.04)) * rng.uniform(0.3, 0.6)
            off = max(1, int(th * 0.04))
            _paste_alpha(bg, hsv(0, 0, 0.05), sh, ml + off, mt + off)
        if stroke_out > 0:
            _paste_alpha(bg, pal["outer"], outer, ml, mt)
        if stroke_in > 0:
            _paste_alpha(bg, pal["inner"], inner, ml, mt)
        grad = _vertical_gradient(th, tw, pal["top"], pal["bot"])
        if prefix and text_x0 > bx0:
            # CJK prefix in plain fill color (white pill text)
            pass
        _paste_alpha(bg, grad, fill, ml, mt)

    # Optional global hue rotation of the full composite (kept only if contrast survives)
    if rng.random() < 0.15 and style != "brown_digits":
        u8 = np.clip(bg, 0, 255).astype(np.uint8)
        hsv_img = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
        hsv_img[:, :, 0] = ((hsv_img[:, :, 0].astype(np.int32) + int(rng.integers(1, 180))) % 180).astype(np.uint8)
        shifted = cv2.cvtColor(hsv_img, cv2.COLOR_HSV2RGB).astype(np.float32)
        if render_text:
            m_out = np.maximum(outer, inner) if (stroke_out or stroke_in) else fill
            ring = (m_out > 0.5)
            pad_bg = np.ones((H, W), dtype=bool)
            pad_bg[max(0, mt) : max(0, mt) + th, max(0, ml) : max(0, ml) + tw] = False
            sub = shifted[max(0, mt) : max(0, mt) + th, max(0, ml) : max(0, ml) + tw]
            ring = ring[: sub.shape[0], : sub.shape[1]]
            if ring.any() and pad_bg.any():
                l_ring = lum(sub[ring])
                l_bg = lum(shifted[pad_bg])
                if abs(l_ring - l_bg) >= 0.14:
                    bg = shifted
        else:
            bg = shifted

    lo, hi = out_h_range
    out_h = int(rng.integers(lo, hi + 1))
    out = _degrade_and_finalize(rng, bg, out_h)
    return out, label, sidx


def label_to_indices(label: str) -> list[int]:
    return [CHAR_TO_INDEX[ch] for ch in label]


# --------------------------------------------------------------------------------------
# Dataset generation / caching
# --------------------------------------------------------------------------------------


def _gen_chunk(args: tuple[int, int, int]) -> tuple[np.ndarray, list[str], np.ndarray]:
    seed, chunk_idx, count = args
    rng = np.random.default_rng([int(seed), int(chunk_idx), GEN_VERSION])
    imgs = np.zeros((count, 32, 96, 3), dtype=np.uint8)
    labels: list[str] = []
    styles = np.zeros((count,), dtype=np.uint8)
    for i in range(count):
        img, lbl, s = synth_one(rng)
        imgs[i] = img
        labels.append(lbl)
        styles[i] = s
    return imgs, labels, styles


def generate_dataset(n: int, seed: int, workers: int = 0, chunk: int = 500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ``n`` samples deterministically for a seed. Returns ``(images, labels, styles)``."""
    tasks = []
    left = int(n)
    idx = 0
    while left > 0:
        c = min(chunk, left)
        tasks.append((int(seed), idx, c))
        left -= c
        idx += 1
    workers = int(workers) if workers else max(1, min(16, (os.cpu_count() or 4) - 2))
    if workers <= 1 or len(tasks) == 1:
        parts = [_gen_chunk(t) for t in tasks]
    else:
        with get_context("spawn").Pool(processes=workers) as pool:
            parts = pool.map(_gen_chunk, tasks)
    images = np.concatenate([p[0] for p in parts], axis=0)
    labels = np.array([lbl for p in parts for lbl in p[1]], dtype="<U8")
    styles = np.concatenate([p[2] for p in parts], axis=0)
    return images, labels, styles


def dataset_path(out_dir: Path, split: str, n: int, seed: int) -> Path:
    return Path(out_dir) / f"{split}_{int(n)}_s{int(seed)}_v{GEN_VERSION}.npz"


def load_or_generate(split: str, n: int, seed: int, out_dir: Path = DEFAULT_OUT_DIR, workers: int = 0) -> dict[str, np.ndarray]:
    path = dataset_path(out_dir, split, n, seed)
    if path.is_file():
        with np.load(path) as z:
            return {"images": z["images"], "labels": z["labels"], "styles": z["styles"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    images, labels, styles = generate_dataset(n, seed, workers=workers)
    np.savez(path, images=images, labels=labels, styles=styles)
    print(f"[synth] generated {split}: {n} samples in {time.perf_counter() - t0:.1f}s -> {path}", flush=True)
    return {"images": images, "labels": labels, "styles": styles}


def save_preview(images: np.ndarray, labels: np.ndarray, path: Path, cols: int = 8, rows: int = 16) -> None:
    n = min(len(images), cols * rows)
    tile_h, tile_w = 32 + 14, 96 + 4
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (40, 40, 40))
    d = ImageDraw.Draw(canvas)
    for i in range(n):
        r, c = divmod(i, cols)
        canvas.paste(Image.fromarray(images[i]), (c * tile_w + 2, r * tile_h))
        d.text((c * tile_w + 4, r * tile_h + 32), repr(str(labels[i])), fill=(255, 255, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=50000)
    ap.add_argument("--val", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--val-seed", type=int, default=777)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    tr = load_or_generate("train", args.train, args.seed, args.out_dir, args.workers)
    va = load_or_generate("val", args.val, args.val_seed, args.out_dir, args.workers)
    for name, d in (("train", tr), ("val", va)):
        counts = np.bincount(d["styles"], minlength=len(STYLES))
        print(f"[synth] {name}: {len(d['labels'])} samples | " + ", ".join(f"{s}={int(c)}" for s, c in zip(STYLES, counts)))
    if args.preview:
        save_preview(tr["images"][:128], tr["labels"][:128], Path(args.out_dir) / "preview_train.png")
        print(f"[synth] preview -> {Path(args.out_dir) / 'preview_train.png'}")


if __name__ == "__main__":
    main()
