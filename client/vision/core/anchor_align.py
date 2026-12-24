"""Border/black-bar cropping, 720x1280 logical canvas alignment, and touch unmapping.

Implements Section 3.2 of ``VISION_UPGRADE_V2.2_PLAN.md``:
- Locates the pure 9:16 game content rectangle ``(ox, oy, cw, ch)`` inside a raw
  capture frame of size ``(W_cap, H_cap)``, stripping black pillarbox/letterbox
  bars and uniform emulator window chrome (title bars / side toolbars) when present.
- Scales the cropped content to the canonical ``720x1280`` RGB canvas.
- Bridges logical ``720x1280`` UI coordinates to Android native touch space
  ``(max_x, max_y)`` via normalized window coordinates:

      x_touch = round(((ox + x_720 * (cw / 720)) / W_cap) * max_x)
      y_touch = round(((oy + y_1280 * (ch / 1280)) / H_cap) * max_y)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

CANVAS_WIDTH = 720
CANVAS_HEIGHT = 1280
CANVAS_SIZE: tuple[int, int] = (CANVAS_WIDTH, CANVAS_HEIGHT)
TARGET_ASPECT = CANVAS_WIDTH / float(CANVAS_HEIGHT)


def unmap_canvas_to_touch(
    x_720: float,
    y_1280: float,
    ox: int,
    oy: int,
    cw: int,
    ch: int,
    cap_w: int,
    cap_h: int,
    max_x: int,
    max_y: int,
) -> tuple[int, int]:
    """Unmap a logical ``720x1280`` point to Android touch coordinates ``(max_x, max_y)``."""
    if cap_w <= 0 or cap_h <= 0:
        raise ValueError(f"Invalid capture size ({cap_w}x{cap_h}).")
    if cw <= 0 or ch <= 0:
        raise ValueError(f"Invalid content rect size ({cw}x{ch}).")
    if max_x <= 0 or max_y <= 0:
        raise ValueError(f"Invalid touch coordinate space ({max_x}x{max_y}).")

    x_cap = float(ox) + float(x_720) * (float(cw) / float(CANVAS_WIDTH))
    y_cap = float(oy) + float(y_1280) * (float(ch) / float(CANVAS_HEIGHT))
    tx = int(round((x_cap / float(cap_w)) * float(max_x)))
    ty = int(round((y_cap / float(cap_h)) * float(max_y)))
    tx = max(0, min(int(max_x), tx))
    ty = max(0, min(int(max_y), ty))
    return (tx, ty)


@dataclass(frozen=True)
class ContentRect:
    """Detected pure game content rectangle within a raw captured frame."""

    ox: int
    oy: int
    cw: int
    ch: int
    cap_w: int
    cap_h: int

    @property
    def aspect(self) -> float:
        return float(self.cw) / float(max(1, self.ch))

    @property
    def is_full_frame(self) -> bool:
        return self.ox == 0 and self.oy == 0 and self.cw == self.cap_w and self.ch == self.cap_h

    def as_tuple(self) -> tuple[int, int, int, int]:
        """Return ``(ox, oy, cw, ch)``."""
        return (self.ox, self.oy, self.cw, self.ch)

    def as_crop_box(self) -> tuple[int, int, int, int]:
        """Return PIL crop box ``(ox, oy, ox + cw, oy + ch)``."""
        return (self.ox, self.oy, self.ox + self.cw, self.oy + self.ch)

    def unmap_point(self, x_720: float, y_1280: float, max_x: int, max_y: int) -> tuple[int, int]:
        """Map a ``720x1280`` coordinate into touch space ``(max_x, max_y)``."""
        return unmap_canvas_to_touch(
            x_720=x_720,
            y_1280=y_1280,
            ox=self.ox,
            oy=self.oy,
            cw=self.cw,
            ch=self.ch,
            cap_w=self.cap_w,
            cap_h=self.cap_h,
            max_x=max_x,
            max_y=max_y,
        )

    def map_cap_to_canvas(self, x_cap: float, y_cap: float) -> tuple[float, float]:
        """Map a raw capture pixel coordinate back into logical ``720x1280`` space."""
        if self.cw <= 0 or self.ch <= 0:
            raise ValueError(f"Invalid content rect size ({self.cw}x{self.ch}).")
        cx = (float(x_cap) - float(self.ox)) * (float(CANVAS_WIDTH) / float(self.cw))
        cy = (float(y_cap) - float(self.oy)) * (float(CANVAS_HEIGHT) / float(self.ch))
        return (cx, cy)

    @classmethod
    def identity(cls, width: int, height: int) -> "ContentRect":
        """Create a full-frame uncropped rect for ``(width, height)``."""
        w = int(width)
        h = int(height)
        return cls(ox=0, oy=0, cw=w, ch=h, cap_w=w, cap_h=h)


@dataclass(frozen=True)
class AlignedFrame:
    """Normalized ``720x1280`` RGB frame paired with its source :class:`ContentRect`."""

    canvas: Image.Image
    rect: ContentRect


def _to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return np.repeat(image[:, :, None], 3, axis=2)
        if image.shape[2] == 4:
            return image[:, :, :3]
        return image
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _trim_dark_edges(
    row_mean: np.ndarray,
    row_std: np.ndarray,
    col_mean: np.ndarray,
    col_std: np.ndarray,
    h: int,
    w: int,
    black_mean_thresh: float,
    bar_std_thresh: float,
    min_dim_ratio: float = 0.20,
) -> tuple[int, int, int, int]:
    is_dark_row = (row_mean <= black_mean_thresh) & (row_std <= bar_std_thresh)
    is_dark_col = (col_mean <= black_mean_thresh) & (col_std <= bar_std_thresh)

    y0 = 0
    y1 = h
    x0 = 0
    x1 = w
    min_h = max(1, int(h * min_dim_ratio))
    min_w = max(1, int(w * min_dim_ratio))

    while y0 < y1 - min_h and is_dark_row[y0]:
        y0 += 1
    while y1 > y0 + min_h and is_dark_row[y1 - 1]:
        y1 -= 1
    while x0 < x1 - min_w and is_dark_col[x0]:
        x0 += 1
    while x1 > x0 + min_w and is_dark_col[x1 - 1]:
        x1 -= 1

    return (x0, y0, x1 - x0, y1 - y0)


def _trim_uniform_chrome(
    gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    bar_std_thresh: float,
    target_aspect: float,
    aspect_tolerance: float,
    max_ratio_per_side: float,
    require_step_jump: bool,
    step_jump_thresh: float = 12.0,
) -> tuple[int, int, int, int]:
    """Trim low-variance title bars / side toolbars from the active sub-region."""
    sub = gray[y0:y1, x0:x1]
    sh, sw = sub.shape
    if sh <= 4 or sw <= 4:
        return (x0, y0, x1, y1)

    rmean = sub.mean(axis=1)
    rstd = sub.std(axis=1)
    cmean = sub.mean(axis=0)
    cstd = sub.std(axis=0)

    def _edge_run(
        means: np.ndarray,
        stds: np.ndarray,
        from_end: bool,
        limit: int,
    ) -> int:
        length = int(means.shape[0])
        cap = max(0, min(limit, length - 4))
        if cap <= 0:
            return 0
        run = 0
        for step in range(cap):
            idx = (length - 1 - step) if from_end else step
            if stds[idx] > bar_std_thresh:
                break
            run += 1
        if run == 0:
            return 0
        if not require_step_jump:
            return run
        # Require a clear visual transition from dark/neutral chrome into game content
        # so bright skies or white modal margins inside a 9:16 frame are never trimmed.
        edge_ref = float(means[-1] if from_end else means[0])
        if edge_ref > 80.0:
            return 0
        next_idx = (length - 1 - run) if from_end else run
        if next_idx < 0 or next_idx >= length:
            return 0
        if abs(float(means[next_idx]) - edge_ref) < step_jump_thresh and stds[next_idx] <= bar_std_thresh * 2.0:
            return 0
        return run

    cur_x0, cur_y0, cur_x1, cur_y1 = x0, y0, x1, y1
    max_w_trim = int(sw * max_ratio_per_side)
    max_h_trim = int(sh * max_ratio_per_side)

    if require_step_jump:
        # Handle title bars / side toolbars when aspect stays near 9:16:
        # - On an already pure 9:16 frame (cur_err <= 0.005), require BOTH H and V chrome edges
        #   so a single UI strip inside the game frame is never cropped.
        # - On a non-9:16 frame (cur_err > 0.005, e.g. 720x1320 with a 40px title bar), allow
        #   trimming only when it strictly improves aspect ratio toward 9:16.
        cur_err = abs(float(sw) / float(max(1, sh)) - target_aspect)
        t_run = _edge_run(rmean, rstd, from_end=False, limit=max_h_trim)
        b_run = _edge_run(rmean, rstd, from_end=True, limit=max_h_trim)
        l_run = _edge_run(cmean, cstd, from_end=False, limit=max_w_trim)
        r_run = _edge_run(cmean, cstd, from_end=True, limit=max_w_trim)
        has_h = (l_run + r_run) > 0
        has_v = (t_run + b_run) > 0
        if (has_h and has_v) or (cur_err > 0.005 and (has_h or has_v)):
            cand_w = (cur_x1 - r_run) - (cur_x0 + l_run)
            cand_h = (cur_y1 - b_run) - (cur_y0 + t_run)
            if cand_w > 0 and cand_h > 0:
                cand_aspect = float(cand_w) / float(cand_h)
                cand_err = abs(cand_aspect - target_aspect)
                ok = (
                    (cand_err <= aspect_tolerance and cand_err <= cur_err + 0.002)
                    if cur_err <= 0.005
                    else (cand_err <= aspect_tolerance and cand_err + 0.002 < cur_err)
                )
                if ok:
                    cur_x0 += l_run
                    cur_x1 -= r_run
                    cur_y0 += t_run
                    cur_y1 -= b_run
        return (cur_x0, cur_y0, cur_x1, cur_y1)

    cur_w = cur_x1 - cur_x0
    cur_h = cur_y1 - cur_y0
    cur_aspect = float(cur_w) / float(max(1, cur_h))

    if cur_aspect > target_aspect + aspect_tolerance:
        # Too wide: trim left/right uniform borders without narrowing past target_aspect.
        excess_w = max(0, int(round(cur_w - cur_h * target_aspect)))
        l_run = _edge_run(cmean, cstd, from_end=False, limit=min(max_w_trim, excess_w))
        r_run = _edge_run(cmean, cstd, from_end=True, limit=min(max_w_trim, excess_w))
        total = l_run + r_run
        if total > excess_w:
            # Trim proportionally down to excess_w so we stay centered on the 9:16 content.
            take_l = min(l_run, excess_w // 2)
            take_r = min(r_run, excess_w - take_l)
            if take_l + take_r < excess_w:
                take_l = min(l_run, excess_w - take_r)
            l_run, r_run = take_l, take_r
        cur_x0 += l_run
        cur_x1 -= r_run
    elif cur_aspect < target_aspect - aspect_tolerance:
        # Too tall: trim top/bottom uniform borders (e.g. title bar) without shortening past target_aspect.
        excess_h = max(0, int(round(cur_h - cur_w / target_aspect)))
        t_run = _edge_run(rmean, rstd, from_end=False, limit=min(max_h_trim, excess_h))
        b_run = _edge_run(rmean, rstd, from_end=True, limit=min(max_h_trim, excess_h))
        total = t_run + b_run
        if total > excess_h:
            take_t = min(t_run, excess_h // 2)
            take_b = min(b_run, excess_h - take_t)
            if take_t + take_b < excess_h:
                take_t = min(t_run, excess_h - take_b)
            t_run, b_run = take_t, take_b
        cur_y0 += t_run
        cur_y1 -= b_run

    return (cur_x0, cur_y0, cur_x1, cur_y1)


def detect_content_rect(
    image: Image.Image | np.ndarray,
    *,
    target_aspect: float = TARGET_ASPECT,
    aspect_tolerance: float = 0.04,
    black_mean_thresh: float = 12.0,
    bar_std_thresh: float = 4.0,
) -> ContentRect:
    """Detect pure 9:16 game content rectangle ``(ox, oy, cw, ch)`` inside a capture frame."""
    rgb = _to_rgb_array(image)
    if rgb.size == 0 or rgb.ndim != 3:
        raise ValueError("Cannot detect content rect of an empty or invalid image.")
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions ({w}x{h}).")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.shape[2] >= 3 else rgb[:, :, 0]
    overall_std = float(gray.std())
    if overall_std <= bar_std_thresh:
        # Solid/uniform frame (e.g. blank test fixture or black frame): never crop away.
        return ContentRect.identity(w, h)

    orig_aspect = float(w) / float(h)
    orig_err = abs(orig_aspect - target_aspect)

    row_mean = gray.mean(axis=1)
    row_std = gray.std(axis=1)
    col_mean = gray.mean(axis=0)
    col_std = gray.std(axis=0)

    # Pass 1: Strip near-black letterbox/pillarbox bars without degrading an already pure 9:16 frame.
    dx, dy, dw, dh = _trim_dark_edges(
        row_mean,
        row_std,
        col_mean,
        col_std,
        h,
        w,
        black_mean_thresh=black_mean_thresh,
        bar_std_thresh=bar_std_thresh,
    )
    x0, y0, x1, y1 = 0, 0, w, h
    if dw > 0 and dh > 0:
        new_err = abs((float(dw) / float(dh)) - target_aspect)
        has_h_trim = (dx > 0) or (dx + dw < w)
        has_v_trim = (dy > 0) or (dy + dh < h)
        if orig_err <= 0.005:
            if (new_err + 1e-6 < orig_err) or (has_h_trim and has_v_trim and new_err <= orig_err + 0.005):
                x0, y0, x1, y1 = dx, dy, dx + dw, dy + dh
        elif new_err <= aspect_tolerance or new_err + 1e-6 < orig_err:
            x0, y0, x1, y1 = dx, dy, dx + dw, dy + dh

    # Pass 2: If frame is still outside 9:16 tolerance, trim uniform emulator title bars / sidebars.
    cur_aspect = float(x1 - x0) / float(max(1, y1 - y0))
    if abs(cur_aspect - target_aspect) > aspect_tolerance:
        x0, y0, x1, y1 = _trim_uniform_chrome(
            gray,
            x0,
            y0,
            x1,
            y1,
            bar_std_thresh=bar_std_thresh,
            target_aspect=target_aspect,
            aspect_tolerance=aspect_tolerance,
            max_ratio_per_side=0.35,
            require_step_jump=False,
        )
    else:
        # Handle matching top title bar + right toolbar (aspect happens to remain ~9:16).
        x0, y0, x1, y1 = _trim_uniform_chrome(
            gray,
            x0,
            y0,
            x1,
            y1,
            bar_std_thresh=min(bar_std_thresh, 2.5),
            target_aspect=target_aspect,
            aspect_tolerance=aspect_tolerance,
            max_ratio_per_side=0.08,
            require_step_jump=True,
        )

    cw = x1 - x0
    ch = y1 - y0
    if cw <= 0 or ch <= 0:
        return ContentRect.identity(w, h)
    return ContentRect(ox=int(x0), oy=int(y0), cw=int(cw), ch=int(ch), cap_w=w, cap_h=h)


class AnchorAlign:
    """Normalizes raw emulator captures to a pure 9:16 ``720x1280`` RGB canvas.

    Retains the latest :class:`ContentRect` so :class:`FastTouchClient` can unmap
    any ``720x1280`` UI point back into native Android touch coordinates.
    """

    def __init__(
        self,
        target_size: tuple[int, int] = CANVAS_SIZE,
        aspect_tolerance: float = 0.04,
        black_mean_thresh: float = 12.0,
        bar_std_thresh: float = 4.0,
        crop_borders: bool = True,
    ):
        self.target_size = (int(target_size[0]), int(target_size[1]))
        self.target_aspect = float(self.target_size[0]) / float(self.target_size[1])
        self.aspect_tolerance = float(aspect_tolerance)
        self.black_mean_thresh = float(black_mean_thresh)
        self.bar_std_thresh = float(bar_std_thresh)
        self.crop_borders = bool(crop_borders)
        self.last_rect: ContentRect | None = None

    def detect_rect(self, image: Image.Image | np.ndarray) -> ContentRect:
        """Compute the content rect for ``image`` without resizing."""
        if not self.crop_borders:
            rgb = _to_rgb_array(image)
            return ContentRect.identity(int(rgb.shape[1]), int(rgb.shape[0]))
        return detect_content_rect(
            image,
            target_aspect=self.target_aspect,
            aspect_tolerance=self.aspect_tolerance,
            black_mean_thresh=self.black_mean_thresh,
            bar_std_thresh=self.bar_std_thresh,
        )

    def align(self, image: Image.Image, *, validate_aspect: bool = True) -> AlignedFrame:
        """Crop borders/bars, validate portrait 9:16 ratio, and resize to ``720x1280`` RGB."""
        if image.width <= 0 or image.height <= 0:
            raise ValueError("Cannot align an empty image.")

        rgb_img = image.convert("RGB")
        rect = self.detect_rect(rgb_img)

        if validate_aspect:
            if rect.cw > rect.ch:
                raise ValueError(
                    f"Captured content is landscape ({rect.cw}x{rect.ch}); switch emulator to 9:16 portrait."
                )
            if abs(rect.aspect - self.target_aspect) > self.aspect_tolerance:
                raise ValueError(
                    f"Unexpected aspect ratio {rect.cw}x{rect.ch} ({rect.aspect:.3f}); "
                    f"expected ~9:16 ({self.target_aspect:.3f})."
                )

        if rect.is_full_frame:
            cropped = rgb_img
        else:
            cropped = rgb_img.crop(rect.as_crop_box())

        tw, th = self.target_size
        if cropped.size == (tw, th):
            canvas = cropped
        else:
            arr = np.asarray(cropped, dtype=np.uint8)
            interp = cv2.INTER_AREA if (rect.cw >= tw and rect.ch >= th) else cv2.INTER_LINEAR
            resized = cv2.resize(arr, (tw, th), interpolation=interp)
            canvas = Image.fromarray(resized, mode="RGB")

        self.last_rect = rect
        return AlignedFrame(canvas=canvas, rect=rect)

    def normalize(self, image: Image.Image, *, validate_aspect: bool = True) -> Image.Image:
        """Convenience wrapper returning only the ``720x1280`` RGB ``PIL.Image``."""
        return self.align(image, validate_aspect=validate_aspect).canvas

    def unmap_touch(
        self,
        x_720: float,
        y_1280: float,
        max_x: int,
        max_y: int,
        rect: ContentRect | None = None,
    ) -> tuple[int, int]:
        """Unmap logical ``720x1280`` point into Android touch coordinates using ``rect`` or ``last_rect``."""
        use_rect = rect or self.last_rect or ContentRect.identity(self.target_size[0], self.target_size[1])
        return use_rect.unmap_point(x_720, y_1280, max_x=max_x, max_y=max_y)
