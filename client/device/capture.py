"""Unified 720x1280 screen capture backends (LDPlayer GDI, MuMu 12 IPC DLL, ADB screencap)."""

from __future__ import annotations

import atexit
import ctypes
import os
import threading
import time
import weakref
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

import numpy as np
from PIL import Image, ImageOps

from .adb import Adb
from .emulators import (
    EmulatorDevice,
    find_ldplayer_render_hwnd,
    find_mumu_render_hwnd,
    resolve_mumu_connect_dirs,
    resolve_mumu_ipc_dll,
)
from .ldopengl import LdOpenGlCapture, LdOpenGlError, parse_display_size
from .wgc import WgcError, WgcWindowCapture, compute_child_crop_in_top_window, is_wgc_supported

if TYPE_CHECKING:
    from client.vision.core.anchor_align import AlignedFrame, AnchorAlign, ContentRect

CANVAS_WIDTH = 720
CANVAS_HEIGHT = 1280
CANVAS_SIZE: tuple[int, int] = (CANVAS_WIDTH, CANVAS_HEIGHT)

IDLE_FPS_DEFAULT = 4.0
IDLE_FPS_RANGE: tuple[float, float] = (3.0, 5.0)
BURST_FPS_DEFAULT = 45.0
BURST_FPS_RANGE: tuple[float, float] = (30.0, 60.0)
DEFAULT_BLACK_RECONNECT_THRESHOLD = 3


def _make_anchor_align(
    target_size: tuple[int, int] = CANVAS_SIZE,
    aspect_tolerance: float = 0.04,
) -> AnchorAlign:
    from client.vision.core.anchor_align import AnchorAlign

    return AnchorAlign(target_size=target_size, aspect_tolerance=aspect_tolerance)

_PW_CLIENTONLY = 1
_PW_RENDERFULLCONTENT = 2
_SRCCOPY = 0x00CC0020
_DIB_RGB_COLORS = 0
_BI_RGB = 0


class CaptureError(RuntimeError):
    """Raised when capturing or normalizing a frame fails."""


def is_black_or_invalid_frame(image: Image.Image | None) -> bool:
    """Return True if an image is empty, unreadable, or solid-black/uninitialized."""
    if image is None or image.width <= 0 or image.height <= 0:
        return True
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if arr.size == 0:
        return True
    if int(arr.max()) < 5:
        return True
    if float(arr.mean()) < 2.0 and float(arr.std()) < 1.5:
        return True
    return False


def normalize_to_canvas(
    image: Image.Image,
    target_size: tuple[int, int] = CANVAS_SIZE,
    aspect_tolerance: float = 0.04,
) -> Image.Image:
    """Validate 9:16 portrait orientation and normalize any frame to ``720x1280`` RGB."""
    aligner = _make_anchor_align(target_size=target_size, aspect_tolerance=aspect_tolerance)
    try:
        return aligner.normalize(image, validate_aspect=True)
    except ValueError as exc:
        raise CaptureError(str(exc)) from exc


class CaptureBackend(ABC):
    """Uniform capture interface returning normalized ``720x1280`` RGB ``PIL.Image``."""

    backend_name: str = "base"

    def __init__(self) -> None:
        self.last_used_fallback: bool = False
        self.last_fallback_reason: str = ""
        self.last_raw_size: tuple[int, int] = (0, 0)
        self.last_content_rect: ContentRect | None = None
        self._aligner: AnchorAlign | None = None

    @abstractmethod
    def grab_raw(self) -> Image.Image:
        """Grab one raw RGB frame at native device resolution."""

    def grab_aligned(self) -> AlignedFrame:
        """Grab a raw frame, verify it is non-black, crop borders, and align to ``720x1280``."""
        raw = self.grab_raw()
        self.last_raw_size = raw.size
        if is_black_or_invalid_frame(raw):
            raise CaptureError(f"{self.backend_name} returned a black/invalid frame.")
        if self._aligner is None:
            self._aligner = _make_anchor_align(target_size=CANVAS_SIZE)
        try:
            aligned = self._aligner.align(raw, validate_aspect=True)
        except ValueError as exc:
            raise CaptureError(str(exc)) from exc
        self.last_content_rect = aligned.rect
        return aligned

    def grab(self) -> Image.Image:
        """Grab a frame, verify it is non-black, and resize cleanly to ``720x1280`` RGB."""
        return self.grab_aligned().canvas

    def reconnect(self) -> None:
        """Attempt to re-acquire native capture handles after black frames or errors."""

    def close(self) -> None:
        """Release any held OS/DLL resources."""

    def __enter__(self) -> "CaptureBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class AdbScreencapCapture(CaptureBackend):
    """Universal ADB screenshot backend (fast raw ``exec-out screencap`` with PNG fallback)."""

    backend_name = "adb"

    def __init__(self, adb_or_serial: Adb | str, adb_path: str | None = None):
        super().__init__()
        self.adb = adb_or_serial if isinstance(adb_or_serial, Adb) else Adb(adb_or_serial, adb_path=adb_path)
        self.active_sub_backend: str = "adb"

    @property
    def active_backend_name(self) -> str:
        return self.active_sub_backend or self.backend_name

    def grab_raw(self) -> Image.Image:
        self.last_used_fallback = False
        self.last_fallback_reason = ""
        try:
            fast_fn = getattr(self.adb, "screencap_fast", None)
            if callable(fast_fn):
                img, mode = fast_fn()
                self.active_sub_backend = str(mode or "adb_raw")
                return img
            self.active_sub_backend = "adb_png"
            return self.adb.screencap()
        except Exception as exc:
            raise CaptureError(f"ADB capture failed: {exc}") from exc


if os.name == "nt":
    from ctypes import wintypes

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [
            ("bmiHeader", _BITMAPINFOHEADER),
            ("bmiColors", wintypes.DWORD * 3),
        ]

    _USER32 = None
    _GDI32 = None

    def _win32_apis():
        global _USER32, _GDI32
        if _USER32 is None or _GDI32 is None:
            u32 = ctypes.WinDLL("user32", use_last_error=True)
            g32 = ctypes.WinDLL("gdi32", use_last_error=True)

            u32.IsIconic.argtypes = [wintypes.HWND]
            u32.IsIconic.restype = wintypes.BOOL
            u32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
            u32.GetClientRect.restype = wintypes.BOOL
            u32.GetDC.argtypes = [wintypes.HWND]
            u32.GetDC.restype = wintypes.HDC
            u32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
            u32.ReleaseDC.restype = ctypes.c_int
            u32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
            u32.PrintWindow.restype = wintypes.BOOL

            g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
            g32.CreateCompatibleDC.restype = wintypes.HDC
            g32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
            g32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
            g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
            g32.SelectObject.restype = wintypes.HGDIOBJ
            g32.BitBlt.argtypes = [
                wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
            ]
            g32.BitBlt.restype = wintypes.BOOL
            g32.GetDIBits.argtypes = [
                wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
                ctypes.c_void_p, ctypes.POINTER(_BITMAPINFO), wintypes.UINT,
            ]
            g32.GetDIBits.restype = ctypes.c_int
            g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
            g32.DeleteObject.restype = wintypes.BOOL
            g32.DeleteDC.argtypes = [wintypes.HDC]
            g32.DeleteDC.restype = wintypes.BOOL

            _USER32 = u32
            _GDI32 = g32
        return _USER32, _GDI32


_DPI_AWARE_SET = False
_E_ACCESSDENIED_HRESULT = -2147024891  # 0x80070005 signed 32-bit
_LOADED_MUMU_DLLS: dict[str, Any] = {}
_LOADED_MUMU_DLLS_LOCK = threading.Lock()


def ensure_dpi_aware() -> bool:
    """Ensure Windows process DPI awareness so ``PrintWindow`` captures full physical pixels.

    Without per-monitor DPI awareness under 125%/150%/200% Windows scaling, Win32
    ``GetClientRect``/``PrintWindow`` on LDPlayer 9 ``TheRender`` returns a cropped
    logical-size sub-region (e.g. ``480x853`` out of ``720x1280``).
    """
    global _DPI_AWARE_SET
    if _DPI_AWARE_SET or os.name != "nt":
        return _DPI_AWARE_SET
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        # PROCESS_PER_MONITOR_DPI_AWARE = 2; S_OK (0) or E_ACCESSDENIED means awareness is already set.
        hr = int(shcore.SetProcessDpiAwareness(2))
        if hr == 0 or hr == _E_ACCESSDENIED_HRESULT:
            _DPI_AWARE_SET = True
            return True
    except Exception:
        pass
    try:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.SetProcessDPIAware.argtypes = []
        u32.SetProcessDPIAware.restype = wintypes.BOOL
        if bool(u32.SetProcessDPIAware()):
            _DPI_AWARE_SET = True
            return True
    except Exception:
        pass
    return False


def _win32_print_window_rgb(hwnd: int) -> Image.Image:
    """Capture a Win32 window client area via PrintWindow + DIB section with strict GDI cleanup."""
    if os.name != "nt":
        raise CaptureError("Win32 PrintWindow capture is only supported on Windows.")
    if hwnd <= 0:
        raise CaptureError(f"Invalid HWND: {hwnd}")

    ensure_dpi_aware()
    user32, gdi32 = _win32_apis()
    hwnd_t = wintypes.HWND(hwnd)
    if user32.IsIconic(hwnd_t):
        raise CaptureError(f"Window HWND={hwnd} is minimized.")

    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd_t, ctypes.byref(rect)):
        raise CaptureError(f"GetClientRect failed for HWND={hwnd}")
    width = int(rect.right - rect.left)
    height = int(rect.bottom - rect.top)
    if width <= 0 or height <= 0:
        raise CaptureError(f"Window client rect is empty ({width}x{height}) for HWND={hwnd}")

    hdc_window = user32.GetDC(hwnd_t)
    if not hdc_window:
        raise CaptureError(f"GetDC failed for HWND={hwnd}")

    hdc_mem = None
    hbmp = None
    old_obj = None
    try:
        hdc_mem = gdi32.CreateCompatibleDC(hdc_window)
        if not hdc_mem:
            raise CaptureError("CreateCompatibleDC failed")
        hbmp = gdi32.CreateCompatibleBitmap(hdc_window, width, height)
        if not hbmp:
            raise CaptureError("CreateCompatibleBitmap failed")
        old_obj = gdi32.SelectObject(hdc_mem, hbmp)

        ok = user32.PrintWindow(hwnd_t, hdc_mem, _PW_RENDERFULLCONTENT)
        if not ok:
            ok = user32.PrintWindow(hwnd_t, hdc_mem, _PW_CLIENTONLY)
        if not ok:
            ok = gdi32.BitBlt(hdc_mem, 0, 0, width, height, hdc_window, 0, 0, _SRCCOPY)
        if not ok:
            raise CaptureError(f"PrintWindow/BitBlt failed for HWND={hwnd}")

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB

        buf = (ctypes.c_ubyte * (width * height * 4))()
        lines = gdi32.GetDIBits(
            hdc_mem,
            hbmp,
            0,
            height,
            ctypes.byref(buf),
            ctypes.byref(bmi),
            _DIB_RGB_COLORS,
        )
        if lines != height:
            raise CaptureError(f"GetDIBits copied {lines}/{height} scanlines")
        return Image.frombuffer("RGBA", (width, height), bytes(buf), "raw", "BGRA", 0, 1).convert("RGB")
    finally:
        if hdc_mem and old_obj:
            gdi32.SelectObject(hdc_mem, old_obj)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if hdc_mem:
            gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(hwnd_t, hdc_window)


class LdPlayerCapture(CaptureBackend):
    """Fast Win32 ``TheRender`` HWND capture for LDPlayer 9 with automatic ADB fallback."""

    backend_name = "ldplayer"

    def __init__(
        self,
        top_hwnd: int | None = None,
        render_hwnd: int | None = None,
        adb_fallback: CaptureBackend | None = None,
        window_capture_fn: Any | None = None,
        is_minimized_fn: Any | None = None,
        render_hwnd_finder: Callable[[int], int | None] | None = None,
    ):
        super().__init__()
        self.top_hwnd = top_hwnd or 0
        self.render_hwnd = render_hwnd or 0
        self.adb_fallback = adb_fallback
        self._capture_fn = window_capture_fn or _win32_print_window_rgb
        self._using_default_capture_fn = window_capture_fn is None
        self._is_minimized_fn = is_minimized_fn or self._default_is_minimized
        self._render_hwnd_finder = render_hwnd_finder or find_ldplayer_render_hwnd

    def reconnect(self) -> None:
        """Re-query the child ``TheRender`` HWND under ``top_hwnd``."""
        if self.top_hwnd > 0:
            found = self._render_hwnd_finder(self.top_hwnd)
            if found:
                self.render_hwnd = int(found)

    @staticmethod
    def _default_is_minimized(hwnd: int) -> bool:
        if os.name != "nt" or hwnd <= 0:
            return False
        user32, _ = _win32_apis()
        return bool(user32.IsIconic(wintypes.HWND(hwnd)))

    def _fallback_grab(self, reason: str) -> Image.Image:
        if self.adb_fallback is None:
            raise CaptureError(f"LDPlayer capture failed ({reason}) and no ADB fallback is configured.")
        self.last_used_fallback = True
        self.last_fallback_reason = reason
        return self.adb_fallback.grab_raw()

    def grab_raw(self) -> Image.Image:
        self.last_used_fallback = False
        self.last_fallback_reason = ""
        if self.top_hwnd > 0 and self._is_minimized_fn(self.top_hwnd):
            return self._fallback_grab("window_minimized")

        if self.render_hwnd <= 0:
            if self.top_hwnd > 0:
                self.reconnect()
            if self.render_hwnd <= 0:
                return self._fallback_grab("missing_render_hwnd")

        try:
            img = self._capture_fn(self.render_hwnd)
        except Exception as exc:
            # Optional top-window cropped fallback when direct child PrintWindow fails.
            if self._using_default_capture_fn and self.top_hwnd > 0 and self.top_hwnd != self.render_hwnd:
                try:
                    top_img = self._capture_fn(self.top_hwnd)
                    crop = compute_child_crop_in_top_window(self.top_hwnd, self.render_hwnd, top_img.size)
                    if crop is not None:
                        cropped = top_img.crop(crop)
                        if not is_black_or_invalid_frame(cropped):
                            return cropped
                except Exception:
                    pass
            return self._fallback_grab(f"gdi_error: {exc}")

        if is_black_or_invalid_frame(img):
            if self._using_default_capture_fn and self.top_hwnd > 0 and self.top_hwnd != self.render_hwnd:
                try:
                    top_img = self._capture_fn(self.top_hwnd)
                    crop = compute_child_crop_in_top_window(self.top_hwnd, self.render_hwnd, top_img.size)
                    if crop is not None:
                        cropped = top_img.crop(crop)
                        if not is_black_or_invalid_frame(cropped):
                            return cropped
                except Exception:
                    pass
            return self._fallback_grab("black_frame")
        return img


class WgcCapture(CaptureBackend):
    """Windows Graphics Capture (``Win10 1903+`` / ``Win11``) backend cropping ``top_hwnd -> render_hwnd``."""

    backend_name = "wgc"

    def __init__(
        self,
        top_hwnd: int,
        render_hwnd: int | None = None,
        *,
        render_hwnd_finder: Callable[[int], int | None] | None = None,
        adb_fallback: CaptureBackend | None = None,
        timeout_s: float = 1.0,
        wgc_impl: Any | None = None,
    ) -> None:
        super().__init__()
        self.top_hwnd = int(top_hwnd or 0)
        self.render_hwnd = int(render_hwnd) if render_hwnd else None
        self._render_hwnd_finder = render_hwnd_finder
        self.adb_fallback = adb_fallback
        self.timeout_s = float(timeout_s)
        self._wgc = wgc_impl

    def _ensure_wgc(self) -> Any:
        if self._wgc is None:
            if self.top_hwnd <= 0:
                raise CaptureError("WGC capture requires a valid top-level HWND.")
            try:
                self._wgc = WgcWindowCapture(
                    self.top_hwnd,
                    render_hwnd=self.render_hwnd,
                    render_hwnd_finder=self._render_hwnd_finder,
                )
            except Exception as exc:
                raise CaptureError(f"WGC init failed: {exc}") from exc
        return self._wgc

    def reconnect(self) -> None:
        try:
            wgc = self._ensure_wgc()
            wgc.reconnect()
        except CaptureError:
            raise
        except Exception as exc:
            raise CaptureError(f"WGC reconnect failed: {exc}") from exc

    def _fallback_grab(self, reason: str) -> Image.Image:
        if self.adb_fallback is None:
            raise CaptureError(f"WGC capture failed ({reason}) and no ADB fallback is configured.")
        self.last_used_fallback = True
        self.last_fallback_reason = reason
        return self.adb_fallback.grab_raw()

    def grab_raw(self) -> Image.Image:
        self.last_used_fallback = False
        self.last_fallback_reason = ""
        try:
            wgc = self._ensure_wgc()
            img = wgc.grab_rgb(timeout_s=self.timeout_s)
        except Exception as exc:
            return self._fallback_grab(f"wgc_error: {exc}")
        if is_black_or_invalid_frame(img):
            return self._fallback_grab("black_frame")
        return img

    def close(self) -> None:
        if self._wgc is not None:
            try:
                self._wgc.close()
            except Exception:
                pass
            self._wgc = None


class LdOpenGlCaptureBackend(CaptureBackend):
    """LDPlayer 9 native ``ldopengl64.dll`` capture backend."""

    backend_name = "ldopengl"

    def __init__(
        self,
        dll_path: str | Path | None,
        *,
        index: int = 0,
        pid: int = 0,
        width: int = 0,
        height: int = 0,
        adb_fallback: CaptureBackend | None = None,
        impl: Any | None = None,
    ) -> None:
        super().__init__()
        self.adb_fallback = adb_fallback
        self._impl = impl or LdOpenGlCapture(
            dll_path,
            index=index,
            pid=pid,
            width=width,
            height=height,
        )

    def reconnect(self) -> None:
        try:
            self._impl.reconnect()
        except Exception as exc:
            raise CaptureError(f"ldopengl reconnect failed: {exc}") from exc

    def _fallback_grab(self, reason: str) -> Image.Image:
        if self.adb_fallback is None:
            raise CaptureError(f"ldopengl capture failed ({reason}) and no ADB fallback is configured.")
        self.last_used_fallback = True
        self.last_fallback_reason = reason
        return self.adb_fallback.grab_raw()

    def grab_raw(self) -> Image.Image:
        self.last_used_fallback = False
        self.last_fallback_reason = ""
        try:
            img = self._impl.grab_rgb()
        except (LdOpenGlError, Exception) as exc:
            return self._fallback_grab(f"ldopengl_error: {exc}")
        if is_black_or_invalid_frame(img):
            return self._fallback_grab("black_frame")
        return img

    def close(self) -> None:
        try:
            self._impl.close()
        except Exception:
            pass


class MuMuIpcCapture(CaptureBackend):
    """Fast MuMu 12 / v5 / v6 IPC capture via ``external_renderer_ipc.dll`` with multi-dir probing."""

    backend_name = "mumu_ipc"

    def __init__(
        self,
        install_dir: str | Path | None = None,
        instance_index: int = 0,
        dll_path: str | Path | None = None,
        adb_fallback: CaptureBackend | None = None,
        display_id: int = 0,
        flip_y: bool = True,
        dll_handle_override: Any | None = None,
        connect_dirs: tuple[str, ...] | list[str] = (),
    ):
        super().__init__()
        self.install_dir = str(install_dir) if install_dir else ""
        self.instance_index = int(instance_index)
        self.display_id = int(display_id)
        self.flip_y = bool(flip_y)
        self.adb_fallback = adb_fallback

        if dll_path:
            self.dll_path: Path | None = Path(dll_path)
        else:
            self.dll_path = resolve_mumu_ipc_dll(install_dir)

        if connect_dirs:
            raw_dirs = [str(d) for d in connect_dirs if d]
        elif self.install_dir:
            raw_dirs = list(resolve_mumu_connect_dirs(self.install_dir, dll_path=self.dll_path))
        else:
            raw_dirs = []
        if self.install_dir and self.install_dir not in raw_dirs:
            raw_dirs.insert(0, self.install_dir)
        self.connect_dirs: tuple[str, ...] = tuple(dict.fromkeys(raw_dirs))
        self.active_connect_dir: str = ""

        self._dll: Any | None = dll_handle_override
        self._owns_dll: bool = False
        self._handle: int = 0
        self._pixel_buf: Any | None = None
        self._buf_dims: tuple[int, int] = (0, 0)
        self._lock = threading.RLock()

    def get_dll_handle(self) -> Any:
        """Load (if needed) and return the shared MuMu IPC DLL handle safely."""
        with self._lock:
            return self._ensure_dll()

    def _ensure_dll(self) -> Any:
        with self._lock:
            if self._dll is not None:
                return self._dll
            if os.name != "nt":
                raise CaptureError("MuMu IPC DLL capture is only supported on Windows.")
            if self.dll_path is None or not self.dll_path.is_file():
                raise CaptureError(f"MuMu external_renderer_ipc.dll not found: {self.dll_path}")

            cache_key = str(self.dll_path.resolve()).lower()
            with _LOADED_MUMU_DLLS_LOCK:
                cached = _LOADED_MUMU_DLLS.get(cache_key)
                if cached is not None:
                    self._dll = cached
                    self._owns_dll = False
                    return cached

                dll_dirs: list[Any] = []
                add_dll_directory = getattr(os, "add_dll_directory", None)
                try:
                    if add_dll_directory is not None:
                        for d in (self.dll_path.parent, self.dll_path.parent.parent):
                            if d.is_dir():
                                try:
                                    dll_dirs.append(add_dll_directory(str(d)))
                                except OSError:
                                    pass
                    dll = ctypes.WinDLL(str(self.dll_path))
                finally:
                    for handle in reversed(dll_dirs):
                        try:
                            handle.close()
                        except Exception:
                            pass

                dll.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
                dll.nemu_connect.restype = ctypes.c_int
                dll.nemu_disconnect.argtypes = [ctypes.c_int]
                dll.nemu_disconnect.restype = None
                dll.nemu_capture_display.argtypes = [
                    ctypes.c_int,
                    ctypes.c_uint,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_ubyte),
                ]
                dll.nemu_capture_display.restype = ctypes.c_int
                _LOADED_MUMU_DLLS[cache_key] = dll
                self._dll = dll
                self._owns_dll = False
                return dll

    def _ensure_connected(self) -> int:
        with self._lock:
            dll = self._ensure_dll()
            if self._handle <= 0:
                candidates: list[str] = []
                if self.active_connect_dir:
                    candidates.append(self.active_connect_dir)
                for d in self.connect_dirs:
                    if d not in candidates:
                        candidates.append(d)
                if not candidates:
                    raise CaptureError("MuMu install_dir / connect_dirs is empty.")
                errors: list[str] = []
                for cand in candidates:
                    try:
                        handle = int(dll.nemu_connect(cand, self.instance_index))
                    except Exception as exc:
                        errors.append(f"{cand!r}: {exc}")
                        continue
                    if handle > 0:
                        self._handle = handle
                        self.active_connect_dir = cand
                        return self._handle
                    errors.append(f"{cand!r} -> {handle}")
                raise CaptureError(
                    f"nemu_connect failed across {len(candidates)} candidate dir(s) "
                    f"(idx={self.instance_index}): {'; '.join(errors)}"
                )
            return self._handle

    def _capture_ipc_rgb(self) -> Image.Image:
        with self._lock:
            dll = self._ensure_dll()
            handle = self._ensure_connected()
            w = ctypes.c_int(0)
            h = ctypes.c_int(0)
            ret = int(dll.nemu_capture_display(handle, self.display_id, 0, ctypes.byref(w), ctypes.byref(h), None))
            if ret != 0 or w.value <= 0 or h.value <= 0:
                self._disconnect_quietly()
                raise CaptureError(f"nemu_capture_display size query failed (ret={ret}, {w.value}x{h.value})")

            width, height = int(w.value), int(h.value)
            buf_size = width * height * 4
            if self._pixel_buf is None or self._buf_dims != (width, height):
                self._pixel_buf = (ctypes.c_ubyte * buf_size)()
                self._buf_dims = (width, height)

            ret = int(
                dll.nemu_capture_display(
                    handle,
                    self.display_id,
                    buf_size,
                    ctypes.byref(w),
                    ctypes.byref(h),
                    self._pixel_buf,
                )
            )
            if ret != 0:
                self._disconnect_quietly()
                raise CaptureError(f"nemu_capture_display pixel read failed (ret={ret})")

            img = Image.frombuffer("RGBA", (width, height), bytes(self._pixel_buf), "raw", "RGBA", 0, 1)
            if self.flip_y:
                img = ImageOps.flip(img)
            return img.convert("RGB")

    def _disconnect_quietly(self) -> None:
        with self._lock:
            if self._dll is not None and self._handle > 0:
                try:
                    self._dll.nemu_disconnect(self._handle)
                except Exception:
                    pass
            self._handle = 0
            self._pixel_buf = None
            self._buf_dims = (0, 0)

    def reconnect(self) -> None:
        """Drop and re-establish the MuMu IPC connection handle (reusing loaded DLL)."""
        with self._lock:
            self._disconnect_quietly()
            self._ensure_connected()

    def _fallback_grab(self, reason: str) -> Image.Image:
        if self.adb_fallback is None:
            raise CaptureError(f"MuMu IPC capture failed ({reason}) and no ADB fallback is configured.")
        self.last_used_fallback = True
        self.last_fallback_reason = reason
        return self.adb_fallback.grab_raw()

    def grab_raw(self) -> Image.Image:
        self.last_used_fallback = False
        self.last_fallback_reason = ""
        try:
            img = self._capture_ipc_rgb()
        except Exception as exc:
            return self._fallback_grab(f"ipc_error: {exc}")
        if is_black_or_invalid_frame(img):
            return self._fallback_grab("black_frame")
        return img

    def close(self) -> None:
        with self._lock:
            self._disconnect_quietly()
            # Never call FreeLibrary() here: the DLL is cached process-wide so any
            # companion MuMuIpcTouch borrowing this handle cannot UAF-segfault.
            self._dll = None
            self._owns_dll = False

    def __del__(self) -> None:
        try:
            # Never FreeLibrary() from GC thread; disconnect handle only.
            self._disconnect_quietly()
        except Exception:
            pass


class AutoProbingCapture(CaptureBackend):
    """Universal 4-tier auto-probing capture cascade with runtime self-healing.

    Candidate order by device kind:
    - ``ldplayer``: ``[ldopengl, wgc, ldplayer (GDI), adb]``
    - ``mumu``: ``[mumu_ipc, wgc, ldplayer (Win32 GDI on render_hwnd), adb]``
    - ``adb`` (generic): ``[wgc, adb]``

    On first grab, tries candidates in priority order and locks onto the first working
    non-black frame. At runtime, retries once after ``reconnect()``; if the top window
    is minimized and ADB is available, borrows ADB temporarily without permanently
    disabling the fast backend. Otherwise marks the failing backend unhealthy and
    cascades cleanly to the next tier.
    """

    backend_name = "auto"
    _WINDOW_DEPENDENT_BACKENDS = frozenset({"wgc", "ldplayer"})

    def __init__(
        self,
        candidates: list[CaptureBackend],
        *,
        top_hwnd: int = 0,
        is_minimized_fn: Callable[[int], bool] | None = None,
        initial_skipped: list[str] | None = None,
    ) -> None:
        super().__init__()
        self._candidates: list[CaptureBackend] = list(candidates)
        self.top_hwnd = int(top_hwnd or 0)
        self._is_minimized_fn = is_minimized_fn or LdPlayerCapture._default_is_minimized
        self._lock = threading.RLock()
        self._active_idx: int | None = None
        self._unhealthy: set[int] = set()
        self._last_display_backend: str = ""
        self._last_degraded: bool = False
        self.probe_log: list[str] = list(initial_skipped or [])

    @property
    def has_non_adb_candidate(self) -> bool:
        return any(c.backend_name != "adb" for c in self._candidates)

    @property
    def active_backend(self) -> CaptureBackend | None:
        if self._active_idx is None:
            return None
        return self._candidates[self._active_idx]

    @property
    def active_backend_name(self) -> str:
        if self._last_display_backend:
            return self._last_display_backend
        active = self.active_backend
        if active is None:
            return ""
        return str(getattr(active, "active_backend_name", active.backend_name))

    @property
    def is_degraded(self) -> bool:
        return bool(self._last_degraded)

    def find_inner_backend(self, cls: type[Any]) -> Any | None:
        """Return the first candidate matching ``cls`` (e.g. borrowing MuMu DLL handle)."""
        for cand in self._candidates:
            if isinstance(cand, cls):
                return cand
        return None

    def _adb_candidate_index(self) -> int | None:
        for idx, cand in enumerate(self._candidates):
            if cand.backend_name == "adb" and idx not in self._unhealthy:
                return idx
        return None

    def _is_top_minimized(self) -> bool:
        if self.top_hwnd <= 0:
            return False
        try:
            return bool(self._is_minimized_fn(self.top_hwnd))
        except Exception:
            return False

    @classmethod
    def _is_window_dependent(cls, cand: CaptureBackend) -> bool:
        return cand.backend_name in cls._WINDOW_DEPENDENT_BACKENDS

    def _log_probe(self, msg: str) -> None:
        if not self.probe_log or self.probe_log[-1] != msg:
            self.probe_log.append(msg)

    def _set_active_meta(self, idx: int, *, used_temp_adb: bool = False, reason: str = "") -> None:
        cand = self._candidates[idx]
        name = str(getattr(cand, "active_backend_name", cand.backend_name))
        self._last_display_backend = name
        is_adb = cand.backend_name == "adb"
        degraded = used_temp_adb or (is_adb and self.has_non_adb_candidate)
        self._last_degraded = degraded
        self.last_used_fallback = degraded
        self.last_fallback_reason = reason if degraded else ""

    def _try_candidate(self, idx: int, *, allow_reconnect: bool = False) -> tuple[Image.Image | None, str]:
        cand = self._candidates[idx]
        try:
            img = cand.grab_raw()
        except Exception as exc:
            err = str(exc)
            if allow_reconnect and "window_minimized" not in err.lower():
                try:
                    cand.reconnect()
                    img = cand.grab_raw()
                except Exception as retry_exc:
                    return (None, str(retry_exc))
            else:
                return (None, err)

        if is_black_or_invalid_frame(img):
            if allow_reconnect:
                try:
                    cand.reconnect()
                    retry_img = cand.grab_raw()
                except Exception as retry_exc:
                    return (None, f"black_frame then reconnect error: {retry_exc}")
                if not is_black_or_invalid_frame(retry_img):
                    return (retry_img, "")
            return (None, "black_frame")
        return (img, "")

    def grab_raw(self) -> Image.Image:
        with self._lock:
            if not self._candidates:
                raise CaptureError("No capture backends configured.")

            minimized = self._is_top_minimized()
            adb_idx = self._adb_candidate_index()

            # Steady state: try locked active backend first.
            # Native IPC/OpenGL backends (ldopengl, mumu_ipc) and ADB keep working while minimized;
            # only window-dependent backends (wgc, ldplayer GDI) borrow ADB temporarily.
            if self._active_idx is not None and self._active_idx not in self._unhealthy:
                idx = self._active_idx
                cand = self._candidates[idx]
                if minimized and self._is_window_dependent(cand):
                    if adb_idx is not None and adb_idx != idx:
                        adb_img, adb_err = self._try_candidate(adb_idx, allow_reconnect=False)
                        if adb_img is not None:
                            self._set_active_meta(adb_idx, used_temp_adb=True, reason="window_minimized")
                            return adb_img
                        self._log_probe(f"adb(temp_minimized) failed: {adb_err}")
                    else:
                        self._log_probe(f"{cand.backend_name} skipped: window_minimized")
                        raise CaptureError(f"{cand.backend_name} skipped: window_minimized")
                else:
                    img, err = self._try_candidate(idx, allow_reconnect=True)
                    if img is not None:
                        self._set_active_meta(idx, used_temp_adb=False)
                        return img
                    if "window_minimized" in err.lower():
                        if adb_idx is not None and adb_idx != idx:
                            adb_img, adb_err = self._try_candidate(adb_idx, allow_reconnect=False)
                            if adb_img is not None:
                                self._set_active_meta(adb_idx, used_temp_adb=True, reason="window_minimized")
                                return adb_img
                            self._log_probe(f"adb(temp_minimized) failed: {adb_err}")
                        self._log_probe(f"{cand.backend_name} skipped: window_minimized")
                        raise CaptureError(f"{cand.backend_name} failed: {err}")
                    if err == "black_frame":
                        # Only blacklist a proven locked backend if a downstream candidate
                        # captures a non-black frame (proving broken capture vs an in-game fade).
                        skipped_minimized = False
                        for j in range(idx + 1, len(self._candidates)):
                            if j in self._unhealthy:
                                continue
                            other = self._candidates[j]
                            if minimized and self._is_window_dependent(other):
                                skipped_minimized = True
                                self._log_probe(f"{other.backend_name} skipped: window_minimized")
                                continue
                            other_img, other_err = self._try_candidate(j, allow_reconnect=False)
                            if other_img is not None:
                                self._unhealthy.add(idx)
                                self._log_probe(f"{cand.backend_name} failed: {err}")
                                temp_adb = skipped_minimized and other.backend_name == "adb"
                                self._active_idx = None if temp_adb else j
                                self._set_active_meta(
                                    j,
                                    used_temp_adb=temp_adb,
                                    reason="window_minimized" if temp_adb else f"cascaded_to_{other.backend_name}",
                                )
                                return other_img
                            if "window_minimized" in other_err.lower():
                                skipped_minimized = True
                                self._log_probe(f"{other.backend_name} skipped: window_minimized")
                                continue
                        raise CaptureError("black_frame")
                    # Non-minimized hard failure -> mark unhealthy and cascade.
                    self._unhealthy.add(idx)
                    self._log_probe(f"{cand.backend_name} failed: {err}")
                    self._active_idx = None

            # Probe remaining healthy candidates in priority order (still trying native
            # ldopengl / mumu_ipc even when minimized, skipping only window-dependent tiers).
            skipped_minimized = False
            for idx, cand in enumerate(self._candidates):
                if idx in self._unhealthy:
                    continue
                if minimized and self._is_window_dependent(cand):
                    skipped_minimized = True
                    self._log_probe(f"{cand.backend_name} skipped: window_minimized")
                    continue
                img, err = self._try_candidate(idx, allow_reconnect=False)
                if img is not None:
                    temp_adb = skipped_minimized and cand.backend_name == "adb"
                    # Do not lock onto ADB if faster window-dependent backends were only skipped
                    # due to window_minimized during initial probe; re-probe them after restore.
                    self._active_idx = None if temp_adb else idx
                    self._set_active_meta(
                        idx,
                        used_temp_adb=temp_adb,
                        reason=("window_minimized" if temp_adb else f"cascaded_to_{cand.backend_name}"),
                    )
                    return img
                if "window_minimized" in err.lower():
                    skipped_minimized = True
                    self._log_probe(f"{cand.backend_name} skipped: window_minimized")
                    continue
                self._unhealthy.add(idx)
                self._log_probe(f"{cand.backend_name} failed: {err}")

            trail = "; ".join(self.probe_log[-8:]) if self.probe_log else "no candidates succeeded"
            raise CaptureError(f"All capture candidates failed ({trail})")

    def reconnect(self) -> None:
        with self._lock:
            self._unhealthy.clear()
            if self._active_idx is not None:
                try:
                    self._candidates[self._active_idx].reconnect()
                except Exception:
                    pass
            self._active_idx = None
            self._last_display_backend = ""

    def close(self) -> None:
        with self._lock:
            self._active_idx = None
            for cand in self._candidates:
                try:
                    cand.close()
                except Exception:
                    pass


def _build_auto_candidates(
    device: EmulatorDevice,
    *,
    adb_cap: AdbScreencapCapture | None,
    include_adb: bool,
) -> tuple[list[CaptureBackend], list[str]]:
    candidates: list[CaptureBackend] = []
    skipped: list[str] = []

    if device.kind == "ldplayer":
        dims = parse_display_size(device.size)
        pid = int(device.vbox_pid or device.player_pid or 0)
        if device.ldplayer_opengl_dll and dims is not None and pid > 0:
            candidates.append(
                LdOpenGlCaptureBackend(
                    device.ldplayer_opengl_dll,
                    index=device.index or 0,
                    pid=pid,
                    width=dims[0],
                    height=dims[1],
                )
            )
        else:
            skipped.append("ldopengl skipped: missing dll/dims/pid")
        if device.top_hwnd and is_wgc_supported():
            candidates.append(
                WgcCapture(
                    device.top_hwnd,
                    render_hwnd=device.render_hwnd,
                    render_hwnd_finder=find_ldplayer_render_hwnd,
                )
            )
        else:
            skipped.append("wgc skipped: unsupported or no top_hwnd")
        if device.top_hwnd or device.render_hwnd:
            candidates.append(
                LdPlayerCapture(
                    top_hwnd=device.top_hwnd,
                    render_hwnd=device.render_hwnd,
                    adb_fallback=None,
                )
            )
        if include_adb and adb_cap is not None:
            candidates.append(adb_cap)
        return (candidates, skipped)

    if device.kind == "mumu":
        if device.mumu_ipc_dll or device.mumu_install_dir:
            candidates.append(
                MuMuIpcCapture(
                    install_dir=device.mumu_install_dir,
                    instance_index=device.index or 0,
                    dll_path=device.mumu_ipc_dll,
                    adb_fallback=None,
                    connect_dirs=device.mumu_connect_dirs,
                )
            )
        if device.top_hwnd and is_wgc_supported():
            candidates.append(
                WgcCapture(
                    device.top_hwnd,
                    render_hwnd=device.render_hwnd,
                    render_hwnd_finder=find_mumu_render_hwnd,
                )
            )
        else:
            skipped.append("wgc skipped: unsupported or no top_hwnd")
        if device.top_hwnd or device.render_hwnd:
            candidates.append(
                LdPlayerCapture(
                    top_hwnd=device.top_hwnd,
                    render_hwnd=device.render_hwnd,
                    adb_fallback=None,
                    render_hwnd_finder=find_mumu_render_hwnd,
                )
            )
        if include_adb and adb_cap is not None:
            candidates.append(adb_cap)
        return (candidates, skipped)

    # Generic emulator / ADB device
    if device.top_hwnd and is_wgc_supported():
        candidates.append(WgcCapture(device.top_hwnd, render_hwnd=device.render_hwnd))
    if include_adb and adb_cap is not None:
        candidates.append(adb_cap)
    return (candidates, skipped)


def create_capture_backend(
    device: EmulatorDevice,
    backend: str = "auto",
    adb_path: str | None = None,
    allow_adb_fallback: bool | None = None,
) -> CaptureBackend:
    """Instantiate a capture backend (``auto | ldopengl | wgc | ldplayer | mumu_ipc | adb``).

    - When ``backend="auto"`` and ``allow_adb_fallback`` is ``None`` (or ``True``),
      returns :class:`AutoProbingCapture` with the full 4-tier cascade including fast
      ADB raw fallback if ``device.adb_serial`` exists.
    - When ``allow_adb_fallback=False`` is explicitly passed on single backends
      (``ldplayer``, ``mumu_ipc``, ``wgc``, ``ldopengl``) — or on ``auto`` — ADB is
      excluded strictly.
    """
    mode = backend.strip().lower()
    if mode not in ("auto", "ldopengl", "wgc", "ldplayer", "mumu_ipc", "adb"):
        raise ValueError(
            f"Unsupported capture backend {backend!r}; expected auto|ldopengl|wgc|ldplayer|mumu_ipc|adb."
        )

    adb_cap = AdbScreencapCapture(device.adb_serial, adb_path=adb_path) if device.adb_serial else None
    explicit_fallback = adb_cap if (allow_adb_fallback is True) else None

    if mode == "adb":
        if adb_cap is None:
            raise CaptureError(f"Device {device.device_id} has no ADB serial for pure ADB capture.")
        return adb_cap

    if mode == "ldopengl":
        dims = parse_display_size(device.size) or (0, 0)
        pid = int(device.vbox_pid or device.player_pid or 0)
        return LdOpenGlCaptureBackend(
            device.ldplayer_opengl_dll,
            index=device.index or 0,
            pid=pid,
            width=dims[0],
            height=dims[1],
            adb_fallback=explicit_fallback,
        )

    if mode == "wgc":
        finder = find_mumu_render_hwnd if device.kind == "mumu" else find_ldplayer_render_hwnd
        return WgcCapture(
            device.top_hwnd or 0,
            render_hwnd=device.render_hwnd,
            render_hwnd_finder=finder,
            adb_fallback=explicit_fallback,
        )

    if mode == "ldplayer":
        return LdPlayerCapture(
            top_hwnd=device.top_hwnd,
            render_hwnd=device.render_hwnd,
            adb_fallback=explicit_fallback,
        )

    if mode == "mumu_ipc":
        return MuMuIpcCapture(
            install_dir=device.mumu_install_dir,
            instance_index=device.index or 0,
            dll_path=device.mumu_ipc_dll,
            adb_fallback=explicit_fallback,
            connect_dirs=device.mumu_connect_dirs,
        )

    # mode == "auto": full universal 4-tier cascade (omitting ADB only when allow_adb_fallback is False)
    include_adb = allow_adb_fallback is not False
    candidates, skipped = _build_auto_candidates(device, adb_cap=adb_cap, include_adb=include_adb)
    if not candidates:
        raise CaptureError(f"Device {device.device_id} cannot capture without HWND, IPC DLL, or ADB.")
    return AutoProbingCapture(candidates, top_hwnd=device.top_hwnd or 0, initial_skipped=skipped)


@dataclass(frozen=True)
class FramePacket:
    """Monotonically sequenced captured frame paired with its :class:`ContentRect`."""

    seq: int
    timestamp: float
    canvas: Image.Image
    rect: ContentRect
    raw_size: tuple[int, int]
    is_black: bool = False


class PersistentCaptureSession:
    """Long-lived dual-FPS capture session for LDPlayer 9, MuMu 12, or explicit generic ADB.

    Features:
    - Reuses one capture backend handle across all scans (zero repeated ``LoadLibrary``).
    - Supports two FPS modes: ``idle`` (3~5 FPS for Auto-Watch) and ``burst`` (30~60 FPS
      for ``FastTurnScanner`` tab switching).
    - Assigns strictly monotonic ``frame_seq`` and ``time.monotonic()`` timestamps.
    - Tracks consecutive black/invalid frames: after ``max_black_frames`` (default 3),
      attempts ``backend.reconnect()``; if still failing, raises an explicit
      :class:`CaptureError` and flags ``needs_window_restore`` without silently falling
      back to slow ``adb screencap``.
    """

    MODE_IDLE = "idle"
    MODE_BURST = "burst"

    def __init__(
        self,
        backend: CaptureBackend,
        *,
        idle_fps: float = IDLE_FPS_DEFAULT,
        burst_fps: float = BURST_FPS_DEFAULT,
        max_black_frames: int = DEFAULT_BLACK_RECONNECT_THRESHOLD,
        on_frame: Callable[[FramePacket], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        register_atexit: bool = True,
    ) -> None:
        self.backend = backend
        self.idle_fps = max(IDLE_FPS_RANGE[0], min(IDLE_FPS_RANGE[1], float(idle_fps)))
        self.burst_fps = max(BURST_FPS_RANGE[0], min(BURST_FPS_RANGE[1], float(burst_fps)))
        self.max_black_frames = max(1, int(max_black_frames))
        self._on_frame = on_frame
        self._on_error = on_error

        self._mode: str = self.MODE_IDLE
        self._active_fps: float = self.idle_fps
        self._aligner: AnchorAlign | None = None

        self._cond = threading.Condition()
        self._grab_lock = threading.Lock()
        self._mode_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

        self._seq: int = 0
        self._latest: FramePacket | None = None
        self._consecutive_black: int = 0
        self.reconnect_attempts: int = 0
        self.needs_window_restore: bool = False
        self.last_error: str = ""
        self._error_notified: bool = False
        self._error_backoff_s: float = 1.5

        self._atexit_cb: Callable[[], None] | None = None
        if register_atexit:
            ref = weakref.ref(self)

            def _cleanup() -> None:
                obj = ref()
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass

            self._atexit_cb = _cleanup
            atexit.register(_cleanup)

    @classmethod
    def from_device(
        cls,
        device: EmulatorDevice,
        backend: str = "auto",
        adb_path: str | None = None,
        allow_adb_fallback: bool | None = None,
        **kwargs: Any,
    ) -> "PersistentCaptureSession":
        """Create a persistent session (``auto`` enables the full 4-tier cascade)."""
        cap = create_capture_backend(
            device=device,
            backend=backend,
            adb_path=adb_path,
            allow_adb_fallback=allow_adb_fallback,
        )
        return cls(backend=cap, **kwargs)

    @property
    def backend_name(self) -> str:
        return self.backend.backend_name

    @property
    def active_backend_name(self) -> str:
        return str(getattr(self.backend, "active_backend_name", self.backend.backend_name))

    @property
    def is_degraded(self) -> bool:
        return bool(getattr(self.backend, "is_degraded", self.backend.last_used_fallback))

    @property
    def probe_summary(self) -> str:
        log = getattr(self.backend, "probe_log", None)
        return " | ".join(log) if log else ""

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def target_fps(self) -> float:
        return self._active_fps

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def latest_seq(self) -> int:
        with self._cond:
            return self._seq

    @property
    def latest_frame(self) -> FramePacket | None:
        with self._cond:
            return self._latest

    @property
    def last_rect(self) -> ContentRect | None:
        with self._cond:
            if self._latest is not None:
                return self._latest.rect
            return self._aligner.last_rect if self._aligner is not None else None

    def set_mode(self, mode: str, fps: float | None = None) -> None:
        """Switch between ``idle`` (3~5 FPS) and ``burst`` (30~60 FPS) immediately."""
        norm = mode.strip().lower()
        if norm == self.MODE_IDLE:
            target = self.idle_fps if fps is None else max(IDLE_FPS_RANGE[0], min(IDLE_FPS_RANGE[1], float(fps)))
        elif norm == self.MODE_BURST:
            target = self.burst_fps if fps is None else max(BURST_FPS_RANGE[0], min(BURST_FPS_RANGE[1], float(fps)))
        else:
            raise ValueError(f"Unsupported capture mode {mode!r}; expected 'idle' or 'burst'.")
        self._mode = norm
        self._active_fps = target
        self._mode_event.set()

    @contextmanager
    def burst_mode(self, fps: float | None = None) -> Iterator[None]:
        """Temporarily switch session capture rate to burst (30~60 FPS) and restore on exit."""
        prev_mode = self._mode
        prev_fps = self._active_fps
        self.set_mode(self.MODE_BURST, fps=fps)
        try:
            yield
        finally:
            self._mode = prev_mode
            self._active_fps = prev_fps
            self._mode_event.set()

    def _build_unrecovered_error(self, reason: str) -> str:
        active = self.active_backend_name or self.backend_name
        trail = f" [{self.probe_summary}]" if self.probe_summary else ""
        return (
            f"{active} 捕获异常（{reason}），自动重连/切换后仍未恢复{trail}。"
            "请确认模拟器窗口未最小化且游戏画面可见，或在设置中切换捕获后端。"
        )

    def _emit_error_once(self, msg: str) -> None:
        self.last_error = msg
        if self._on_error is not None and not self._error_notified:
            self._error_notified = True
            self._on_error(msg)

    def _record_valid_frame(self, raw: Image.Image) -> FramePacket:
        if self._aligner is None:
            self._aligner = _make_anchor_align(target_size=CANVAS_SIZE)
        try:
            aligned = self._aligner.align(raw, validate_aspect=True)
        except ValueError as exc:
            raise CaptureError(str(exc)) from exc
        self.backend.last_raw_size = raw.size
        self.backend.last_content_rect = aligned.rect
        self._consecutive_black = 0
        self.needs_window_restore = False
        self.last_error = ""
        self._error_notified = False
        with self._cond:
            self._seq += 1
            pkt = FramePacket(
                seq=self._seq,
                timestamp=time.monotonic(),
                canvas=aligned.canvas,
                rect=aligned.rect,
                raw_size=raw.size,
                is_black=False,
            )
            self._latest = pkt
            self._cond.notify_all()
        if self._on_frame is not None:
            try:
                self._on_frame(pkt)
            except Exception:
                pass
        return pkt

    def _try_reconnect(self) -> None:
        self.reconnect_attempts += 1
        try:
            self.backend.reconnect()
        except Exception:
            pass

    def _grab_once_internal(self, *, raise_on_transient_black: bool) -> FramePacket | None:
        with self._grab_lock:
            if self._closed:
                raise CaptureError("Capture session is closed.")
            try:
                raw = self.backend.grab_raw()
            except Exception as exc:
                self._consecutive_black += 1
                if self._consecutive_black >= self.max_black_frames:
                    self._try_reconnect()
                    try:
                        raw = self.backend.grab_raw()
                    except Exception as retry_exc:
                        msg = self._build_unrecovered_error(f"连续 {self._consecutive_black} 次抓取失败: {retry_exc}")
                        self.needs_window_restore = True
                        self._emit_error_once(msg)
                        raise CaptureError(msg) from retry_exc
                    if not is_black_or_invalid_frame(raw):
                        return self._record_valid_frame(raw)
                    msg = self._build_unrecovered_error(f"连续 {self._consecutive_black} 帧黑屏")
                    self.needs_window_restore = True
                    self._emit_error_once(msg)
                    raise CaptureError(msg)
                msg = f"{self.backend_name} 抓取失败（{self._consecutive_black}/{self.max_black_frames}）: {exc}"
                self.last_error = msg
                if raise_on_transient_black:
                    raise CaptureError(msg) from exc
                return None

            if is_black_or_invalid_frame(raw):
                self._consecutive_black += 1
                if self._consecutive_black >= self.max_black_frames:
                    self._try_reconnect()
                    try:
                        retry_raw = self.backend.grab_raw()
                    except Exception as retry_exc:
                        msg = self._build_unrecovered_error(f"连续 {self._consecutive_black} 帧黑屏后重连失败: {retry_exc}")
                        self.needs_window_restore = True
                        self._emit_error_once(msg)
                        raise CaptureError(msg) from retry_exc
                    if not is_black_or_invalid_frame(retry_raw):
                        return self._record_valid_frame(retry_raw)
                    msg = self._build_unrecovered_error(f"连续 {self._consecutive_black} 帧黑屏")
                    self.needs_window_restore = True
                    self._emit_error_once(msg)
                    raise CaptureError(msg)
                msg = f"{self.backend_name} 返回黑屏帧（{self._consecutive_black}/{self.max_black_frames}）。"
                self.last_error = msg
                if raise_on_transient_black:
                    raise CaptureError(msg)
                return None

            return self._record_valid_frame(raw)

    def capture_now(self) -> FramePacket:
        """Synchronously capture one aligned frame using the held backend handle."""
        pkt = self._grab_once_internal(raise_on_transient_black=True)
        if pkt is None:
            raise CaptureError(self.last_error or f"{self.backend_name} returned no frame.")
        return pkt

    def grab(self) -> Image.Image:
        """Convenience wrapper returning a fresh ``720x1280`` RGB ``PIL.Image``."""
        return self.capture_now().canvas

    def wait_for_frame(self, after_seq: int, timeout_s: float = 0.45) -> FramePacket | None:
        """Wait for a frame with ``seq > after_seq`` up to ``timeout_s`` seconds."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        if not self.is_running:
            while True:
                min_period = 1.0 / max(1.0, self._active_fps)
                with self._cond:
                    last_ts = self._latest.timestamp if self._latest is not None else None
                if last_ts is not None:
                    next_due = last_ts + min_period
                    sleep_for = next_due - time.monotonic()
                    if sleep_for > 0.0:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            return None
                        time.sleep(min(sleep_for, rem))
                pkt = self._grab_once_internal(raise_on_transient_black=False)
                if pkt is not None and pkt.seq > after_seq:
                    return pkt
                if self.needs_window_restore:
                    raise CaptureError(self.last_error)
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                time.sleep(min(min_period, rem))

        with self._cond:
            while self._seq <= after_seq and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            if self._seq > after_seq and self._latest is not None:
                return self._latest
            return None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                self._grab_once_internal(raise_on_transient_black=False)
            except CaptureError as exc:
                # Surface non-black CaptureErrors (e.g. align() non-9:16 resize) once without spam.
                self._emit_error_once(str(exc))
                backoff = self._error_backoff_s if self.needs_window_restore else 0.5
                self._mode_event.wait(timeout=backoff)
                self._mode_event.clear()
                continue
            period = 1.0 / max(1.0, self._active_fps)
            elapsed = time.monotonic() - t0
            wait_s = max(0.0, period - elapsed)
            if wait_s > 0.0:
                self._mode_event.wait(timeout=wait_s)
            self._mode_event.clear()

    def start(self) -> None:
        """Start the background capture pump thread if not already running."""
        if self._closed:
            raise CaptureError("Cannot start a closed PersistentCaptureSession.")
        if self.is_running:
            return
        self._stop_event.clear()
        self._mode_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"capture-session-{self.backend_name}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        """Stop the background capture pump thread without closing the backend handle."""
        self._stop_event.set()
        self._mode_event.set()
        with self._cond:
            self._cond.notify_all()
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout_s)

    def close(self) -> None:
        """Stop background capture and release the underlying capture backend handle."""
        if self._closed:
            return
        self._closed = True
        self.stop()
        if self._atexit_cb is not None:
            try:
                atexit.unregister(self._atexit_cb)
            except Exception:
                pass
            self._atexit_cb = None
        with self._grab_lock:
            try:
                self.backend.close()
            except Exception:
                pass

    def __enter__(self) -> "PersistentCaptureSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
