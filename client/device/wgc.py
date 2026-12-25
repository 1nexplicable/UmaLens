"""Pure-ctypes Windows Graphics Capture (WGC) window capture (Win10 1903+ / Win11).

Zero third-party dependencies beyond stdlib ``ctypes`` and ``Pillow``.
Captures a top-level HWND via ``IGraphicsCaptureItemInterop::CreateForWindow`` and
``IDirect3D11CaptureFramePoolStatics2::CreateFreeThreaded`` (no DispatcherQueue
required on worker threads), copies frames via a CPU-readable D3D11 staging texture,
handles arbitrary ``RowPitch`` strides, and crops the client region of a child render
HWND using ``DWMWA_EXTENDED_FRAME_BOUNDS`` with DPI-ratio scaling.

Read-only screen capture only.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from ctypes import wintypes
from typing import Callable

from PIL import Image

# HRESULT helpers
_S_OK = 0
_S_FALSE = 1
_RPC_E_CHANGED_MODE = 0x80010106

# Win32 / DWM / D3D11 / DXGI constants
_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_D3D_DRIVER_TYPE_HARDWARE = 1
_D3D_DRIVER_TYPE_WARP = 5
_D3D11_SDK_VERSION = 7
_D3D11_CREATE_DEVICE_BGRA_SUPPORT = 0x20
_D3D11_USAGE_STAGING = 3
_D3D11_CPU_ACCESS_READ = 0x20000
_D3D11_MAP_READ = 1
_DXGI_FORMAT_B8G8R8A8_UNORM = 87
_RO_INIT_MULTITHREADED = 1


class WgcError(RuntimeError):
    """Raised when Windows Graphics Capture is unavailable or fails."""


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, text: str) -> "_GUID":
        import uuid

        u = uuid.UUID(text)
        data4 = (ctypes.c_ubyte * 8)(*u.bytes[8:])
        return cls(u.time_low, u.time_mid, u.time_hi_version, data4)


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_long),
        ("y", ctypes.c_long),
    ]


class _DXGI_SAMPLE_DESC(ctypes.Structure):
    _fields_ = [
        ("Count", wintypes.UINT),
        ("Quality", wintypes.UINT),
    ]


class _D3D11_TEXTURE2D_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", wintypes.UINT),
        ("Height", wintypes.UINT),
        ("MipLevels", wintypes.UINT),
        ("ArraySize", wintypes.UINT),
        ("Format", wintypes.UINT),
        ("SampleDesc", _DXGI_SAMPLE_DESC),
        ("Usage", wintypes.UINT),
        ("BindFlags", wintypes.UINT),
        ("CPUAccessFlags", wintypes.UINT),
        ("MiscFlags", wintypes.UINT),
    ]


class _D3D11_MAPPED_SUBRESOURCE(ctypes.Structure):
    _fields_ = [
        ("pData", ctypes.c_void_p),
        ("RowPitch", wintypes.UINT),
        ("DepthPitch", wintypes.UINT),
    ]


class _SIZE_INT32(ctypes.Structure):
    _fields_ = [
        ("Width", ctypes.c_int32),
        ("Height", ctypes.c_int32),
    ]


# WinRT / COM IIDs
_IID_IDXGIDevice = _GUID.from_str("54ec77fa-1377-44e6-8c32-88fd5f44c84c")
_IID_ID3D11Texture2D = _GUID.from_str("6f15aaf2-d208-4e89-9ab4-489535d34f9c")
_IID_IGraphicsCaptureItemInterop = _GUID.from_str("3628e81b-3cac-4c60-b7f4-23ce0e0c3356")
_IID_IGraphicsCaptureItem = _GUID.from_str("79c3f95b-31f7-4ec2-a464-632ef5d30760")
_IID_IGraphicsCaptureSessionStatics = _GUID.from_str("2224a540-5974-49aa-b232-0882536f4cb5")
_IID_IGraphicsCaptureSession3 = _GUID.from_str("f2cdd966-22ae-5ea1-9596-3a289344c3be")
_IID_IDirect3D11CaptureFramePoolStatics2 = _GUID.from_str("589b103f-6bbc-5df5-a991-02e28b3b66d5")
_IID_IDirect3DDxgiInterfaceAccess = _GUID.from_str("a9b3d012-3df2-4ee3-b8d1-8695f457d3c1")
_IID_IClosable = _GUID.from_str("30d5a829-7fa4-4026-83bb-d75bae4ea99e")


def _pack_size_int32(width: int, height: int) -> ctypes.c_uint64:
    """Pack WinRT ``SizeInt32`` (8 bytes) into a single register value for x64 ABI safety."""
    return ctypes.c_uint64((int(width) & 0xFFFFFFFF) | ((int(height) & 0xFFFFFFFF) << 32))


def _vtable_fn(ptr: ctypes.c_void_p, index: int, restype: object, *argtypes: object):
    """Fetch a COM vtable slot callable bound to ``ptr``."""
    vtable = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn_type = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return fn_type(vtable[index])


def _com_release(ptr: ctypes.c_void_p | None) -> None:
    if not ptr or not ptr.value:
        return
    try:
        release = _vtable_fn(ptr, 2, wintypes.ULONG)
        release(ptr)
    except Exception:
        pass


def _com_query_interface(ptr: ctypes.c_void_p, iid: _GUID) -> ctypes.c_void_p | None:
    qi = _vtable_fn(ptr, 0, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
    out = ctypes.c_void_p()
    hr = qi(ptr, ctypes.byref(iid), ctypes.byref(out))
    if hr < 0 or not out.value:
        return None
    return out


def _winrt_close(ptr: ctypes.c_void_p | None) -> None:
    if not ptr or not ptr.value:
        return
    closable = _com_query_interface(ptr, _IID_IClosable)
    if closable is not None:
        try:
            close_fn = _vtable_fn(closable, 6, ctypes.c_long)
            close_fn(closable)
        except Exception:
            pass
        finally:
            _com_release(closable)


def _create_hstring(combase: ctypes.WinDLL, text: str) -> ctypes.c_void_p:
    hstr = ctypes.c_void_p()
    hr = combase.WindowsCreateString(text, len(text), ctypes.byref(hstr))
    if hr < 0 or not hstr.value:
        raise WgcError(f"WindowsCreateString failed for {text!r}: hr=0x{hr & 0xFFFFFFFF:08X}")
    return hstr


def _ro_get_activation_factory(combase: ctypes.WinDLL, class_name: str, iid: _GUID) -> ctypes.c_void_p:
    hstr = _create_hstring(combase, class_name)
    try:
        out = ctypes.c_void_p()
        hr = combase.RoGetActivationFactory(hstr, ctypes.byref(iid), ctypes.byref(out))
        if hr < 0 or not out.value:
            raise WgcError(
                f"RoGetActivationFactory failed for {class_name}: hr=0x{hr & 0xFFFFFFFF:08X}"
            )
        return out
    finally:
        combase.WindowsDeleteString(hstr)


def _setup_winrt_dlls() -> tuple[ctypes.WinDLL, ctypes.WinDLL, ctypes.WinDLL]:
    combase = ctypes.WinDLL("combase", use_last_error=True)
    combase.RoInitialize.argtypes = [ctypes.c_int]
    combase.RoInitialize.restype = ctypes.c_long
    combase.RoUninitialize.argtypes = []
    combase.RoUninitialize.restype = None
    combase.WindowsCreateString.argtypes = [wintypes.LPCWSTR, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)]
    combase.WindowsCreateString.restype = ctypes.c_long
    combase.WindowsDeleteString.argtypes = [ctypes.c_void_p]
    combase.WindowsDeleteString.restype = ctypes.c_long
    combase.RoGetActivationFactory.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_GUID),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    combase.RoGetActivationFactory.restype = ctypes.c_long

    d3d11 = ctypes.WinDLL("d3d11", use_last_error=True)
    d3d11.D3D11CreateDevice.argtypes = [
        ctypes.c_void_p,
        wintypes.UINT,
        ctypes.c_void_p,
        wintypes.UINT,
        ctypes.c_void_p,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.UINT),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    d3d11.D3D11CreateDevice.restype = ctypes.c_long
    d3d11.CreateDirect3D11DeviceFromDXGIDevice.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    d3d11.CreateDirect3D11DeviceFromDXGIDevice.restype = ctypes.c_long
    return combase, d3d11, ctypes.WinDLL("user32", use_last_error=True)


def is_wgc_supported() -> bool:
    """Return True if Windows Graphics Capture is supported on this host (Win10 1903+ / Win11)."""
    if os.name != "nt":
        return False
    try:
        winver = sys.getwindowsversion()
    except AttributeError:
        return False
    if winver.major < 10 or (winver.major == 10 and winver.build < 18362):
        return False
    try:
        combase, _d3d11, _user32 = _setup_winrt_dlls()
    except OSError:
        return False

    ro_inited = False
    statics: ctypes.c_void_p | None = None
    try:
        hr_init = combase.RoInitialize(_RO_INIT_MULTITHREADED)
        if hr_init in (_S_OK, _S_FALSE):
            ro_inited = True
        elif (hr_init & 0xFFFFFFFF) != _RPC_E_CHANGED_MODE and hr_init < 0:
            return False

        statics = _ro_get_activation_factory(
            combase,
            "Windows.Graphics.Capture.GraphicsCaptureSession",
            _IID_IGraphicsCaptureSessionStatics,
        )
        is_supported_fn = _vtable_fn(statics, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_ubyte))
        supported = ctypes.c_ubyte(0)
        hr = is_supported_fn(statics, ctypes.byref(supported))
        return hr >= 0 and bool(supported.value)
    except Exception:
        return False
    finally:
        _com_release(statics)
        if ro_inited:
            try:
                combase.RoUninitialize()
            except Exception:
                pass


def compute_child_crop_from_rects(
    top_rect: tuple[int, int, int, int],
    child_client_rect: tuple[int, int, int, int],
    frame_size: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Pure math helper computing child client crop ``(x0, y0, x1, y1)`` inside a WGC top-window frame.

    Scales linearly by ``frame_size / top_rect_size`` so mixed-DPI monitors and virtualized
    window bounds map accurately into pixel coordinates.
    """
    tx0, ty0, tx1, ty1 = (int(v) for v in top_rect)
    cx0, cy0, cx1, cy1 = (int(v) for v in child_client_rect)
    fw, fh = int(frame_size[0]), int(frame_size[1])
    tw = tx1 - tx0
    th = ty1 - ty0
    if tw <= 0 or th <= 0 or fw <= 0 or fh <= 0:
        return None
    sx = float(fw) / float(tw)
    sy = float(fh) / float(th)
    x0 = max(0, min(fw, int(round((cx0 - tx0) * sx))))
    y0 = max(0, min(fh, int(round((cy0 - ty0) * sy))))
    x1 = max(0, min(fw, int(round((cx1 - tx0) * sx))))
    y1 = max(0, min(fh, int(round((cy1 - ty0) * sy))))
    if (x1 - x0) < 16 or (y1 - y0) < 16:
        return None
    return (x0, y0, x1, y1)


def _get_top_window_bounds(hwnd: int) -> tuple[int, int, int, int] | None:
    if os.name != "nt" or hwnd <= 0:
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    rect = _RECT()
    try:
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        dwmapi.DwmGetWindowAttribute.argtypes = [
            wintypes.HWND,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            _DWMWA_EXTENDED_FRAME_BOUNDS,
            ctypes.byref(rect),
            ctypes.sizeof(rect),
        )
        if hr >= 0 and (rect.right - rect.left) > 0 and (rect.bottom - rect.top) > 0:
            return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    except OSError:
        pass
    if user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
        return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    return None


def _get_client_screen_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    if os.name != "nt" or hwnd <= 0:
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(_POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    if not user32.IsWindow(wintypes.HWND(hwnd)):
        return None
    crect = _RECT()
    if not user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(crect)):
        return None
    if (crect.right - crect.left) <= 0 or (crect.bottom - crect.top) <= 0:
        return None
    tl = _POINT(crect.left, crect.top)
    br = _POINT(crect.right, crect.bottom)
    if not user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(tl)):
        return None
    if not user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(br)):
        return None
    return (int(tl.x), int(tl.y), int(br.x), int(br.y))


def compute_child_crop_in_top_window(
    top_hwnd: int,
    render_hwnd: int | None,
    frame_size: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Return ``(x0, y0, x1, y1)`` crop box of ``render_hwnd`` client area inside ``top_hwnd`` WGC frame."""
    if os.name != "nt" or top_hwnd <= 0 or render_hwnd is None or render_hwnd <= 0:
        return None
    top_rect = _get_top_window_bounds(top_hwnd)
    child_rect = _get_client_screen_rect(render_hwnd)
    if top_rect is None or child_rect is None:
        return None
    return compute_child_crop_from_rects(top_rect, child_rect, frame_size)


class WgcWindowCapture:
    """Stateful free-threaded Windows Graphics Capture session for a top-level HWND."""

    def __init__(
        self,
        top_hwnd: int,
        render_hwnd: int | None = None,
        render_hwnd_finder: Callable[[int], int | None] | None = None,
    ) -> None:
        self.top_hwnd = int(top_hwnd)
        self.render_hwnd = int(render_hwnd) if render_hwnd else None
        self._render_hwnd_finder = render_hwnd_finder
        self._lock = threading.RLock()

        self._combase: ctypes.WinDLL | None = None
        self._d3d11: ctypes.WinDLL | None = None
        self._user32: ctypes.WinDLL | None = None
        self._ro_inited_thread: int | None = None

        self._d3d_device: ctypes.c_void_p | None = None
        self._d3d_context: ctypes.c_void_p | None = None
        self._winrt_device: ctypes.c_void_p | None = None
        self._item: ctypes.c_void_p | None = None
        self._frame_pool: ctypes.c_void_p | None = None
        self._session: ctypes.c_void_p | None = None
        self._staging_tex: ctypes.c_void_p | None = None
        self._staging_size: tuple[int, int] = (0, 0)
        self._pool_size: tuple[int, int] = (0, 0)
        self._last_img: Image.Image | None = None
        self._closed = False

    def _ensure_initialized(self) -> None:
        if self._session is not None:
            return
        if os.name != "nt":
            raise WgcError("Windows Graphics Capture is only supported on Windows.")
        if self.top_hwnd <= 0:
            raise WgcError(f"Invalid top_hwnd for WGC: {self.top_hwnd}")

        combase, d3d11, user32 = _setup_winrt_dlls()
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        if not user32.IsWindow(wintypes.HWND(self.top_hwnd)):
            raise WgcError(f"Target top window does not exist: hwnd={self.top_hwnd}")
        if user32.IsIconic(wintypes.HWND(self.top_hwnd)):
            raise WgcError(f"Target window is minimized (window_minimized): hwnd={self.top_hwnd}")

        self._combase = combase
        self._d3d11 = d3d11
        self._user32 = user32

        hr_init = combase.RoInitialize(_RO_INIT_MULTITHREADED)
        if hr_init in (_S_OK, _S_FALSE):
            self._ro_inited_thread = threading.get_ident()
        elif (hr_init & 0xFFFFFFFF) != _RPC_E_CHANGED_MODE and hr_init < 0:
            raise WgcError(f"RoInitialize failed: hr=0x{hr_init & 0xFFFFFFFF:08X}")

        try:
            # 1) Create D3D11 device (hardware first, WARP fallback) with BGRA support.
            d3d_device = ctypes.c_void_p()
            d3d_context = ctypes.c_void_p()
            feature_level = wintypes.UINT(0)
            hr = -1
            for driver in (_D3D_DRIVER_TYPE_HARDWARE, _D3D_DRIVER_TYPE_WARP):
                hr = d3d11.D3D11CreateDevice(
                    None,
                    driver,
                    None,
                    _D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    0,
                    _D3D11_SDK_VERSION,
                    ctypes.byref(d3d_device),
                    ctypes.byref(feature_level),
                    ctypes.byref(d3d_context),
                )
                if hr >= 0 and d3d_device.value and d3d_context.value:
                    break
            if hr < 0 or not d3d_device.value or not d3d_context.value:
                raise WgcError(f"D3D11CreateDevice failed: hr=0x{hr & 0xFFFFFFFF:08X}")
            self._d3d_device = d3d_device
            self._d3d_context = d3d_context

            # 2) Wrap IDXGIDevice into WinRT IDirect3DDevice.
            dxgi_dev = _com_query_interface(d3d_device, _IID_IDXGIDevice)
            if dxgi_dev is None:
                raise WgcError("ID3D11Device does not expose IDXGIDevice.")
            winrt_dev = ctypes.c_void_p()
            try:
                hr = d3d11.CreateDirect3D11DeviceFromDXGIDevice(dxgi_dev, ctypes.byref(winrt_dev))
            finally:
                _com_release(dxgi_dev)
            if hr < 0 or not winrt_dev.value:
                raise WgcError(f"CreateDirect3D11DeviceFromDXGIDevice failed: hr=0x{hr & 0xFFFFFFFF:08X}")
            self._winrt_device = winrt_dev

            # 3) Create GraphicsCaptureItem for top_hwnd (WinRT rejects child HWNDs).
            interop = _ro_get_activation_factory(
                combase,
                "Windows.Graphics.Capture.GraphicsCaptureItem",
                _IID_IGraphicsCaptureItemInterop,
            )
            item = ctypes.c_void_p()
            try:
                create_for_window = _vtable_fn(
                    interop,
                    3,
                    ctypes.c_long,
                    wintypes.HWND,
                    ctypes.POINTER(_GUID),
                    ctypes.POINTER(ctypes.c_void_p),
                )
                hr = create_for_window(
                    interop,
                    wintypes.HWND(self.top_hwnd),
                    ctypes.byref(_IID_IGraphicsCaptureItem),
                    ctypes.byref(item),
                )
            finally:
                _com_release(interop)
            if hr < 0 or not item.value:
                raise WgcError(
                    f"IGraphicsCaptureItemInterop::CreateForWindow({self.top_hwnd}) failed: "
                    f"hr=0x{hr & 0xFFFFFFFF:08X}"
                )
            self._item = item

            item_size = _SIZE_INT32()
            get_size = _vtable_fn(item, 7, ctypes.c_long, ctypes.POINTER(_SIZE_INT32))
            hr = get_size(item, ctypes.byref(item_size))
            if hr < 0 or item_size.Width <= 0 or item_size.Height <= 0:
                raise WgcError(
                    f"Invalid WGC GraphicsCaptureItem size: {item_size.Width}x{item_size.Height} "
                    f"(hr=0x{hr & 0xFFFFFFFF:08X})"
                )
            self._pool_size = (int(item_size.Width), int(item_size.Height))

            # 4) Create free-threaded frame pool (no DispatcherQueue needed on worker threads).
            pool_statics = _ro_get_activation_factory(
                combase,
                "Windows.Graphics.Capture.Direct3D11CaptureFramePool",
                _IID_IDirect3D11CaptureFramePoolStatics2,
            )
            frame_pool = ctypes.c_void_p()
            try:
                create_free = _vtable_fn(
                    pool_statics,
                    6,
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_void_p),
                )
                hr = create_free(
                    pool_statics,
                    winrt_dev,
                    _DXGI_FORMAT_B8G8R8A8_UNORM,
                    2,
                    _pack_size_int32(self._pool_size[0], self._pool_size[1]),
                    ctypes.byref(frame_pool),
                )
            finally:
                _com_release(pool_statics)
            if hr < 0 or not frame_pool.value:
                raise WgcError(f"CreateFreeThreaded failed: hr=0x{hr & 0xFFFFFFFF:08X}")
            self._frame_pool = frame_pool

            # 5) Create capture session, optionally disable yellow border on Win10 21H1+ / Win11.
            session = ctypes.c_void_p()
            create_session = _vtable_fn(
                frame_pool,
                10,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )
            hr = create_session(frame_pool, item, ctypes.byref(session))
            if hr < 0 or not session.value:
                raise WgcError(f"CreateCaptureSession failed: hr=0x{hr & 0xFFFFFFFF:08X}")
            self._session = session

            session3 = _com_query_interface(session, _IID_IGraphicsCaptureSession3)
            if session3 is not None:
                try:
                    put_border = _vtable_fn(session3, 7, ctypes.c_long, ctypes.c_ubyte)
                    put_border(session3, ctypes.c_ubyte(0))
                except Exception:
                    pass
                finally:
                    _com_release(session3)

            start_capture = _vtable_fn(session, 6, ctypes.c_long)
            hr = start_capture(session)
            if hr < 0:
                raise WgcError(f"StartCapture failed: hr=0x{hr & 0xFFFFFFFF:08X}")
            self._closed = False
        except Exception:
            self._release_resources()
            raise

    def _ensure_staging_texture(self, width: int, height: int) -> ctypes.c_void_p:
        assert self._d3d_device is not None
        if self._staging_tex is not None and self._staging_size == (width, height):
            return self._staging_tex
        _com_release(self._staging_tex)
        self._staging_tex = None
        self._staging_size = (0, 0)

        desc = _D3D11_TEXTURE2D_DESC(
            Width=width,
            Height=height,
            MipLevels=1,
            ArraySize=1,
            Format=_DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc=_DXGI_SAMPLE_DESC(Count=1, Quality=0),
            Usage=_D3D11_USAGE_STAGING,
            BindFlags=0,
            CPUAccessFlags=_D3D11_CPU_ACCESS_READ,
            MiscFlags=0,
        )
        create_tex = _vtable_fn(
            self._d3d_device,
            5,
            ctypes.c_long,
            ctypes.POINTER(_D3D11_TEXTURE2D_DESC),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )
        tex = ctypes.c_void_p()
        hr = create_tex(self._d3d_device, ctypes.byref(desc), None, ctypes.byref(tex))
        if hr < 0 or not tex.value:
            raise WgcError(f"CreateTexture2D(staging {width}x{height}) failed: hr=0x{hr & 0xFFFFFFFF:08X}")
        self._staging_tex = tex
        self._staging_size = (width, height)
        return tex

    def _recreate_pool_if_resized(self, content_w: int, content_h: int) -> None:
        if self._frame_pool is None or self._winrt_device is None:
            return
        if content_w <= 0 or content_h <= 0 or (content_w, content_h) == self._pool_size:
            return
        recreate = _vtable_fn(
            self._frame_pool,
            6,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint64,
        )
        hr = recreate(
            self._frame_pool,
            self._winrt_device,
            _DXGI_FORMAT_B8G8R8A8_UNORM,
            2,
            _pack_size_int32(content_w, content_h),
        )
        if hr >= 0:
            self._pool_size = (content_w, content_h)

    def _try_get_next_frame(self) -> ctypes.c_void_p | None:
        if self._frame_pool is None:
            return None
        try_next = _vtable_fn(self._frame_pool, 7, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))
        frame = ctypes.c_void_p()
        hr = try_next(self._frame_pool, ctypes.byref(frame))
        if hr < 0 or not frame.value:
            return None
        return frame

    def _read_frame_rgb(self, frame: ctypes.c_void_p) -> tuple[Image.Image, bool]:
        assert self._d3d_context is not None
        content_size = _SIZE_INT32()
        get_content_size = _vtable_fn(frame, 8, ctypes.c_long, ctypes.POINTER(_SIZE_INT32))
        hr = get_content_size(frame, ctypes.byref(content_size))
        if hr < 0:
            raise WgcError(f"get_ContentSize failed: hr=0x{hr & 0xFFFFFFFF:08X}")
        cw, ch = int(content_size.Width), int(content_size.Height)

        surface = ctypes.c_void_p()
        get_surface = _vtable_fn(frame, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))
        hr = get_surface(frame, ctypes.byref(surface))
        if hr < 0 or not surface.value:
            raise WgcError(f"get_Surface failed: hr=0x{hr & 0xFFFFFFFF:08X}")

        access: ctypes.c_void_p | None = None
        src_tex: ctypes.c_void_p | None = None
        mapped = _D3D11_MAPPED_SUBRESOURCE()
        staging: ctypes.c_void_p | None = None
        is_mapped = False
        try:
            access = _com_query_interface(surface, _IID_IDirect3DDxgiInterfaceAccess)
            if access is None:
                raise WgcError("Capture surface does not expose IDirect3DDxgiInterfaceAccess.")
            get_iface = _vtable_fn(
                access,
                3,
                ctypes.c_long,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            )
            src_tex = ctypes.c_void_p()
            hr = get_iface(access, ctypes.byref(_IID_ID3D11Texture2D), ctypes.byref(src_tex))
            if hr < 0 or not src_tex.value:
                raise WgcError(f"GetInterface(ID3D11Texture2D) failed: hr=0x{hr & 0xFFFFFFFF:08X}")

            src_desc = _D3D11_TEXTURE2D_DESC()
            get_desc = _vtable_fn(src_tex, 10, None, ctypes.POINTER(_D3D11_TEXTURE2D_DESC))
            get_desc(src_tex, ctypes.byref(src_desc))
            tex_w, tex_h = int(src_desc.Width), int(src_desc.Height)
            if tex_w <= 0 or tex_h <= 0:
                raise WgcError(f"Invalid source D3D11 texture size: {tex_w}x{tex_h}")

            staging = self._ensure_staging_texture(tex_w, tex_h)
            copy_res = _vtable_fn(self._d3d_context, 47, None, ctypes.c_void_p, ctypes.c_void_p)
            copy_res(self._d3d_context, staging, src_tex)

            map_fn = _vtable_fn(
                self._d3d_context,
                14,
                ctypes.c_long,
                ctypes.c_void_p,
                wintypes.UINT,
                wintypes.UINT,
                wintypes.UINT,
                ctypes.POINTER(_D3D11_MAPPED_SUBRESOURCE),
            )
            hr = map_fn(self._d3d_context, staging, 0, _D3D11_MAP_READ, 0, ctypes.byref(mapped))
            if hr < 0 or not mapped.pData:
                raise WgcError(f"ID3D11DeviceContext::Map failed: hr=0x{hr & 0xFFFFFFFF:08X}")
            is_mapped = True

            row_pitch = int(mapped.RowPitch)
            if row_pitch < tex_w * 4:
                raise WgcError(f"Unexpected D3D11 RowPitch={row_pitch} for width={tex_w}")
            raw_bytes = ctypes.string_at(mapped.pData, row_pitch * tex_h)
            img = Image.frombytes("RGB", (tex_w, tex_h), raw_bytes, "raw", "BGRX", row_pitch, 1)

            resized = cw > 0 and ch > 0 and (cw, ch) != self._pool_size
            if cw > 0 and ch > 0 and (cw < tex_w or ch < tex_h):
                img = img.crop((0, 0, min(cw, tex_w), min(ch, tex_h)))
            if resized:
                self._recreate_pool_if_resized(cw, ch)
            return (img, resized)
        finally:
            if is_mapped and staging is not None and self._d3d_context is not None:
                try:
                    unmap_fn = _vtable_fn(self._d3d_context, 15, None, ctypes.c_void_p, wintypes.UINT)
                    unmap_fn(self._d3d_context, staging, 0)
                except Exception:
                    pass
            _com_release(src_tex)
            _com_release(access)
            _com_release(surface)

    def grab_rgb(self, timeout_s: float = 1.0, *, warm_timeout_s: float = 0.0) -> Image.Image:
        """Grab the latest RGB frame for ``top_hwnd``, cropped to ``render_hwnd`` when present.

        On the initial cold grab (``_last_img is None``), waits up to ``timeout_s`` for the
        first frame. On subsequent warm grabs, drains any newly queued frame immediately and
        waits at most ``warm_timeout_s`` (default ``0.0``) before reusing ``_last_img`` so
        static screens never stall at 1 FPS.
        """
        with self._lock:
            self._ensure_initialized()
            if self._user32 is not None and not self._user32.IsWindow(wintypes.HWND(self.top_hwnd)):
                raise WgcError(f"Target top window does not exist: hwnd={self.top_hwnd}")
            if self._user32 is not None and self._user32.IsIconic(wintypes.HWND(self.top_hwnd)):
                raise WgcError(f"Target window is minimized (window_minimized): hwnd={self.top_hwnd}")

            is_warm = self._last_img is not None
            wait_s = max(0.0, float(warm_timeout_s)) if is_warm else max(0.05, float(timeout_s))
            deadline = time.monotonic() + wait_s
            frame: ctypes.c_void_p | None = None
            while True:
                cand = self._try_get_next_frame()
                if cand is not None:
                    # Drain queued frames so we always return the freshest image.
                    frame = cand
                    while True:
                        newer = self._try_get_next_frame()
                        if newer is None:
                            break
                        _com_release(frame)
                        frame = newer
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.005)

            if frame is None:
                # WGC emits frames only when the target window repaints; reuse last valid frame on static screens.
                if (
                    self._last_img is not None
                    and self._user32 is not None
                    and self._user32.IsWindow(wintypes.HWND(self.top_hwnd))
                    and not self._user32.IsIconic(wintypes.HWND(self.top_hwnd))
                ):
                    return self._last_img.copy()
                raise WgcError(f"WGC frame timeout after {wait_s:.2f}s for hwnd={self.top_hwnd}")

            try:
                img, _resized = self._read_frame_rgb(frame)
            finally:
                _com_release(frame)

            if self._render_hwnd_finder is not None:
                if self.render_hwnd is None or (
                    self._user32 is not None and not self._user32.IsWindow(wintypes.HWND(self.render_hwnd))
                ):
                    self.render_hwnd = self._render_hwnd_finder(self.top_hwnd)

            if self.render_hwnd:
                crop = compute_child_crop_in_top_window(self.top_hwnd, self.render_hwnd, img.size)
                if crop is not None:
                    img = img.crop(crop)
            self._last_img = img
            return img

    def reconnect(self) -> None:
        """Tear down and re-create WGC resources (e.g. after device lost or resize)."""
        with self._lock:
            self._release_resources()
            if self._render_hwnd_finder is not None:
                self.render_hwnd = self._render_hwnd_finder(self.top_hwnd)
            self._ensure_initialized()

    def _release_resources(self) -> None:
        _winrt_close(self._session)
        _winrt_close(self._frame_pool)
        _com_release(self._staging_tex)
        self._staging_tex = None
        self._staging_size = (0, 0)
        _com_release(self._session)
        self._session = None
        _com_release(self._frame_pool)
        self._frame_pool = None
        _com_release(self._item)
        self._item = None
        _com_release(self._winrt_device)
        self._winrt_device = None
        _com_release(self._d3d_context)
        self._d3d_context = None
        _com_release(self._d3d_device)
        self._d3d_device = None
        self._pool_size = (0, 0)
        self._last_img = None

        if self._ro_inited_thread is not None and self._ro_inited_thread == threading.get_ident():
            if self._combase is not None:
                try:
                    self._combase.RoUninitialize()
                except Exception:
                    pass
            self._ro_inited_thread = None

    def close(self) -> None:
        with self._lock:
            if self._closed and self._session is None:
                return
            self._release_resources()
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
