"""Pure-ctypes wrapper for LDPlayer 9 native OpenGL capture (``ldopengl64.dll``).

Exports used:
- ``CreateScreenShotInstance(unsigned int index, unsigned int pid) -> IScreenShotClass*``
- ``IScreenShotClass`` MSVC x64 3-slot vtable (exports ``??1IScreenShotClass@@UEAA@XZ``):
  - slot 0: scalar deleting virtual destructor ``~ScreenShotClass(flags)``
  - slot 1: ``void* cap()`` — returns pointer to bottom-to-top BGR24 pixels (``w * h * 3``)
  - slot 2: ``void release()`` — frees the native screenshot instance (``delete this``)

Safety guards:
- Strictly validates 64-bit Windows, DLL existence, positive portrait/reasonable dimensions,
  and readable committed memory span via ``kernel32.VirtualQuery`` before ``ctypes.string_at``.
- Process-wide DLL cache (never calls ``FreeLibrary()``) so concurrent workers cannot UAF.
- Any failure raises :class:`LdOpenGlError` so the 4-tier ``AutoProbingCapture`` cascade
  falls through cleanly to WGC / Win32 GDI / fast ADB raw.
"""

from __future__ import annotations

import ctypes
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable

from PIL import Image

_SIZE_RE = re.compile(r"^\s*(\d+)\s*[xX*]\s*(\d+)\s*$")
_LOADED_LDOPENGL_DLLS: dict[str, Any] = {}
_LOADED_LDOPENGL_DLLS_LOCK = threading.Lock()

_MEM_COMMIT = 0x1000
_READABLE_PAGE_MASKS = (
    0x02,  # PAGE_READONLY
    0x04,  # PAGE_READWRITE
    0x08,  # PAGE_WRITECOPY
    0x20,  # PAGE_EXECUTE_READ
    0x40,  # PAGE_EXECUTE_READWRITE
    0x80,  # PAGE_EXECUTE_WRITECOPY
)
_PAGE_GUARD = 0x100
_PAGE_NOACCESS = 0x01


class LdOpenGlError(RuntimeError):
    """Raised when LDPlayer native OpenGL capture fails or is unavailable."""


def parse_display_size(size_str: str | None) -> tuple[int, int] | None:
    """Parse ``'720x1280'`` into ``(width, height)``, or ``None`` if invalid."""
    if not size_str:
        return None
    m = _SIZE_RE.match(size_str)
    if not m:
        return None
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0 or w > 4096 or h > 4096:
        return None
    return (w, h)


if os.name == "nt":

    class _MEMORY_BASIC_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BaseAddress", ctypes.c_void_p),
            ("AllocationBase", ctypes.c_void_p),
            ("AllocationProtect", ctypes.c_ulong),
            ("PartitionId", ctypes.c_ushort),
            ("RegionSize", ctypes.c_size_t),
            ("State", ctypes.c_ulong),
            ("Protect", ctypes.c_ulong),
            ("Type", ctypes.c_ulong),
        ]

    _KERNEL32: Any | None = None

    def _is_readable_region(ptr: int, length: int) -> bool:
        """Verify ``[ptr, ptr + length)`` sits inside committed readable memory via VirtualQuery."""
        global _KERNEL32
        if ptr <= 0 or length <= 0:
            return False
        if _KERNEL32 is None:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.VirtualQuery.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_MEMORY_BASIC_INFORMATION),
                ctypes.c_size_t,
            ]
            k32.VirtualQuery.restype = ctypes.c_size_t
            _KERNEL32 = k32

        remaining = int(length)
        cur = int(ptr)
        mbi = _MEMORY_BASIC_INFORMATION()
        while remaining > 0:
            queried = int(_KERNEL32.VirtualQuery(ctypes.c_void_p(cur), ctypes.byref(mbi), ctypes.sizeof(mbi)))
            if queried == 0:
                return False
            if int(mbi.State) != _MEM_COMMIT:
                return False
            prot = int(mbi.Protect)
            if (prot & _PAGE_GUARD) or (prot & 0xFF) == _PAGE_NOACCESS:
                return False
            if (prot & 0xFF) not in _READABLE_PAGE_MASKS:
                return False
            base = int(mbi.BaseAddress or 0)
            reg_end = base + int(mbi.RegionSize)
            avail = reg_end - cur
            if avail <= 0:
                return False
            if avail >= remaining:
                return True
            cur = reg_end
            remaining -= avail
        return True

else:

    def _is_readable_region(ptr: int, length: int) -> bool:
        return ptr > 0 and length > 0


def _load_ldopengl_dll(dll_path: Path) -> Any:
    if os.name != "nt":
        raise LdOpenGlError("ldopengl64.dll capture is only supported on Windows.")
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        raise LdOpenGlError("ldopengl64.dll requires 64-bit Python.")
    if not dll_path.is_file():
        raise LdOpenGlError(f"ldopengl64.dll not found: {dll_path}")

    cache_key = str(dll_path.resolve()).lower()
    with _LOADED_LDOPENGL_DLLS_LOCK:
        cached = _LOADED_LDOPENGL_DLLS.get(cache_key)
        if cached is not None:
            return cached

        cookie = None
        add_dll_directory = getattr(os, "add_dll_directory", None)
        try:
            if add_dll_directory is not None and dll_path.parent.is_dir():
                try:
                    cookie = add_dll_directory(str(dll_path.parent))
                except OSError:
                    cookie = None
            dll = ctypes.WinDLL(str(dll_path))
        except OSError as exc:
            raise LdOpenGlError(f"Failed to load {dll_path}: {exc}") from exc
        finally:
            if cookie is not None:
                try:
                    cookie.close()
                except Exception:
                    pass

        create_fn = getattr(dll, "CreateScreenShotInstance", None)
        if create_fn is None:
            raise LdOpenGlError(f"{dll_path} does not export CreateScreenShotInstance.")
        create_fn.argtypes = [ctypes.c_uint, ctypes.c_uint]
        create_fn.restype = ctypes.c_void_p
        _LOADED_LDOPENGL_DLLS[cache_key] = dll
        return dll


def _extract_vtable_slots(instance_addr: int) -> tuple[Callable[[int], int], Callable[[int], None]]:
    """Read slots 1 (``cap``) and 2 (``release``) from MSVC x64 ``IScreenShotClass`` vtable.

    ``ldopengl64.dll`` exports a virtual destructor (``??1IScreenShotClass@@UEAA@XZ``) at
    slot 0; reading slot 0 as ``cap()`` would invoke the destructor on the first grab.
    """
    if not _is_readable_region(instance_addr, ctypes.sizeof(ctypes.c_void_p)):
        raise LdOpenGlError("IScreenShotClass instance pointer is unreadable.")
    vtable_addr = int(ctypes.cast(instance_addr, ctypes.POINTER(ctypes.c_void_p)).contents.value or 0)
    if not _is_readable_region(vtable_addr, ctypes.sizeof(ctypes.c_void_p) * 3):
        raise LdOpenGlError("IScreenShotClass vtable pointer is unreadable.")
    vtable = ctypes.cast(vtable_addr, ctypes.POINTER(ctypes.c_void_p))
    cap_addr = int(vtable[1] or 0)
    rel_addr = int(vtable[2] or 0)
    if cap_addr == 0 or rel_addr == 0:
        raise LdOpenGlError("IScreenShotClass vtable contains null cap()/release() entry.")
    cap_proto = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
    rel_proto = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    raw_cap = cap_proto(cap_addr)
    raw_rel = rel_proto(rel_addr)

    def _cap(this_ptr: int) -> int:
        return int(raw_cap(ctypes.c_void_p(this_ptr)) or 0)

    def _release(this_ptr: int) -> None:
        raw_rel(ctypes.c_void_p(this_ptr))

    return (_cap, _release)


class LdOpenGlCapture:
    """Thread-safe LDPlayer 9 native OpenGL frame grabber via ``ldopengl64.dll``."""

    def __init__(
        self,
        dll_path: str | Path | None,
        *,
        index: int = 0,
        pid: int = 0,
        width: int = 0,
        height: int = 0,
        flip_y: bool = True,
        dll_loader: Callable[[Path], Any] | None = None,
        vtable_reader: Callable[[int], tuple[Callable[[int], int], Callable[[int], None]]] | None = None,
        memory_validator: Callable[[int, int], bool] | None = None,
    ) -> None:
        self.dll_path: Path | None = Path(dll_path) if dll_path else None
        self.index = int(index)
        self.pid = int(pid)
        self.width = int(width)
        self.height = int(height)
        self.flip_y = bool(flip_y)

        self._dll_loader = dll_loader or _load_ldopengl_dll
        self._vtable_reader = vtable_reader or _extract_vtable_slots
        self._memory_validator = memory_validator or _is_readable_region

        self._lock = threading.RLock()
        self._dll: Any | None = None
        self._instance: int = 0
        self._cap_fn: Callable[[int], int] | None = None
        self._release_fn: Callable[[int], None] | None = None

    @property
    def is_connected(self) -> bool:
        return self._instance > 0 and self._cap_fn is not None

    def _validate_dims(self) -> tuple[int, int]:
        w, h = self.width, self.height
        if w <= 0 or h <= 0 or w > 4096 or h > 4096:
            raise LdOpenGlError(
                f"Invalid or unknown LDPlayer display dimensions ({w}x{h}) for ldopengl64.dll capture."
            )
        return (w, h)

    def _ensure_connected(self) -> None:
        if self.is_connected:
            return
        self._validate_dims()
        if self.pid <= 0:
            raise LdOpenGlError(f"Invalid LDPlayer PID ({self.pid}) for CreateScreenShotInstance.")
        if self.dll_path is None:
            raise LdOpenGlError("ldopengl64.dll path is not configured.")
        if self._dll is None:
            self._dll = self._dll_loader(self.dll_path)
        create_fn = getattr(self._dll, "CreateScreenShotInstance", None)
        if not callable(create_fn):
            raise LdOpenGlError("Loaded ldopengl64.dll lacks CreateScreenShotInstance.")
        inst = int(create_fn(ctypes.c_uint(self.index), ctypes.c_uint(self.pid)) or 0)
        if inst <= 0:
            raise LdOpenGlError(
                f"CreateScreenShotInstance(index={self.index}, pid={self.pid}) returned NULL."
            )
        try:
            cap_fn, rel_fn = self._vtable_reader(inst)
        except Exception:
            self._instance = 0
            raise
        self._instance = inst
        self._cap_fn = cap_fn
        self._release_fn = rel_fn

    def grab_rgb(self) -> Image.Image:
        """Capture one RGB frame from LDPlayer's native OpenGL buffer."""
        with self._lock:
            w, h = self._validate_dims()
            self._ensure_connected()
            assert self._cap_fn is not None
            buf_ptr = int(self._cap_fn(self._instance) or 0)
            if buf_ptr <= 0:
                raise LdOpenGlError("ldopengl64.dll cap() returned NULL.")
            expected_bytes = w * h * 3
            if not self._memory_validator(buf_ptr, expected_bytes):
                raise LdOpenGlError(
                    f"ldopengl64.dll cap() buffer unreadable for expected {w}x{h} BGR24 ({expected_bytes} bytes)."
                )
            raw = ctypes.string_at(buf_ptr, expected_bytes)
            orientation = -1 if self.flip_y else 1
            return Image.frombuffer("RGB", (w, h), raw, "raw", "BGR", 0, orientation).copy()

    def _release_instance_quietly(self) -> None:
        inst = self._instance
        rel_fn = self._release_fn
        self._instance = 0
        self._cap_fn = None
        self._release_fn = None
        if inst > 0 and rel_fn is not None:
            try:
                rel_fn(inst)
            except Exception:
                pass

    def reconnect(self) -> None:
        """Release and recreate the native ``IScreenShotClass`` instance."""
        with self._lock:
            self._release_instance_quietly()
            self._ensure_connected()

    def close(self) -> None:
        """Release the native screenshot instance (DLL stays cached process-wide)."""
        with self._lock:
            self._release_instance_quietly()
            self._dll = None

    def __del__(self) -> None:
        try:
            self._release_instance_quietly()
        except Exception:
            pass


__all__ = [
    "LdOpenGlCapture",
    "LdOpenGlError",
    "parse_display_size",
]
