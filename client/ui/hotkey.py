"""Dependency-free Win32 global hotkey listener integrated with Qt's native event loop.

Uses ``user32.RegisterHotKey`` / ``UnregisterHotKey`` (never ``WH_KEYBOARD_LL`` hooks)
so pressing ``F6`` triggers read-only scans even while an emulator window (including
elevated LDPlayer 9 / MuMu 12) has keyboard focus.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import itertools
import os
from typing import Any, Callable

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Signal
from PySide6.QtWidgets import QApplication

WM_HOTKEY = 0x0312
VK_F6 = 0x75
MOD_NOREPEAT = 0x4000
ERROR_HOTKEY_ALREADY_REGISTERED = 1409

_WINDOWS_MSG_TYPES = (b"windows_generic_MSG", b"windows_dispatcher_MSG")
_NEXT_HOTKEY_ID = itertools.count(0x55A0)


class _NativeHotkeyFilter(QAbstractNativeEventFilter):
    """Qt native event filter decoding Win32 ``WM_HOTKEY`` messages via ``ctypes.wintypes.MSG``."""

    def __init__(
        self,
        *,
        hotkey_id: int,
        hwnd: int | None,
        on_triggered: Callable[[], None],
    ) -> None:
        super().__init__()
        self._hotkey_id = int(hotkey_id)
        self._hwnd = int(hwnd) if hwnd else 0
        self._on_triggered = on_triggered

    def nativeEventFilter(self, eventType: Any, message: Any) -> tuple[bool, int]:  # noqa: N802
        try:
            etype = bytes(eventType)
        except Exception:
            return (False, 0)
        if etype not in _WINDOWS_MSG_TYPES:
            return (False, 0)
        try:
            addr = int(message)
        except Exception:
            return (False, 0)
        if addr == 0:
            return (False, 0)
        msg = wt.MSG.from_address(addr)
        if int(msg.message) != WM_HOTKEY:
            return (False, 0)
        if int(msg.wParam) != self._hotkey_id:
            return (False, 0)
        if int(msg.hWnd or 0) != self._hwnd:
            return (False, 0)
        self._on_triggered()
        # Consume WM_HOTKEY immediately so Qt does not re-dispatch a duplicate event.
        return (True, 0)


def _load_win32_user32() -> Any:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.RegisterHotKey.argtypes = [wt.HWND, ctypes.c_int, wt.UINT, wt.UINT]
    user32.RegisterHotKey.restype = wt.BOOL
    user32.UnregisterHotKey.argtypes = [wt.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wt.BOOL
    return user32


class Win32GlobalHotkey(QObject):
    """Thread-level (default ``hwnd=0``) Win32 global hotkey emitting Qt ``triggered``."""

    triggered = Signal()

    def __init__(
        self,
        *,
        vk: int = VK_F6,
        modifiers: int = MOD_NOREPEAT,
        hotkey_id: int | None = None,
        hwnd: int | None = None,
        user32: Any | None = None,
        allow_in_tests: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._vk = int(vk)
        self._modifiers = int(modifiers)
        self._hotkey_id = int(next(_NEXT_HOTKEY_ID) if hotkey_id is None else hotkey_id)
        self._hwnd = int(hwnd) if hwnd else None
        self._user32_override = user32
        self._user32: Any | None = user32
        self._allow_in_tests = bool(allow_in_tests)

        self._registered = False
        self._last_error = ""
        self._last_error_code = 0
        self._filter: _NativeHotkeyFilter | None = None
        self._filter_installed = False
        self._quit_connected = False

    @property
    def hotkey_id(self) -> int:
        return self._hotkey_id

    @property
    def vk(self) -> int:
        return self._vk

    @property
    def modifiers(self) -> int:
        return self._modifiers

    @property
    def hwnd(self) -> int | None:
        return self._hwnd

    @property
    def is_registered(self) -> bool:
        return self._registered

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def last_error_code(self) -> int:
        return self._last_error_code

    @property
    def native_filter(self) -> QAbstractNativeEventFilter | None:
        return self._filter

    def _hwnd_arg(self) -> Any:
        if self._user32_override is not None:
            return self._hwnd
        return wt.HWND(self._hwnd) if self._hwnd else None

    def register(self) -> bool:
        """Register the OS-wide hotkey idempotently; return True when active."""
        if self._registered:
            return True

        if self._user32_override is None:
            if os.name != "nt":
                self._last_error_code = 0
                self._last_error = "非 Windows 平台，不支持系统全局热键"
                return False
            if not self._allow_in_tests and os.environ.get("PYTEST_CURRENT_TEST"):
                self._last_error_code = 0
                self._last_error = "测试环境已跳过系统全局热键注册"
                return False

        try:
            user32 = self._user32 if self._user32 is not None else _load_win32_user32()
            self._user32 = user32
            if self._user32_override is None:
                ctypes.set_last_error(0)
            ok = bool(user32.RegisterHotKey(self._hwnd_arg(), self._hotkey_id, self._modifiers, self._vk))
        except Exception as exc:
            self._last_error_code = 0
            self._last_error = str(exc)
            return False

        if not ok:
            if self._user32_override is None:
                err_code = int(ctypes.get_last_error())
            else:
                err_code = int(getattr(self._user32_override, "last_error", 0) or 0)
            self._last_error_code = err_code
            if err_code == ERROR_HOTKEY_ALREADY_REGISTERED:
                self._last_error = "热键已被其他程序占用"
            elif err_code:
                self._last_error = f"Win32 错误码 {err_code}"
            else:
                self._last_error = "RegisterHotKey 返回失败"
            return False

        self._registered = True
        self._last_error = ""
        self._last_error_code = 0

        self._filter = _NativeHotkeyFilter(
            hotkey_id=self._hotkey_id,
            hwnd=self._hwnd,
            on_triggered=self.triggered.emit,
        )
        app = QApplication.instance()
        if app is not None:
            app.installNativeEventFilter(self._filter)
            self._filter_installed = True
            if not self._quit_connected:
                app.aboutToQuit.connect(self.unregister)
                self._quit_connected = True
        return True

    def unregister(self) -> None:
        """Remove native event filter and release the OS hotkey idempotently."""
        app = QApplication.instance()
        if self._filter is not None and self._filter_installed:
            if app is not None:
                try:
                    app.removeNativeEventFilter(self._filter)
                except RuntimeError:
                    pass
            self._filter_installed = False
        self._filter = None

        if self._quit_connected and app is not None:
            try:
                app.aboutToQuit.disconnect(self.unregister)
            except (RuntimeError, TypeError):
                pass
            self._quit_connected = False

        if self._registered:
            self._registered = False
            user32 = self._user32
            if user32 is not None:
                try:
                    user32.UnregisterHotKey(self._hwnd_arg(), self._hotkey_id)
                except Exception:
                    pass


__all__ = [
    "ERROR_HOTKEY_ALREADY_REGISTERED",
    "MOD_NOREPEAT",
    "VK_F6",
    "WM_HOTKEY",
    "Win32GlobalHotkey",
]
