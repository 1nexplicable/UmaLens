"""Unit tests for Win32 global F6 hotkey registration, dispatch, fallback, and cleanup."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import client.ui.main_window as main_window_mod
from client.core.presets import PresetStore
from client.ui.hotkey import (
    ERROR_HOTKEY_ALREADY_REGISTERED,
    MOD_NOREPEAT,
    VK_F6,
    WM_HOTKEY,
    Win32GlobalHotkey,
)
from client.ui.main_window import UmaOverlayWindow


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


class _FakeUser32:
    def __init__(self, *, register_ok: bool = True, last_error: int = 0) -> None:
        self.register_ok = register_ok
        self.last_error = last_error
        self.register_calls: list[tuple[Any, int, int, int]] = []
        self.unregister_calls: list[tuple[Any, int]] = []

    def RegisterHotKey(self, hwnd: Any, hotkey_id: int, fs_modifiers: int, vk: int) -> int:  # noqa: N802
        self.register_calls.append((hwnd, int(hotkey_id), int(fs_modifiers), int(vk)))
        return 1 if self.register_ok else 0

    def UnregisterHotKey(self, hwnd: Any, hotkey_id: int) -> int:  # noqa: N802
        self.unregister_calls.append((hwnd, int(hotkey_id)))
        return 1


def _make_win(tmp_path: Path) -> UmaOverlayWindow:
    store = PresetStore(presets_path=tmp_path / "p.json", session_path=tmp_path / "s.json")
    return UmaOverlayWindow(
        config_store=store,
        auto_discover_devices=False,
        auto_start_engine=False,
    )


def test_global_hotkey_register_dispatch_filter_and_idempotent_unregister() -> None:
    _get_app()
    fake_u32 = _FakeUser32(register_ok=True)
    hk = Win32GlobalHotkey(vk=VK_F6, modifiers=MOD_NOREPEAT, user32=fake_u32)

    assert hk.register() is True
    assert hk.register() is True  # idempotent
    assert hk.is_registered is True
    assert hk.last_error == ""
    assert fake_u32.register_calls == [(None, hk.hotkey_id, MOD_NOREPEAT, VK_F6)]

    hits: list[int] = []
    hk.triggered.connect(lambda: hits.append(1))
    nf = hk.native_filter
    assert nf is not None

    # Matching WM_HOTKEY on both supported Qt Windows native message tags
    for etype in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
        msg = wt.MSG()
        msg.hWnd = None
        msg.message = WM_HOTKEY
        msg.wParam = hk.hotkey_id
        msg.lParam = 0
        consumed, res = nf.nativeEventFilter(etype, ctypes.addressof(msg))
        assert consumed is True
        assert res == 0
    assert len(hits) == 2

    # Non-matching eventType, message, wParam, or hWnd must be ignored
    wrong_msg = wt.MSG()
    wrong_msg.hWnd = None
    wrong_msg.message = 0x0100  # WM_KEYDOWN
    wrong_msg.wParam = hk.hotkey_id
    assert nf.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(wrong_msg)) == (False, 0)

    wrong_id = wt.MSG()
    wrong_id.hWnd = None
    wrong_id.message = WM_HOTKEY
    wrong_id.wParam = hk.hotkey_id + 99
    assert nf.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(wrong_id)) == (False, 0)

    wrong_hwnd = wt.MSG()
    wrong_hwnd.hWnd = 0x1234
    wrong_hwnd.message = WM_HOTKEY
    wrong_hwnd.wParam = hk.hotkey_id
    assert nf.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(wrong_hwnd)) == (False, 0)

    assert nf.nativeEventFilter(b"xcb_generic_event_t", ctypes.addressof(wrong_id)) == (False, 0)
    assert nf.nativeEventFilter(b"windows_generic_MSG", 0) == (False, 0)
    assert len(hits) == 2

    # Idempotent unregister
    hk.unregister()
    hk.unregister()
    assert hk.is_registered is False
    assert fake_u32.unregister_calls == [(None, hk.hotkey_id)]


def test_global_hotkey_skipped_by_default_under_pytest() -> None:
    _get_app()
    hk = Win32GlobalHotkey()
    assert hk.register() is False
    assert hk.is_registered is False
    assert hk.last_error_code == 0
    assert hk.last_error != ""


def test_main_window_global_f6_disables_local_shortcut_guards_busy_and_unregisters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _get_app()
    fake_u32 = _FakeUser32(register_ok=True)
    created: list[Win32GlobalHotkey] = []

    def _make_hotkey(**kwargs: Any) -> Win32GlobalHotkey:
        hk = Win32GlobalHotkey(user32=fake_u32, **kwargs)
        created.append(hk)
        return hk

    monkeypatch.setattr(main_window_mod, "Win32GlobalHotkey", _make_hotkey)
    win = _make_win(tmp_path)
    try:
        assert len(created) == 1
        hk = created[0]
        assert hk.is_registered is True
        assert fake_u32.register_calls == [(None, hk.hotkey_id, MOD_NOREPEAT, VK_F6)]
        # Zero double-trigger: local QShortcut disabled when OS global F6 succeeds.
        assert win._shortcut_f6.isEnabled() is False
        assert "全局快捷键 F6" in win.scan_btn.toolTip()

        calls: list[int] = []
        monkeypatch.setattr(win, "trigger_scan_and_infer", lambda: calls.append(1))

        # Busy guard: ignored while scan_btn is disabled.
        win.scan_btn.setEnabled(False)
        hk.triggered.emit()
        assert calls == []

        win.scan_btn.setEnabled(True)
        hk.triggered.emit()
        assert calls == [1]
    finally:
        win.close()

    assert fake_u32.unregister_calls == [(None, created[0].hotkey_id)]
    assert created[0].is_registered is False


def test_main_window_falls_back_to_local_shortcut_when_f6_occupied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _get_app()
    fake_u32 = _FakeUser32(register_ok=False, last_error=ERROR_HOTKEY_ALREADY_REGISTERED)

    def _make_hotkey(**kwargs: Any) -> Win32GlobalHotkey:
        return Win32GlobalHotkey(user32=fake_u32, **kwargs)

    monkeypatch.setattr(main_window_mod, "Win32GlobalHotkey", _make_hotkey)
    win = _make_win(tmp_path)
    try:
        assert win._global_hotkey_f6.is_registered is False
        assert win._global_hotkey_f6.last_error_code == ERROR_HOTKEY_ALREADY_REGISTERED
        assert win._shortcut_f6.isEnabled() is True
        assert "热键已被其他程序占用" in win.scan_btn.toolTip()
    finally:
        win.close()
    assert fake_u32.unregister_calls == []
