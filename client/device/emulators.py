"""Auto-discovery for LDPlayer 9, MuMu 12, and generic ADB emulator devices."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adb import AdbError, dedupe_devices, describe, find_adb, list_devices

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_LDCONSOLE_CANDIDATES: tuple[str, ...] = (
    r"C:\leidian\LDPlayer9\ldconsole.exe",
    r"D:\leidian\LDPlayer9\ldconsole.exe",
    r"E:\leidian\LDPlayer9\ldconsole.exe",
    r"F:\leidian\LDPlayer9\ldconsole.exe",
    r"C:\LDPlayer\LDPlayer9\ldconsole.exe",
    r"D:\LDPlayer\LDPlayer9\ldconsole.exe",
    r"E:\LDPlayer\LDPlayer9\ldconsole.exe",
    r"C:\Program Files\leidian\LDPlayer9\ldconsole.exe",
    r"C:\Program Files\LDPlayer\LDPlayer9\ldconsole.exe",
)

_MUMU_MANAGER_CANDIDATES: tuple[str, ...] = (
    r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"D:\Program Files\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"E:\Program Files\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"F:\Program Files\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"C:\Program Files\Netease\MuMu Player 12\shell\MuMuManager.exe",
    r"D:\Program Files\Netease\MuMu Player 12\shell\MuMuManager.exe",
    r"E:\Program Files\Netease\MuMu Player 12\shell\MuMuManager.exe",
    r"C:\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
    r"D:\Netease\MuMuPlayer-12.0\shell\MuMuManager.exe",
)


_LDPLAYER_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "dnplayer.exe",
        "ld9boxheadless.exe",
        "ldboxheadless.exe",
        "ldconsole.exe",
        "dnconsole.exe",
    }
)

_MUMU_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "mumunxdevice.exe",
        "mumunxmain.exe",
        "mumuplayer.exe",
        "mumuvmmheadless.exe",
        "mumunxheadless.exe",
        "nemuplayer.exe",
    }
)


@dataclass(frozen=True)
class LdPlayerInstance:
    index: int
    title: str
    top_hwnd: int
    bind_hwnd: int
    android_started: bool
    pid: int
    vbox_pid: int
    render_hwnd: int | None = None
    width: int = 0
    height: int = 0
    install_dir: str | None = None
    opengl_dll_path: str | None = None

    @property
    def expected_adb_port(self) -> int:
        return 5555 + 2 * self.index

    @property
    def expected_emulator_serial(self) -> str:
        return f"emulator-{5554 + 2 * self.index}"


@dataclass(frozen=True)
class MuMuInstance:
    index: int
    title: str
    is_running: bool
    adb_host: str
    adb_port: int
    main_hwnd: int | None = None
    render_hwnd: int | None = None
    width: int = 0
    height: int = 0
    install_dir: str | None = None
    ipc_dll_path: str | None = None
    connect_dirs: tuple[str, ...] = ()

    @property
    def adb_serial(self) -> str:
        if self.adb_port <= 0:
            return ""
        host = self.adb_host or "127.0.0.1"
        return f"{host}:{self.adb_port}"


@dataclass(frozen=True)
class EmulatorDevice:
    device_id: str
    kind: str  # "ldplayer" | "mumu" | "adb"
    title: str
    index: int | None
    adb_serial: str | None
    android_id: str
    size: str
    foreground_pkg: str
    foreground_app: str
    is_uma: bool
    state: str
    top_hwnd: int | None = None
    render_hwnd: int | None = None
    mumu_install_dir: str | None = None
    mumu_ipc_dll: str | None = None
    recommended_backend: str = "adb"  # "ldplayer" | "mumu_ipc" | "adb" | "wgc" | "ldopengl"
    ldplayer_install_dir: str | None = None
    ldplayer_opengl_dll: str | None = None
    mumu_connect_dirs: tuple[str, ...] = ()
    player_pid: int | None = None
    vbox_pid: int | None = None


def _norm_path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for p in paths:
        key = _norm_path_key(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _parse_reg_install_dir(raw: str) -> Path | None:
    """Extract an install directory from ``InstallLocation`` or ``UninstallString``."""
    s = str(raw or "").strip()
    if not s:
        return None
    if s.startswith('"'):
        end = s.find('"', 1)
        s = s[1:end] if end > 1 else s.strip('"')
    else:
        m_exe = re.search(r"^(.*?\.exe)\b", s, flags=re.IGNORECASE)
        if m_exe:
            s = m_exe.group(1)
    s = s.strip().strip('"')
    if not s:
        return None
    p = Path(s)
    return p.parent if p.suffix.lower() == ".exe" else p


def _infer_emulator_root_from_exe(exe_path: Path, kind: str) -> Path:
    """Climb from an emulator executable path up to its version-agnostic install root."""
    parent = exe_path.parent
    pname = parent.name.lower()
    if kind == "mumu":
        if pname == "nx_main":
            return parent.parent
        if pname == "shell":
            gp = parent.parent
            if gp.parent.name.lower() == "nx_device":
                return gp.parent.parent
            return gp
        if pname == "emulator":
            return parent.parent
        if parent.parent.name.lower() == "nx_device":
            return parent.parent.parent
        return parent
    if pname in ("vbox", "vms"):
        return parent.parent
    return parent


def _query_process_image_path(pid: int) -> Path | None:
    """Return full executable path for ``pid`` using ``QueryFullProcessImageNameW``."""
    if os.name != "nt" or pid <= 0:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.OpenProcess(0x1000, False, wintypes.DWORD(pid))
        if not handle:
            return None
        try:
            buf_len = wintypes.DWORD(1024)
            buf = ctypes.create_unicode_buffer(buf_len.value)
            if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
                return None
            return Path(buf.value) if buf.value else None
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return None


def find_running_emulator_roots() -> dict[str, list[Path]]:
    """Enumerate running emulator processes via Win32 Toolhelp32 and infer install roots."""
    result: dict[str, list[Path]] = {"ldplayer": [], "mumu": []}
    if os.name != "nt":
        return result
    try:
        import ctypes
        from ctypes import wintypes

        class _PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        kernel32.Process32FirstW.restype = wintypes.BOOL
        kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        kernel32.Process32NextW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        invalid_handle = ctypes.c_void_p(-1).value
        snap = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
        if not snap or snap == invalid_handle:
            return result
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
            while ok:
                exe_name = entry.szExeFile.lower()
                kind: str | None = None
                if exe_name in _LDPLAYER_PROCESS_NAMES:
                    kind = "ldplayer"
                elif exe_name in _MUMU_PROCESS_NAMES:
                    kind = "mumu"
                if kind is not None:
                    img_path = _query_process_image_path(int(entry.th32ProcessID))
                    if img_path is not None:
                        result[kind].append(_infer_emulator_root_from_exe(img_path, kind))
                ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snap)
    except Exception:
        return result

    return {k: _dedupe_paths(v) for k, v in result.items()}


def _classify_registry_entry(subkey_name: str, display_name: str) -> str | None:
    joined = f"{subkey_name} {display_name}".lower()
    if "mumu" in joined:
        return "mumu"
    if any(tok in joined for tok in ("ldplayer", "leidian", "雷电")):
        return "ldplayer"
    return None


def _scan_uninstall_registry() -> dict[str, list[Path]]:
    """Dynamically scan Uninstall & leidian registry hives for MuMu/LDPlayer install roots."""
    out: dict[str, list[Path]] = {"ldplayer": [], "mumu": []}
    if os.name != "nt":
        return out
    try:
        import winreg
    except ImportError:
        return out

    hives = (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    for hive, base_key in hives:
        try:
            with winreg.OpenKey(hive, base_key) as root_key:
                idx = 0
                while True:
                    try:
                        sub_name = winreg.EnumKey(root_key, idx)
                    except OSError:
                        break
                    idx += 1
                    try:
                        with winreg.OpenKey(root_key, sub_name) as sk:
                            display_name = ""
                            try:
                                dn_val, _ = winreg.QueryValueEx(sk, "DisplayName")
                                display_name = str(dn_val or "")
                            except OSError:
                                pass
                            kind = _classify_registry_entry(sub_name, display_name)
                            if kind is None:
                                continue
                            for val_name in ("InstallLocation", "UninstallString"):
                                try:
                                    raw_val, _ = winreg.QueryValueEx(sk, val_name)
                                except OSError:
                                    continue
                                parsed = _parse_reg_install_dir(str(raw_val or ""))
                                if parsed is not None:
                                    out[kind].append(parsed)
                    except OSError:
                        continue
        except OSError:
            continue

    # Also enumerate Software\leidian\* (handles LDPlayer 4/5/9 keys lacking UninstallString).
    for hive, base_key in (
        (winreg.HKEY_CURRENT_USER, r"Software\leidian"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\leidian"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\leidian"),
    ):
        try:
            with winreg.OpenKey(hive, base_key) as root_key:
                idx = 0
                while True:
                    try:
                        sub_name = winreg.EnumKey(root_key, idx)
                    except OSError:
                        break
                    idx += 1
                    try:
                        with winreg.OpenKey(root_key, sub_name) as sk:
                            raw_val, _ = winreg.QueryValueEx(sk, "InstallDir")
                            parsed = _parse_reg_install_dir(str(raw_val or ""))
                            if parsed is not None:
                                out["ldplayer"].append(parsed)
                    except OSError:
                        continue
        except OSError:
            continue

    return {k: _dedupe_paths(v) for k, v in out.items()}


def _legacy_install_roots(kind: str) -> list[Path]:
    if kind == "ldplayer":
        return _dedupe_paths([Path(p).parent for p in _LDCONSOLE_CANDIDATES])
    return _dedupe_paths([_infer_emulator_root_from_exe(Path(p), "mumu") for p in _MUMU_MANAGER_CANDIDATES])


def find_emulator_install_roots(kind: str) -> list[Path]:
    """Return deduplicated install roots: running processes -> registry -> legacy paths."""
    running = find_running_emulator_roots().get(kind, [])
    reg = _scan_uninstall_registry().get(kind, [])
    legacy = _legacy_install_roots(kind)
    return _dedupe_paths([*running, *reg, *legacy])


def find_ldconsole() -> Path | None:
    """Locate LDPlayer ``ldconsole.exe`` via running processes, registry, and legacy paths."""
    for root in find_emulator_install_roots("ldplayer"):
        for name in ("ldconsole.exe", "dnconsole.exe"):
            try:
                cand = root / name
                if cand.is_file():
                    return cand
            except OSError:
                continue
    return None


def resolve_ldplayer_opengl_dll(
    install_dir: str | Path | None = None,
    ldconsole_path: str | Path | None = None,
) -> Path | None:
    """Resolve LDPlayer native OpenGL capture DLL (``ldopengl64.dll`` on 64-bit Python)."""
    roots: list[Path] = []
    if install_dir:
        roots.append(Path(install_dir))
    if ldconsole_path:
        roots.append(Path(ldconsole_path).parent)
    if not roots:
        roots = find_emulator_install_roots("ldplayer")

    names = ("ldopengl64.dll", "ldopengl32.dll") if struct.calcsize("P") == 8 else ("ldopengl32.dll",)
    for root in _dedupe_paths(roots):
        for name in names:
            try:
                cand = root / name
                if cand.is_file():
                    return cand
            except OSError:
                continue
    return None


def find_mumu_manager() -> Path | None:
    """Locate MuMu ``MuMuManager.exe`` via running processes, dynamic registry, and legacy paths."""
    for root in find_emulator_install_roots("mumu"):
        for rel in ("nx_main/MuMuManager.exe", "shell/MuMuManager.exe", "MuMuManager.exe"):
            try:
                cand = root / rel
                if cand.is_file():
                    return cand
            except OSError:
                continue
        try:
            for cand in sorted(root.glob("nx_device/*/shell/MuMuManager.exe"), reverse=True):
                if cand.is_file():
                    return cand
        except OSError:
            continue
    return None


def resolve_mumu_ipc_dll(install_dir: str | Path | None, manager_path: str | Path | None = None) -> Path | None:
    """Resolve MuMu ``external_renderer_ipc.dll`` across v3/v4/v5/v6/Global layouts."""
    roots: list[Path] = []
    if install_dir:
        roots.append(Path(install_dir))
    if manager_path:
        mp = Path(manager_path)
        roots.append(_infer_emulator_root_from_exe(mp, "mumu"))
        roots.append(mp.parent)
        roots.append(mp.parent.parent)

    rel_candidates = (
        "nx_main/sdk/external_renderer_ipc.dll",
        "shell/sdk/external_renderer_ipc.dll",
        "sdk/external_renderer_ipc.dll",
        "external_renderer_ipc.dll",
    )
    for root in _dedupe_paths(roots):
        try:
            for cand in sorted(root.glob("nx_device/*/shell/sdk/external_renderer_ipc.dll"), reverse=True):
                if cand.is_file():
                    return cand
            for cand in sorted(root.glob("nx_device/*/sdk/external_renderer_ipc.dll"), reverse=True):
                if cand.is_file():
                    return cand
        except OSError:
            pass
        for rel in rel_candidates:
            try:
                cand = root / rel
                if cand.is_file():
                    return cand
            except OSError:
                continue
    return None


def resolve_mumu_connect_dirs(
    install_dir: str | Path | None,
    dll_path: str | Path | None = None,
    manager_path: str | Path | None = None,
) -> tuple[str, ...]:
    """Return ordered, deduplicated candidate directories to probe in ``nemu_connect(dir, idx)``."""
    candidates: list[Path] = []
    roots: list[Path] = []
    if install_dir:
        r = Path(install_dir)
        roots.append(r)
        candidates.append(r)
    if manager_path:
        mp = Path(manager_path)
        roots.append(_infer_emulator_root_from_exe(mp, "mumu"))
    if dll_path:
        dp = Path(dll_path)
        # <root>/.../sdk/external_renderer_ipc.dll -> sdk parent & grandparent are key candidates.
        if dp.parent.name.lower() == "sdk":
            parent = dp.parent.parent
            if parent.name.lower() == "shell":
                roots.append(_infer_emulator_root_from_exe(parent / "dummy.exe", "mumu"))
            elif parent.name.lower() == "nx_main":
                roots.append(parent.parent)

    for root in _dedupe_paths(roots):
        candidates.append(root)
        try:
            nx_dev = root / "nx_device"
            if nx_dev.is_dir():
                for ver_dir in sorted(nx_dev.iterdir(), key=lambda p: p.name, reverse=True):
                    if ver_dir.is_dir():
                        candidates.append(ver_dir)
        except OSError:
            pass
        for rel in ("nx_main", "shell"):
            try:
                sub = root / rel
                if sub.is_dir():
                    candidates.append(sub)
            except OSError:
                continue

    if dll_path:
        dp = Path(dll_path)
        if dp.parent.name.lower() == "sdk":
            candidates.append(dp.parent.parent)
            candidates.append(dp.parent.parent.parent)
    if manager_path:
        mp = Path(manager_path)
        candidates.append(mp.parent)
        candidates.append(mp.parent.parent)

    return tuple(str(p) for p in _dedupe_paths(candidates))


def _parse_int(val: Any, default: int = 0) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        try:
            return int(s, 16) if s.lower().startswith("0x") else int(s)
        except ValueError:
            return default
    return default


def _parse_hwnd(val: Any) -> int | None:
    """Parse Win32 HWND from int, ``0x...`` hex string, bare 8-digit MuMu hex string, or decimal string."""
    if isinstance(val, int) and not isinstance(val, bool):
        return val if val > 0 else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            if s.lower().startswith("0x"):
                h = int(s, 16)
            elif re.fullmatch(r"[0-9a-fA-F]+", s) and (
                any(ch in "abcdefABCDEF" for ch in s) or (len(s) >= 8 and s.startswith("0"))
            ):
                h = int(s, 16)
            else:
                h = int(s, 10)
            return h if h > 0 else None
        except ValueError:
            return None
    return None


def find_ldplayer_render_hwnd(top_hwnd: int) -> int | None:
    """Find the child ``TheRender`` render HWND under an LDPlayer 9 top HWND."""
    if os.name != "nt" or top_hwnd <= 0:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user32.EnumChildWindows.argtypes = [wintypes.HWND, WNDENUMPROC, wintypes.LPARAM]
        user32.EnumChildWindows.restype = wintypes.BOOL
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.FindWindowExW.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
        user32.FindWindowExW.restype = wintypes.HWND

        found: list[int] = []

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            title_buf = ctypes.create_unicode_buffer(128)
            cls_buf = ctypes.create_unicode_buffer(128)
            user32.GetWindowTextW(hwnd, title_buf, 128)
            user32.GetClassNameW(hwnd, cls_buf, 128)
            if title_buf.value == "TheRender" or cls_buf.value == "RenderWindow":
                found.append(int(hwnd))
                return False
            return True

        cb = WNDENUMPROC(_enum_cb)
        user32.EnumChildWindows(wintypes.HWND(top_hwnd), cb, 0)
        if found:
            return found[0]
        child = user32.FindWindowExW(wintypes.HWND(top_hwnd), None, "RenderWindow", "TheRender")
        return int(child) if child else None
    except Exception:
        return None


def parse_ldconsole_list2(output: str, lookup_render_hwnd: bool = True) -> list[LdPlayerInstance]:
    """Parse ``ldconsole.exe list2`` CSV lines into ``LdPlayerInstance`` records."""
    instances: list[LdPlayerInstance] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx = _parse_int(parts[0], -1)
        if idx < 0:
            continue
        title = parts[1]
        top_hwnd = _parse_int(parts[2], 0)
        bind_hwnd = _parse_int(parts[3], 0)
        started = _parse_int(parts[4], 0) == 1
        pid = _parse_int(parts[5], 0) if len(parts) > 5 else 0
        vbox_pid = _parse_int(parts[6], 0) if len(parts) > 6 else 0
        width = _parse_int(parts[7], 0) if len(parts) > 7 else 0
        height = _parse_int(parts[8], 0) if len(parts) > 8 else 0
        render_hwnd = (
            find_ldplayer_render_hwnd(top_hwnd)
            if (lookup_render_hwnd and started and top_hwnd > 0)
            else None
        )
        instances.append(
            LdPlayerInstance(
                index=idx,
                title=title,
                top_hwnd=top_hwnd,
                bind_hwnd=bind_hwnd,
                android_started=started,
                pid=pid,
                vbox_pid=vbox_pid,
                render_hwnd=render_hwnd,
                width=width,
                height=height,
            )
        )
    return instances


def find_mumu_render_hwnd(top_hwnd: int) -> int | None:
    """Find the child render HWND (``nemuwin`` / ``MuMuPlayer`` / largest child) under a MuMu top HWND."""
    if os.name != "nt" or top_hwnd <= 0:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user32.EnumChildWindows.argtypes = [wintypes.HWND, WNDENUMPROC, wintypes.LPARAM]
        user32.EnumChildWindows.restype = wintypes.BOOL
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
        user32.GetClientRect.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL

        preferred: list[tuple[int, int]] = []
        fallback: list[tuple[int, int]] = []

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            rect = _RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
                return True
            w = int(rect.right - rect.left)
            h = int(rect.bottom - rect.top)
            if w <= 100 or h <= 100:
                return True
            area = w * h
            title_buf = ctypes.create_unicode_buffer(128)
            cls_buf = ctypes.create_unicode_buffer(128)
            user32.GetWindowTextW(hwnd, title_buf, 128)
            user32.GetClassNameW(hwnd, cls_buf, 128)
            tl = title_buf.value.lower()
            cl = cls_buf.value.lower()
            if "nemuwin" in cl or "nemudisplay" in cl or "nemuwin" in tl or "mumu" in tl or "render" in tl:
                preferred.append((area, int(hwnd)))
            elif user32.IsWindowVisible(hwnd):
                fallback.append((area, int(hwnd)))
            return True

        cb = WNDENUMPROC(_enum_cb)
        user32.EnumChildWindows(wintypes.HWND(top_hwnd), cb, 0)
        if preferred:
            preferred.sort(key=lambda t: t[0], reverse=True)
            return preferred[0][1]
        if fallback:
            fallback.sort(key=lambda t: t[0], reverse=True)
            return fallback[0][1]
        return None
    except Exception:
        return None


def _discover_window_fallback_instances(
    existing_ld_hwnds: set[int],
    existing_mumu_hwnds: set[int],
) -> tuple[list[LdPlayerInstance], list[MuMuInstance]]:
    """Fallback Win32 window-class discovery when ``ldconsole`` / ``MuMuManager`` are absent or fail."""
    ld_extra: list[LdPlayerInstance] = []
    mumu_extra: list[MuMuInstance] = []
    if os.name != "nt":
        return (ld_extra, mumu_extra)
    try:
        import ctypes
        from ctypes import wintypes

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
        user32.GetClientRect.restype = wintypes.BOOL

        ld_idx = 0
        mumu_idx = 0

        def _top_cb(hwnd: int, _lparam: int) -> bool:
            nonlocal ld_idx, mumu_idx
            hval = int(hwnd)
            if not user32.IsWindowVisible(hwnd):
                return True
            if hval in existing_ld_hwnds or hval in existing_mumu_hwnds:
                return True
            cls_buf = ctypes.create_unicode_buffer(128)
            title_buf = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, cls_buf, 128)
            user32.GetWindowTextW(hwnd, title_buf, 256)
            cls_name = cls_buf.value
            title = title_buf.value

            pid_dw = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_dw))
            pid = int(pid_dw.value)

            # Check LDPlayer main frame / LDPlayer title before enumerating child windows.
            is_ld_top = (
                cls_name == "LDPlayerMainFrame"
                or "ldplayer" in title.lower()
                or "雷电" in title
            )
            if is_ld_top:
                ld_render = find_ldplayer_render_hwnd(hval)
                if cls_name != "LDPlayerMainFrame" and ld_render is None:
                    return True
                exe_path = _query_process_image_path(pid)
                inst_dir = _infer_emulator_root_from_exe(exe_path, "ldplayer") if exe_path else None
                dll = resolve_ldplayer_opengl_dll(install_dir=inst_dir) if inst_dir else None
                w = h = 0
                target = ld_render or hval
                r = _RECT()
                if user32.GetClientRect(wintypes.HWND(target), ctypes.byref(r)):
                    w, h = max(0, int(r.right - r.left)), max(0, int(r.bottom - r.top))
                ld_extra.append(
                    LdPlayerInstance(
                        index=ld_idx,
                        title=title or f"LDPlayer-{ld_idx}",
                        top_hwnd=hval,
                        bind_hwnd=0,
                        android_started=True,
                        pid=pid,
                        vbox_pid=0,
                        render_hwnd=ld_render,
                        width=w,
                        height=h,
                        install_dir=str(inst_dir) if inst_dir else None,
                        opengl_dll_path=str(dll) if dll else None,
                    )
                )
                ld_idx += 1
                return True

            # Check MuMu top-level window / nemuwin child.
            if "mumu" in title.lower() or "mumu" in cls_name.lower():
                mumu_render = find_mumu_render_hwnd(hval)
                if mumu_render is not None:
                    exe_path = _query_process_image_path(pid)
                    inst_dir = _infer_emulator_root_from_exe(exe_path, "mumu") if exe_path else None
                    dll = resolve_mumu_ipc_dll(inst_dir) if inst_dir else None
                    cdirs = resolve_mumu_connect_dirs(inst_dir, dll_path=dll) if inst_dir else ()
                    w = h = 0
                    r = _RECT()
                    if user32.GetClientRect(wintypes.HWND(mumu_render), ctypes.byref(r)):
                        w, h = max(0, int(r.right - r.left)), max(0, int(r.bottom - r.top))
                    mumu_extra.append(
                        MuMuInstance(
                            index=mumu_idx,
                            title=title or f"MuMu-{mumu_idx}",
                            is_running=True,
                            adb_host="127.0.0.1",
                            adb_port=16384 + 32 * mumu_idx,
                            main_hwnd=hval,
                            render_hwnd=mumu_render,
                            width=w,
                            height=h,
                            install_dir=str(inst_dir) if inst_dir else None,
                            ipc_dll_path=str(dll) if dll else None,
                            connect_dirs=cdirs,
                        )
                    )
                    mumu_idx += 1
            return True

        cb = WNDENUMPROC(_top_cb)
        user32.EnumWindows(cb, 0)
    except Exception:
        pass
    return (ld_extra, mumu_extra)


def discover_ldplayer_instances(
    ldconsole_path: str | Path | None = None,
    timeout: float = 3.0,
) -> list[LdPlayerInstance]:
    """Discover LDPlayer instances via ``ldconsole.exe list2`` and enrich install/OpenGL DLL metadata."""
    exe = Path(ldconsole_path) if ldconsole_path else find_ldconsole()
    if exe is None or not exe.is_file():
        return []
    try:
        proc = subprocess.run(
            [str(exe), "list2"],
            capture_output=True,
            timeout=timeout,
            check=False,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []
    for enc in ("utf-8", "gbk", "mbcs"):
        try:
            text = proc.stdout.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = proc.stdout.decode("utf-8", "ignore")
    install_dir = exe.parent
    gl_dll = resolve_ldplayer_opengl_dll(install_dir=install_dir, ldconsole_path=exe)
    parsed = parse_ldconsole_list2(text, lookup_render_hwnd=True)
    return [
        LdPlayerInstance(
            index=inst.index,
            title=inst.title,
            top_hwnd=inst.top_hwnd,
            bind_hwnd=inst.bind_hwnd,
            android_started=inst.android_started,
            pid=inst.pid,
            vbox_pid=inst.vbox_pid,
            render_hwnd=inst.render_hwnd,
            width=inst.width,
            height=inst.height,
            install_dir=str(install_dir),
            opengl_dll_path=str(gl_dll) if gl_dll else None,
        )
        for inst in parsed
    ]


def parse_mumu_info_output(
    raw_text: str,
    install_dir: str | Path | None = None,
    ipc_dll_path: str | Path | None = None,
    connect_dirs: tuple[str, ...] = (),
) -> list[MuMuInstance]:
    """Parse ``MuMuManager.exe info -v all`` JSON output (dict-of-dicts, single dict, or list)."""
    text = raw_text.strip()
    if not text:
        return []
    # Some versions prefix logs before JSON object/array; locate first '{' or '['.
    m = re.search(r"[\[{]", text)
    if not m:
        return []
    try:
        payload = json.loads(text[m.start() :])
    except json.JSONDecodeError:
        return []

    records: list[dict[str, Any]] = []
    if isinstance(payload, list):
        records = [item for item in payload if isinstance(item, dict)]
    elif isinstance(payload, dict):
        if "index" in payload or "adb_port" in payload or "name" in payload:
            records = [payload]
        else:
            for k, v in payload.items():
                if isinstance(v, dict):
                    rec = dict(v)
                    rec.setdefault("index", k)
                    records.append(rec)

    install_str = str(install_dir) if install_dir else None
    dll_str = str(ipc_dll_path) if ipc_dll_path else None
    instances: list[MuMuInstance] = []
    for rec in records:
        idx = _parse_int(rec.get("index"), 0)
        title = str(rec.get("name") or rec.get("title") or f"MuMu-{idx}")
        state_str = str(rec.get("player_state") or "").lower()
        is_running = bool(
            rec.get("is_process_started")
            or rec.get("is_android_started")
            or state_str in ("start_finished", "running")
        )
        adb_host = str(rec.get("adb_host_ip") or "127.0.0.1").strip() or "127.0.0.1"
        adb_port = _parse_int(rec.get("adb_port"), 0)
        if adb_port <= 0 and is_running:
            adb_port = 16384 + 32 * idx
        main_hwnd = _parse_hwnd(rec.get("main_wnd"))
        render_hwnd = _parse_hwnd(rec.get("render_wnd"))
        width = _parse_int(rec.get("width"), 0)
        height = _parse_int(rec.get("height"), 0)
        instances.append(
            MuMuInstance(
                index=idx,
                title=title,
                is_running=is_running,
                adb_host=adb_host,
                adb_port=adb_port,
                main_hwnd=main_hwnd,
                render_hwnd=render_hwnd,
                width=width,
                height=height,
                install_dir=install_str,
                ipc_dll_path=dll_str,
                connect_dirs=tuple(connect_dirs),
            )
        )
    return instances


def discover_mumu_instances(
    manager_path: str | Path | None = None,
    timeout: float = 3.0,
) -> list[MuMuInstance]:
    """Discover MuMu instances via ``MuMuManager.exe info -v all`` (supports v3/v4/v5/v6/Global)."""
    exe = Path(manager_path) if manager_path else find_mumu_manager()
    if exe is None or not exe.is_file():
        return []
    install_dir = _infer_emulator_root_from_exe(exe, "mumu")
    ipc_dll = resolve_mumu_ipc_dll(install_dir, exe)
    connect_dirs = resolve_mumu_connect_dirs(install_dir, dll_path=ipc_dll, manager_path=exe)
    try:
        proc = subprocess.run(
            [str(exe), "info", "-v", "all"],
            capture_output=True,
            timeout=timeout,
            check=False,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []
    text = proc.stdout.decode("utf-8", "ignore")
    parsed = parse_mumu_info_output(
        text,
        install_dir=install_dir,
        ipc_dll_path=ipc_dll,
        connect_dirs=connect_dirs,
    )
    out: list[MuMuInstance] = []
    for inst in parsed:
        r_hwnd = inst.render_hwnd
        if (not r_hwnd) and inst.is_running and inst.main_hwnd:
            r_hwnd = find_mumu_render_hwnd(inst.main_hwnd)
        if r_hwnd != inst.render_hwnd:
            inst = MuMuInstance(
                index=inst.index,
                title=inst.title,
                is_running=inst.is_running,
                adb_host=inst.adb_host,
                adb_port=inst.adb_port,
                main_hwnd=inst.main_hwnd,
                render_hwnd=r_hwnd,
                width=inst.width,
                height=inst.height,
                install_dir=inst.install_dir,
                ipc_dll_path=inst.ipc_dll_path,
                connect_dirs=inst.connect_dirs,
            )
        out.append(inst)
    return out


def _port_of_serial(serial: str) -> int | None:
    if ":" in serial:
        tail = serial.rsplit(":", 1)[-1]
        return int(tail) if tail.isdigit() else None
    if serial.startswith("emulator-") and serial[len("emulator-") :].isdigit():
        return int(serial[len("emulator-") :]) + 1
    return None


def _match_adb_row(
    adb_rows: list[dict],
    used_indices: set[int],
    target_ports: tuple[int, ...],
    target_serials: tuple[str, ...] = (),
) -> dict | None:
    for idx, row in enumerate(adb_rows):
        if idx in used_indices or row.get("state") != "device":
            continue
        if row["serial"] in target_serials:
            used_indices.add(idx)
            return row
    for idx, row in enumerate(adb_rows):
        if idx in used_indices or row.get("state") != "device":
            continue
        p = _port_of_serial(row["serial"])
        if p is not None and p in target_ports:
            used_indices.add(idx)
            return row
    return None


def _build_devices_from_sources(
    ld_instances: list[LdPlayerInstance],
    mumu_instances: list[MuMuInstance],
    adb_rows: list[dict],
) -> list[EmulatorDevice]:
    """Merge LDPlayer 9, MuMu 12, and deduplicated ADB rows into unified ``EmulatorDevice`` entries."""
    devices: list[EmulatorDevice] = []
    used_adb: set[int] = set()
    matched_ports: set[int] = set()

    for inst in mumu_instances:
        targets = (inst.adb_serial,) if inst.adb_serial else ()
        ports = (inst.adb_port,) if inst.adb_port > 0 else ()
        row = _match_adb_row(adb_rows, used_adb, ports, targets)
        serial = row["serial"] if row else (inst.adb_serial or None)
        if row is not None:
            matched_port = _port_of_serial(row["serial"])
            if matched_port is not None:
                matched_ports.add(matched_port)
        rec_backend = "mumu_ipc" if inst.ipc_dll_path else "adb"
        devices.append(
            EmulatorDevice(
                device_id=f"mumu:{inst.index}",
                kind="mumu",
                title=inst.title,
                index=inst.index,
                adb_serial=serial,
                android_id=str(row.get("android_id", "")) if row else "",
                size=str(row.get("size", "")) if row else (f"{inst.width}x{inst.height}" if inst.width and inst.height else ""),
                foreground_pkg=str(row.get("foreground", "")) if row else "",
                foreground_app=str(row.get("app", "")) if row else "",
                is_uma=bool(row.get("is_uma", False)) if row else False,
                state=str(row.get("state", "running")) if row else "running",
                top_hwnd=inst.main_hwnd,
                render_hwnd=inst.render_hwnd,
                mumu_install_dir=inst.install_dir,
                mumu_ipc_dll=inst.ipc_dll_path,
                recommended_backend=rec_backend,
                mumu_connect_dirs=inst.connect_dirs,
            )
        )

    for inst in ld_instances:
        row = _match_adb_row(
            adb_rows,
            used_adb,
            (inst.expected_adb_port,),
            (f"127.0.0.1:{inst.expected_adb_port}", inst.expected_emulator_serial),
        )
        serial = row["serial"] if row else None
        if row is not None:
            matched_port = _port_of_serial(row["serial"])
            if matched_port is not None:
                matched_ports.add(matched_port)
        rec_backend = "ldplayer" if inst.render_hwnd else "adb"
        devices.append(
            EmulatorDevice(
                device_id=f"ldplayer:{inst.index}",
                kind="ldplayer",
                title=inst.title or f"LDPlayer-{inst.index}",
                index=inst.index,
                adb_serial=serial,
                android_id=str(row.get("android_id", "")) if row else "",
                size=str(row.get("size", "")) if row else (f"{inst.width}x{inst.height}" if inst.width and inst.height else ""),
                foreground_pkg=str(row.get("foreground", "")) if row else "",
                foreground_app=str(row.get("app", "")) if row else "",
                is_uma=bool(row.get("is_uma", False)) if row else False,
                state=str(row.get("state", "running")) if row else "running",
                top_hwnd=inst.top_hwnd or None,
                render_hwnd=inst.render_hwnd,
                recommended_backend=rec_backend,
                ldplayer_install_dir=inst.install_dir,
                ldplayer_opengl_dll=inst.opengl_dll_path,
                player_pid=inst.pid or None,
                vbox_pid=inst.vbox_pid or None,
            )
        )

    for idx, row in enumerate(adb_rows):
        if idx in used_adb:
            continue
        serial = row["serial"]
        port = _port_of_serial(serial)
        if row.get("state") != "device" and port is not None and port in matched_ports:
            continue
        devices.append(
            EmulatorDevice(
                device_id=f"adb:{serial}",
                kind="adb",
                title=row.get("model") or serial,
                index=None,
                adb_serial=serial,
                android_id=str(row.get("android_id", "")),
                size=str(row.get("size", "")),
                foreground_pkg=str(row.get("foreground", "")),
                foreground_app=str(row.get("app", "")),
                is_uma=bool(row.get("is_uma", False)),
                state=str(row.get("state", "unknown")),
                recommended_backend="adb",
            )
        )

    return devices


def discover_devices(
    connect: str | bool = "auto",
    adb_path: str | None = None,
    include_adb: bool = True,
) -> list[EmulatorDevice]:
    """Discover running LDPlayer 9, MuMu 12, and generic ADB devices with deduplication."""
    ld_instances = [inst for inst in discover_ldplayer_instances() if inst.android_started]
    mumu_instances = [inst for inst in discover_mumu_instances() if inst.is_running]
    if not ld_instances or not mumu_instances:
        fb_ld, fb_mumu = _discover_window_fallback_instances(
            {inst.top_hwnd for inst in ld_instances if inst.top_hwnd},
            {inst.main_hwnd for inst in mumu_instances if inst.main_hwnd},
        )
        if not ld_instances:
            ld_instances = fb_ld
        if not mumu_instances:
            mumu_instances = fb_mumu

    extra_ports: list[int] = []
    for inst in ld_instances:
        extra_ports.append(inst.expected_adb_port)
    for inst in mumu_instances:
        if inst.adb_port > 0:
            extra_ports.append(inst.adb_port)

    adb_rows: list[dict] = []
    if include_adb:
        try:
            resolved_adb = adb_path or find_adb()
            raw = list_devices(adb_path=resolved_adb, connect=connect, extra_ports=extra_ports)
            enriched: list[dict] = []
            for row in raw:
                item = dict(row)
                if row["state"] == "device":
                    item.update(describe(row["serial"], adb_path=resolved_adb))
                enriched.append(item)
            adb_rows = dedupe_devices(enriched)
        except AdbError:
            adb_rows = []

    return _build_devices_from_sources(ld_instances, mumu_instances, adb_rows)


def select_device(
    devices: list[EmulatorDevice],
    device_id: str | None = None,
    serial: str | None = None,
) -> EmulatorDevice:
    """Select one target device by explicit id/serial, single device, or Uma foreground app."""
    if not devices:
        raise RuntimeError("No running emulator or ADB device found.")
    if device_id:
        for d in devices:
            if d.device_id == device_id:
                return d
        raise RuntimeError(f"Device id {device_id!r} not found.")
    if serial:
        for d in devices:
            if d.adb_serial == serial:
                return d
        raise RuntimeError(f"ADB serial {serial!r} not found.")
    if len(devices) == 1:
        return devices[0]
    uma_devs = [d for d in devices if d.is_uma]
    if len(uma_devs) == 1:
        return uma_devs[0]
    if len(uma_devs) > 1:
        return uma_devs[0]
    avail = ", ".join(f"{d.device_id}({d.adb_serial or 'no-adb'})" for d in devices)
    raise RuntimeError(
        f"Multiple devices online and none has Uma Musume in foreground; specify --device or --serial: {avail}"
    )
