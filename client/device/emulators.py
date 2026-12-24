"""Auto-discovery for LDPlayer 9, MuMu 12, and generic ADB emulator devices."""

from __future__ import annotations

import json
import os
import re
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
    recommended_backend: str = "adb"  # "ldplayer" | "mumu_ipc" | "adb"


def _reg_query_paths(subkeys: tuple[tuple[Any, str, str], ...]) -> list[Path]:
    if os.name != "nt":
        return []
    try:
        import winreg
    except ImportError:
        return []

    out: list[Path] = []
    for root, subkey, value_name in subkeys:
        try:
            with winreg.OpenKey(root, subkey) as key:
                val, _ = winreg.QueryValueEx(key, value_name)
        except OSError:
            continue
        raw = str(val).strip().strip('"')
        if raw:
            out.append(Path(raw))
    return out


def find_ldconsole() -> Path | None:
    """Locate LDPlayer 9 ``ldconsole.exe`` via registry and standard install locations."""
    for cand in _LDCONSOLE_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            return p
    if os.name == "nt":
        import winreg

        reg_dirs = _reg_query_paths(
            (
                (winreg.HKEY_CURRENT_USER, r"Software\leidian\LDPlayer9", "InstallDir"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\leidian\LDPlayer9", "InstallDir"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\leidian\LDPlayer9", "InstallDir"),
            )
        )
        for d in reg_dirs:
            base = d.parent if d.suffix.lower() == ".exe" else d
            for name in ("ldconsole.exe", "dnconsole.exe"):
                p = base / name
                if p.is_file():
                    return p
    return None


def find_mumu_manager() -> Path | None:
    """Locate MuMu 12 ``MuMuManager.exe`` via registry and standard install locations."""
    for cand in _MUMU_MANAGER_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            return p
    if os.name == "nt":
        import winreg

        reg_vals = _reg_query_paths(
            (
                (
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayer-12.0",
                    "UninstallString",
                ),
                (
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayerGlobal-12.0",
                    "UninstallString",
                ),
                (
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayer-12.0",
                    "UninstallString",
                ),
            )
        )
        for v in reg_vals:
            base = v.parent if v.suffix.lower() == ".exe" else v
            for rel in ("shell/MuMuManager.exe", "nx_main/MuMuManager.exe", "MuMuManager.exe"):
                p = base / rel
                if p.is_file():
                    return p
    return None


def resolve_mumu_ipc_dll(install_dir: str | Path | None, manager_path: str | Path | None = None) -> Path | None:
    """Resolve MuMu 12 ``external_renderer_ipc.dll`` from install or manager directories."""
    roots: list[Path] = []
    if install_dir:
        roots.append(Path(install_dir))
    if manager_path:
        mp = Path(manager_path)
        roots.append(mp.parent)
        roots.append(mp.parent.parent)

    rel_candidates = (
        "shell/sdk/external_renderer_ipc.dll",
        "nx_main/sdk/external_renderer_ipc.dll",
        "sdk/external_renderer_ipc.dll",
        "external_renderer_ipc.dll",
    )
    for root in roots:
        for rel in rel_candidates:
            cand = root / rel
            if cand.is_file():
                return cand
    return None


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


def discover_ldplayer_instances(
    ldconsole_path: str | Path | None = None,
    timeout: float = 3.0,
) -> list[LdPlayerInstance]:
    """Discover LDPlayer 9 instances via ``ldconsole.exe list2``."""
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
    return parse_ldconsole_list2(text, lookup_render_hwnd=True)


def parse_mumu_info_output(
    raw_text: str,
    install_dir: str | Path | None = None,
    ipc_dll_path: str | Path | None = None,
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
        main_hwnd = _parse_int(rec.get("main_wnd"), 0) or None
        render_hwnd = _parse_int(rec.get("render_wnd"), 0) or None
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
            )
        )
    return instances


def discover_mumu_instances(
    manager_path: str | Path | None = None,
    timeout: float = 3.0,
) -> list[MuMuInstance]:
    """Discover MuMu 12 instances via ``MuMuManager.exe info -v all``."""
    exe = Path(manager_path) if manager_path else find_mumu_manager()
    if exe is None or not exe.is_file():
        return []
    install_dir = exe.parent.parent if exe.parent.name.lower() in ("shell", "nx_main") else exe.parent
    ipc_dll = resolve_mumu_ipc_dll(install_dir, exe)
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
    return parse_mumu_info_output(text, install_dir=install_dir, ipc_dll_path=ipc_dll)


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
