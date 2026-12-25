"""ADB wrapper with multi-emulator port sweep, android_id deduplication, and foreground detection.

Multi-emulator port probing, private-IP dual-bind workaround (LDPlayer 0.0.0.0 vs MuMu 127.0.0.1),
android_id deduplication, and Windows CREATE_NO_WINDOW patterns are inspired by the public
findings documented in ``mioX-9527/uma-skill-optimizer`` (implemented independently here).

Compliance boundary:
- Read-only screen inspection only. ``tap()`` is restricted strictly to read-only UI tab/popup
  inspection; never automate training/race confirmation clicks or double-taps.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import socket
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

# Suppress flashing console windows when invoked from a PySide6 GUI / pythonw.exe process.
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

DEFAULT_SERIAL = "127.0.0.1:5555"

CANDIDATE_PORTS: tuple[int, ...] = (
    5555,
    5557,
    5559,
    7555,
    16384,
    16416,
    16448,
    62001,
    62025,
    5565,
)

UMA_PACKAGES: tuple[str, ...] = (
    "com.bilibili.umamusu",
    "jp.co.cygames.umamusume",
)

PACKAGE_LABELS: dict[str, str] = {
    "com.bilibili.umamusu": "闪耀！优俊少女(国服)",
    "jp.co.cygames.umamusume": "赛马娘(日服)",
    "com.bilibili.azurlane": "碧蓝航线",
}

_ADB_CANDIDATE_PATHS: tuple[str, ...] = (
    r"C:\leidian\LDPlayer9\adb.exe",
    r"D:\leidian\LDPlayer9\adb.exe",
    r"E:\leidian\LDPlayer9\adb.exe",
    r"F:\leidian\LDPlayer9\adb.exe",
    r"C:\LDPlayer\LDPlayer9\adb.exe",
    r"D:\LDPlayer\LDPlayer9\adb.exe",
    r"E:\LDPlayer\LDPlayer9\adb.exe",
    r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
    r"D:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
    r"E:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
    r"C:\Program Files\Netease\MuMu Player 12\shell\adb.exe",
    r"D:\Program Files\Netease\MuMu Player 12\shell\adb.exe",
)

_swept_once = False


class AdbError(RuntimeError):
    """Raised when an ADB command fails or times out."""


@dataclass(frozen=True)
class ScreenMeta:
    width: int
    height: int
    density: int
    serial: str

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)


def _adb_candidates_under_root(root: Path) -> list[Path]:
    """Return candidate ``adb.exe`` paths under an emulator install root (version-agnostic)."""
    out: list[Path] = []
    for rel in ("nx_main/adb.exe", "shell/adb.exe", "adb.exe"):
        try:
            cand = root / rel
            if cand.is_file():
                out.append(cand)
        except OSError:
            continue
    try:
        for cand in sorted(root.glob("nx_device/*/shell/adb.exe"), reverse=True):
            if cand.is_file():
                out.append(cand)
    except OSError:
        pass
    return out


def _registry_adb_candidates() -> list[Path]:
    """Query Windows registry (dynamic Uninstall scan + legacy leidian keys) for adb.exe."""
    if os.name != "nt":
        return []
    found: list[Path] = []
    try:
        from .emulators import _scan_uninstall_registry

        reg_map = _scan_uninstall_registry()
        for kind in ("mumu", "ldplayer"):
            for root in reg_map.get(kind, ()):
                found.extend(_adb_candidates_under_root(root))
    except Exception:
        pass
    return found


def find_adb() -> str:
    """Locate ``adb`` binary from running emulator roots, registry, legacy paths, or PATH."""
    seen: set[str] = set()

    def _dedup_hit(path: Path | str) -> str | None:
        s = str(path)
        key = os.path.normcase(os.path.normpath(s))
        if key in seen:
            return None
        seen.add(key)
        return s if os.path.isfile(s) else None

    # 1) Running emulator process roots first (avoids adb version mismatch on MuMu v5/v6 & LDPlayer 9.5+).
    try:
        from .emulators import find_running_emulator_roots

        running = find_running_emulator_roots()
        for kind in ("mumu", "ldplayer"):
            for root in running.get(kind, ()):
                for cand in _adb_candidates_under_root(root):
                    hit = _dedup_hit(cand)
                    if hit:
                        return hit
    except Exception:
        pass

    # 2) Dynamic Uninstall / legacy registry scan (arbitrary drive letters & install dirs).
    for cand in _registry_adb_candidates():
        hit = _dedup_hit(cand)
        if hit:
            return hit

    # 3) Legacy static candidate paths.
    for cand in _ADB_CANDIDATE_PATHS:
        hit = _dedup_hit(cand)
        if hit:
            return hit

    # 4) System PATH fallback.
    found = shutil.which("adb")
    if found:
        return found
    raise AdbError(
        "adb executable not found. Ensure LDPlayer / MuMu is installed or add platform-tools to PATH."
    )


def parse_screencap_raw(raw: bytes | bytearray) -> Image.Image:
    """Parse Android raw ``exec-out screencap`` RGBA stream (12-byte or 16-byte header) into RGB PIL Image."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 12:
        raise AdbError("ADB raw screencap stream is empty or truncated.")
    w, h, fmt = struct.unpack_from("<III", raw, 0)
    if w <= 0 or h <= 0 or w > 8192 or h > 8192 or fmt != 1:
        raise AdbError(f"Unsupported ADB raw screencap header: {w}x{h} fmt={fmt}")
    px_len = w * h * 4
    if len(raw) == 12 + px_len:
        hdr_len = 12
    elif len(raw) == 16 + px_len:
        hdr_len = 16
    else:
        raise AdbError(f"Unexpected ADB raw screencap length: got {len(raw)}, expected {12 + px_len} or {16 + px_len}")
    rgba = Image.frombuffer("RGBA", (w, h), bytes(raw[hdr_len : hdr_len + px_len]), "raw", "RGBA", 0, 1)
    return rgba.convert("RGB")


class Adb:
    """Lightweight subprocess wrapper around a target ADB serial."""

    def __init__(self, serial: str = DEFAULT_SERIAL, adb_path: str | None = None, timeout: float = 20.0):
        self.serial = serial
        self.adb = adb_path or find_adb()
        self.timeout = timeout

    def _run(self, *args: str, binary: bool = False, timeout: float | None = None) -> bytes | str:
        cmd = [self.adb, "-s", self.serial, *args]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout or self.timeout,
                check=False,
                creationflags=_NO_WINDOW,
            )
        except FileNotFoundError as exc:
            raise AdbError(f"adb cannot be executed: {self.adb}") from exc
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"adb command timed out: {' '.join(args)}") from exc
        if proc.returncode != 0:
            msg = proc.stderr.decode("utf-8", "ignore").strip() or proc.stdout.decode("utf-8", "ignore").strip()
            raise AdbError(f"adb {' '.join(args)} failed: {msg}")
        return proc.stdout if binary else proc.stdout.decode("utf-8", "ignore")

    def shell(self, *args: str, timeout: float | None = None) -> str:
        return str(self._run("shell", *args, timeout=timeout))

    def foreground_package(self) -> str:
        """Return foreground Android package name, or empty string if unavailable."""
        try:
            out = self.shell(
                "dumpsys window | grep -E 'mCurrentFocus|mFocusedApp' 2>/dev/null || dumpsys window",
                timeout=6.0,
            )
        except AdbError:
            return ""
        return _extract_foreground_package(out) or ""

    def connect(self) -> ScreenMeta:
        """Connect to serial and verify ``device`` state + screen dimensions."""
        try:
            proc = subprocess.run(
                [self.adb, "connect", self.serial],
                capture_output=True,
                timeout=10.0,
                check=False,
                creationflags=_NO_WINDOW,
            )
            out = proc.stdout.decode("utf-8", "ignore") + proc.stderr.decode("utf-8", "ignore")
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AdbError(f"adb connect {self.serial} failed: {exc}") from exc
        if "cannot" in out.lower() or "failed" in out.lower():
            raise AdbError(f"Cannot connect to {self.serial}: {out.strip()}")
        state = str(self._run("get-state", timeout=8.0)).strip()
        if state != "device":
            raise AdbError(f"{self.serial} state is {state!r} (expected 'device').")
        return self.meta()

    def meta(self) -> ScreenMeta:
        w, h = 0, 0
        size_out = self.shell("wm", "size")
        # Prefer Override size when present; fall back to Physical size.
        for pattern in (r"Override size:\s*(\d+)x(\d+)", r"Physical size:\s*(\d+)x(\d+)"):
            m = re.search(pattern, size_out)
            if m:
                w, h = int(m.group(1)), int(m.group(2))
                break
        density_out = self.shell("wm", "density")
        dm = re.search(r"(?:Override|Physical) density:\s*(\d+)", density_out)
        density = int(dm.group(1)) if dm else 0
        if w <= 0 or h <= 0:
            raise AdbError(f"Unable to parse screen dimensions from `wm size`: {size_out!r}")
        return ScreenMeta(width=w, height=h, density=density, serial=self.serial)

    def screencap(self) -> Image.Image:
        """Capture PNG screenshot over ADB and return an RGB PIL Image."""
        raw = self._run("exec-out", "screencap", "-p", binary=True)
        if not isinstance(raw, (bytes, bytearray)) or raw[:8] != b"\x89PNG\r\n\x1a\n":
            raise AdbError("ADB screencap did not return a valid PNG stream.")
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def screencap_raw(self) -> Image.Image:
        """Capture raw RGBA screenshot via ``exec-out screencap`` (no PNG encode/decode overhead)."""
        raw = self._run("exec-out", "screencap", binary=True)
        return parse_screencap_raw(raw if isinstance(raw, (bytes, bytearray)) else b"")

    def screencap_fast(self) -> tuple[Image.Image, str]:
        """Try raw ``exec-out screencap`` first, falling back to PNG ``screencap -p``."""
        try:
            return (self.screencap_raw(), "adb_raw")
        except AdbError:
            return (self.screencap(), "adb_png")

    def tap(self, x: int, y: int) -> None:
        """Read-only UI inspection tap only (tab/popup switching; never gameplay-confirming clicks)."""
        self.shell("input", "tap", str(int(x)), str(int(y)))

    def long_press(self, x: int, y: int, duration_ms: int = 650) -> None:
        """Read-only UI inspection long-press (opening support card detail popup on formation screen)."""
        xi, yi, dur = str(int(x)), str(int(y)), str(max(200, int(duration_ms)))
        self.shell("input", "swipe", xi, yi, xi, yi, dur)


def _is_private_ipv4(ip: str) -> bool:
    parts = ip.split(".")
    if len(parts) != 4 or not all(p.isdigit() for p in parts):
        return False
    a, b = int(parts[0]), int(parts[1])
    return a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168)


def local_ips() -> list[str]:
    """Return local RFC1918 IPv4 addresses (helps reach LDPlayer bound on 0.0.0.0 when MuMu owns 127.0.0.1)."""
    out: list[str] = []
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("223.5.5.5", 53))
            out.append(sock.getsockname()[0])
        finally:
            sock.close()
    except OSError:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip not in out:
                out.append(ip)
    except OSError:
        pass
    return [ip for ip in out if _is_private_ipv4(ip)]


def connect_candidates(
    adb_path: str,
    timeout: float = 1.5,
    extra_ports: Iterable[int] = (),
) -> None:
    """Probe common emulator ADB ports in parallel on 127.0.0.1 and local LAN IPs."""
    ports = list(dict.fromkeys([*CANDIDATE_PORTS, *(int(p) for p in extra_ports if int(p) > 0)]))
    hosts = ["127.0.0.1", *local_ips()]
    targets = [(host, port) for host in hosts for port in ports]
    if not targets:
        return

    def _connect_one(target: tuple[str, int]) -> None:
        host, port = target
        try:
            subprocess.run(
                [adb_path, "connect", f"{host}:{port}"],
                capture_output=True,
                timeout=timeout,
                check=False,
                creationflags=_NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass

    with ThreadPoolExecutor(max_workers=min(32, len(targets))) as pool:
        list(pool.map(_connect_one, targets))


def _raw_devices(adb_path: str) -> list[dict]:
    try:
        proc = subprocess.run(
            [adb_path, "devices", "-l"],
            capture_output=True,
            timeout=10.0,
            check=False,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdbError(f"Failed to run `adb devices -l`: {exc}") from exc

    out = proc.stdout.decode("utf-8", "ignore")
    devs: list[dict] = []
    for line in out.splitlines()[1:]:
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        model = ""
        for part in parts[2:]:
            if part.startswith("model:"):
                model = part[len("model:") :]
        devs.append({"serial": parts[0], "state": parts[1], "model": model})
    return devs


def list_devices(
    adb_path: str | None = None,
    connect: str | bool = "auto",
    extra_ports: Iterable[int] = (),
) -> list[dict]:
    """List ADB devices, optionally sweeping candidate emulator ports first."""
    global _swept_once
    path = adb_path or find_adb()
    devs = _raw_devices(path)
    need_sweep = connect is True or (
        connect == "auto" and (not _swept_once or not any(d["state"] == "device" for d in devs))
    )
    if need_sweep:
        connect_candidates(path, extra_ports=extra_ports)
        _swept_once = True
        devs = _raw_devices(path)
    return devs


def _extract_foreground_package(out: str) -> str | None:
    for pat in (
        r"mCurrentFocus=Window\{[^}]*?\s+([\w.]+)/",
        r"mFocusedApp=ActivityRecord\{[^}]*?\s+([\w.]+)/",
    ):
        m = re.search(pat, out)
        if m:
            return m.group(1)
    return None


def parse_describe(out: str) -> dict:
    """Parse batched device property + wm size + dumpsys window output."""
    m_model = re.search(r"^M=(.*)$", out, re.M)
    m_ser = re.search(r"^S=(.*)$", out, re.M)
    m_aid = re.search(r"^A=(.*)$", out, re.M)
    model = m_model.group(1).strip() if m_model else ""
    serialno = m_ser.group(1).strip() if m_ser else ""
    android_id = m_aid.group(1).strip() if m_aid else ""
    if serialno.lower() in ("unknown", "null", "none"):
        serialno = ""
    if android_id.lower() in ("", "null", "unknown", "none"):
        android_id = ""

    size = ""
    for pat in (r"Override size:\s*(\d+)x(\d+)", r"Physical size:\s*(\d+)x(\d+)", r"(\d+)x(\d+)"):
        m_size = re.search(pat, out)
        if m_size:
            size = f"{m_size.group(1)}x{m_size.group(2)}"
            break

    pkg = _extract_foreground_package(out)
    return {
        "model": model,
        "serialno": serialno,
        "android_id": android_id,
        "size": size,
        "foreground": pkg or "",
        "app": PACKAGE_LABELS.get(pkg or "", pkg or ""),
        "is_uma": pkg in UMA_PACKAGES,
    }


def describe(serial: str, adb_path: str | None = None, timeout: float = 8.0) -> dict:
    """Collect model, serialno, android_id, screen size, and foreground app in one shell round-trip."""
    adb = Adb(serial, adb_path=adb_path, timeout=timeout)
    try:
        out = adb.shell(
            "echo M=$(getprop ro.product.model); "
            "echo S=$(getprop ro.serialno); "
            "echo A=$(settings get secure android_id); "
            "wm size; "
            "(dumpsys window | grep -E 'mCurrentFocus|mFocusedApp' 2>/dev/null || dumpsys window)",
            timeout=timeout,
        )
    except AdbError as exc:
        return {"error": str(exc)}
    return parse_describe(out)


def _serial_rank(serial: str) -> tuple[int, str]:
    if serial.startswith("127.0.0.1:"):
        return (0, serial)
    if ":" in serial:
        return (1, serial)
    return (2, serial)


def dedupe_devices(rows: list[dict]) -> list[dict]:
    """Deduplicate multiple ADB serials pointing to the same VM via serialno / android_id."""
    kept: dict[str, dict] = {}
    order: list[str] = []
    for row in rows:
        key = row.get("serialno") or row.get("android_id") or row["serial"]
        prev = kept.get(key)
        if prev is None:
            kept[key] = row
            order.append(key)
        else:
            if _serial_rank(row["serial"]) < _serial_rank(prev["serial"]):
                kept[key] = row
    return [kept[k] for k in order]


def probe(serial: str = DEFAULT_SERIAL, adb_path: str | None = None) -> dict:
    """Diagnostic connectivity and ADB screencap timing probe."""
    adb = Adb(serial, adb_path=adb_path)
    meta = adb.connect()
    t0 = time.perf_counter()
    img = adb.screencap()
    cost_ms = round((time.perf_counter() - t0) * 1000)
    desc = describe(meta.serial, adb_path=adb.adb)
    return {
        "adb": adb.adb,
        "serial": meta.serial,
        "size": f"{meta.width}x{meta.height}",
        "density": meta.density,
        "frame_ms": cost_ms,
        "frame_size": f"{img.width}x{img.height}",
        "android": adb.shell("getprop", "ro.build.version.release").strip(),
        "foreground": desc.get("foreground", ""),
        "is_uma": bool(desc.get("is_uma", False)),
    }
