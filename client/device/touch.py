"""Fast read-only touch backends (MaaTouch persistent stream and MuMu 12 native IPC).

Runtime design & compliance (VISION_UPGRADE_V2.2_PLAN.md Sections 3.1, 3.2, 6.1, 6.3):
- Zero runtime ``adb shell input tap`` calls.
- ``MaaTouchClient`` pushes ``assets/bin/maatouch`` once per connection (or reconnect),
  launches a persistent ``app_process`` stream (direct ADB server ``127.0.0.1:5037``
  socket or ``CREATE_NO_WINDOW`` subprocess pipe), parses the mandatory ``^`` handshake
  header for ``(max_contacts, max_x, max_y, max_pressure)``, and writes ``d/c`` ->
  ``15..25ms`` hold -> ``u/c`` commands over the open stream.
- ``MuMuIpcTouch`` calls ``nemu_input_event_touch_down`` -> ``15..30ms`` hold ->
  ``nemu_input_event_touch_up`` through ``external_renderer_ipc.dll`` with portrait/
  orientation validation and deterministic handle cleanup.
- All logical ``720x1280`` taps unmap through :class:`ContentRect` to native Android
  touch coordinates ``(max_x, max_y)``.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import queue
import re
import socket
import subprocess
import threading
import time
import weakref
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from client.device.adb import find_adb
from client.device.emulators import EmulatorDevice, resolve_mumu_connect_dirs, resolve_mumu_ipc_dll
from client.paths import get_maatouch_path
from client.vision.core.anchor_align import CANVAS_HEIGHT, CANVAS_WIDTH, ContentRect

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_MAATOUCH_MAIN_CLASS = "com.shxyke.MaaTouch.App"
_MAATOUCH_REMOTE_PATH = "/data/local/tmp/maatouch"
_MAATOUCH_HEADER_RE = re.compile(r"^\s*\^\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")

if os.name == "nt":
    from ctypes import wintypes


class TouchError(RuntimeError):
    """Raised when connecting to or injecting a read-only touch event fails."""


def parse_maatouch_header(line: str) -> tuple[int, int, int, int]:
    """Parse MaaTouch handshake header ``^ <max_contacts> <max_x> <max_y> <max_pressure>``."""
    m = _MAATOUCH_HEADER_RE.match(line or "")
    if not m:
        raise TouchError(f"Invalid MaaTouch handshake header: {line!r}")
    max_contacts, max_x, max_y, max_pressure = (int(m.group(i)) for i in range(1, 5))
    if max_contacts <= 0 or max_x <= 0 or max_y <= 0 or max_pressure <= 0:
        raise TouchError(
            f"Invalid MaaTouch bounds in header {line!r}: "
            f"contacts={max_contacts}, max_x={max_x}, max_y={max_y}, pressure={max_pressure}"
        )
    return (max_contacts, max_x, max_y, max_pressure)


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(val)))


def _encode_adb_packet(payload: str) -> bytes:
    data = payload.encode("utf-8")
    return f"{len(data):04x}".encode("ascii") + data


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise TouchError("ADB server closed socket unexpectedly.")
        buf.extend(chunk)
    return bytes(buf)


def _read_adb_status(sock: socket.socket) -> None:
    status = _recv_exact(sock, 4)
    if status == b"OKAY":
        return
    if status == b"FAIL":
        ln = int(_recv_exact(sock, 4).decode("ascii"), 16)
        msg = _recv_exact(sock, ln).decode("utf-8", "ignore")
        raise TouchError(f"ADB server rejected request: {msg}")
    raise TouchError(f"Unexpected ADB server status: {status!r}")


def _read_line_from_socket(sock: socket.socket, deadline: float, remainder: bytearray) -> str:
    while True:
        nl = remainder.find(b"\n")
        if nl >= 0:
            raw = bytes(remainder[:nl]).rstrip(b"\r")
            del remainder[: nl + 1]
            return raw.decode("utf-8", "ignore")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TouchError("Timed out waiting for MaaTouch handshake header.")
        sock.settimeout(remaining)
        chunk = sock.recv(256)
        if not chunk:
            raise TouchError("MaaTouch stream closed before sending '^' handshake header.")
        remainder.extend(chunk)


class _SocketStreamAdapter:
    """Thin write/flush/close wrapper over a connected ADB ``shell:`` TCP socket."""

    def __init__(self, sock: socket.socket, initial_buf: bytearray | None = None):
        self._sock = sock
        self._initial_buf = initial_buf or bytearray()

    def write(self, data: bytes) -> int:
        self._sock.sendall(data)
        return len(data)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass


class FastTouchClient(ABC):
    """Abstract base class for persistent read-only UI inspection touch clients."""

    backend_name: str = "base"

    def __init__(self, register_atexit: bool = True) -> None:
        self.max_contacts: int = 1
        self.max_x: int = CANVAS_WIDTH
        self.max_y: int = CANVAS_HEIGHT
        self.max_pressure: int = 50
        self._lock = threading.RLock()
        self._closed = False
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

    def _unregister_atexit(self) -> None:
        if self._atexit_cb is not None:
            try:
                atexit.unregister(self._atexit_cb)
            except Exception:
                pass
            self._atexit_cb = None

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the persistent touch transport is active."""

    @abstractmethod
    def connect(self) -> None:
        """Initialize the persistent touch transport and populate ``(max_x, max_y)``."""

    @abstractmethod
    def tap_raw(self, x: int, y: int, hold_ms: int | None = None) -> None:
        """Send a short read-only tap in native touch coordinates ``(0..max_x, 0..max_y)``."""

    @abstractmethod
    def long_press_raw(self, x: int, y: int, duration_ms: int = 650) -> None:
        """Send a read-only long-press in native touch coordinates."""

    def tap(self, x: int, y: int, hold_ms: int | None = None) -> None:
        """Alias for :meth:`tap_raw`."""
        self.tap_raw(x, y, hold_ms=hold_ms)

    def long_press(self, x: int, y: int, duration_ms: int = 650) -> None:
        """Alias for :meth:`long_press_raw`."""
        self.long_press_raw(x, y, duration_ms=duration_ms)

    def _resolve_rect(
        self,
        rect: ContentRect | None,
        cap_size: tuple[int, int] | None,
    ) -> ContentRect:
        if rect is not None:
            return rect
        if cap_size is not None and cap_size[0] > 0 and cap_size[1] > 0:
            return ContentRect.identity(cap_size[0], cap_size[1])
        return ContentRect.identity(CANVAS_WIDTH, CANVAS_HEIGHT)

    def _validate_capture_rect(self, rect: ContentRect) -> None:
        """Optional hook validating capture rect compatibility with touch coordinate space."""

    def tap_canvas(
        self,
        x_720: float,
        y_1280: float,
        rect: ContentRect | None = None,
        *,
        cap_size: tuple[int, int] | None = None,
        hold_ms: int | None = None,
    ) -> tuple[int, int]:
        """Unmap logical ``720x1280`` coords via ``ContentRect`` and inject a tap."""
        with self._lock:
            if not self.is_connected:
                self.connect()
            use_rect = self._resolve_rect(rect, cap_size)
            self._validate_capture_rect(use_rect)
            tx, ty = use_rect.unmap_point(x_720, y_1280, self.max_x, self.max_y)
            self.tap_raw(tx, ty, hold_ms=hold_ms)
            return (tx, ty)

    def long_press_canvas(
        self,
        x_720: float,
        y_1280: float,
        duration_ms: int = 650,
        rect: ContentRect | None = None,
        *,
        cap_size: tuple[int, int] | None = None,
    ) -> tuple[int, int]:
        """Unmap logical ``720x1280`` coords via ``ContentRect`` and inject a long-press."""
        with self._lock:
            if not self.is_connected:
                self.connect()
            use_rect = self._resolve_rect(rect, cap_size)
            self._validate_capture_rect(use_rect)
            tx, ty = use_rect.unmap_point(x_720, y_1280, self.max_x, self.max_y)
            self.long_press_raw(tx, ty, duration_ms=duration_ms)
            return (tx, ty)

    def close(self) -> None:
        """Close the persistent transport and release resources."""
        self._closed = True
        self._unregister_atexit()

    def __enter__(self) -> "FastTouchClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class MaaTouchClient(FastTouchClient):
    """Persistent MaaTouch ``app_process`` touch client for LDPlayer 9 / generic emulators."""

    backend_name = "maatouch"

    def __init__(
        self,
        serial: str,
        adb_path: str | None = None,
        maatouch_local_path: Path | None = None,
        remote_path: str = _MAATOUCH_REMOTE_PATH,
        hold_ms: int = 25,
        transport: str = "auto",
        adb_server_host: str = "127.0.0.1",
        adb_server_port: int = 5037,
        connect_timeout: float = 5.0,
        sleep_fn: Callable[[float], None] | None = None,
        popen_fn: Callable[..., Any] | None = None,
        push_fn: Callable[[], None] | None = None,
        socket_factory: Callable[[], socket.socket] | None = None,
        register_atexit: bool = True,
    ) -> None:
        super().__init__(register_atexit=register_atexit)
        if not serial:
            raise TouchError("MaaTouchClient requires a non-empty ADB serial.")
        mode = transport.strip().lower()
        if mode not in ("auto", "adb_socket", "subprocess"):
            raise ValueError(f"Unsupported MaaTouch transport {transport!r}; expected auto|adb_socket|subprocess.")
        self.serial = serial
        self._adb_path = adb_path
        self.maatouch_local_path = Path(maatouch_local_path) if maatouch_local_path else get_maatouch_path()
        self.remote_path = remote_path
        self.hold_ms = _clamp_int(hold_ms, 15, 25)
        self.transport = mode
        self.adb_server_host = adb_server_host
        self.adb_server_port = int(adb_server_port)
        self.connect_timeout = float(connect_timeout)

        self._sleep = sleep_fn or time.sleep
        self._popen_fn = popen_fn or subprocess.Popen
        self._push_fn = push_fn
        self._socket_factory = socket_factory

        self._proc: Any | None = None
        self._stream: Any | None = None
        self._pushed: bool = False
        self.active_transport: str = ""
        self.push_count: int = 0
        self.connect_count: int = 0

    def _resolve_adb(self) -> str:
        if self._adb_path:
            return self._adb_path
        self._adb_path = find_adb()
        return self._adb_path

    @property
    def is_connected(self) -> bool:
        if self._stream is None:
            return False
        if self._proc is not None:
            poll = getattr(self._proc, "poll", None)
            if callable(poll) and poll() is not None:
                return False
        return True

    def _push_binary(self) -> None:
        if self._push_fn is not None:
            self._push_fn()
            self._pushed = True
            self.push_count += 1
            return
        if not self.maatouch_local_path.is_file():
            raise TouchError(
                f"MaaTouch binary not found at {self.maatouch_local_path}. "
                "Place the official Apache-2.0 binary at assets/bin/maatouch."
            )
        adb = self._resolve_adb()
        try:
            proc = subprocess.run(
                [adb, "-s", self.serial, "push", str(self.maatouch_local_path), self.remote_path],
                capture_output=True,
                timeout=8.0,
                check=False,
                creationflags=_NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TouchError(f"Failed to push MaaTouch binary to {self.serial}: {exc}") from exc
        if proc.returncode != 0:
            msg = proc.stderr.decode("utf-8", "ignore").strip() or proc.stdout.decode("utf-8", "ignore").strip()
            raise TouchError(f"adb push maatouch failed on {self.serial}: {msg}")
        self._pushed = True
        self.push_count += 1

    def _shell_command(self) -> str:
        return f"CLASSPATH={self.remote_path} app_process / {_MAATOUCH_MAIN_CLASS}"

    def _connect_via_adb_socket(self) -> None:
        sock = (
            self._socket_factory()
            if self._socket_factory is not None
            else socket.create_connection((self.adb_server_host, self.adb_server_port), timeout=self.connect_timeout)
        )
        try:
            sock.settimeout(self.connect_timeout)
            sock.sendall(_encode_adb_packet(f"host:transport:{self.serial}"))
            _read_adb_status(sock)
            sock.sendall(_encode_adb_packet(f"shell:{self._shell_command()}"))
            _read_adb_status(sock)

            remainder = bytearray()
            deadline = time.monotonic() + self.connect_timeout
            header: tuple[int, int, int, int] | None = None
            for _ in range(10):
                line = _read_line_from_socket(sock, deadline, remainder).strip()
                if not line:
                    continue
                if line.startswith("^"):
                    header = parse_maatouch_header(line)
                    break
            if header is None:
                raise TouchError("MaaTouch did not emit '^ <contacts> <max_x> <max_y> <pressure>' header.")
            if header[1] > header[2]:
                raise TouchError(
                    f"MaaTouch reported landscape bounds ({header[1]}x{header[2]}); expected 9:16 portrait orientation."
                )
            self.max_contacts, self.max_x, self.max_y, self.max_pressure = header
            sock.settimeout(None)
            self._stream = _SocketStreamAdapter(sock, initial_buf=remainder)
            self._proc = None
            self.active_transport = "adb_socket"

            def _drain_socket() -> None:
                try:
                    while True:
                        chunk = sock.recv(1024)
                        if not chunk:
                            break
                except OSError:
                    pass

            threading.Thread(target=_drain_socket, name="maatouch-sock-drain", daemon=True).start()
        except Exception:
            try:
                sock.close()
            except OSError:
                pass
            raise

    def _read_handshake_from_pipe(self, stdout: Any) -> tuple[int, int, int, int]:
        q: queue.Queue[str | Exception | None] = queue.Queue()

        def _reader() -> None:
            header_seen = False
            try:
                while True:
                    raw = stdout.readline()
                    if not raw:
                        if not header_seen:
                            q.put(None)
                        return
                    if header_seen:
                        # Continue draining stdout to prevent 4KB pipe deadlock over long sessions.
                        continue
                    line = raw.decode("utf-8", "ignore").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
                    if line:
                        q.put(line)
                        if line.startswith("^"):
                            header_seen = True
            except Exception as exc:
                if not header_seen:
                    q.put(exc)

        t = threading.Thread(target=_reader, name="maatouch-pipe-reader", daemon=True)
        t.start()
        deadline = time.monotonic() + self.connect_timeout
        lines_seen = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TouchError("Timed out waiting for MaaTouch '^' handshake header over subprocess pipe.")
            try:
                item = q.get(timeout=remaining)
            except queue.Empty as exc:
                raise TouchError("Timed out waiting for MaaTouch '^' handshake header over subprocess pipe.") from exc
            if isinstance(item, Exception):
                raise TouchError(f"Failed reading MaaTouch handshake header: {item}") from item
            if item is None:
                raise TouchError("MaaTouch subprocess closed before sending '^' handshake header.")
            lines_seen += 1
            if item.startswith("^"):
                return parse_maatouch_header(item)
            if lines_seen >= 10:
                raise TouchError("MaaTouch did not emit '^' handshake header within 10 lines.")

    def _connect_via_subprocess(self) -> None:
        adb = self._resolve_adb()
        cmd = [adb, "-s", self.serial, "shell", self._shell_command()]
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "bufsize": 0,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = _NO_WINDOW
        try:
            proc = self._popen_fn(cmd, **popen_kwargs)
        except OSError as exc:
            raise TouchError(f"Failed to launch persistent MaaTouch subprocess: {exc}") from exc

        try:
            if proc.stdin is None or proc.stdout is None:
                raise TouchError("MaaTouch subprocess did not expose stdin/stdout pipes.")
            header = self._read_handshake_from_pipe(proc.stdout)
            if header[1] > header[2]:
                raise TouchError(
                    f"MaaTouch reported landscape bounds ({header[1]}x{header[2]}); expected 9:16 portrait orientation."
                )
            self.max_contacts, self.max_x, self.max_y, self.max_pressure = header
            self._proc = proc
            self._stream = proc.stdin
            self.active_transport = "subprocess"
        except Exception:
            self._terminate_process(proc)
            raise

    @staticmethod
    def _terminate_process(proc: Any) -> None:
        for stream_name in ("stdin", "stdout", "stderr"):
            st = getattr(proc, stream_name, None)
            if st is not None:
                try:
                    st.close()
                except Exception:
                    pass
        terminate = getattr(proc, "terminate", None)
        wait = getattr(proc, "wait", None)
        kill = getattr(proc, "kill", None)
        if callable(terminate):
            try:
                terminate()
            except Exception:
                pass
        if callable(wait):
            try:
                wait(timeout=1.0)
                return
            except Exception:
                pass
        if callable(kill):
            try:
                kill()
            except Exception:
                pass

    def _close_stream_only(self) -> None:
        stream = self._stream
        proc = self._proc
        self._stream = None
        self._proc = None
        self.active_transport = ""
        if stream is not None:
            # Best-effort release so contact slot 0 never stays stuck down on disconnect.
            try:
                stream.write(b"u 0\nc\n")
                stream.flush()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if proc is not None:
            self._terminate_process(proc)

    def _validate_capture_rect(self, rect: ContentRect) -> None:
        cw, ch = int(rect.cap_w), int(rect.cap_h)
        if cw <= 0 or ch <= 0 or self.max_x <= 0 or self.max_y <= 0:
            return
        if (cw <= ch) != (self.max_x <= self.max_y):
            raise TouchError(
                f"MaaTouch capture orientation ({cw}x{ch}) mismatches "
                f"touch coordinate space ({self.max_x}x{self.max_y})."
            )

    def connect(self) -> None:
        with self._lock:
            self._closed = False
            if self.is_connected:
                return
            self._close_stream_only()
            if not self._pushed:
                self._push_binary()

            if self.transport == "adb_socket":
                self._connect_via_adb_socket()
            elif self.transport == "subprocess":
                self._connect_via_subprocess()
            else:
                try:
                    self._connect_via_adb_socket()
                except (OSError, TouchError):
                    self._connect_via_subprocess()
            self.connect_count += 1

    def _reconnect(self) -> None:
        self._close_stream_only()
        self._pushed = False
        self.connect()

    def _write_cmd(self, cmd: str) -> None:
        if self._stream is None:
            raise BrokenPipeError("MaaTouch stream is not connected.")
        payload = cmd.encode("ascii")
        self._stream.write(payload)
        self._stream.flush()

    def _send_touch_pulse(self, x: int, y: int, hold_ms: int) -> None:
        xi = _clamp_int(x, 0, self.max_x)
        yi = _clamp_int(y, 0, self.max_y)
        pressure = min(50, max(1, int(self.max_pressure)))
        down_cmd = f"d 0 {xi} {yi} {pressure}\nc\n"
        up_cmd = "u 0\nc\n"

        # Step 1: Ensure transport is connected BEFORE sending touch-down.
        if not self.is_connected:
            self._reconnect()

        # Step 2: Send touch-down. NEVER retry down_cmd after write/flush begins
        # (avoids silent double-tap if Android received d/c before ACK/flush failed).
        try:
            self._write_cmd(down_cmd)
        except (BrokenPipeError, ConnectionError, OSError) as exc:
            try:
                self._write_cmd(up_cmd)
            except Exception:
                pass
            self._close_stream_only()
            raise TouchError(f"MaaTouch touch-down failed (not retried for double-tap safety): {exc}") from exc

        # Step 3: Hold contact, then release. On release error close cleanly for next call.
        try:
            self._sleep(float(hold_ms) / 1000.0)
        finally:
            try:
                self._write_cmd(up_cmd)
            except (BrokenPipeError, ConnectionError, OSError):
                self._close_stream_only()

    def tap_raw(self, x: int, y: int, hold_ms: int | None = None) -> None:
        with self._lock:
            if not self.is_connected:
                self.connect()
            dur = self.hold_ms if hold_ms is None else _clamp_int(hold_ms, 15, 25)
            self._send_touch_pulse(x, y, hold_ms=dur)

    def long_press_raw(self, x: int, y: int, duration_ms: int = 650) -> None:
        with self._lock:
            if not self.is_connected:
                self.connect()
            dur = max(200, int(duration_ms))
            self._send_touch_pulse(x, y, hold_ms=dur)

    def close(self) -> None:
        with self._lock:
            self._close_stream_only()
            super().close()


class MuMuIpcTouch(FastTouchClient):
    """Native MuMu 12 IPC touch client via ``external_renderer_ipc.dll``."""

    backend_name = "mumu_ipc"

    def __init__(
        self,
        install_dir: str | Path | None = None,
        instance_index: int = 0,
        dll_path: str | Path | None = None,
        display_id: int = 0,
        hold_ms: int = 25,
        dll_handle_override: Any | None = None,
        existing_handle: int = 0,
        owns_handle: bool = True,
        sleep_fn: Callable[[float], None] | None = None,
        register_atexit: bool = True,
        connect_dirs: tuple[str, ...] | list[str] = (),
    ) -> None:
        super().__init__(register_atexit=register_atexit)
        self.install_dir = str(install_dir) if install_dir else ""
        self.instance_index = int(instance_index)
        self.display_id = int(display_id)
        self.hold_ms = _clamp_int(hold_ms, 15, 30)
        self.dll_path: Path | None = Path(dll_path) if dll_path else resolve_mumu_ipc_dll(install_dir)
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
        self._signatures_bound: bool = False
        self._handle: int = int(existing_handle) if existing_handle > 0 else 0
        self._owns_handle: bool = bool(owns_handle) if self._handle > 0 else True
        self._sleep = sleep_fn or time.sleep

    @property
    def is_connected(self) -> bool:
        return self._dll is not None and self._handle > 0

    def _ensure_dll(self) -> Any:
        if self._dll is not None:
            if not self._signatures_bound and isinstance(self._dll, ctypes.CDLL):
                self._bind_dll_signatures(self._dll)
                self._signatures_bound = True
            return self._dll
        if os.name != "nt":
            raise TouchError("MuMu IPC touch is only supported on Windows.")
        if self.dll_path is None or not self.dll_path.is_file():
            raise TouchError(f"MuMu external_renderer_ipc.dll not found: {self.dll_path}")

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
            for cookie in reversed(dll_dirs):
                try:
                    cookie.close()
                except Exception:
                    pass

        self._bind_dll_signatures(dll)
        self._dll = dll
        self._owns_dll = True
        self._signatures_bound = True
        return dll

    @staticmethod
    def _bind_dll_signatures(dll: Any) -> None:
        if hasattr(dll, "nemu_connect"):
            dll.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
            dll.nemu_connect.restype = ctypes.c_int
        if hasattr(dll, "nemu_disconnect"):
            dll.nemu_disconnect.argtypes = [ctypes.c_int]
            dll.nemu_disconnect.restype = None
        if hasattr(dll, "nemu_capture_display"):
            dll.nemu_capture_display.argtypes = [
                ctypes.c_int,
                ctypes.c_uint,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_ubyte),
            ]
            dll.nemu_capture_display.restype = ctypes.c_int
        dll.nemu_input_event_touch_down.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        dll.nemu_input_event_touch_down.restype = ctypes.c_int
        dll.nemu_input_event_touch_up.argtypes = [ctypes.c_int, ctypes.c_int]
        dll.nemu_input_event_touch_up.restype = ctypes.c_int

    def _query_display_size_and_check_orientation(self, dll: Any, handle: int) -> None:
        cap_fn = getattr(dll, "nemu_capture_display", None)
        if not callable(cap_fn):
            return
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        ret = int(cap_fn(handle, self.display_id, 0, ctypes.byref(w), ctypes.byref(h), None))
        if ret != 0 or w.value <= 0 or h.value <= 0:
            raise TouchError(f"MuMu IPC display query failed (ret={ret}, {w.value}x{h.value}).")
        if int(w.value) > int(h.value):
            raise TouchError(
                f"MuMu IPC display is landscape ({w.value}x{h.value}); expected 9:16 portrait orientation."
            )
        self.max_x = int(w.value)
        self.max_y = int(h.value)

    def check_orientation(self, capture_size: tuple[int, int]) -> bool:
        """Verify capture frame orientation matches the MuMu touch coordinate space."""
        cw, ch = int(capture_size[0]), int(capture_size[1])
        if cw <= 0 or ch <= 0 or self.max_x <= 0 or self.max_y <= 0:
            return False
        return (cw <= ch) == (self.max_x <= self.max_y)

    def _validate_capture_rect(self, rect: ContentRect) -> None:
        if not self.check_orientation((rect.cap_w, rect.cap_h)):
            raise TouchError(
                f"MuMu capture orientation ({rect.cap_w}x{rect.cap_h}) mismatches "
                f"touch coordinate space ({self.max_x}x{self.max_y})."
            )

    def connect(self) -> None:
        with self._lock:
            self._closed = False
            dll = self._ensure_dll()
            if self._handle <= 0:
                candidates: list[str] = []
                if self.active_connect_dir:
                    candidates.append(self.active_connect_dir)
                for d in self.connect_dirs:
                    if d not in candidates:
                        candidates.append(d)
                if not candidates:
                    raise TouchError("MuMu install_dir / connect_dirs is empty.")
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
                        self._owns_handle = True
                        break
                    errors.append(f"{cand!r} -> {handle}")
                if self._handle <= 0:
                    raise TouchError(
                        f"nemu_connect failed across {len(candidates)} candidate dir(s) "
                        f"(idx={self.instance_index}): {'; '.join(errors)}."
                    )
            try:
                self._query_display_size_and_check_orientation(dll, self._handle)
            except Exception:
                self._disconnect_quietly()
                raise

    def _disconnect_quietly(self) -> None:
        if self._owns_handle and self._dll is not None and self._handle > 0:
            try:
                self._dll.nemu_disconnect(self._handle)
            except Exception:
                pass
        if self._owns_handle:
            self._handle = 0

    def _send_touch_pulse(self, x: int, y: int, hold_ms: int) -> None:
        if not self.is_connected:
            self.connect()
        assert self._dll is not None
        xi = _clamp_int(x, 0, self.max_x)
        yi = _clamp_int(y, 0, self.max_y)
        ret = int(self._dll.nemu_input_event_touch_down(self._handle, self.display_id, xi, yi))
        if ret != 0:
            raise TouchError(f"nemu_input_event_touch_down({xi}, {yi}) failed with ret={ret}.")
        try:
            self._sleep(float(hold_ms) / 1000.0)
        finally:
            try:
                self._dll.nemu_input_event_touch_up(self._handle, self.display_id)
            except Exception:
                pass

    def tap_raw(self, x: int, y: int, hold_ms: int | None = None) -> None:
        with self._lock:
            dur = self.hold_ms if hold_ms is None else _clamp_int(hold_ms, 15, 30)
            self._send_touch_pulse(x, y, hold_ms=dur)

    def long_press_raw(self, x: int, y: int, duration_ms: int = 650) -> None:
        with self._lock:
            dur = max(200, int(duration_ms))
            self._send_touch_pulse(x, y, hold_ms=dur)

    def close(self) -> None:
        with self._lock:
            self._disconnect_quietly()
            # Intentionally avoid FreeLibrary() on external_renderer_ipc.dll because a
            # companion MuMuIpcCapture/MuMuIpcTouch may share the loaded module handle.
            # OS reclaims the module cleanly at process exit without UAF segfault risk.
            self._dll = None
            self._owns_dll = False
            super().close()


def create_touch_client(
    device: EmulatorDevice,
    backend: str = "auto",
    *,
    adb_path: str | None = None,
    maatouch_path: Path | None = None,
    mumu_dll_handle: Any | None = None,
    mumu_handle: int = 0,
    **kwargs: Any,
) -> FastTouchClient:
    """Create the fast read-only touch client for ``device`` (zero ``adb shell input tap``)."""
    mode = backend.strip().lower()
    if mode not in ("auto", "ldopengl", "wgc", "ldplayer", "mumu_ipc", "maatouch", "adb"):
        raise ValueError(f"Unsupported touch backend {backend!r}.")

    use_mumu = (
        mode == "mumu_ipc"
        or (mode == "auto" and device.kind == "mumu" and bool(device.mumu_ipc_dll or mumu_dll_handle))
    )
    if use_mumu:
        return MuMuIpcTouch(
            install_dir=device.mumu_install_dir,
            instance_index=device.index or 0,
            dll_path=device.mumu_ipc_dll,
            dll_handle_override=mumu_dll_handle,
            existing_handle=mumu_handle,
            owns_handle=(mumu_handle <= 0),
            connect_dirs=device.mumu_connect_dirs,
            **kwargs,
        )

    if not device.adb_serial:
        raise TouchError(
            f"Device {device.device_id} has neither MuMu IPC DLL nor ADB serial for fast touch."
        )
    return MaaTouchClient(
        serial=device.adb_serial,
        adb_path=adb_path,
        maatouch_local_path=maatouch_path,
        **kwargs,
    )
