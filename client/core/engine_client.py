"""Local C++ ``uma_engine.exe`` subprocess lifecycle manager and HTTP/JSON client."""

from __future__ import annotations

import atexit
import ctypes
import os
import socket
import subprocess
import threading
import time
import weakref
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from client.paths import find_default_model, get_app_dir, get_data_dir, get_engine_executable


def resolve_engine_models(
    scenario: str = "uaf",
    model_high: str | Path | None = None,
    model_balanced: str | Path | None = None,
    larc_model_high: str | Path | None = None,
    larc_model_balanced: str | Path | None = None,
) -> dict[str, Path | None]:
    """Resolve UAF and L'Arc ONNX model paths with automatic ``models/`` fallback.

    Custom ``model_high`` / ``model_balanced`` values override the active ``scenario``
    while keeping default ``models/<scenario>_standard_<fp16|int8>.onnx`` weights loaded
    for both UAF and L'Arc so runtime scenario switching works without restarting.
    """
    uaf_high: Path | None = None
    uaf_bal: Path | None = None
    larc_high: Path | None = Path(larc_model_high) if larc_model_high else None
    larc_bal: Path | None = Path(larc_model_balanced) if larc_model_balanced else None

    if scenario == "larc":
        if model_high and larc_high is None:
            larc_high = Path(model_high)
        if model_balanced and larc_bal is None:
            larc_bal = Path(model_balanced)
    else:
        if model_high:
            uaf_high = Path(model_high)
        if model_balanced:
            uaf_bal = Path(model_balanced)

    if uaf_high is None:
        uaf_high = find_default_model("uaf", "high")
    if uaf_bal is None:
        uaf_bal = find_default_model("uaf", "balanced")
    if larc_high is None:
        larc_high = find_default_model("larc", "high")
    if larc_bal is None:
        larc_bal = find_default_model("larc", "balanced")

    return {
        "model_high": uaf_high,
        "model_balanced": uaf_bal,
        "larc_model_high": larc_high,
        "larc_model_balanced": larc_bal,
    }

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_ACTIVE_MANAGERS: weakref.WeakSet["EngineProcessManager"] = weakref.WeakSet()


def _cleanup_active_managers() -> None:
    for mgr in list(_ACTIVE_MANAGERS):
        try:
            mgr.stop()
        except Exception:
            pass


atexit.register(_cleanup_active_managers)


class EngineError(RuntimeError):
    """Raised when launching, connecting to, or querying ``uma_engine`` fails."""


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _is_port_available(host: str, port: int) -> bool:
    """Return True only when ``(host, port)`` has no active listener and can be bound."""
    if port <= 0:
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.15)
            if probe.connect_ex((host, port)) == 0:
                return False
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            srv.bind((host, port))
            return True
    except OSError:
        return False


def _attach_kill_on_close_job(proc: subprocess.Popen[Any]) -> int | None:
    """Attach a Windows child process to a Job Object that kills it if the parent exits."""
    if os.name != "nt":
        return None
    proc_handle = getattr(proc, "_handle", None)
    if not proc_handle:
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000) | JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK (0x1000)
        info.BasicLimitInformation.LimitFlags = 0x2000
        JobObjectExtendedLimitInformation = 9
        if not kernel32.SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            kernel32.CloseHandle(job)
            return None
        if not kernel32.AssignProcessToJobObject(job, ctypes.c_void_p(int(proc_handle))):
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _close_job_handle(job_handle: int | None) -> None:
    if os.name != "nt" or not job_handle:
        return
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle(ctypes.c_void_p(int(job_handle)))
    except Exception:
        pass


class EngineClient:
    """Typed HTTP/JSON client for ``uma_engine.exe`` local API."""

    def __init__(self, base_url: str = "http://127.0.0.1:18765", timeout_s: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._session = requests.Session()
        host = (urlparse(self.base_url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            self._session.trust_env = False

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "EngineClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            resp = self._session.request(
                method,
                url,
                json=payload,
                timeout=self.timeout_s if timeout_s is None else float(timeout_s),
            )
        except requests.RequestException as exc:
            raise EngineError(f"Engine HTTP request {method} {path} failed: {exc}") from exc

        try:
            body = resp.json()
        except ValueError as exc:
            raise EngineError(
                f"Engine returned non-JSON response ({resp.status_code}) on {path}: {resp.text[:300]}"
            ) from exc

        if resp.status_code >= 400:
            err_msg = body.get("error") if isinstance(body, dict) else str(body)
            raise EngineError(f"Engine {path} returned HTTP {resp.status_code}: {err_msg}")
        if not isinstance(body, dict):
            raise EngineError(f"Engine {path} returned unexpected JSON type: {type(body).__name__}")
        return body

    def health(self, timeout_s: float | None = 2.0) -> dict[str, Any]:
        return self._request("GET", "/api/v1/health", timeout_s=timeout_s)

    def infer_turn(self, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        return self._request("POST", "/api/v1/infer/turn", payload=payload, timeout_s=timeout_s)

    def infer_event(self, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        return self._request("POST", "/api/v1/infer/event", payload=payload, timeout_s=timeout_s)


class EngineProcessManager:
    """Manages local ``uma_engine.exe --serve`` subprocess startup, health polling, and teardown."""

    def __init__(
        self,
        executable: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 18765,
        profile: str = "auto",
        data_dir: str | Path | None = None,
        model_high: str | Path | None = None,
        model_balanced: str | Path | None = None,
        larc_model_high: str | Path | None = None,
        larc_model_balanced: str | Path | None = None,
        scenario: str = "uaf",
        startup_timeout_s: float = 15.0,
    ):
        self.explicit_executable = Path(executable) if executable else None
        self.host = host
        self.requested_port = int(port)
        self.port = self.requested_port
        self.profile = profile
        self.scenario = scenario
        self.data_dir = Path(data_dir) if data_dir else get_data_dir()
        self.model_high = Path(model_high) if model_high else None
        self.model_balanced = Path(model_balanced) if model_balanced else None
        self.larc_model_high = Path(larc_model_high) if larc_model_high else None
        self.larc_model_balanced = Path(larc_model_balanced) if larc_model_balanced else None
        self.startup_timeout_s = float(startup_timeout_s)

        self._proc: subprocess.Popen[str] | None = None
        self._job_handle: int | None = None
        self._logs: deque[str] = deque(maxlen=300)
        self._reader_thread: threading.Thread | None = None
        self._client: EngineClient | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def recent_logs(self) -> str:
        return "\n".join(self._logs)

    def resolve_executable(self) -> Path:
        if self.explicit_executable is not None:
            if not self.explicit_executable.is_file():
                raise EngineError(f"Engine executable not found at explicit path: {self.explicit_executable}")
            return self.explicit_executable
        found = get_engine_executable()
        if found is None or not found.is_file():
            raise EngineError(
                "uma_engine.exe not found. Set UMA_ENGINE_PATH, place binary in app/bin directory, or add to PATH."
            )
        return found

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _drain_output(self, proc: subprocess.Popen[str]) -> None:
        pipe = proc.stdout
        if pipe is None:
            return
        try:
            for line in iter(pipe.readline, ""):
                self._logs.append(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    @staticmethod
    def _cli_path(path: Path, base_dir: Path | None) -> str:
        if base_dir is not None:
            try:
                rel = path.resolve().relative_to(base_dir.resolve())
                return str(rel)
            except Exception:
                pass
        return str(path)

    def build_command(self, exe_path: Path, port: int, base_dir: Path | None = None) -> list[str]:
        cmd = [
            str(exe_path),
            "--serve",
            "--host",
            self.host,
            "--port",
            str(port),
            "--profile",
            self.profile,
            "--scenario",
            self.scenario,
            "--data",
            self._cli_path(self.data_dir, base_dir),
        ]
        if self.model_high and self.model_high.is_file():
            cmd.extend(["--model-high", self._cli_path(self.model_high, base_dir)])
        if self.model_balanced and self.model_balanced.is_file():
            cmd.extend(["--model-balanced", self._cli_path(self.model_balanced, base_dir)])
        if self.larc_model_high and self.larc_model_high.is_file():
            cmd.extend(["--larc-model-high", self._cli_path(self.larc_model_high, base_dir)])
        if self.larc_model_balanced and self.larc_model_balanced.is_file():
            cmd.extend(["--larc-model-balanced", self._cli_path(self.larc_model_balanced, base_dir)])
        return cmd

    def start(self) -> EngineClient:
        if self.is_running() and self._client is not None:
            return self._client

        exe_path = self.resolve_executable().resolve()
        if not self.data_dir.is_dir():
            raise EngineError(f"Engine data directory not found: {self.data_dir}")

        self._logs.clear()
        if self.requested_port == 0:
            self.port = _find_free_port(self.host)
        elif not _is_port_available(self.host, self.requested_port):
            fallback_port = _find_free_port(self.host)
            self._logs.append(
                f"[EngineProcessManager] Port {self.requested_port} is already in use; "
                f"launching managed engine on free port {fallback_port} instead."
            )
            self.port = fallback_port
        else:
            self.port = self.requested_port

        app_dir = get_app_dir()
        cwd = str(app_dir) if app_dir.is_dir() else None
        cmd = self.build_command(exe_path, self.port, base_dir=app_dir if cwd else None)

        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=_NO_WINDOW,
            )
        except OSError as exc:
            raise EngineError(f"Failed to start {exe_path}: {exc}") from exc

        self._job_handle = _attach_kill_on_close_job(self._proc)
        _ACTIVE_MANAGERS.add(self)
        self._reader_thread = threading.Thread(
            target=self._drain_output,
            args=(self._proc,),
            daemon=True,
        )
        self._reader_thread.start()

        client = EngineClient(self.base_url, timeout_s=10.0)
        deadline = time.monotonic() + self.startup_timeout_s
        last_err: str = ""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                if self._reader_thread is not None:
                    self._reader_thread.join(timeout=1.0)
                client.close()
                raise EngineError(
                    f"uma_engine exited prematurely with code {rc}.\nLogs:\n{self.recent_logs}"
                )
            try:
                client.health(timeout_s=0.5)
                if self._proc.poll() is not None:
                    continue
                self._client = client
                return client
            except EngineError as exc:
                last_err = str(exc)
                time.sleep(0.05)

        self.stop()
        client.close()
        raise EngineError(
            f"Timed out waiting {self.startup_timeout_s:.1f}s for engine health ({last_err}).\nLogs:\n{self.recent_logs}"
        )

    def stop(self, timeout_s: float = 3.0) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except OSError:
                    pass
            if self._reader_thread is not None and self._reader_thread.is_alive():
                self._reader_thread.join(timeout=1.0)
        self._reader_thread = None
        _close_job_handle(self._job_handle)
        self._job_handle = None

    def restart(self) -> EngineClient:
        self.stop()
        return self.start()

    def client(self) -> EngineClient:
        if not self.is_running() or self._client is None:
            return self.start()
        return self._client

    def __enter__(self) -> "EngineProcessManager":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
