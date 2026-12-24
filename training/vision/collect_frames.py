"""Silent background frame collector for Vision Pipeline v2.2.

Read-only tool: captures frames via :class:`PersistentCaptureSession` and
:class:`AnchorAlign` at 3~5 FPS (zero touch injection), applies ``180x320``
grayscale MAD change + stability gating and deduplication, and writes unique
``720x1280`` RGB PNGs to ``.gemini/vision_data/raw/<scenario>/``.

Example:
    python -m training.vision.collect_frames --scenario uaf --fps 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from client.core.fast_scanner import (
    DEFAULT_MOTION_MAD,
    DEFAULT_STABLE_FRAMES,
    DEFAULT_STABLE_MAD,
    WATCHER_SIZE,
    FrameStabilityWatcher,
    compute_frame_mad,
    to_watcher_gray,
)
from client.device.capture import FramePacket, PersistentCaptureSession, ensure_dpi_aware
from client.device.emulators import discover_devices, select_device


def default_output_dir(scenario: str) -> Path:
    """Return the isolated git-ignored raw frame directory for ``scenario``."""
    clean = (scenario or "uaf").strip().lower() or "uaf"
    return REPO_ROOT / ".gemini" / "vision_data" / "raw" / clean


def default_run_id() -> str:
    """Generate a unique per-session ``run_YYYYMMDD_HHMMSS`` identifier."""
    return datetime.now().strftime("run_%Y%m%d_%H%M%S")


class FrameCollector:
    """Deduplicating collector that writes settled ``720x1280`` PNGs to disk."""

    def __init__(
        self,
        output_dir: Path,
        scenario: str = "uaf",
        *,
        run_id: str | None = None,
        motion_mad_threshold: float = DEFAULT_MOTION_MAD,
        stable_mad_threshold: float = DEFAULT_STABLE_MAD,
        stable_frames_required: int = DEFAULT_STABLE_FRAMES,
        dedupe_mad_threshold: float = 2.0,
        watcher_size: tuple[int, int] = WATCHER_SIZE,
        max_recent_grays: int = 128,
        save_first_frame: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.scenario = (scenario or "uaf").strip().lower() or "uaf"
        self.run_id = (run_id or "").strip() or default_run_id()
        self.dedupe_mad_threshold = float(dedupe_mad_threshold)
        self.watcher_size = (int(watcher_size[0]), int(watcher_size[1]))
        self.max_recent_grays = max(1, int(max_recent_grays))
        self.save_first_frame = bool(save_first_frame)

        self.watcher = FrameStabilityWatcher(
            session=None,
            motion_mad_threshold=motion_mad_threshold,
            stable_mad_threshold=stable_mad_threshold,
            stable_frames_required=stable_frames_required,
            size=self.watcher_size,
        )
        self._recent_grays: list[np.ndarray] = []
        self._saved_hashes: set[str] = set()
        self.saved_count: int = 0
        self.skipped_duplicate_count: int = 0
        self._manifest_path = self.output_dir / "manifest.jsonl"

    def _is_duplicate(self, gray: np.ndarray, raw_hash: str) -> bool:
        if raw_hash in self._saved_hashes:
            return True
        for prev in self._recent_grays:
            if compute_frame_mad(prev, gray) < self.dedupe_mad_threshold:
                return True
        return False

    def _save_packet(self, packet: FramePacket, gray: np.ndarray, raw_hash: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        self.saved_count += 1
        out_path = self.output_dir / f"{self.scenario}_{ts_str}_{self.saved_count:05d}.png"
        packet.canvas.save(out_path, format="PNG")

        self._saved_hashes.add(raw_hash)
        self._recent_grays.append(gray)
        if len(self._recent_grays) > self.max_recent_grays:
            self._recent_grays.pop(0)

        meta = {
            "file": out_path.name,
            "run_id": self.run_id,
            "scenario": self.scenario,
            "seq": int(packet.seq),
            "timestamp": round(float(packet.timestamp), 4),
            "wall_time": datetime.now().isoformat(timespec="milliseconds"),
            "raw_size": list(packet.raw_size),
            "content_rect": list(packet.rect.as_tuple()),
            "sha1": raw_hash,
        }
        with self._manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
        return out_path

    def consider_frame(self, packet: FramePacket) -> Path | None:
        """Process one aligned ``FramePacket``; save and return path if newly settled & unique."""
        is_first = self.watcher._prev_gray is None
        triggered = self.watcher.feed_packet(packet)
        if not triggered and not (is_first and self.save_first_frame):
            return None

        gray = to_watcher_gray(packet.canvas, size=self.watcher_size)
        raw_hash = hashlib.sha1(packet.canvas.tobytes()).hexdigest()
        if self._is_duplicate(gray, raw_hash):
            self.skipped_duplicate_count += 1
            return None
        return self._save_packet(packet, gray, raw_hash)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m training.vision.collect_frames",
        description="Silent background 720x1280 frame collector for Vision Pipeline v2.2.",
    )
    p.add_argument("--scenario", default="uaf", help="Scenario folder name under .gemini/vision_data/raw/ (e.g. uaf, larc)")
    p.add_argument("--run-id", default=None, help="Run subfolder name (default: auto run_YYYYMMDD_HHMMSS)")
    p.add_argument("--device", default=None, help="Explicit device_id (e.g. ldplayer:0, mumu:0)")
    p.add_argument("--serial", default=None, help="Explicit ADB serial (e.g. 127.0.0.1:5555)")
    p.add_argument(
        "--backend",
        choices=("auto", "ldplayer", "mumu_ipc", "adb"),
        default="auto",
        help="Capture backend (default: auto; no silent ADB fallback on LDPlayer/MuMu)",
    )
    p.add_argument("--fps", type=float, default=4.0, help="Idle polling FPS (clamped to 3~5 FPS)")
    p.add_argument("--output-dir", default=None, help="Override output directory (default: .gemini/vision_data/raw/<scenario>)")
    p.add_argument("--motion-mad", type=float, default=DEFAULT_MOTION_MAD, help="Motion trigger MAD threshold")
    p.add_argument("--stable-mad", type=float, default=DEFAULT_STABLE_MAD, help="Stable frame MAD threshold")
    p.add_argument("--stable-frames", type=int, default=DEFAULT_STABLE_FRAMES, help="Consecutive stable frames required")
    p.add_argument("--dedupe-mad", type=float, default=2.0, help="Minimum MAD against recent saved frames")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after saving N frames (0 = unlimited)")
    p.add_argument("--duration-s", type=float, default=0.0, help="Stop after N seconds (0 = unlimited)")
    p.add_argument("--no-save-first", action="store_true", help="Wait for first motion before saving")
    p.add_argument("--list-devices", action="store_true", help="Print discovered devices and exit")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ensure_dpi_aware()
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    devices = discover_devices(connect=True)
    if args.list_devices:
        if not devices:
            print("No running emulator or ADB device found.")
            return 1
        for d in devices:
            print(f"{d.device_id}\tkind={d.kind}\ttitle={d.title}\tuma={d.is_uma}\tbackend={d.recommended_backend}\tserial={d.adb_serial}")
        return 0

    device = select_device(devices, device_id=args.device, serial=args.serial)
    run_id = (args.run_id or "").strip() or default_run_id()
    base_dir = Path(args.output_dir) if args.output_dir else default_output_dir(args.scenario)
    out_dir = base_dir / run_id
    collector = FrameCollector(
        output_dir=out_dir,
        scenario=args.scenario,
        run_id=run_id,
        motion_mad_threshold=args.motion_mad,
        stable_mad_threshold=args.stable_mad,
        stable_frames_required=args.stable_frames,
        dedupe_mad_threshold=args.dedupe_mad,
        save_first_frame=not args.no_save_first,
    )

    print(
        f"[collect_frames] device={device.device_id} backend={args.backend} "
        f"fps={args.fps:.1f} out={out_dir} (read-only, Ctrl+C to stop)"
    )

    def _on_error(msg: str) -> None:
        print(f"[collect_frames][warn] {msg}", flush=True)

    with PersistentCaptureSession.from_device(
        device,
        backend=args.backend,
        idle_fps=args.fps,
        on_error=_on_error,
    ) as session:
        session.set_mode(PersistentCaptureSession.MODE_IDLE, fps=args.fps)
        session.start()

        start_t = time.monotonic()
        last_seq = session.latest_seq
        poll_timeout = max(0.05, 1.0 / max(3.0, min(5.0, float(args.fps))))
        try:
            while True:
                if args.max_frames > 0 and collector.saved_count >= args.max_frames:
                    break
                if args.duration_s > 0.0 and (time.monotonic() - start_t) >= args.duration_s:
                    break

                pkt = session.wait_for_frame(after_seq=last_seq, timeout_s=poll_timeout)
                if pkt is None or pkt.seq <= last_seq:
                    continue
                last_seq = pkt.seq
                saved = collector.consider_frame(pkt)
                if saved is not None:
                    print(
                        f"[collect_frames] saved #{collector.saved_count}: {saved.name} "
                        f"(seq={pkt.seq}, raw={pkt.raw_size[0]}x{pkt.raw_size[1]}, rect={pkt.rect.as_tuple()}, "
                        f"skipped_dup={collector.skipped_duplicate_count})",
                        flush=True,
                    )
        except KeyboardInterrupt:
            print("\n[collect_frames] interrupted by user.")

    print(
        f"[collect_frames] done: saved={collector.saved_count}, "
        f"skipped_duplicates={collector.skipped_duplicate_count}, dir={out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
