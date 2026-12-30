"""Automated multi-round AlphaZero selfplay -> train -> export -> compare loop."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


_CUDNN_DEFAULT_DIR = r"C:\Program Files\NVIDIA\CUDNN\v9.24\bin\13.3\x64"


def _build_env() -> Dict[str, str]:
    env = dict(os.environ)
    if os.name == "nt" and os.path.isdir(_CUDNN_DEFAULT_DIR):
        cur_path = env.get("PATH", "")
        if _CUDNN_DEFAULT_DIR.lower() not in cur_path.lower():
            env["PATH"] = _CUDNN_DEFAULT_DIR + os.pathsep + cur_path
    return env


def _run_streamed(cmd: List[str], env: Dict[str, str]) -> str:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    lines: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")
    return "".join(lines)


def _parse_selfplay(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m = re.search(r"Throughput:\s*([\d.]+)\s*sims/s\s*\(([\d.]+)\s*games/s\)", text)
    if m:
        out["sims_per_s"] = float(m.group(1))
        out["games_per_s"] = float(m.group(2))
    m = re.search(r"avg_batch_size=([\d.]+)", text)
    if m:
        out["avg_batch_size"] = float(m.group(1))
    m = re.search(r"Games:\s*(\d+),\s*Records:\s*(\d+),\s*Shards:\s*(\d+),\s*Elapsed:\s*([\d.]+)\s*ms", text)
    if m:
        out["games"] = int(m.group(1))
        out["records"] = int(m.group(2))
        out["shards"] = int(m.group(3))
        out["elapsed_ms"] = float(m.group(4))
    m = re.search(r"Avg Rating Score:\s*([\d.]+)\s*\|\s*Avg Custom Score:\s*([\d.]+)", text)
    if m:
        out["avg_rating_score"] = float(m.group(1))
        out["avg_custom_score"] = float(m.group(2))
    return out


def _parse_train(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m = re.search(r"best_val=([\d.]+)", text)
    if m:
        out["best_val"] = float(m.group(1))
    m = re.search(r"Training completed in\s*([\d.]+)s", text)
    if m:
        out["train_seconds"] = float(m.group(1))
    return out


def _parse_compare_line(text: str, prefix: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    pat = re.escape(prefix) + r"\s*(.+)"
    m = re.search(pat, text)
    if not m:
        return out
    body = m.group(1)
    for key in ("Random", "Heuristic", "PureMCTS", "NN-High", "NN-Bal", "NN-0Search"):
        km = re.search(re.escape(key) + r"=([\d.]+)", body)
        if km:
            out[key] = float(km.group(1))
    return out


def build_selfplay_cmd(
    args: argparse.Namespace,
    *,
    r_sims: int,
    r_seed: int,
    cur_model: str,
    shard_dir: Path,
) -> List[str]:
    cmd = [
        str(args.engine),
        "--selfplay",
        "--scenario", args.scenario,
        "--games", str(args.games),
        "--sims", str(r_sims),
        "--threads", str(args.threads),
        "--concurrent-games", str(args.concurrent_games),
        "--eval-batch-size", str(args.eval_batch_size),
        "--seed", str(r_seed),
        "--model", cur_model,
        "--out", str(shard_dir),
    ]
    return cmd


def build_train_cmd(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    window_dirs: List[str],
    ckpt_path: Path,
    cur_ckpt: str,
) -> List[str]:
    cmd = [
        str(args.python),
        str(repo_root / "training" / "train.py"),
        "--data", *window_dirs,
        "--out", str(ckpt_path),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--warmup-epochs", str(args.warmup_epochs),
        "--value-hidden", str(args.value_hidden),
        "--value-loss-weight", str(args.value_loss_weight),
        "--root-q-alpha", str(args.root_q_alpha),
        "--token-slice", str(args.token_slice),
        "--aux-mode", str(args.aux_mode),
        "--npc-missing-prob", str(args.npc_missing_prob),
        "--amp", args.amp,
        "--preload", args.preload,
        "--cuda-graph", getattr(args, "cuda_graph", "auto"),
    ]
    if args.afterstate:
        cmd.extend(
            [
                "--afterstate",
                "--afterstate-value-weight", str(args.afterstate_value_weight),
                "--afterstate-huber-beta", str(args.afterstate_huber_beta),
            ]
        )
    if cur_ckpt and os.path.isfile(cur_ckpt):
        cmd.extend(["--init-ckpt", cur_ckpt])
    return cmd


def build_export_cmd(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    ckpt_path: Path,
    onnx_fp32: Path,
) -> List[str]:
    return [
        str(args.python),
        str(repo_root / "training" / "export_onnx.py"),
        "--arch", "standard",
        "--ckpt", str(ckpt_path),
        "--out", str(onnx_fp32),
        "--fp16",
        "--int8",
    ]


def build_compare_cmd(
    args: argparse.Namespace,
    *,
    onnx_fp16: Path,
    onnx_int8: Path,
    eval_out_path: Path | None = None,
) -> List[str]:
    cmd = [
        str(args.engine),
        "--compare",
        "--scenario", args.scenario,
        "--games", str(args.compare_games),
        "--sims", str(args.compare_sims),
        "--threads", str(args.compare_threads),
        "--model-high", str(onnx_fp16),
        "--model-balanced", str(onnx_int8),
    ]
    if args.eval_manifest:
        cmd.extend(["--eval-manifest", str(args.eval_manifest)])
        if eval_out_path is not None:
            cmd.extend(["--eval-out", str(eval_out_path)])
    if args.baseline_model:
        cmd.extend(["--baseline-model", str(args.baseline_model)])
    if getattr(args, "skip_baselines", False):
        cmd.append("--skip-baselines")
    return cmd


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Multi-round AlphaZero selfplay -> train -> export -> compare loop")
    ap.add_argument("--engine", required=True, help="Path to uma_engine executable")
    ap.add_argument("--python", default=sys.executable, help="Python executable for training/export")
    ap.add_argument("--scenario", choices=("uaf", "larc"), default="uaf")
    ap.add_argument("--work-dir", required=True, help="Working directory for round shards, checkpoints, and ONNX files")
    ap.add_argument("--base-shards", nargs="*", default=[], help="Earlier shard directories retained as diversity anchors")
    ap.add_argument("--max-recent-rounds", type=int, default=3, help="Max newest generated round dirs kept in replay window")
    ap.add_argument("--init-model", required=True, help="Initial FP16 ONNX model path for selfplay")
    ap.add_argument("--init-ckpt", default="", help="Optional initial .pt checkpoint for warm-start")
    ap.add_argument("--start-round", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--sims", type=int, default=512)
    ap.add_argument("--sims-step", type=int, default=0, help="Additional sims per round after start-round")
    ap.add_argument("--threads", type=int, default=15)
    ap.add_argument("--concurrent-games", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=2048)
    ap.add_argument("--seed-base", type=int, default=20261200)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--value-hidden", type=int, default=128)
    ap.add_argument("--value-loss-weight", type=float, default=8.0)
    ap.add_argument("--root-q-alpha", type=float, default=0.5)
    # v2 M1/M2 hooks
    ap.add_argument("--token-slice", type=int, choices=(0, 12, 13), default=0, help="0=auto from shard, or 12/13")
    ap.add_argument("--aux-mode", choices=("auto", "residual", "absolute"), default="auto")
    ap.add_argument("--npc-missing-prob", type=float, default=-1.0)
    ap.add_argument("--afterstate", action="store_true", help="M2 hook: forward --afterstate to training")
    ap.add_argument("--afterstate-value-weight", type=float, default=0.5, help="M2 hook: afterstate value loss weight")
    ap.add_argument("--afterstate-huber-beta", type=float, default=-1.0, help="M2 hook: afterstate Huber beta (<0 inherits)")
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="bf16")
    ap.add_argument("--preload", choices=("auto", "gpu", "cpu"), default="gpu")
    ap.add_argument("--cuda-graph", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--compare-games", type=int, default=30)
    ap.add_argument("--compare-sims", type=int, default=512)
    ap.add_argument("--compare-threads", type=int, default=4)
    ap.add_argument(
        "--skip-baselines",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip Random/Heuristic/PureMCTS baselines during --compare (default: enabled; use --no-skip-baselines to include)",
    )
    ap.add_argument(
        "--async-compare",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run --compare asynchronously so the next round keeps GPU saturated (default: enabled; use --no-async-compare to block)",
    )
    # Dual-track manifest comparison hooks
    ap.add_argument("--eval-manifest", default="", help="Optional Track B frozen eval manifest JSON path")
    ap.add_argument("--baseline-model", default="", help="Optional baseline ONNX model path for paired dVersion")
    ap.add_argument("--skip-existing-shards", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    history_path = work_dir / "loop_history.json"
    history: List[Dict[str, Any]] = []
    if history_path.is_file():
        try:
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except Exception:
            history = []

    env = _build_env()
    cur_model = str(Path(args.init_model))
    cur_ckpt = str(Path(args.init_ckpt)) if args.init_ckpt else ""
    recent_round_dirs: List[str] = []
    repo_root = Path(__file__).resolve().parent.parent
    pending_compares: List[Dict[str, Any]] = []

    def _collect_pending_compares(*, wait_all: bool) -> None:
        still_running: List[Dict[str, Any]] = []
        changed = False
        for job in pending_compares:
            proc: subprocess.Popen[str] = job["proc"]
            if not wait_all and proc.poll() is None:
                still_running.append(job)
                continue
            out_text, _ = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Async compare failed for round {job['round']} (rc={proc.returncode}):\n{out_text}"
                )
            print(f"\n[Async Compare Complete: Round {job['round']}]\n{out_text}", flush=True)
            entry_ref: Dict[str, Any] = job["entry"]
            entry_ref["mode_a"] = _parse_compare_line(out_text, "[Mode A: Rating]")
            entry_ref["mode_b"] = _parse_compare_line(out_text, "[Mode B: CustomWeights]")
            changed = True
        pending_compares[:] = still_running
        if changed:
            history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    try:
        for offset in range(args.rounds):
            r = args.start_round + offset
            r_sims = args.sims + offset * args.sims_step
            r_seed = args.seed_base + r * 1000
            shard_dir = work_dir / f"r{r}_shards"
            ckpt_path = work_dir / f"{args.scenario}_r{r}.pt"
            onnx_fp32 = work_dir / f"{args.scenario}_r{r}.onnx"
            onnx_fp16 = work_dir / f"{args.scenario}_r{r}_fp16.onnx"
            onnx_int8 = work_dir / f"{args.scenario}_r{r}_int8.onnx"
            eval_out_path = work_dir / f"eval_r{r}.json" if args.eval_manifest else None

            t_round = time.monotonic()
            print(f"\n==================== ROUND {r} (scenario={args.scenario}, games={args.games}, sims={r_sims}) ====================", flush=True)

            # 1) Selfplay
            sp_stats: Dict[str, Any] = {}
            existing_bins = list(shard_dir.glob("*.bin")) if shard_dir.is_dir() else []
            if args.skip_existing_shards and existing_bins:
                print(f"Skipping selfplay for round {r}: found {len(existing_bins)} existing shard(s) in {shard_dir}", flush=True)
                sp_stats = {"skipped": True, "shards": len(existing_bins)}
            else:
                sp_cmd = build_selfplay_cmd(args, r_sims=r_sims, r_seed=r_seed, cur_model=cur_model, shard_dir=shard_dir)
                sp_out = _run_streamed(sp_cmd, env=env)
                sp_stats = _parse_selfplay(sp_out)

            recent_round_dirs.append(str(shard_dir))
            keep_recent = recent_round_dirs[-max(1, args.max_recent_rounds) :]
            window_dirs = list(args.base_shards) + keep_recent

            # 2) Train
            train_cmd = build_train_cmd(args, repo_root=repo_root, window_dirs=window_dirs, ckpt_path=ckpt_path, cur_ckpt=cur_ckpt)
            tr_out = _run_streamed(train_cmd, env=env)
            tr_stats = _parse_train(tr_out)

            # 3) Export ONNX (FP32 + FP16 + INT8)
            exp_cmd = build_export_cmd(args, repo_root=repo_root, ckpt_path=ckpt_path, onnx_fp32=onnx_fp32)
            _run_streamed(exp_cmd, env=env)

            # 4) Compare (Track A default or Track B manifest + optional baseline model)
            cmp_cmd = build_compare_cmd(args, onnx_fp16=onnx_fp16, onnx_int8=onnx_int8, eval_out_path=eval_out_path)
            mode_a: Dict[str, float] = {}
            mode_b: Dict[str, float] = {}
            async_cmp_proc: subprocess.Popen[str] | None = None
            if args.async_compare and offset + 1 < args.rounds:
                print(f"\n>>> [async] {' '.join(cmp_cmd)}", flush=True)
                async_cmp_proc = subprocess.Popen(
                    cmp_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
            else:
                cmp_out = _run_streamed(cmp_cmd, env=env)
                mode_a = _parse_compare_line(cmp_out, "[Mode A: Rating]")
                mode_b = _parse_compare_line(cmp_out, "[Mode B: CustomWeights]")

            entry: Dict[str, Any] = {
                "round": r,
                "scenario": args.scenario,
                "games": args.games,
                "sims": r_sims,
                "seed": r_seed,
                "replay_window": window_dirs,
                "token_slice": args.token_slice,
                "aux_mode": args.aux_mode,
                "npc_missing_prob": args.npc_missing_prob,
                "afterstate": bool(args.afterstate),
                "afterstate_value_weight": float(args.afterstate_value_weight),
                "afterstate_huber_beta": float(args.afterstate_huber_beta),
                "eval_manifest": args.eval_manifest,
                "baseline_model": args.baseline_model,
                "selfplay": sp_stats,
                "train": tr_stats,
                "mode_a": mode_a,
                "mode_b": mode_b,
                "ckpt": str(ckpt_path),
                "onnx_fp16": str(onnx_fp16),
                "onnx_int8": str(onnx_int8),
                "round_elapsed_s": round(time.monotonic() - t_round, 1),
            }
            if eval_out_path is not None:
                entry["eval_out"] = str(eval_out_path)
            history.append(entry)
            if async_cmp_proc is not None:
                pending_compares.append({"round": r, "proc": async_cmp_proc, "entry": entry})
            _collect_pending_compares(wait_all=False)
            history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            cur_model = str(onnx_fp16)
            cur_ckpt = str(ckpt_path)

        _collect_pending_compares(wait_all=True)
    finally:
        for job in pending_compares:
            proc = job["proc"]
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    print("\n==================== LOOP SUMMARY ====================")
    print("Round | Sims | Selfplay sims/s | best_val | Mode A (High/Bal/0S/Pure) | Mode B (High/Bal/0S/Pure)")
    for h in history:
        sp = h.get("selfplay") or {}
        tr = h.get("train") or {}
        ma = h.get("mode_a") or {}
        mb = h.get("mode_b") or {}
        sps_s = f"{sp.get('sims_per_s', 0):,.0f}" if "sims_per_s" in sp else "skip"
        bv_s = f"{tr.get('best_val', 0):.4f}" if "best_val" in tr else "n/a"
        ma_s = f"{ma.get('NN-High', 0):.1f}/{ma.get('NN-Bal', 0):.1f}/{ma.get('NN-0Search', 0):.1f}/{ma.get('PureMCTS', 0):.1f}"
        mb_s = f"{mb.get('NN-High', 0):.1f}/{mb.get('NN-Bal', 0):.1f}/{mb.get('NN-0Search', 0):.1f}/{mb.get('PureMCTS', 0):.1f}"
        print(f"R{h['round']:02d}   | {h['sims']:4d} | {sps_s:>15} | {bv_s:>8} | {ma_s} | {mb_s}")


if __name__ == "__main__":
    main()
