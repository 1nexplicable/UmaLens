#!/usr/bin/env python3
"""Reusable Q4 OOD regression replay tool for Umalens v0.2.0.

Starts a managed `uma_engine.exe --serve` subprocess on an ephemeral localhost port,
replays all logged requests from a diagnostic JSONL file, and runs the v0.1.4 OOD checks:
  1. Full replay (turn + event): 0 HTTP errors, 0 null/non-finite numeric values,
     0 unexpected `sims == 0` on non-0S turns, 0 visited stat/Pt rollbacks,
     0 T54+ stat-cap violations.
  2. `time_budget_ms = 1` stress check on previously-0-sim cases (all must finish > 0 sims).
  3. Endgame P0.1 check (L235/L236/L237 + L236 patched to T74).
  4. 0S (`max_simulations = 0`) direct NN eval check (sims == 0, 0 rollbacks,
     candidates sorted descending by `policy_prior`).

Never connects to or kills any pre-existing engine server.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = (len(xs) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(xs[lo])
    frac = idx - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def summarize_latencies(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "count": float(len(values)),
        "mean": sum(values) / float(len(values)),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values),
    }


def make_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(
    opener: urllib.request.OpenerDirector,
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 30.0,
) -> tuple[int, dict[str, Any] | None, list[str], float, str | None]:
    bad_consts: list[str] = []

    def _reject_const(tok: str) -> Any:
        bad_consts.append(tok)
        raise ValueError(f"Non-finite JSON constant: {tok}")

    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            try:
                parsed = json.loads(raw, parse_constant=_reject_const)
            except Exception as exc:
                return int(resp.status), None, bad_consts or [str(exc)], elapsed_ms, f"json_decode_error: {exc}"
            if not isinstance(parsed, dict):
                return int(resp.status), None, ["top_level_not_dict"], elapsed_ms, "top_level_not_dict"
            return int(resp.status), parsed, bad_consts, elapsed_ms, None
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), None, bad_consts, elapsed_ms, f"http_{exc.code}: {body[:200]}"
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return 0, None, bad_consts, elapsed_ms, f"request_error: {exc}"


def scan_null_or_non_finite(obj: Any, path: str = "$") -> list[str]:
    issues: list[str] = []
    if obj is None:
        issues.append(f"null@{path}")
    elif isinstance(obj, bool):
        return issues
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            issues.append(f"non_finite({obj})@{path}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            issues.extend(scan_null_or_non_finite(item, f"{path}[{i}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            # Optional string metadata like error=null is tolerated only outside numeric payloads
            if k in ("error", "message") and v is None:
                continue
            issues.extend(scan_null_or_non_finite(v, f"{path}.{k}"))
    return issues


def check_turn_candidates(
    req: dict[str, Any],
    resp: dict[str, Any],
    line_no: int,
    *,
    expect_zero_search: bool = False,
) -> dict[str, Any]:
    state = req.get("state") or {}
    turn = int(state.get("turn", 0))
    stats = [float(x) for x in state.get("stats", [0, 0, 0, 0, 0])]
    caps = [float(x) for x in state.get("stat_caps", [2000, 2000, 2000, 2000, 2000])]
    cur_pt = float(state.get("skill_pt", 0.0))
    sims = int(resp.get("simulations_run", -1))
    cands = resp.get("candidates") or []

    stat_rollbacks = 0
    pt_rollbacks = 0
    t54_cap_violations = 0
    invalid_stats_len = 0
    unvisited_violations = 0
    all_zero_return = False
    worst_stat_delta = 0.0
    worst_stat_detail: dict[str, Any] | None = None
    worst_pt_delta = 0.0
    worst_cap_excess = 0.0
    checked_cands = 0
    seen_unvisited = False
    last_unvisited_prior = float("inf")

    for idx, c in enumerate(cands):
        visit_ratio = float(c.get("visit_ratio", 0.0))
        is_checked = expect_zero_search or sims == 0 or visit_ratio > 0.0
        exp_stats = c.get("expected_final_stats")
        if not is_checked:
            seen_unvisited = True
            prior = float(c.get("policy_prior", 0.0))
            if prior > last_unvisited_prior + 1e-12:
                unvisited_violations += 1
            last_unvisited_prior = prior
            if (
                abs(float(c.get("score_mean", 0.0))) > 1e-9
                or abs(float(c.get("risk_adjusted_score", 0.0))) > 1e-9
                or abs(float(c.get("expected_final_pt", 0.0))) > 1e-9
                or not isinstance(exp_stats, list)
                or len(exp_stats) != 5
                or any(abs(float(x)) > 1e-9 for x in exp_stats)
            ):
                unvisited_violations += 1
            continue

        if not expect_zero_search and sims > 0 and seen_unvisited:
            unvisited_violations += 1

        checked_cands += 1
        if not isinstance(exp_stats, list) or len(exp_stats) != 5:
            invalid_stats_len += 1
        else:
            for k in range(min(5, len(stats), len(caps))):
                lo = min(stats[k], caps[k])
                val = float(exp_stats[k])
                delta = val - lo
                if delta < worst_stat_delta:
                    worst_stat_delta = delta
                    worst_stat_detail = {
                        "line": line_no,
                        "turn": turn,
                        "cand_idx": idx,
                        "action": c.get("action"),
                        "stat_idx": k,
                        "expected": val,
                        "lo": lo,
                        "cur": stats[k],
                        "cap": caps[k],
                        "delta": delta,
                    }
                if delta < -1e-6:
                    stat_rollbacks += 1
                if turn >= 54:
                    excess = val - caps[k]
                    if excess > worst_cap_excess:
                        worst_cap_excess = excess
                    if excess > 1e-6:
                        t54_cap_violations += 1

        exp_pt = float(c.get("expected_final_pt", 0.0))
        pt_delta = exp_pt - cur_pt
        if pt_delta < worst_pt_delta:
            worst_pt_delta = pt_delta
        if pt_delta < -1e-6:
            pt_rollbacks += 1

    if not expect_zero_search and sims > 0 and len(cands) > 0 and checked_cands == 0:
        all_zero_return = True

    priors_desc = True
    if expect_zero_search and len(cands) > 1:
        for i in range(len(cands) - 1):
            if float(cands[i].get("policy_prior", 0.0)) + 1e-12 < float(cands[i + 1].get("policy_prior", 0.0)):
                priors_desc = False
                break

    return {
        "line": line_no,
        "turn": turn,
        "simulations_run": sims,
        "num_candidates": len(cands),
        "checked_candidates": checked_cands,
        "all_zero_return": all_zero_return,
        "invalid_stats_len": invalid_stats_len,
        "unvisited_violations": unvisited_violations,
        "stat_rollbacks": stat_rollbacks,
        "pt_rollbacks": pt_rollbacks,
        "t54_cap_violations": t54_cap_violations,
        "worst_stat_delta": worst_stat_delta,
        "worst_stat_detail": worst_stat_detail,
        "worst_pt_delta": worst_pt_delta,
        "worst_cap_excess": worst_cap_excess,
        "priors_descending": priors_desc,
        "best_action": resp.get("best_action"),
        "latency_ms": float(resp.get("latency_ms", 0.0)),
        "active_profile": resp.get("active_profile"),
        "onnx_backend": resp.get("onnx_backend"),
    }


def parse_line_list(raw: str) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Umalens Q4 OOD regression replay against uma_engine.exe.")
    ap.add_argument("--engine", type=Path, default=Path(".gemini/build_ort/uma_engine.exe"))
    ap.add_argument("--log", type=Path, default=Path("user_data/logs/run_20261228_003203_uaf_110501.jsonl"))
    ap.add_argument("--model-high", type=Path, default=Path("models/uaf_standard_fp16.onnx"))
    ap.add_argument("--model-balanced", type=Path, default=Path("models/uaf_standard_int8.onnx"))
    ap.add_argument("--profile", type=str, default="auto")
    ap.add_argument("--out", type=Path, default=Path(".gemini/v020_eval/baseline_v014_ood.json"))
    ap.add_argument("--startup-timeout-s", type=float, default=60.0)
    ap.add_argument("--request-timeout-s", type=float, default=30.0)
    ap.add_argument("--stress-lines", type=str, default="21,106,127,146,202")
    ap.add_argument("--zero-search-lines", type=str, default="228,233,235")
    ap.add_argument("--endgame-lines", type=str, default="235,236,237")
    ap.add_argument("--endgame-patch-line", type=int, default=236)
    ap.add_argument("--expected-replayable", type=int, default=230)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    for p, label in (
        (args.engine, "engine"),
        (args.log, "log"),
        (args.model_high, "model_high"),
        (args.model_balanced, "model_balanced"),
    ):
        if not p.is_file():
            print(f"[ERROR] Missing {label}: {p}", file=sys.stderr)
            return 2

    raw_rows: dict[int, dict[str, Any]] = {}
    replay_rows: list[tuple[int, dict[str, Any]]] = []
    with args.log.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            raw_rows[line_no] = rec
            if rec.get("event") == "infer" and rec.get("engine_request"):
                replay_rows.append((line_no, rec))

    stress_lines = parse_line_list(args.stress_lines)
    zero_search_lines = parse_line_list(args.zero_search_lines)
    endgame_lines = parse_line_list(args.endgame_lines)

    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(args.engine),
        "--serve",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--profile", args.profile,
        "--model-high", str(args.model_high),
        "--model-balanced", str(args.model_balanced),
    ]

    diag_lock = threading.Lock()
    diag_counts = {"uma_mcts": 0, "uma_onnx": 0}
    stderr_lines: collections.deque[str] = collections.deque(maxlen=200)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stripped = line.rstrip("\r\n")
            with diag_lock:
                if "[uma_mcts]" in stripped:
                    diag_counts["uma_mcts"] += 1
                if "[uma_onnx]" in stripped:
                    diag_counts["uma_onnx"] += 1
                stderr_lines.append(stripped)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    def _stop_engine() -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        stderr_thread.join(timeout=2.0)

    opener = make_opener()
    failures: list[str] = []
    health_json: dict[str, Any] = {}

    try:
        # Wait for health ready
        deadline = time.monotonic() + args.startup_timeout_s
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                failures.append(f"engine_exited_early_rc={proc.returncode}")
                break
            status, body, _, _, _ = http_json(opener, "GET", f"{base_url}/api/v1/health", timeout_s=3.0)
            if status == 200 and body and body.get("status") == "ok":
                health_json = body
                ready = True
                break
            time.sleep(0.25)

        if not ready:
            if not failures:
                failures.append("engine_health_timeout")
            raise RuntimeError(f"Engine failed to become ready: {failures}")

        # 1) Full replay
        turn_count = 0
        event_count = 0
        event_invalid = 0
        http_errors = 0
        null_or_non_finite = 0
        sims_zero_non0s = 0
        all_zero_returns = 0
        invalid_stats_len_total = 0
        unvisited_violations_total = 0
        stat_rollbacks = 0
        pt_rollbacks = 0
        t54_cap_violations = 0
        worst_stat_delta = 0.0
        worst_stat_detail: dict[str, Any] | None = None
        worst_pt_delta = 0.0
        worst_cap_excess = 0.0
        turn_latencies: list[float] = []
        event_latencies: list[float] = []
        sims_zero_lines: list[int] = []
        error_samples: list[str] = []
        replay_turn_results: dict[int, dict[str, Any]] = {}

        for line_no, rec in replay_rows:
            req = rec["engine_request"]
            meta = rec.get("meta") or {}
            is_event = (meta.get("mode") == "event") or ("event_context" in req)
            endpoint = "/api/v1/infer/event" if is_event else "/api/v1/infer/turn"
            status, resp, bad_consts, http_ms, err = http_json(
                opener, "POST", f"{base_url}{endpoint}", req, timeout_s=args.request_timeout_s
            )
            if is_event:
                event_count += 1
            else:
                turn_count += 1

            if status != 200 or resp is None or err is not None:
                http_errors += 1
                if len(error_samples) < 20:
                    error_samples.append(f"L{line_no} {endpoint} status={status} err={err}")
                continue

            nf_issues = list(bad_consts) + scan_null_or_non_finite(resp)
            if nf_issues:
                null_or_non_finite += 1
                if len(error_samples) < 20:
                    error_samples.append(f"L{line_no} non_finite={nf_issues[:3]}")

            if is_event:
                event_latencies.append(float(resp.get("latency_ms", http_ms)))
                opts = resp.get("options")
                best_idx = resp.get("best_option_index")
                valid_opts = isinstance(opts, list) and len(opts) > 0
                valid_best = (
                    isinstance(best_idx, int)
                    and not isinstance(best_idx, bool)
                    and valid_opts
                    and 0 <= best_idx < len(opts)
                )
                if not valid_opts or not valid_best:
                    event_invalid += 1
                    if len(error_samples) < 20:
                        error_samples.append(
                            f"L{line_no} invalid_event_resp opts={len(opts) if isinstance(opts, list) else type(opts).__name__} best={best_idx}"
                        )
            else:
                turn_latencies.append(float(resp.get("latency_ms", http_ms)))
                sc = req.get("search_config") or {}
                max_sims = int(sc.get("max_simulations", 1))
                chk = check_turn_candidates(req, resp, line_no, expect_zero_search=False)
                replay_turn_results[line_no] = chk
                if max_sims != 0 and chk["num_candidates"] > 0 and chk["simulations_run"] == 0:
                    sims_zero_non0s += 1
                    sims_zero_lines.append(line_no)
                if chk["all_zero_return"]:
                    all_zero_returns += 1
                invalid_stats_len_total += chk["invalid_stats_len"]
                unvisited_violations_total += chk["unvisited_violations"]
                stat_rollbacks += chk["stat_rollbacks"]
                pt_rollbacks += chk["pt_rollbacks"]
                t54_cap_violations += chk["t54_cap_violations"]
                if chk["worst_stat_delta"] < worst_stat_delta:
                    worst_stat_delta = chk["worst_stat_delta"]
                    worst_stat_detail = chk["worst_stat_detail"]
                if chk["worst_pt_delta"] < worst_pt_delta:
                    worst_pt_delta = chk["worst_pt_delta"]
                if chk["worst_cap_excess"] > worst_cap_excess:
                    worst_cap_excess = chk["worst_cap_excess"]

        if args.expected_replayable > 0 and len(replay_rows) != args.expected_replayable:
            failures.append(f"replayable_count={len(replay_rows)}!=expected_{args.expected_replayable}")
        if http_errors > 0:
            failures.append(f"http_errors={http_errors}")
        if event_invalid > 0:
            failures.append(f"event_invalid={event_invalid}")
        if null_or_non_finite > 0:
            failures.append(f"null_or_non_finite={null_or_non_finite}")
        if sims_zero_non0s > 0:
            failures.append(f"sims_zero_non0s={sims_zero_non0s} lines={sims_zero_lines}")
        if all_zero_returns > 0:
            failures.append(f"all_zero_returns={all_zero_returns}")
        if invalid_stats_len_total > 0:
            failures.append(f"invalid_stats_len={invalid_stats_len_total}")
        if unvisited_violations_total > 0:
            failures.append(f"unvisited_violations={unvisited_violations_total}")
        if stat_rollbacks > 0:
            failures.append(f"stat_rollbacks={stat_rollbacks} worst={worst_stat_delta}")
        if pt_rollbacks > 0:
            failures.append(f"pt_rollbacks={pt_rollbacks} worst={worst_pt_delta}")
        if t54_cap_violations > 0:
            failures.append(f"t54_cap_violations={t54_cap_violations} worst_excess={worst_cap_excess}")

        # 2) Forced time_budget_ms = 1 stress check on previously-0-sim cases
        stress_results: list[dict[str, Any]] = []
        for ln in stress_lines:
            rec = raw_rows.get(ln)
            if not rec or not rec.get("engine_request"):
                failures.append(f"stress_missing_line_L{ln}")
                continue
            req = copy.deepcopy(rec["engine_request"])
            req.setdefault("search_config", {})["time_budget_ms"] = 1
            status, resp, bad_consts, http_ms, err = http_json(
                opener, "POST", f"{base_url}/api/v1/infer/turn", req, timeout_s=args.request_timeout_s
            )
            if status != 200 or resp is None or err is not None:
                failures.append(f"stress_L{ln}_http_err={status}:{err}")
                stress_results.append({"line": ln, "ok": False, "error": err})
                continue
            nf_issues = list(bad_consts) + scan_null_or_non_finite(resp)
            chk = check_turn_candidates(req, resp, ln, expect_zero_search=False)
            ok = (
                (not nf_issues)
                and chk["simulations_run"] > 0
                and (chk["num_candidates"] == 0 or chk["checked_candidates"] > 0)
                and not chk["all_zero_return"]
                and chk["invalid_stats_len"] == 0
                and chk["unvisited_violations"] == 0
                and chk["stat_rollbacks"] == 0
                and chk["pt_rollbacks"] == 0
                and chk["t54_cap_violations"] == 0
            )
            if not ok:
                failures.append(
                    f"stress_L{ln}_failed sims={chk['simulations_run']} checked={chk['checked_candidates']} "
                    f"unv={chk['unvisited_violations']} inv_len={chk['invalid_stats_len']} "
                    f"stat_rb={chk['stat_rollbacks']} pt_rb={chk['pt_rollbacks']} "
                    f"cap_v={chk['t54_cap_violations']} nf={len(nf_issues)}"
                )
            stress_results.append({**chk, "http_ms": http_ms, "nf_issues": nf_issues, "ok": ok})

        # 3) Endgame P0.1 check (endgame_lines + optional patched T74 line)
        endgame_results: list[dict[str, Any]] = []
        for ln in endgame_lines:
            chk = replay_turn_results.get(ln)
            if chk is None:
                failures.append(f"endgame_missing_replay_L{ln}")
            else:
                endgame_results.append({"label": f"L{ln}_T{chk['turn']}", **chk})
        if args.endgame_patch_line > 0:
            patch_ln = args.endgame_patch_line
            rec_patch = raw_rows.get(patch_ln)
            if not rec_patch or not rec_patch.get("engine_request"):
                failures.append(f"endgame_missing_patch_line_L{patch_ln}")
            else:
                req74 = copy.deepcopy(rec_patch["engine_request"])
                req74["state"]["turn"] = 74
                req74.setdefault("search_config", {})["max_simulations"] = 2048
                req74["search_config"]["time_budget_ms"] = 5000
                status, resp, bad_consts, http_ms, err = http_json(
                    opener, "POST", f"{base_url}/api/v1/infer/turn", req74, timeout_s=args.request_timeout_s
                )
                if status != 200 or resp is None or err is not None:
                    failures.append(f"endgame_L{patch_ln}_T74_http_err={status}:{err}")
                else:
                    nf_issues = list(bad_consts) + scan_null_or_non_finite(resp)
                    chk74 = check_turn_candidates(req74, resp, patch_ln, expect_zero_search=False)
                    if (
                        nf_issues
                        or chk74["simulations_run"] <= 0
                        or (chk74["num_candidates"] > 0 and chk74["checked_candidates"] == 0)
                        or chk74["all_zero_return"]
                        or chk74["invalid_stats_len"] > 0
                        or chk74["unvisited_violations"] > 0
                        or chk74["stat_rollbacks"] > 0
                        or chk74["pt_rollbacks"] > 0
                        or chk74["t54_cap_violations"] > 0
                    ):
                        failures.append(
                            f"endgame_L{patch_ln}_T74_failed sims={chk74['simulations_run']} nf={len(nf_issues)} "
                            f"checked={chk74['checked_candidates']} unv={chk74['unvisited_violations']} "
                            f"stat_rb={chk74['stat_rollbacks']} cap_v={chk74['t54_cap_violations']}"
                        )
                    endgame_results.append({"label": f"L{patch_ln}_patched_T74", "http_ms": http_ms, "nf_issues": nf_issues, **chk74})

        # 4) 0S direct NN eval check (L228, L233, L235)
        zero_search_results: list[dict[str, Any]] = []
        for ln in zero_search_lines:
            rec = raw_rows.get(ln)
            if not rec or not rec.get("engine_request"):
                failures.append(f"0s_missing_line_L{ln}")
                continue
            req0 = copy.deepcopy(rec["engine_request"])
            req0.setdefault("search_config", {})["max_simulations"] = 0
            status, resp, bad_consts, http_ms, err = http_json(
                opener, "POST", f"{base_url}/api/v1/infer/turn", req0, timeout_s=args.request_timeout_s
            )
            if status != 200 or resp is None or err is not None:
                failures.append(f"0s_L{ln}_http_err={status}:{err}")
                zero_search_results.append({"line": ln, "ok": False, "error": err})
                continue
            nf_issues = list(bad_consts) + scan_null_or_non_finite(resp)
            chk0 = check_turn_candidates(req0, resp, ln, expect_zero_search=True)
            ok0 = (
                (not nf_issues)
                and chk0["simulations_run"] == 0
                and chk0["num_candidates"] > 0
                and chk0["invalid_stats_len"] == 0
                and chk0["stat_rollbacks"] == 0
                and chk0["pt_rollbacks"] == 0
                and chk0["t54_cap_violations"] == 0
                and chk0["priors_descending"]
            )
            if not ok0:
                failures.append(
                    f"0s_L{ln}_failed sims={chk0['simulations_run']} n_cands={chk0['num_candidates']} "
                    f"inv_len={chk0['invalid_stats_len']} priors_desc={chk0['priors_descending']} "
                    f"stat_rb={chk0['stat_rollbacks']} pt_rb={chk0['pt_rollbacks']} cap_v={chk0['t54_cap_violations']} nf={len(nf_issues)}"
                )
            zero_search_results.append({**chk0, "http_ms": http_ms, "nf_issues": nf_issues, "ok": ok0})

        # Stop subprocess and drain stderr BEFORE snapshotting diag counters / evaluating gate.
        _stop_engine()
        with diag_lock:
            diag_snapshot = dict(diag_counts)
            stderr_tail = list(stderr_lines)[-20:]
        if diag_snapshot.get("uma_mcts", 0) > 0:
            failures.append(f"stderr_uma_mcts={diag_snapshot['uma_mcts']}")
        if diag_snapshot.get("uma_onnx", 0) > 0:
            failures.append(f"stderr_uma_onnx={diag_snapshot['uma_onnx']}")

        summary = {
            "passed": len(failures) == 0,
            "failures": failures,
            "log_path": str(args.log),
            "log_sha256": sha256_file(args.log),
            "engine_path": str(args.engine),
            "engine_sha256": sha256_file(args.engine),
            "model_high_path": str(args.model_high),
            "model_high_sha256": sha256_file(args.model_high),
            "model_balanced_path": str(args.model_balanced),
            "model_balanced_sha256": sha256_file(args.model_balanced),
            "profile": args.profile,
            "health": health_json,
            "counts": {
                "replayable": len(replay_rows),
                "turn": turn_count,
                "event": event_count,
                "event_invalid": event_invalid,
                "http_errors": http_errors,
                "null_or_non_finite": null_or_non_finite,
                "sims_zero_non0s": sims_zero_non0s,
                "sims_zero_lines": sims_zero_lines,
                "all_zero_returns": all_zero_returns,
                "invalid_stats_len": invalid_stats_len_total,
                "unvisited_violations": unvisited_violations_total,
                "stat_rollbacks_visited": stat_rollbacks,
                "pt_rollbacks_visited": pt_rollbacks,
                "t54_cap_violations": t54_cap_violations,
            },
            "worst_deltas": {
                "worst_stat_delta": worst_stat_delta,
                "worst_stat_detail": worst_stat_detail,
                "worst_pt_delta": worst_pt_delta,
                "worst_cap_excess": worst_cap_excess,
            },
            "latency_ms": {
                "turn": summarize_latencies(turn_latencies),
                "event": summarize_latencies(event_latencies),
            },
            "error_samples": error_samples,
            "stress_time_budget_1ms": stress_results,
            "endgame_p01": endgame_results,
            "zero_search_0s": zero_search_results,
            "stderr_diag_counts": diag_snapshot,
            "stderr_tail": stderr_tail,
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        print(
            f"[OOD] passed={summary['passed']} replayable={len(replay_rows)} "
            f"(turn={turn_count}, event={event_count}) http_err={http_errors} "
            f"nf={null_or_non_finite} sims0={sims_zero_non0s} "
            f"stat_rb={stat_rollbacks} pt_rb={pt_rollbacks} t54_cap_v={t54_cap_violations} "
            f"turn_p50={summary['latency_ms']['turn']['p50']:.1f}ms "
            f"turn_p95={summary['latency_ms']['turn']['p95']:.1f}ms "
            f"event_p50={summary['latency_ms']['event']['p50']:.1f}ms "
            f"diag={diag_snapshot}"
        )
        if failures:
            print("[OOD] failures:", failures, file=sys.stderr)
        print(f"[OOD] wrote {args.out}")
        return 0 if summary["passed"] else 1
    finally:
        _stop_engine()


if __name__ == "__main__":
    raise SystemExit(main())
