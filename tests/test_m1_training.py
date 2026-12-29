"""Comprehensive unit tests for M1 Wave 1B PyTorch v2 pipeline."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from training.dataset import (
    FLAG_HAS_ROOT_Q,
    HEADER_STRUCT,
    POLICY_SIZE,
    RECORD_DTYPE_V1,
    RECORD_DTYPE_V2,
    RECORD_DTYPE_V3,
    SHARD_MAGIC,
    TOKEN_DIM,
    UafSelfplayShardReader,
    UafTensorBatcher,
    UafTorchDataset,
    V1_NUM_TOKENS,
    V2_NUM_TOKENS,
    compute_aux_target,
    sha256_file,
    split_indices_by_game,
)
from training.export_onnx import (
    FP16_HEAD_MAX_LIMITS,
    FP16_POLICY_KL_LIMIT,
    FP16_POLICY_MAX_ABS_FLOOR,
    FP16_POLICY_MAX_REL_LIMIT,
    FP16_POLICY_MEAN_ABS_LIMIT,
    _expand_gemm_to_matmul_add,
    assert_fp16_heads_fp32_graph,
    assert_int8_unquantized_graph,
    assert_ort_metadata,
    check_output_parity,
    export_checkpoint,
)
from training.model import (
    UafStandardNet,
    build_onnx_metadata,
    count_parameters,
    estimate_parameter_counts,
)
from training.run_selfplay_loop import (
    build_arg_parser,
    build_compare_cmd,
    build_train_cmd,
)
from training.train import (
    apply_npc_missingness_aug,
    run_epoch,
    validate_init_ckpt_compat,
)


def _write_shard(path: Path, version: int, arr: np.ndarray) -> None:
    num_tokens = V2_NUM_TOKENS if version == 3 else V1_NUM_TOKENS
    hdr = HEADER_STRUCT.pack(
        SHARD_MAGIC,
        version,
        num_tokens,
        TOKEN_DIM,
        POLICY_SIZE,
        int(len(arr)),
        int(arr.dtype.itemsize),
    )
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(arr.tobytes())


def _make_synthetic_v3_records(game_turns: list[list[int]], seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total = sum(len(g) for g in game_turns)
    arr = np.zeros(total, dtype=RECORD_DTYPE_V3)
    idx = 0
    for g_id, turns in enumerate(game_turns):
        for t in turns:
            tok = rng.uniform(0.0, 0.8, size=(V2_NUM_TOKENS, TOKEN_DIM)).astype(np.float32)
            tok[0, 0] = float(t) / 78.0
            # Set realistic raw stat slots and skill_pt slot.
            tok[7:12, 28] = rng.uniform(0.2, 0.6, size=(5,)).astype(np.float32)
            tok[0, 6] = float(rng.uniform(0.05, 0.4))
            # Fanfest active if turn <= 53; known NPC values in [0, 1].
            tok[12, 0] = 0.0
            tok[12, 41] = 1.0 if t <= 53 else 0.0
            tok[12, 36] = 0.72
            tok[12, 37] = 0.25 if t <= 53 else 0.0
            tok[12, 38] = 0.55
            tok[12, 39] = 0.66
            arr[idx]["tokens"] = tok.reshape(-1)
            arr[idx]["legal_mask"][:5] = 1
            arr[idx]["goal_mode"] = np.uint8(g_id % 2)
            arr[idx]["flags"] = np.uint8(FLAG_HAS_ROOT_Q if (idx % 2 == 0) else 0)
            arr[idx]["policy_target"][:5] = np.array([0.4, 0.25, 0.15, 0.1, 0.1], dtype=np.float32)
            arr[idx]["value_target"] = float(rng.uniform(-0.8, 0.8))
            arr[idx]["final_raw_score"] = float(32000.0 + g_id * 500.0)
            arr[idx]["final_stats"] = np.array([1500, 1200, 1300, 900, 1100], dtype=np.float32)
            arr[idx]["final_pt"] = float(1800.0 + g_id * 100.0)
            arr[idx]["root_q_target"] = float(rng.uniform(-0.8, 0.8))
            idx += 1
    return arr


def _assert_raises(exc_type: type[BaseException], fn, msg: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__}: {msg}")


def test_shard_v3_reader_and_rejection_rules(tmp_path: Path) -> None:
    assert HEADER_STRUCT.size == 32
    assert RECORD_DTYPE_V1.itemsize == 2608
    assert RECORD_DTYPE_V2.itemsize == 2612
    assert RECORD_DTYPE_V3.itemsize == 2804

    v1_path = tmp_path / "legacy_v1.bin"
    v2_path = tmp_path / "legacy_v2.bin"
    v3_path = tmp_path / "data_v3.bin"

    v1 = np.zeros(2, dtype=RECORD_DTYPE_V1)
    v1["legal_mask"][:, 0] = 1
    _write_shard(v1_path, 1, v1)

    v2 = np.zeros(2, dtype=RECORD_DTYPE_V2)
    v2["legal_mask"][:, 0] = 1
    _write_shard(v2_path, 2, v2)

    v3_arr = _make_synthetic_v3_records([[0, 1, 2, 3], [0, 1, 2, 3]], seed=7)
    _write_shard(v3_path, 3, v3_arr)

    rdr = UafSelfplayShardReader(str(v3_path))
    assert len(rdr) == 8
    assert rdr.shard_version == 3
    assert rdr.shard_num_tokens == 13
    assert rdr.num_tokens == 13
    assert rdr.tokens.shape == (8, 13, 48)
    assert rdr.shard_hashes[v3_path.name] == sha256_file(str(v3_path))
    np.testing.assert_allclose(rdr.final_stats, v3_arr["final_stats"], atol=1e-6)
    np.testing.assert_allclose(rdr.final_pt, v3_arr["final_pt"], atol=1e-6)
    np.testing.assert_allclose(rdr.root_q_target, v3_arr["root_q_target"], atol=1e-6)
    np.testing.assert_allclose(rdr.final_raw_score, v3_arr["final_raw_score"], atol=1e-6)
    np.testing.assert_array_equal(rdr.goal_mode, v3_arr["goal_mode"])
    assert rdr.summary()["all_finite"] is True
    assert rdr.summary()["shard_version"] == 3

    # Reject mixing v1/v2 with v3.
    _assert_raises(
        ValueError,
        lambda: UafSelfplayShardReader([str(v1_path), str(v3_path)]),
        "mixing v1 and v3 shards must fail",
    )
    _assert_raises(
        ValueError,
        lambda: UafSelfplayShardReader([str(v2_path), str(v3_path)]),
        "mixing v2 and v3 shards must fail",
    )

    # Reject loading 12-token v1/v2 shards when 13-token is required (no zero-padding!).
    _assert_raises(
        ValueError,
        lambda: UafSelfplayShardReader(str(v2_path), expected_num_tokens=13),
        "loading v2 shard with expected_num_tokens=13 must fail",
    )
    _assert_raises(
        ValueError,
        lambda: UafSelfplayShardReader(str(v2_path), token_slice=13),
        "requesting token_slice=13 from v2 shard must fail",
    )

    # Multi-directory duplicate basename disambiguation (no SHA-256 overwrite across rounds).
    d1 = tmp_path / "r1_shards"
    d2 = tmp_path / "r2_shards"
    d1.mkdir(parents=True, exist_ok=True)
    d2.mkdir(parents=True, exist_ok=True)
    p1 = d1 / "uaf_selfplay_00000.bin"
    p2 = d2 / "uaf_selfplay_00000.bin"
    _write_shard(p1, 3, _make_synthetic_v3_records([[0, 1]], seed=101))
    _write_shard(p2, 3, _make_synthetic_v3_records([[0, 1]], seed=202))
    rdr_dup = UafSelfplayShardReader([str(d1), str(d2)])
    assert len(rdr_dup.shard_hashes) == 2, f"Expected 2 disambiguated hashes, got {rdr_dup.shard_hashes}"
    assert rdr_dup.shard_hashes["r1_shards/uaf_selfplay_00000.bin"] == sha256_file(str(p1))
    assert rdr_dup.shard_hashes["r2_shards/uaf_selfplay_00000.bin"] == sha256_file(str(p2))
    assert rdr_dup.shard_hashes["r1_shards/uaf_selfplay_00000.bin"] != rdr_dup.shard_hashes["r2_shards/uaf_selfplay_00000.bin"]


def test_defensive_split_and_token_slice_parity(tmp_path: Path) -> None:
    # Include both strictly-drop boundary (g0->g1: 20->5) and equal-turn boundary (g1->g2: 20->20,
    # e.g. mid-game pre-injection truncation!).
    game_turns = [
        [10, 15, 20],
        [5, 12, 20],
        [20, 25, 30],
        [1, 2, 3],
    ]
    v3_path = tmp_path / "split_v3.bin"
    _write_shard(v3_path, 3, _make_synthetic_v3_records(game_turns, seed=99))

    rdr13 = UafSelfplayShardReader(str(v3_path), token_slice=13)
    rdr12 = UafSelfplayShardReader(str(v3_path), token_slice=12)

    tr13, va13 = split_indices_by_game(rdr13, val_frac=0.25, seed=42)
    tr12, va12 = split_indices_by_game(rdr12, val_frac=0.25, seed=42)
    np.testing.assert_array_equal(tr13, tr12)
    np.testing.assert_array_equal(va13, va12)

    # Verify all 4 games stay intact (no split inside a game and no dropped/dup indices).
    all_idx = sorted(np.concatenate([tr13, va13]).tolist())
    assert all_idx == list(range(12))
    game_groups = [{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {9, 10, 11}]
    tr_set = set(tr13.tolist())
    va_set = set(va13.tolist())
    for grp in game_groups:
        assert grp.issubset(tr_set) or grp.issubset(va_set), f"Game group {grp} was split across train/val"

    # Zero-confound token_slice parity.
    np.testing.assert_array_equal(rdr12.tokens, rdr13.tokens[:, :12, :])
    b12 = next(iter(UafTensorBatcher(rdr13, tr13, batch_size=32, shuffle=False, token_slice=12, aux_mode="absolute")))
    b13 = next(iter(UafTensorBatcher(rdr13, tr13, batch_size=32, shuffle=False, token_slice=13, aux_mode="residual")))
    assert b12["tokens"].shape[1] == 12
    assert b13["tokens"].shape[1] == 13
    assert torch.equal(b12["tokens"], b13["tokens"][:, :12, :])


def test_model_v2_defaults_and_param_counts() -> None:
    net_m1 = UafStandardNet()
    assert net_m1.num_tokens == 13
    assert net_m1.has_afterstate is False
    assert net_m1.aux_mode == "residual"
    assert count_parameters(net_m1) == estimate_parameter_counts(128, num_tokens=13, has_afterstate=False)["UafStandardNet"]
    assert count_parameters(net_m1) == 1_268_222
    assert estimate_parameter_counts(128, num_tokens=13, has_afterstate=True)["UafStandardNet"] == 1_309_824
    assert estimate_parameter_counts(128, num_tokens=12, has_afterstate=False)["UafStandardNet"] == 1_268_094
    cfg = net_m1.config_dict()
    assert cfg["num_tokens"] == 13 and cfg["has_afterstate"] is False and cfg["aux_mode"] == "residual"

    outs = net_m1(torch.randn(2, 13, 48))
    assert len(outs) == 3
    assert outs[0].shape == (2, 54) and outs[1].shape == (2, 2) and outs[2].shape == (2, 6)

    # M2 unlocked 13-token has_afterstate=True, while 12-token afterstate remains forbidden.
    _assert_raises(
        ValueError,
        lambda: UafStandardNet(num_tokens=12, has_afterstate=True),
        "12-token has_afterstate=True must fail",
    )


def test_residual_aux_exactness_and_old_target_bypass() -> None:
    tokens = torch.zeros(2, 13, 48, dtype=torch.float32)
    # Poison Token0[1..5] to ensure residual formula NEVER touches them!
    tokens[:, 0, 1:6] = 999.0
    # Sample 0: stats below final (positive deltas), pt below final.
    tokens[0, 7:12, 28] = torch.tensor([0.5, 0.4, 0.3, 0.2, 0.1])  # *2000 = [1000,800,600,400,200]
    tokens[0, 0, 6] = 0.25  # *4000 = 1000
    # Sample 1: some stats/pt already exceed final (must clamp delta to 0.0).
    tokens[1, 7:12, 28] = torch.tensor([0.9, 0.5, 0.7, 0.1, 0.6])  # *2000 = [1800,1000,1400,200,1200]
    tokens[1, 0, 6] = 0.75  # *4000 = 3000

    final_stats = torch.tensor(
        [[1500.0, 1200.0, 900.0, 700.0, 1200.0], [1500.0, 1200.0, 900.0, 700.0, 1200.0]],
        dtype=torch.float32,
    )
    final_pt = torch.tensor([2000.0, 2000.0], dtype=torch.float32)

    res = compute_aux_target(tokens, final_stats, final_pt, "residual")
    expected_res = torch.tensor(
        [
            [0.5, 0.4, 0.3, 0.3, 1.0, 0.5],
            [0.0, 0.2, 0.0, 0.5, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(res, expected_res, atol=1e-6, rtol=1e-6)

    # C++ decode_uaf_eval_outputs round-trip check:
    cur_raw = tokens[:, 7:12, 28] * 2000.0
    cur_pt = tokens[:, 0, 6] * 4000.0
    decoded_stats = cur_raw + torch.clamp_min(res[:, :5], 0.0) * 1000.0
    decoded_pt = cur_pt + torch.clamp_min(res[:, 5], 0.0) * 2000.0
    torch.testing.assert_close(decoded_stats, torch.maximum(cur_raw, final_stats), atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(decoded_pt, torch.maximum(cur_pt, final_pt), atol=1e-4, rtol=1e-5)

    # Verify absolute mode matches v1 verbatim.
    abs_t = compute_aux_target(tokens, final_stats, final_pt, "absolute")
    torch.testing.assert_close(abs_t[:, :5], final_stats / 2000.0, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(abs_t[:, 5], final_pt / 4000.0, atol=1e-6, rtol=1e-6)

    # Verify run_epoch(..., aux_mode='residual') completely bypasses a poisoned batch['aux_target']!
    net = UafStandardNet(value_hidden=128, num_tokens=13, aux_mode="residual")
    legal = torch.ones(2, 54, dtype=torch.bool)
    pol = torch.full((2, 54), 1.0 / 54.0, dtype=torch.float32)
    val = torch.zeros(2, dtype=torch.float32)
    batch_poison = {
        "tokens": tokens,
        "legal_mask": legal,
        "policy_target": pol,
        "value_target": val,
        "final_stats": final_stats,
        "final_pt": final_pt,
        "aux_target": torch.full((2, 6), 1.0e6, dtype=torch.float32),
    }
    batch_clean = dict(batch_poison)
    del batch_clean["aux_target"]
    m_poison = run_epoch(net, [batch_poison], None, torch.device("cpu"), aux_mode="residual")
    m_clean = run_epoch(net, [batch_clean], None, torch.device("cpu"), aux_mode="residual")
    assert abs(m_poison["aux"] - m_clean["aux"]) < 1e-6
    assert abs(m_poison["loss"] - m_clean["loss"]) < 1e-6


def test_non_mutating_npc_missingness_aug(tmp_path: Path) -> None:
    v3_path = tmp_path / "npc_v3.bin"
    arr = _make_synthetic_v3_records([[10, 20, 50, 60], [30, 40, 55, 70]], seed=17)
    _write_shard(v3_path, 3, arr)
    rdr = UafSelfplayShardReader(str(v3_path))
    batcher = UafTensorBatcher(rdr, None, batch_size=8, shuffle=False, device="cpu", aux_mode="residual")
    snapshot = batcher.tokens.clone()

    # Deterministic force_mask test: post-fanfest slot 37 must stay 0.0, active slot 37 must become -1.0.
    masked = apply_npc_missingness_aug(batcher.tokens, 0.0, force_mask=True)
    assert torch.equal(batcher.tokens, snapshot), "apply_npc_missingness_aug mutated input tensor!"
    fanfest_active = snapshot[:, 12, 41] > 0.5
    assert bool((masked[:, 12, 36] == -1.0).all())
    assert bool((masked[fanfest_active, 12, 37] == -1.0).all())
    assert bool((masked[~fanfest_active, 12, 37] == 0.0).all())
    assert bool((masked[:, 12, 38:40] == -1.0).all())
    # All non-NPC slots unchanged (including aux base Token7..11[28] and Token0[6]).
    assert torch.equal(masked[:, :12, :], snapshot[:, :12, :])
    assert torch.equal(masked[:, 12, :36], snapshot[:, 12, :36])
    assert torch.equal(masked[:, 12, 40:], snapshot[:, 12, 40:])

    # Probabilistic test: preserves at least 1 full-known sample even at high missing prob < 1.0.
    gen = torch.Generator(device="cpu").manual_seed(1234)
    rand_masked = apply_npc_missingness_aug(batcher.tokens, 0.99, generator=gen)
    full_known_rows = (rand_masked[:, 12, 36] != -1.0) & (rand_masked[:, 12, 38] != -1.0)
    assert bool(full_known_rows.any()), "Expected at least one full-known sample preserved in batch"

    # Run train step + forced-missing validation step and confirm persistent batcher VRAM/CPU tensor untouched.
    net = UafStandardNet(value_hidden=128, num_tokens=13, aux_mode="residual")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    tr = run_epoch(net, batcher, opt, torch.device("cpu"), aux_mode="residual", npc_missing_prob=0.8, aug_generator=gen)
    va_full = run_epoch(net, batcher, None, torch.device("cpu"), aux_mode="residual", npc_missing_prob=0.0)
    va_sim = run_epoch(net, batcher, None, torch.device("cpu"), aux_mode="residual", force_npc_mask=True)
    assert torch.equal(batcher.tokens, snapshot), "run_epoch mutated persistent UafTensorBatcher.tokens!"
    assert np.isfinite(tr["loss"]) and np.isfinite(va_full["val_mae"]) and np.isfinite(va_sim["val_mae"])


def test_init_ckpt_compat_and_cli_training(tmp_path: Path) -> None:
    v3_path = tmp_path / "train_v3.bin"
    _write_shard(v3_path, 3, _make_synthetic_v3_records([[i for i in range(0, 20)] for _ in range(2)], seed=55))

    net12 = UafStandardNet(value_hidden=128, num_tokens=12, aux_mode="absolute")
    ckpt12_path = tmp_path / "v1_12.pt"
    torch.save({"model": net12.state_dict(), "arch_config": net12.config_dict()}, ckpt12_path)

    net13_res = UafStandardNet(value_hidden=128, num_tokens=13, aux_mode="residual")
    ckpt13_res_path = tmp_path / "v2_13_res.pt"
    torch.save({"model": net13_res.state_dict(), "arch_config": net13_res.config_dict()}, ckpt13_res_path)

    ck12 = torch.load(ckpt12_path, map_location="cpu", weights_only=True)
    ck13 = torch.load(ckpt13_res_path, map_location="cpu", weights_only=True)

    _assert_raises(ValueError, lambda: validate_init_ckpt_compat(ck12, 13, "residual"), "12->13 must fail")
    _assert_raises(ValueError, lambda: validate_init_ckpt_compat(ck13, 12, "absolute"), "13->12 must fail")
    _assert_raises(ValueError, lambda: validate_init_ckpt_compat(ck13, 13, "absolute"), "residual->absolute must fail")
    validate_init_ckpt_compat(ck13, 13, "residual")

    # CLI rejection test: 12-token init-ckpt into 13-token training must exit non-zero.
    proc_bad = subprocess.run(
        [
            sys.executable,
            "training/train.py",
            "--data", str(v3_path),
            "--out", str(tmp_path / "bad.pt"),
            "--epochs", "1",
            "--batch-size", "16",
            "--init-ckpt", str(ckpt12_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode != 0, f"Expected non-zero exit for 12->13 warm start, got 0:\n{proc_bad.stdout}"

    # CLI smoke test: 13-token residual training saves complete metadata and both val metrics.
    out_ck = tmp_path / "smoke_v2.pt"
    proc_ok = subprocess.run(
        [
            sys.executable,
            "training/train.py",
            "--data", str(v3_path),
            "--out", str(out_ck),
            "--epochs", "1",
            "--batch-size", "16",
            "--preload", "cpu",
            "--amp", "off",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, f"train.py failed:\n{proc_ok.stdout}\n{proc_ok.stderr}"
    assert "val_full_known=" in proc_ok.stdout and "val_sim_missing=" in proc_ok.stdout
    saved = torch.load(out_ck, map_location="cpu", weights_only=True)
    assert saved["num_tokens"] == 13
    assert saved["has_afterstate"] is False
    assert saved["aux_mode"] == "residual"
    assert saved["shard_version"] == 3
    assert v3_path.name in saved["shard_hashes"]
    assert saved["arch_config"]["num_tokens"] == 13
    assert "val_full_known" in saved and "val_sim_missing" in saved


def test_onnx_export_metadata_sentinel_and_int8_graph_check(tmp_path: Path) -> None:
    import onnx
    from onnx import helper, numpy_helper

    # 13-token v2 checkpoint export (FP32 + FP16 + INT8).
    net13 = UafStandardNet(value_hidden=128, num_tokens=13, aux_mode="residual")
    ckpt13 = tmp_path / "uaf_v2.pt"
    torch.save(
        {
            "model": net13.state_dict(),
            "arch_config": net13.config_dict(),
            "num_tokens": 13,
            "has_afterstate": False,
            "aux_mode": "residual",
        },
        ckpt13,
    )
    out13 = tmp_path / "uaf_v2.onnx"
    exported13 = export_checkpoint(str(ckpt13), str(out13), arch="standard", do_fp16=True, do_int8=True)
    expected_v2 = build_onnx_metadata(13, False, "residual")
    assert expected_v2 == {
        "uma_schema_version": "2.0",
        "uma_num_tokens": "13",
        "uma_has_afterstate": "false",
        "uma_aux_mode": "residual",
    }
    for tier in ("fp32", "fp16", "int8"):
        assert_ort_metadata(exported13[tier], expected_v2)

    # 12-token v1 checkpoint export (FP32 + FP16 + INT8).
    net12 = UafStandardNet(value_hidden=128, num_tokens=12, aux_mode="absolute")
    ckpt12 = tmp_path / "uaf_v1.pt"
    torch.save({"model": net12.state_dict(), "arch_config": net12.config_dict()}, ckpt12)
    out12 = tmp_path / "uaf_v1.onnx"
    exported12 = export_checkpoint(str(ckpt12), str(out12), arch="standard", do_fp16=True, do_int8=True)
    expected_v1 = {
        "uma_schema_version": "1.0",
        "uma_num_tokens": "12",
        "uma_has_afterstate": "false",
        "uma_aux_mode": "absolute",
    }
    for tier in ("fp32", "fp16", "int8"):
        assert_ort_metadata(exported12[tier], expected_v1)

    # Positive FP16 pure-FP32 head graph assertions (both 13-token v2 and 12-token v1).
    assert_fp16_heads_fp32_graph(exported13["fp32"], exported13["fp16"], arch="standard")["head_nodes_checked"] > 0
    assert_fp16_heads_fp32_graph(exported12["fp32"], exported12["fp16"], arch="standard")["head_nodes_checked"] > 0

    # Tamper tests: ensure metadata check catches stripped props, FP16 head check catches FP16 truncation,
    # & INT8 graph check catches quantized op in head.
    tampered_fp16 = tmp_path / "tampered_fp16.onnx"
    fp16_tp = onnx.load(exported13["fp16"])
    vp_idx = next(i for i, n in enumerate(fp16_tp.graph.node) if "value_mu_logstd" in n.output)
    vp = fp16_tp.graph.node[vp_idx]
    orig_vp_in = vp.input[0]
    fp16_tp.graph.node.insert(
        vp_idx,
        helper.make_node("Cast", [orig_vp_in], ["bad_val_fp16"], name="sneaky_downcast", to=onnx.TensorProto.FLOAT16),
    )
    fp16_tp.graph.node.insert(
        vp_idx + 1,
        helper.make_node("Cast", ["bad_val_fp16"], ["bad_val_fp32"], name="sneaky_upcast", to=onnx.TensorProto.FLOAT),
    )
    vp.input[0] = "bad_val_fp32"
    onnx.save(fp16_tp, str(tampered_fp16))
    _assert_raises(
        AssertionError,
        lambda: assert_fp16_heads_fp32_graph(exported13["fp32"], str(tampered_fp16), arch="standard"),
        "FP16 round-trip cast injected inside value_mu_logstd path must fail FP16 head check",
    )

    stripped = tmp_path / "stripped.onnx"
    mp = onnx.load(exported13["int8"])
    del mp.metadata_props[:]
    onnx.save(mp, str(stripped))
    _assert_raises(
        AssertionError,
        lambda: assert_ort_metadata(str(stripped), expected_v2),
        "stripped metadata must fail assert_ort_metadata",
    )

    expanded = tmp_path / "expanded_v2.onnx"
    _expand_gemm_to_matmul_add(exported13["fp32"], str(expanded))
    tampered_int8 = tmp_path / "tampered_int8.onnx"
    tp = onnx.load(exported13["int8"])
    # Inject a fake DynamicQuantizeLinear node into the value_head subgraph with an innocent name!
    val_prod = next(n for n in tp.graph.node if "value_mu_logstd" in n.output)
    orig_in = val_prod.input[0]
    tp.graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.uint8), "fake_zp"))
    tp.graph.node.insert(
        0,
        helper.make_node("DynamicQuantizeLinear", [orig_in], ["fake_q", "fake_s", "fake_z"], name="innocent_node"),
    )
    val_prod.input[0] = "fake_q"
    onnx.save(tp, str(tampered_int8))
    _assert_raises(
        AssertionError,
        lambda: assert_int8_unquantized_graph(str(expanded), str(tampered_int8), arch="standard"),
        "quantized op injected inside value_head must fail graph traversal check",
    )


def test_fp16_scale_aware_policy_and_head_tolerances() -> None:
    fp16_kwargs = {
        "max_diff_limit": FP16_POLICY_MAX_ABS_FLOOR,
        "mean_diff_limit": 3.5e-3,
        "head_max_diff_limits": FP16_HEAD_MAX_LIMITS,
        "policy_rel_max_limit": FP16_POLICY_MAX_REL_LIMIT,
        "policy_mean_diff_limit": FP16_POLICY_MEAN_ABS_LIMIT,
        "policy_kl_limit": FP16_POLICY_KL_LIMIT,
    }

    # High-magnitude logits (~17.3) with ~0.1% relative error (max ~1.73e-2, mean ~3.3e-3) must pass.
    rng = np.random.default_rng(2026)
    ref_pol = rng.uniform(-17.3, 17.3, size=(4, POLICY_SIZE)).astype(np.float32)
    ref_pol[:, 0] = 17.3
    ref_pol[:, 1] = 16.0
    noise_01pct = (ref_pol * 0.001).astype(np.float32)
    # Keep mean abs error near real pilot CUDA FP16 (~3.3e-3) while max touches ~1.73e-2.
    act_ok = ref_pol + np.where(np.abs(ref_pol) > 16.5, noise_01pct, noise_01pct * 0.35).astype(np.float32)
    m_ok = check_output_parity("policy_logits", ref_pol, act_ok, **fp16_kwargs)
    assert m_ok["max_d"] > 1.2e-2 and m_ok["max_d"] <= m_ok["eff_max_limit"]
    assert m_ok["mean_d"] <= FP16_POLICY_MEAN_ABS_LIMIT
    assert m_ok["top1_agree"] == 1.0 and m_ok["max_kl"] <= FP16_POLICY_KL_LIMIT

    # Near-tie top-1 swap with tiny KL (well within rounding tolerance) must pass.
    tie_ref = np.full((2, POLICY_SIZE), -10.0, dtype=np.float32)
    tie_ref[:, 0] = 17.0
    tie_ref[:, 1] = 16.999
    tie_act = tie_ref.copy()
    tie_act[:, 0] = 16.995
    tie_act[:, 1] = 17.002
    m_tie = check_output_parity("policy_logits", tie_ref, tie_act, **fp16_kwargs)
    assert m_tie["top1_agree"] == 0.0 and m_tie["max_kl"] <= 1e-3

    # High-magnitude logits exceeding relative max bound (0.05 > 2.5e-3 * 17.3 = 0.04325) must fail.
    act_bad_max = ref_pol.copy()
    act_bad_max[0, 0] -= 0.05
    _assert_raises(
        AssertionError,
        lambda: check_output_parity("policy_logits", ref_pol, act_bad_max, **fp16_kwargs),
        "policy_logits exceeding scale-aware max bound must fail",
    )

    # High-magnitude logits exceeding mean bound (> 5e-3) even below max bound must fail.
    act_bad_mean = ref_pol + np.float32(6e-3)
    _assert_raises(
        AssertionError,
        lambda: check_output_parity("policy_logits", ref_pol, act_bad_mean, **fp16_kwargs),
        "policy_logits exceeding mean bound must fail",
    )

    # Non-finite policy output must fail.
    act_nan = ref_pol.copy()
    act_nan[0, 0] = np.nan
    _assert_raises(
        AssertionError,
        lambda: check_output_parity("policy_logits", ref_pol, act_nan, **fp16_kwargs),
        "non-finite policy_logits must fail",
    )

    # Strict FP32 parity (no relative scaling) must still fail on 2e-4 diff at |logits|~17.
    act_fp32_drift = ref_pol.copy()
    act_fp32_drift[0, 0] -= 2e-4
    _assert_raises(
        AssertionError,
        lambda: check_output_parity("policy_logits", ref_pol, act_fp32_drift, max_diff_limit=1e-4),
        "FP32 strict parity must reject 2e-4 drift even at high magnitude",
    )

    # Low-magnitude logits keep 1.2e-2 floor.
    low_ref = np.full((2, POLICY_SIZE), 0.5, dtype=np.float32)
    check_output_parity("policy_logits", low_ref, low_ref + np.float32(1.0e-3), **fp16_kwargs)
    low_bad = low_ref.copy()
    low_bad[0, 0] += 1.5e-2
    _assert_raises(
        AssertionError,
        lambda: check_output_parity("policy_logits", low_ref, low_bad, **fp16_kwargs),
        "low-magnitude logits must still enforce 1.2e-2 floor",
    )

    # Value and aux heads enforce strict absolute limits even when policy head would allow larger scale.
    val_ref = np.array([[10.0, -1.0], [8.0, -0.5]], dtype=np.float32)
    check_output_parity("value_mu_logstd", val_ref, val_ref + np.float32(2.0e-3), **fp16_kwargs)
    val_bad = val_ref.copy()
    val_bad[0, 0] += 6.0e-3
    _assert_raises(
        AssertionError,
        lambda: check_output_parity("value_mu_logstd", val_ref, val_bad, **fp16_kwargs),
        "value_mu_logstd exceeding 5e-3 must fail",
    )

    aux_ref = np.full((2, 6), 12.0, dtype=np.float32)
    check_output_parity("aux_final_panel", aux_ref, aux_ref + np.float32(2.5e-3), **fp16_kwargs)
    aux_bad = aux_ref.copy()
    aux_bad[0, 0] += 9.0e-3
    _assert_raises(
        AssertionError,
        lambda: check_output_parity("aux_final_panel", aux_ref, aux_bad, **fp16_kwargs),
        "aux_final_panel exceeding 8e-3 must fail",
    )


def test_run_selfplay_loop_flag_passthrough() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--engine", "uma_engine.exe",
            "--work-dir", "work",
            "--init-model", "base.onnx",
            "--token-slice", "13",
            "--aux-mode", "residual",
            "--npc-missing-prob", "0.35",
            "--afterstate",
            "--afterstate-value-weight", "0.4",
            "--eval-manifest", "manifest.json",
            "--baseline-model", "v1_fp16.onnx",
        ]
    )
    tr_cmd = build_train_cmd(
        args,
        repo_root=Path("."),
        window_dirs=["shards"],
        ckpt_path=Path("out.pt"),
        cur_ckpt="",
    )
    for tok in ("--token-slice", "13", "--aux-mode", "residual", "--npc-missing-prob", "0.35", "--afterstate", "--afterstate-value-weight", "0.4"):
        assert tok in tr_cmd, f"Missing {tok} in {tr_cmd}"

    cmp_cmd = build_compare_cmd(
        args,
        onnx_fp16=Path("r3_fp16.onnx"),
        onnx_int8=Path("r3_int8.onnx"),
        eval_out_path=Path("eval_r3.json"),
    )
    for tok in ("--eval-manifest", "manifest.json", "--eval-out", "eval_r3.json", "--baseline-model", "v1_fp16.onnx"):
        assert tok in cmp_cmd, f"Missing {tok} in {cmp_cmd}"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        for name, fn in [
            ("shard_v3_reader_and_rejection_rules", test_shard_v3_reader_and_rejection_rules),
            ("defensive_split_and_token_slice_parity", test_defensive_split_and_token_slice_parity),
            ("non_mutating_npc_missingness_aug", test_non_mutating_npc_missingness_aug),
            ("init_ckpt_compat_and_cli_training", test_init_ckpt_compat_and_cli_training),
            ("onnx_export_metadata_sentinel_and_int8_graph_check", test_onnx_export_metadata_sentinel_and_int8_graph_check),
        ]:
            sub = p / name
            sub.mkdir(parents=True, exist_ok=True)
            fn(sub)
            print(f"[PASS] {name}")
    test_model_v2_defaults_and_param_counts()
    print("[PASS] model_v2_defaults_and_param_counts")
    test_residual_aux_exactness_and_old_target_bypass()
    print("[PASS] residual_aux_exactness_and_old_target_bypass")
    test_fp16_scale_aware_policy_and_head_tolerances()
    print("[PASS] fp16_scale_aware_policy_and_head_tolerances")
    test_run_selfplay_loop_flag_passthrough()
    print("[PASS] run_selfplay_loop_flag_passthrough")
    print("ALL M1 TRAINING PIPELINE TESTS PASSED")
