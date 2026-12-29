"""Comprehensive unit tests for M2 Wave 2A PyTorch 4-output afterstate pipeline."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from training.dataset import (
    FLAG_HAS_ROOT_Q,
    HEADER_STRUCT,
    POLICY_SIZE,
    RECORD_DTYPE_V3,
    SHARD_MAGIC,
    TOKEN_DIM,
    UafSelfplayShardReader,
    UafTensorBatcher,
    V2_NUM_TOKENS,
    apply_afterstate_mask,
    compute_aux_target,
)
from training.export_onnx import (
    FP16_HEAD_MAX_LIMITS,
    OUTPUT_NAMES_4,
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
    infer_ckpt_metadata,
)
from training.run_selfplay_loop import build_arg_parser, build_train_cmd
from training.train import (
    gaussian_value_loss,
    masked_policy_loss,
    run_epoch,
    validate_init_ckpt_compat,
)


def _assert_raises(exc_type: type[BaseException], fn, msg: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__}: {msg}")


def _write_v3_shard(path: Path, arr: np.ndarray) -> None:
    hdr = HEADER_STRUCT.pack(
        SHARD_MAGIC,
        3,
        V2_NUM_TOKENS,
        TOKEN_DIM,
        POLICY_SIZE,
        int(len(arr)),
        int(arr.dtype.itemsize),
    )
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(arr.tobytes())


def _make_synthetic_v3_records(game_turns: list[list[int]], seed: int = 321) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total = sum(len(g) for g in game_turns)
    arr = np.zeros(total, dtype=RECORD_DTYPE_V3)
    idx = 0
    for g_id, turns in enumerate(game_turns):
        for t in turns:
            tok = rng.uniform(0.0, 0.8, size=(V2_NUM_TOKENS, TOKEN_DIM)).astype(np.float32)
            tok[0, 0] = float(t) / 78.0
            tok[7:12, 28] = rng.uniform(0.2, 0.6, size=(5,)).astype(np.float32)
            tok[0, 6] = float(rng.uniform(0.05, 0.4))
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


def test_param_count_and_4output_model() -> None:
    net_after = UafStandardNet(value_hidden=128, num_tokens=13, has_afterstate=True, aux_mode="residual")
    expected_params = estimate_parameter_counts(128, num_tokens=13, has_afterstate=True)["UafStandardNet"]
    assert expected_params == 1_309_824
    assert sum(p.numel() for p in net_after.parameters()) == 1_309_824
    assert count_parameters(net_after) == 1_309_824
    assert net_after.has_afterstate is True
    assert net_after.afterstate_value_head is not None
    assert net_after.config_dict()["has_afterstate"] is True

    # Linear value_hidden=0 variant matches theoretical count too.
    net_lin = UafStandardNet(value_hidden=0, num_tokens=13, has_afterstate=True, aux_mode="residual")
    assert count_parameters(net_lin) == estimate_parameter_counts(0, num_tokens=13, has_afterstate=True)["UafStandardNet"]

    # 12-token + has_afterstate=True rejected.
    _assert_raises(
        ValueError,
        lambda: UafStandardNet(num_tokens=12, has_afterstate=True),
        "12-token model must reject has_afterstate=True",
    )

    # 4-tuple forward with log_std clamped to [-4.0, 2.5] on both value heads.
    with torch.no_grad():
        net_after.value_head[-1].bias.copy_(torch.tensor([0.5, 99.0]))
        net_after.afterstate_value_head[-1].bias.copy_(torch.tensor([-0.5, -99.0]))
    outs = net_after(torch.randn(3, 13, 48))
    assert len(outs) == 4
    p, v, av, a = outs
    assert p.shape == (3, 54) and v.shape == (3, 2) and av.shape == (3, 2) and a.shape == (3, 6)
    assert float(v[:, 1].max()) <= 2.5 and float(v[:, 1].min()) >= -4.0
    assert float(av[:, 1].max()) <= 2.5 and float(av[:, 1].min()) >= -4.0

    # has_afterstate=False still returns exact 3-tuple and no afterstate_value_head weights.
    net_m1 = UafStandardNet(value_hidden=128, num_tokens=13, has_afterstate=False, aux_mode="residual")
    assert len(net_m1(torch.randn(2, 13, 48))) == 3
    assert not any(k.startswith("afterstate_value_head.") for k in net_m1.state_dict())

    # infer_ckpt_metadata infers from state_dict and detects conflicts.
    meta = infer_ckpt_metadata({"model": net_after.state_dict()})
    assert meta["has_afterstate"] is True and meta["num_tokens"] == 13
    _assert_raises(
        ValueError,
        lambda: infer_ckpt_metadata({"model": net_after.state_dict(), "has_afterstate": False}),
        "state_dict with afterstate_value_head cannot claim has_afterstate=False",
    )
    _assert_raises(
        ValueError,
        lambda: infer_ckpt_metadata({"model": net_m1.state_dict(), "has_afterstate": True}),
        "state_dict without afterstate_value_head cannot claim has_afterstate=True",
    )


def test_apply_afterstate_mask_exact_slot_contract() -> None:
    # Build unique non-zero sentinel pattern across every (batch, token, slot).
    b = 3
    t_idx = torch.arange(13, dtype=torch.float32).view(1, 13, 1)
    s_idx = torch.arange(48, dtype=torch.float32).view(1, 1, 48)
    b_idx = torch.arange(b, dtype=torch.float32).view(b, 1, 1)
    x = (b_idx * 1000.0 + t_idx * 100.0 + s_idx + 1.5).contiguous()
    # Explicitly test -1.0 NPC sentinels & 0.0 is_afterstate in Token 12.
    x[:, 12, 0] = 0.0
    x[:, 12, 36:40] = -1.0
    x[:, 12, 47] = 0.75
    snapshot = x.clone()

    y = apply_afterstate_mask(x)
    assert y.data_ptr() != x.data_ptr()
    assert torch.equal(x, snapshot), "apply_afterstate_mask must NEVER mutate caller tensor!"
    assert y.shape == (b, 13, 48) and y.dtype == torch.float32

    # Slot-for-slot verification against V020_ARCHITECTURE §7.4.
    zero_card_slots = {24, 25, 26, 27, 28, 29, 47}
    zero_fac_slots = {0, 1, 2} | set(range(6, 18)) | {25, 26, 27} | set(range(38, 48))

    for tok in range(13):
        for slot in range(48):
            if tok == 0:
                must_zero = False
            elif 1 <= tok <= 6:
                must_zero = slot in zero_card_slots
            elif 7 <= tok <= 11:
                must_zero = slot in zero_fac_slots
            else:
                must_zero = False

            if tok == 12 and slot == 0:
                assert bool((y[:, tok, slot] == 1.0).all()), "Token12[0] must be 1.0"
            elif must_zero:
                assert bool((y[:, tok, slot] == 0.0).all()), f"Token{tok}[{slot}] must be zeroed"
            else:
                assert torch.equal(y[:, tok, slot], snapshot[:, tok, slot]), (
                    f"Token{tok}[{slot}] must be preserved untouched"
                )

    # 2D [13, 48] input + float16/float64 preservation.
    x2d = snapshot[0].clone()
    x2d_snap = x2d.clone()
    y2d = apply_afterstate_mask(x2d)
    assert torch.equal(x2d, x2d_snap)
    assert torch.equal(y2d, y[0])
    assert apply_afterstate_mask(x2d.to(torch.float64)).dtype == torch.float64

    # Aux residual targets MUST be bit-identical before and after masking.
    fs = torch.full((b, 5), 1500.0, dtype=torch.float32)
    fp = torch.full((b,), 2000.0, dtype=torch.float32)
    assert torch.equal(
        compute_aux_target(x, fs, fp, "residual"),
        compute_aux_target(y, fs, fp, "residual"),
    )

    # Invalid shapes/dtypes must raise ValueError.
    for bad in (
        torch.zeros(2, 12, 48),
        torch.zeros(2, 624),
        torch.zeros(2, 13, 47),
        torch.zeros(48),
        torch.zeros(1, 2, 13, 48),
        torch.zeros(13, 48, dtype=torch.int64),
    ):
        _assert_raises(ValueError, lambda t=bad: apply_afterstate_mask(t), f"invalid input {tuple(bad.shape)} {bad.dtype}")


def test_dual_branch_loss_grads_and_calibration(tmp_path: Path) -> None:
    torch.manual_seed(7)
    base_net = UafStandardNet(value_hidden=128, num_tokens=13, has_afterstate=True, aux_mode="residual")

    class _GradSpy(torch.nn.Module):
        def __init__(self, inner: UafStandardNet) -> None:
            super().__init__()
            self.inner = inner
            self.saved_outs: tuple[torch.Tensor, ...] | None = None
            self.seen_input: torch.Tensor | None = None

        def forward(self, tokens: torch.Tensor):
            self.seen_input = tokens
            outs = self.inner(tokens)
            for t in outs:
                t.retain_grad()
            self.saved_outs = outs
            return outs

    spy = _GradSpy(base_net)
    tokens = torch.rand(4, 13, 48)
    tokens[:, 12, 0] = 0.0
    tokens[:, 12, 41] = 1.0
    tokens[:, 12, 36:40] = 0.5
    legal = torch.ones(4, 54, dtype=torch.bool)
    pol_t = torch.full((4, 54), 1.0 / 54.0, dtype=torch.float32)
    val_t = torch.tensor([0.5, -0.2, 0.1, 0.8], dtype=torch.float32)
    rq_t = torch.tensor([0.3, -0.4, 0.2, 0.6], dtype=torch.float32)
    has_rq = torch.tensor([True, False, True, False], dtype=torch.bool)
    fs = torch.full((4, 5), 1400.0, dtype=torch.float32)
    fp = torch.full((4,), 1900.0, dtype=torch.float32)
    batch = {
        "tokens": tokens,
        "legal_mask": legal,
        "policy_target": pol_t,
        "value_target": val_t,
        "root_q_target": rq_t,
        "has_root_q": has_rq,
        "final_stats": fs,
        "final_pt": fp,
    }

    w_after = 0.35
    val_w = 8.0
    after_beta = 0.25
    opt = torch.optim.SGD(base_net.parameters(), lr=0.0)
    m = run_epoch(
        spy,
        [batch],
        opt,
        torch.device("cpu"),
        value_loss_weight=val_w,
        root_q_alpha=0.5,
        value_huber_beta=0.10,
        aux_mode="residual",
        has_afterstate=True,
        afterstate_value_weight=w_after,
        afterstate_huber_beta=after_beta,
    )

    assert spy.seen_input is not None and spy.seen_input.shape == (8, 13, 48)
    assert torch.equal(spy.seen_input[:4], tokens)
    assert torch.equal(spy.seen_input[4:], apply_afterstate_mask(tokens))

    assert spy.saved_outs is not None
    p2b, vd2b, va2b, a2b = spy.saved_outs
    assert p2b.grad is not None and vd2b.grad is not None and va2b.grad is not None and a2b.grad is not None

    # Critical invariants:
    # 1) ZERO policy gradient on after rows!
    assert float(p2b.grad[4:].abs().max()) == 0.0
    assert float(p2b.grad[:4].abs().max()) > 0.0
    # 2) ZERO value_head gradient on after rows, ZERO afterstate_value_head gradient on dec rows!
    assert float(vd2b.grad[4:].abs().max()) == 0.0
    assert float(va2b.grad[:4].abs().max()) == 0.0
    # 3) Aux gradient active on BOTH dec and after rows!
    assert float(a2b.grad[:4].abs().max()) > 0.0
    assert float(a2b.grad[4:].abs().max()) > 0.0

    # Exact formula check (total value weight == 8.0, NOT 16.0; no smooth_l1(V_after, V_dec)).
    l_pol_exp = masked_policy_loss(p2b[:4].detach(), legal, pol_t)
    l_vd_exp = gaussian_value_loss(vd2b[:4].detach(), val_t, rq_t, has_rq, root_q_alpha=0.5, huber_beta=0.10)
    l_va_exp = gaussian_value_loss(va2b[4:].detach(), val_t, rq_t, has_rq, root_q_alpha=0.5, huber_beta=after_beta)
    l_v_exp = (1.0 - w_after) * l_vd_exp + w_after * l_va_exp
    aux_t = compute_aux_target(tokens, fs, fp, "residual")
    l_aux_exp = 0.5 * (
        F.smooth_l1_loss(a2b[:4].detach(), aux_t, beta=0.1)
        + F.smooth_l1_loss(a2b[4:].detach(), aux_t, beta=0.1)
    )
    loss_exp = l_pol_exp + val_w * l_v_exp + 0.5 * l_aux_exp
    assert abs(m["value"] - float(l_v_exp)) < 1e-6
    assert abs(m["loss"] - float(loss_exp)) < 1e-5

    # Exact signed calibration metric check: after_minus_dec = mean(V_after - V_dec).
    with torch.no_grad():
        base_net.value_head[-1].bias.copy_(torch.tensor([0.5, 0.0]))
        base_net.value_head[-1].weight.zero_()
        base_net.afterstate_value_head[-1].bias.copy_(torch.tensor([0.2, 0.0]))
        base_net.afterstate_value_head[-1].weight.zero_()
    m_bias = run_epoch(
        base_net,
        [batch],
        None,
        torch.device("cpu"),
        aux_mode="residual",
        has_afterstate=True,
        afterstate_value_weight=0.5,
    )
    assert abs(m_bias["after_minus_dec"] - (-0.3)) < 1e-6
    assert abs(m_bias["val_dec_mae"] - float((0.5 - val_t).abs().mean())) < 1e-6
    assert abs(m_bias["val_after_mae"] - float((0.2 - val_t).abs().mean())) < 1e-6

    # Invalid w_after rejected.
    for bad_w in (0.0, 1.0, -0.2, 1.5):
        _assert_raises(
            ValueError,
            lambda w=bad_w: run_epoch(
                base_net, [batch], None, torch.device("cpu"), has_afterstate=True, afterstate_value_weight=w
            ),
            f"w_after={bad_w} must fail",
        )

    # Persistent batcher buffer must remain untouched under online NPC aug + afterstate mask.
    shard_p = tmp_path / "dual_v3.bin"
    _write_v3_shard(shard_p, _make_synthetic_v3_records([[10, 20, 30, 40], [50, 55, 60, 65]], seed=11))
    rdr = UafSelfplayShardReader(str(shard_p))
    batcher = UafTensorBatcher(rdr, None, batch_size=8, shuffle=False, device="cpu", aux_mode="residual")
    snap = batcher.tokens.clone()
    gen = torch.Generator(device="cpu").manual_seed(99)
    run_epoch(
        base_net,
        batcher,
        torch.optim.AdamW(base_net.parameters(), lr=1e-4),
        torch.device("cpu"),
        aux_mode="residual",
        npc_missing_prob=0.8,
        aug_generator=gen,
        has_afterstate=True,
    )
    assert torch.equal(batcher.tokens, snap), "run_epoch(has_afterstate=True) mutated persistent batcher tokens!"


def test_awr_ref_v_dec_and_same_aug_invariant() -> None:
    torch.manual_seed(13)
    model = UafStandardNet(value_hidden=128, num_tokens=13, has_afterstate=True, aux_mode="residual")
    ref_clean = UafStandardNet(value_hidden=128, num_tokens=13, has_afterstate=True, aux_mode="residual")
    ref_clean.load_state_dict(model.state_dict())

    class _PoisonAfterRef(torch.nn.Module):
        def __init__(self, inner: UafStandardNet) -> None:
            super().__init__()
            self.inner = inner
            self.seen_tokens: torch.Tensor | None = None

        def forward(self, tokens: torch.Tensor):
            self.seen_tokens = tokens.clone()
            p, v, av, a = self.inner(tokens)
            return p, v, torch.full_like(av, 999.0), a

    class _RecordDecModel(torch.nn.Module):
        def __init__(self, inner: UafStandardNet) -> None:
            super().__init__()
            self.inner = inner
            self.seen_dec: torch.Tensor | None = None

        def forward(self, tokens: torch.Tensor):
            self.seen_dec = tokens[: tokens.shape[0] // 2].clone()
            return self.inner(tokens)

    tokens = torch.rand(6, 13, 48)
    tokens[:, 12, 0] = 0.0
    tokens[:, 12, 41] = 1.0
    tokens[:, 12, 36:40] = 0.6
    batch = {
        "tokens": tokens,
        "legal_mask": torch.ones(6, 54, dtype=torch.bool),
        "policy_target": torch.full((6, 54), 1.0 / 54.0, dtype=torch.float32),
        "value_target": torch.linspace(-0.5, 0.5, 6),
        "final_stats": torch.full((6, 5), 1400.0),
        "final_pt": torch.full((6,), 1900.0),
    }

    spy_model_a = _RecordDecModel(model)
    spy_ref_poison = _PoisonAfterRef(ref_clean)
    gen_a = torch.Generator(device="cpu").manual_seed(2026)
    m_poison = run_epoch(
        spy_model_a,
        [batch],
        None,
        torch.device("cpu"),
        ref_model=spy_ref_poison,
        awr_beta=1.5,
        kl_coef=0.1,
        aux_mode="residual",
        npc_missing_prob=0.6,
        force_npc_mask=True,
        aug_generator=gen_a,
        has_afterstate=True,
    )

    gen_b = torch.Generator(device="cpu").manual_seed(2026)
    m_clean = run_epoch(
        model,
        [batch],
        None,
        torch.device("cpu"),
        ref_model=ref_clean,
        awr_beta=1.5,
        kl_coef=0.1,
        aux_mode="residual",
        npc_missing_prob=0.6,
        force_npc_mask=True,
        aug_generator=gen_b,
        has_afterstate=True,
    )

    assert spy_ref_poison.seen_tokens is not None and spy_model_a.seen_dec is not None
    assert spy_ref_poison.seen_tokens.shape == (6, 13, 48)
    assert torch.equal(spy_ref_poison.seen_tokens, spy_model_a.seen_dec), (
        "ref_model MUST receive the exact same missingness-augmented tokens_dec!"
    )
    for k in ("loss", "policy", "kl", "value", "aux"):
        assert abs(m_poison[k] - m_clean[k]) < 1e-6, f"AWR metric {k} leaked V_after!"


def test_init_ckpt_mismatch_and_cli_smoke(tmp_path: Path) -> None:
    v3_path = tmp_path / "m2_train_v3.bin"
    _write_v3_shard(v3_path, _make_synthetic_v3_records([[i for i in range(20)] for _ in range(2)], seed=77))

    net12 = UafStandardNet(value_hidden=128, num_tokens=12, aux_mode="absolute")
    ck12_p = tmp_path / "v1_12.pt"
    torch.save({"model": net12.state_dict(), "arch_config": net12.config_dict()}, ck12_p)

    net13_no_after = UafStandardNet(value_hidden=128, num_tokens=13, has_afterstate=False, aux_mode="residual")
    ck13_no_p = tmp_path / "v2_no_after.pt"
    torch.save({"model": net13_no_after.state_dict(), "arch_config": net13_no_after.config_dict()}, ck13_no_p)

    net13_after = UafStandardNet(value_hidden=128, num_tokens=13, has_afterstate=True, aux_mode="residual")
    ck13_af_p = tmp_path / "v2_after.pt"
    torch.save({"model": net13_after.state_dict(), "arch_config": net13_after.config_dict()}, ck13_af_p)

    ck12 = torch.load(ck12_p, map_location="cpu", weights_only=True)
    ck13_no = torch.load(ck13_no_p, map_location="cpu", weights_only=True)
    ck13_af = torch.load(ck13_af_p, map_location="cpu", weights_only=True)

    _assert_raises(ValueError, lambda: validate_init_ckpt_compat(ck12, 13, "residual", True), "12->13+after must fail")
    _assert_raises(ValueError, lambda: validate_init_ckpt_compat(ck13_no, 13, "residual", True), "no_after->after must fail")
    _assert_raises(ValueError, lambda: validate_init_ckpt_compat(ck13_af, 13, "residual", False), "after->no_after must fail")
    validate_init_ckpt_compat(ck13_af, 13, "residual", True)

    # CLI rejection for has_afterstate mismatch.
    bad_proc = subprocess.run(
        [
            sys.executable,
            "training/train.py",
            "--data", str(v3_path),
            "--out", str(tmp_path / "bad.pt"),
            "--epochs", "1",
            "--batch-size", "16",
            "--afterstate",
            "--init-ckpt", str(ck13_no_p),
        ],
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0

    # CLI smoke test for --afterstate training + calibration logging.
    out_ck = tmp_path / "smoke_m2.pt"
    ok_proc = subprocess.run(
        [
            sys.executable,
            "training/train.py",
            "--data", str(v3_path),
            "--out", str(out_ck),
            "--epochs", "1",
            "--batch-size", "16",
            "--afterstate",
            "--afterstate-value-weight", "0.4",
            "--afterstate-huber-beta", "0.2",
            "--preload", "cpu",
            "--amp", "off",
        ],
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, f"train.py --afterstate failed:\n{ok_proc.stdout}\n{ok_proc.stderr}"
    for token in ("dec_mae=", "after_mae=", "after_minus_dec=", "val_full_known=", "val_sim_missing="):
        assert token in ok_proc.stdout, f"Missing {token!r} in train output:\n{ok_proc.stdout}"
    saved = torch.load(out_ck, map_location="cpu", weights_only=True)
    assert saved["has_afterstate"] is True
    assert saved["afterstate_value_weight"] == 0.4
    assert saved["afterstate_huber_beta"] == 0.2
    for split_key in ("val_full_known", "val_sim_missing"):
        for mk in ("val_dec_mae", "val_after_mae", "after_minus_dec"):
            assert mk in saved[split_key], f"Missing {mk} in {split_key}"

    # run_selfplay_loop flag passthrough check.
    args = build_arg_parser().parse_args(
        [
            "--engine", "uma_engine.exe",
            "--work-dir", "work",
            "--init-model", "base.onnx",
            "--afterstate",
            "--afterstate-value-weight", "0.35",
            "--afterstate-huber-beta", "0.22",
        ]
    )
    tr_cmd = build_train_cmd(args, repo_root=Path("."), window_dirs=["s"], ckpt_path=Path("c.pt"), cur_ckpt="")
    for tok in ("--afterstate", "--afterstate-value-weight", "0.35", "--afterstate-huber-beta", "0.22"):
        assert tok in tr_cmd, f"Missing {tok} in {tr_cmd}"


def test_4output_onnx_export_protection_and_tamper(tmp_path: Path) -> None:
    import onnx
    from onnx import helper, numpy_helper

    torch.manual_seed(2026)
    net = UafStandardNet(value_hidden=128, num_tokens=13, has_afterstate=True, aux_mode="residual")
    ckpt_p = tmp_path / "uaf_m2.pt"
    torch.save(
        {
            "model": net.state_dict(),
            "arch_config": net.config_dict(),
            "num_tokens": 13,
            "has_afterstate": True,
            "aux_mode": "residual",
        },
        ckpt_p,
    )
    out_p = tmp_path / "uaf_m2.onnx"
    exported = export_checkpoint(str(ckpt_p), str(out_p), arch="standard", do_fp16=True, do_int8=True)

    expected_meta = build_onnx_metadata(13, True, "residual")
    assert expected_meta == {
        "uma_schema_version": "2.0",
        "uma_num_tokens": "13",
        "uma_has_afterstate": "true",
        "uma_aux_mode": "residual",
    }

    for tier in ("fp32", "fp16", "int8"):
        assert_ort_metadata(exported[tier], expected_meta)
        proto = onnx.load(exported[tier])
        assert tuple(o.name for o in proto.graph.output) == OUTPUT_NAMES_4
        for o in proto.graph.output:
            dim0 = o.type.tensor_type.shape.dim[0]
            assert dim0.dim_param == "batch", f"{tier} output {o.name} missing dynamic batch axis: {dim0}"

    # Ensure zero in-graph Where routing ops.
    fp32_proto = onnx.load(exported["fp32"])
    assert not any(n.op_type == "Where" for n in fp32_proto.graph.node), "4-output model must have zero Where ops!"

    # Positive 4-output FP16 pure-FP32 head check.
    assert assert_fp16_heads_fp32_graph(
        exported["fp32"], exported["fp16"], arch="standard", output_names=OUTPUT_NAMES_4
    )["head_nodes_checked"] > 0

    # Strict <= 5e-3 FP16 tolerance enforced on afterstate_value_mu_logstd.
    aval_ref = np.array([[5.0, -0.5], [3.0, 0.2]], dtype=np.float32)
    check_output_parity("afterstate_value_mu_logstd", aval_ref, aval_ref + np.float32(4e-3), head_max_diff_limits=FP16_HEAD_MAX_LIMITS)
    _assert_raises(
        AssertionError,
        lambda: check_output_parity(
            "afterstate_value_mu_logstd", aval_ref, aval_ref + np.float32(6e-3), head_max_diff_limits=FP16_HEAD_MAX_LIMITS
        ),
        "afterstate_value_mu_logstd > 5e-3 must fail",
    )

    # Tamper 1: inject FP16 downcast->upcast on afterstate_value_mu_logstd path.
    tampered_fp16 = tmp_path / "tampered_after_fp16.onnx"
    fp16_tp = onnx.load(exported["fp16"])
    ap_idx = next(i for i, n in enumerate(fp16_tp.graph.node) if "afterstate_value_mu_logstd" in n.output)
    ap_node = fp16_tp.graph.node[ap_idx]
    orig_ap_in = ap_node.input[0]
    fp16_tp.graph.node.insert(
        ap_idx,
        helper.make_node("Cast", [orig_ap_in], ["bad_after_fp16"], name="sneaky_after_down", to=onnx.TensorProto.FLOAT16),
    )
    fp16_tp.graph.node.insert(
        ap_idx + 1,
        helper.make_node("Cast", ["bad_after_fp16"], ["bad_after_fp32"], name="sneaky_after_up", to=onnx.TensorProto.FLOAT),
    )
    ap_node.input[0] = "bad_after_fp32"
    onnx.save(fp16_tp, str(tampered_fp16))
    _assert_raises(
        AssertionError,
        lambda: assert_fp16_heads_fp32_graph(
            exported["fp32"], str(tampered_fp16), arch="standard", output_names=OUTPUT_NAMES_4
        ),
        "FP16 round-trip cast inside afterstate_value_mu_logstd path must fail FP16 head check",
    )

    # Tamper 2: inject innocently-named DynamicQuantizeLinear inside afterstate_value_head.
    expanded = tmp_path / "expanded_m2.onnx"
    _expand_gemm_to_matmul_add(exported["fp32"], str(expanded))
    tampered_int8 = tmp_path / "tampered_after_int8.onnx"
    int8_tp = onnx.load(exported["int8"])
    av_prod = next(n for n in int8_tp.graph.node if "afterstate_value_mu_logstd" in n.output)
    orig_av_in = av_prod.input[0]
    int8_tp.graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.uint8), "fake_after_zp"))
    int8_tp.graph.node.insert(
        0,
        helper.make_node("DynamicQuantizeLinear", [orig_av_in], ["fake_aq", "fake_as", "fake_az"], name="harmless_op"),
    )
    av_prod.input[0] = "fake_aq"
    onnx.save(int8_tp, str(tampered_int8))
    _assert_raises(
        AssertionError,
        lambda: assert_int8_unquantized_graph(
            str(expanded), str(tampered_int8), arch="standard", output_names=OUTPUT_NAMES_4
        ),
        "quantized op injected inside afterstate_value_head must fail INT8 graph check",
    )

    # Tamper 3: stripped metadata on INT8 must fail.
    stripped = tmp_path / "stripped_m2.onnx"
    mp = onnx.load(exported["int8"])
    del mp.metadata_props[:]
    onnx.save(mp, str(stripped))
    _assert_raises(
        AssertionError,
        lambda: assert_ort_metadata(str(stripped), expected_meta),
        "stripped metadata on 4-output INT8 must fail assert_ort_metadata",
    )


if __name__ == "__main__":
    test_param_count_and_4output_model()
    print("[PASS] param_count_and_4output_model")
    test_apply_afterstate_mask_exact_slot_contract()
    print("[PASS] apply_afterstate_mask_exact_slot_contract")
    test_awr_ref_v_dec_and_same_aug_invariant()
    print("[PASS] awr_ref_v_dec_and_same_aug_invariant")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for name, fn in [
            ("dual_branch_loss_grads_and_calibration", test_dual_branch_loss_grads_and_calibration),
            ("init_ckpt_mismatch_and_cli_smoke", test_init_ckpt_mismatch_and_cli_smoke),
            ("4output_onnx_export_protection_and_tamper", test_4output_onnx_export_protection_and_tamper),
        ]:
            sub = root / name
            sub.mkdir(parents=True, exist_ok=True)
            fn(sub)
            print(f"[PASS] {name}")
    print("ALL M2 AFTERSTATE TESTS PASSED")
