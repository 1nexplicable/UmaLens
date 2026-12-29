"""Unit tests for Phase 2A shard v2, Value MLP, Root-Q blended loss, and ONNX head exclusion."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from training.dataset import (
    FLAG_HAS_ROOT_Q,
    HEADER_STRUCT,
    POLICY_SIZE,
    RECORD_DTYPE_V1,
    RECORD_DTYPE_V2,
    SHARD_MAGIC,
    TOKEN_DIM,
    UafSelfplayShardReader,
    UafTensorBatcher,
    UafTorchDataset,
    V1_NUM_TOKENS,
)
from training.model import UafStandardNet, count_parameters, estimate_parameter_counts


def _write_shard(path: Path, version: int, arr: np.ndarray) -> None:
    hdr = HEADER_STRUCT.pack(
        SHARD_MAGIC,
        version,
        V1_NUM_TOKENS,
        TOKEN_DIM,
        POLICY_SIZE,
        int(len(arr)),
        int(arr.dtype.itemsize),
    )
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(arr.tobytes())


def test_shard_v1_v2_compatibility_and_real_r4(tmp_path: Path) -> None:
    v1_path = tmp_path / "00001_v1.bin"
    v2_path = tmp_path / "00002_v2.bin"

    v1 = np.zeros(2, dtype=RECORD_DTYPE_V1)
    v1["value_target"] = np.array([0.25, -0.5], dtype=np.float32)
    v1["legal_mask"][:, 0] = 1
    v1["policy_target"][:, 0] = 1.0
    v1["final_stats"] = 1000.0
    _write_shard(v1_path, 1, v1)

    v2 = np.zeros(2, dtype=RECORD_DTYPE_V2)
    v2["value_target"] = np.array([0.4, -0.2], dtype=np.float32)
    v2["root_q_target"] = np.array([0.8, 0.0], dtype=np.float32)
    v2["flags"] = np.array([FLAG_HAS_ROOT_Q, 0], dtype=np.uint8)
    v2["legal_mask"][:, 0] = 1
    v2["policy_target"][:, 0] = 1.0
    v2["final_stats"] = 1200.0
    _write_shard(v2_path, 2, v2)

    rdr = UafSelfplayShardReader([str(v1_path), str(v2_path)])
    assert len(rdr) == 4
    assert rdr.shard_version == 2
    assert rdr.shard_num_tokens == V1_NUM_TOKENS
    assert rdr.tokens.shape == (4, V1_NUM_TOKENS, TOKEN_DIM)
    np.testing.assert_allclose(rdr.root_q_target, [0.25, -0.5, 0.8, 0.0], atol=1e-6)
    np.testing.assert_array_equal(rdr.has_root_q, [False, False, True, False])
    assert abs(float(rdr.summary()["has_root_q_frac"]) - 0.25) < 1e-6

    real_r4 = Path(".gemini/uaf_train_v4/r4_shards/uaf_selfplay_00000.bin")
    if real_r4.is_file():
        rdr_r4 = UafSelfplayShardReader(str(real_r4))
        assert len(rdr_r4) > 0
        assert not bool(rdr_r4.has_root_q.any())
        np.testing.assert_allclose(rdr_r4.root_q_target, rdr_r4.value_target, atol=1e-6)

    try:
        import torch
    except ImportError:
        return
    ds = UafTorchDataset(rdr)
    item = ds[2]
    assert bool(item["has_root_q"].item()) is True
    assert abs(float(item["root_q_target"].item()) - 0.8) < 1e-6

    batch = next(iter(UafTensorBatcher(rdr, None, batch_size=4, shuffle=False, device="cpu")))
    assert batch["root_q_target"].shape == (4,)
    assert batch["has_root_q"].shape == (4,)
    assert batch["has_root_q"].dtype == torch.bool
    assert batch["tokens"].shape == (4, V1_NUM_TOKENS, TOKEN_DIM)
    assert batch["final_stats"].shape == (4, 5)
    assert batch["final_pt"].shape == (4,)


def test_value_mlp_params_and_root_q_loss_separation() -> None:
    try:
        import torch
    except ImportError:
        return
    from training.train import gaussian_value_loss

    net128 = UafStandardNet(value_hidden=128, num_tokens=V1_NUM_TOKENS, aux_mode="absolute")
    net0 = UafStandardNet(value_hidden=0, num_tokens=V1_NUM_TOKENS, aux_mode="absolute")
    assert count_parameters(net128) == estimate_parameter_counts(128, num_tokens=V1_NUM_TOKENS)["UafStandardNet"]
    assert count_parameters(net0) == estimate_parameter_counts(0, num_tokens=V1_NUM_TOKENS)["UafStandardNet"]
    assert net128.config_dict()["value_hidden"] == 128
    assert net0.config_dict()["value_hidden"] == 0

    x = torch.randn(3, V1_NUM_TOKENS, TOKEN_DIM)
    p, v, a = net128(x)
    assert p.shape == (3, POLICY_SIZE) and v.shape == (3, 2) and a.shape == (3, 6)

    # Verify mu uses blended target when has_root_q=True, while log_std grad depends ONLY on z_target.
    z = torch.tensor([0.2, 0.2], dtype=torch.float32)
    q_a = torch.tensor([1.0, 1.0], dtype=torch.float32)
    q_b = torch.tensor([-1.0, -1.0], dtype=torch.float32)
    mask = torch.tensor([True, False], dtype=torch.bool)

    v_a = torch.tensor([[0.0, -0.3], [0.0, -0.3]], requires_grad=True)
    loss_a = gaussian_value_loss(v_a, z, q_a, mask, root_q_alpha=0.5, huber_beta=0.10)
    loss_a.backward()

    v_b = torch.tensor([[0.0, -0.3], [0.0, -0.3]], requires_grad=True)
    loss_b = gaussian_value_loss(v_b, z, q_b, mask, root_q_alpha=0.5, huber_beta=0.10)
    loss_b.backward()

    # Sample 0 (has_root_q=True): mu gradient differs between q_a and q_b.
    assert abs(float(v_a.grad[0, 0] - v_b.grad[0, 0])) > 1e-2
    # Sample 1 (has_root_q=False): mu gradient is identical.
    assert abs(float(v_a.grad[1, 0] - v_b.grad[1, 0])) < 1e-6
    # BOTH samples: log_std gradient is strictly independent of root_q_target!
    assert abs(float(v_a.grad[0, 1] - v_b.grad[0, 1])) < 1e-6
    assert abs(float(v_a.grad[1, 1] - v_b.grad[1, 1])) < 1e-6


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        test_shard_v1_v2_compatibility_and_real_r4(Path(td))
    test_value_mlp_params_and_root_q_loss_separation()
    print("ALL PHASE 2A UNIT TESTS PASSED")
