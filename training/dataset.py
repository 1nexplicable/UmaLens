"""Binary selfplay shard reader (pure NumPy + optional PyTorch Dataset wrapper)."""

from __future__ import annotations

from dataclasses import dataclass
import glob
import os
import struct
from typing import Dict, List, Sequence, Tuple

import numpy as np

SHARD_MAGIC = b"UAFSP01\x00"
HEADER_STRUCT = struct.Struct("<8sIIIIII")
NUM_TOKENS = 12
TOKEN_DIM = 48
INPUT_FLOATS = NUM_TOKENS * TOKEN_DIM  # 576
POLICY_SIZE = 54

FLAG_HAS_ROOT_Q = 1

RECORD_DTYPE_V1 = np.dtype(
    [
        ("tokens", "<f4", (INPUT_FLOATS,)),
        ("legal_mask", "u1", (POLICY_SIZE,)),
        ("goal_mode", "u1"),
        ("flags", "u1"),
        ("policy_target", "<f4", (POLICY_SIZE,)),
        ("value_target", "<f4"),
        ("final_raw_score", "<f4"),
        ("final_stats", "<f4", (5,)),
        ("final_pt", "<f4"),
    ],
    align=False,
)

RECORD_DTYPE_V2 = np.dtype(
    [
        ("tokens", "<f4", (INPUT_FLOATS,)),
        ("legal_mask", "u1", (POLICY_SIZE,)),
        ("goal_mode", "u1"),
        ("flags", "u1"),
        ("policy_target", "<f4", (POLICY_SIZE,)),
        ("value_target", "<f4"),
        ("final_raw_score", "<f4"),
        ("final_stats", "<f4", (5,)),
        ("final_pt", "<f4"),
        ("root_q_target", "<f4"),
    ],
    align=False,
)

RECORD_DTYPE = RECORD_DTYPE_V2

assert HEADER_STRUCT.size == 32, f"Expected 32-byte header, got {HEADER_STRUCT.size}"
assert RECORD_DTYPE_V1.itemsize == 2608, f"Expected 2608-byte v1 record, got {RECORD_DTYPE_V1.itemsize}"
assert RECORD_DTYPE_V2.itemsize == 2612, f"Expected 2612-byte v2 record, got {RECORD_DTYPE_V2.itemsize}"


@dataclass(frozen=True)
class ShardHeader:
    magic: bytes
    version: int
    num_tokens: int
    token_dim: int
    policy_size: int
    num_records: int
    record_bytes: int


def read_shard_header(file_path: str) -> ShardHeader:
    with open(file_path, "rb") as f:
        raw = f.read(HEADER_STRUCT.size)
    if len(raw) != HEADER_STRUCT.size:
        raise ValueError(f"Truncated shard header in {file_path}: {len(raw)} bytes")
    magic, version, num_tokens, token_dim, policy_size, num_records, record_bytes = HEADER_STRUCT.unpack(raw)
    if magic != SHARD_MAGIC:
        raise ValueError(f"Invalid shard magic in {file_path}: {magic!r}")
    if version not in (1, 2) or num_tokens != NUM_TOKENS or token_dim != TOKEN_DIM or policy_size != POLICY_SIZE:
        raise ValueError(
            f"Incompatible shard metadata in {file_path}: version={version}, "
            f"tokens={num_tokens}x{token_dim}, policy={policy_size}"
        )
    expected_bytes = RECORD_DTYPE_V1.itemsize if version == 1 else RECORD_DTYPE_V2.itemsize
    if record_bytes != expected_bytes:
        raise ValueError(
            f"Record size mismatch in {file_path}: expected {expected_bytes} for v{version}, got {record_bytes}"
        )
    return ShardHeader(
        magic=magic,
        version=version,
        num_tokens=num_tokens,
        token_dim=token_dim,
        policy_size=policy_size,
        num_records=num_records,
        record_bytes=record_bytes,
    )


def load_shard_numpy(file_path: str) -> Tuple[ShardHeader, np.ndarray]:
    hdr = read_shard_header(file_path)
    src_dtype = RECORD_DTYPE_V1 if hdr.version == 1 else RECORD_DTYPE_V2
    with open(file_path, "rb") as f:
        f.seek(HEADER_STRUCT.size)
        arr = np.fromfile(f, dtype=src_dtype, count=hdr.num_records)
    if len(arr) != hdr.num_records:
        raise ValueError(
            f"Truncated shard records in {file_path}: expected {hdr.num_records}, got {len(arr)}"
        )
    if hdr.version == 1:
        out = np.empty(len(arr), dtype=RECORD_DTYPE_V2)
        for name in (
            "tokens",
            "legal_mask",
            "goal_mode",
            "policy_target",
            "value_target",
            "final_raw_score",
            "final_stats",
            "final_pt",
        ):
            out[name] = arr[name]
        out["flags"] = 0
        out["root_q_target"] = arr["value_target"]
        return hdr, out
    return hdr, arr


class UafSelfplayShardReader:
    """Pure NumPy multi-shard dataset loader matching C++ SelfplayRecord byte-for-byte."""

    def __init__(self, path_or_paths: str | Sequence[str]) -> None:
        if isinstance(path_or_paths, str):
            raw_list = [path_or_paths]
        else:
            raw_list = list(path_or_paths)

        paths: List[str] = []
        for item in raw_list:
            if os.path.isdir(item):
                paths.extend(sorted(glob.glob(os.path.join(item, "*.bin"))))
            else:
                paths.append(item)
        paths = sorted(paths)

        if not paths:
            raise FileNotFoundError(f"No .bin selfplay shards found for: {path_or_paths}")

        self.shard_paths: List[str] = paths
        chunks: List[np.ndarray] = []
        for p in paths:
            _, arr = load_shard_numpy(p)
            if len(arr) > 0:
                chunks.append(arr)
        self.records: np.ndarray = np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=RECORD_DTYPE)

    def __len__(self) -> int:
        return int(len(self.records))

    @property
    def tokens(self) -> np.ndarray:
        return self.records["tokens"].reshape(-1, NUM_TOKENS, TOKEN_DIM)

    @property
    def legal_mask(self) -> np.ndarray:
        return self.records["legal_mask"]

    @property
    def policy_target(self) -> np.ndarray:
        return self.records["policy_target"]

    @property
    def value_target(self) -> np.ndarray:
        return self.records["value_target"]

    @property
    def final_raw_score(self) -> np.ndarray:
        return self.records["final_raw_score"]

    @property
    def final_stats(self) -> np.ndarray:
        return self.records["final_stats"]

    @property
    def final_pt(self) -> np.ndarray:
        return self.records["final_pt"]

    @property
    def flags(self) -> np.ndarray:
        return self.records["flags"]

    @property
    def root_q_target(self) -> np.ndarray:
        return self.records["root_q_target"]

    @property
    def has_root_q(self) -> np.ndarray:
        return (self.records["flags"] & FLAG_HAS_ROOT_Q) != 0

    def summary(self) -> Dict[str, object]:
        n = len(self)
        if n == 0:
            return {"shards": len(self.shard_paths), "records": 0}
        return {
            "shards": len(self.shard_paths),
            "records": n,
            "tokens_shape": list(self.tokens.shape),
            "all_finite": bool(
                np.isfinite(self.tokens).all()
                and np.isfinite(self.policy_target).all()
                and np.isfinite(self.value_target).all()
                and np.isfinite(self.final_raw_score).all()
                and np.isfinite(self.final_stats).all()
                and np.isfinite(self.final_pt).all()
                and np.isfinite(self.root_q_target).all()
            ),
            "value_min": float(self.value_target.min()),
            "value_max": float(self.value_target.max()),
            "has_root_q_frac": float(self.has_root_q.mean()),
            "mean_final_stats": [float(x) for x in self.final_stats.mean(axis=0)],
            "mean_final_pt": float(self.final_pt.mean()),
        }


def split_indices_by_game(
    reader: UafSelfplayShardReader,
    val_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split record indices at contiguous game boundaries (turn drops indicate a new game)."""
    n = len(reader)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    turns = reader.tokens[:, 0, 0]
    starts = [0]
    for i in range(1, n):
        if turns[i] < turns[i - 1]:
            starts.append(i)
    starts.append(n)
    games = [np.arange(starts[g], starts[g + 1], dtype=np.int64) for g in range(len(starts) - 1)]
    rng = np.random.default_rng(seed)
    game_perm = rng.permutation(len(games))
    if len(games) >= 2:
        n_val_games = max(1, int(round(len(games) * val_frac)))
        n_val_games = min(n_val_games, len(games) - 1)
        val_idx = np.concatenate([games[g] for g in game_perm[:n_val_games]])
        train_idx = np.concatenate([games[g] for g in game_perm[n_val_games:]])
        return train_idx, val_idx
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    return perm[n_val:], perm[:n_val]


try:
    import torch
    from torch.utils.data import Dataset

    class UafTorchDataset(Dataset):
        """PyTorch Dataset wrapper over UafSelfplayShardReader."""

        def __init__(self, reader: UafSelfplayShardReader, indices: np.ndarray | None = None) -> None:
            self.reader = reader
            self.indices = indices if indices is not None else np.arange(len(reader), dtype=np.int64)

        def __len__(self) -> int:
            return int(len(self.indices))

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            r = self.reader.records[int(self.indices[idx])]
            aux_target = np.concatenate(
                [r["final_stats"] / 2000.0, np.array([r["final_pt"] / 4000.0], dtype=np.float32)]
            )
            return {
                "tokens": torch.from_numpy(r["tokens"].reshape(NUM_TOKENS, TOKEN_DIM).copy()),
                "legal_mask": torch.from_numpy(r["legal_mask"].astype(np.bool_)),
                "policy_target": torch.from_numpy(r["policy_target"].copy()),
                "value_target": torch.tensor(float(r["value_target"]), dtype=torch.float32),
                "aux_target": torch.from_numpy(aux_target.copy()),
                "root_q_target": torch.tensor(float(r["root_q_target"]), dtype=torch.float32),
                "has_root_q": torch.tensor(bool((int(r["flags"]) & FLAG_HAS_ROOT_Q) != 0), dtype=torch.bool),
            }

    class UafTensorBatcher:
        """Vectorized contiguous-tensor batch iterator with automatic GPU VRAM residency.

        Eliminates Python per-sample ``__getitem__`` / ``default_collate`` CPU overhead
        by packing shards once into contiguous tensors. When running on CUDA and the
        dataset fits comfortably within available VRAM (``preload='auto'`` or ``'gpu'``),
        tensors live directly on GPU and each epoch shuffles via ``torch.randperm`` on
        device with zero CPU-GPU transfer. Otherwise falls back to vectorized CPU slicing
        with optional pinned memory and asynchronous transfer.
        """

        def __init__(
            self,
            reader: UafSelfplayShardReader,
            indices: np.ndarray | None,
            batch_size: int,
            *,
            shuffle: bool = False,
            drop_last: bool = False,
            device: torch.device | str = "cpu",
            preload: str = "auto",
            seed: int = 42,
            max_vram_fraction: float = 0.65,
        ) -> None:
            self.batch_size = max(1, int(batch_size))
            self.shuffle = bool(shuffle)
            self.drop_last = bool(drop_last)
            self.device = torch.device(device)

            sub = reader.records if indices is None else reader.records[indices]
            n = int(len(sub))
            self.num_samples = n

            tokens_np = np.ascontiguousarray(sub["tokens"].reshape(n, NUM_TOKENS, TOKEN_DIM), dtype=np.float32)
            legal_np = np.ascontiguousarray(sub["legal_mask"].astype(np.bool_, copy=False))
            policy_np = np.ascontiguousarray(sub["policy_target"], dtype=np.float32)
            value_np = np.ascontiguousarray(sub["value_target"], dtype=np.float32)
            root_q_np = np.ascontiguousarray(sub["root_q_target"], dtype=np.float32)
            has_root_q_np = np.ascontiguousarray((sub["flags"] & FLAG_HAS_ROOT_Q) != 0, dtype=np.bool_)
            aux_np = np.empty((n, 6), dtype=np.float32)
            if n > 0:
                aux_np[:, :5] = sub["final_stats"] * (1.0 / 2000.0)
                aux_np[:, 5] = sub["final_pt"] * (1.0 / 4000.0)
            del sub

            self.total_bytes = int(
                tokens_np.nbytes
                + legal_np.nbytes
                + policy_np.nbytes
                + value_np.nbytes
                + root_q_np.nbytes
                + has_root_q_np.nbytes
                + aux_np.nbytes
            )

            put_on_gpu = False
            if self.device.type == "cuda" and preload != "cpu":
                if preload == "gpu":
                    put_on_gpu = True
                else:
                    try:
                        free_bytes, _ = torch.cuda.mem_get_info(self.device)
                        put_on_gpu = self.total_bytes < int(free_bytes * max_vram_fraction)
                    except Exception:
                        put_on_gpu = False

            self.on_gpu = put_on_gpu
            if put_on_gpu:
                self.tokens = torch.from_numpy(tokens_np).to(self.device)
                self.legal_mask = torch.from_numpy(legal_np).to(self.device)
                self.policy_target = torch.from_numpy(policy_np).to(self.device)
                self.value_target = torch.from_numpy(value_np).to(self.device)
                self.root_q_target = torch.from_numpy(root_q_np).to(self.device)
                self.has_root_q = torch.from_numpy(has_root_q_np).to(self.device)
                self.aux_target = torch.from_numpy(aux_np).to(self.device)
            else:
                self.tokens = torch.from_numpy(tokens_np)
                self.legal_mask = torch.from_numpy(legal_np)
                self.policy_target = torch.from_numpy(policy_np)
                self.value_target = torch.from_numpy(value_np)
                self.root_q_target = torch.from_numpy(root_q_np)
                self.has_root_q = torch.from_numpy(has_root_q_np)
                self.aux_target = torch.from_numpy(aux_np)
                if self.device.type == "cuda" and self.total_bytes <= 4 * 1024**3:
                    self.tokens = self.tokens.pin_memory()
                    self.legal_mask = self.legal_mask.pin_memory()
                    self.policy_target = self.policy_target.pin_memory()
                    self.value_target = self.value_target.pin_memory()
                    self.root_q_target = self.root_q_target.pin_memory()
                    self.has_root_q = self.has_root_q.pin_memory()
                    self.aux_target = self.aux_target.pin_memory()

            self._gen = torch.Generator(device=self.device if self.on_gpu else "cpu")
            self._gen.manual_seed(int(seed))

        def __len__(self) -> int:
            if self.drop_last:
                return self.num_samples // self.batch_size
            return (self.num_samples + self.batch_size - 1) // self.batch_size

        def __iter__(self):
            n = self.num_samples
            bs = self.batch_size
            limit = (n // bs) * bs if self.drop_last else n
            if self.shuffle:
                perm = torch.randperm(
                    n,
                    generator=self._gen,
                    device=self.device if self.on_gpu else None,
                )
                for start in range(0, limit, bs):
                    idx = perm[start : start + bs]
                    if self.on_gpu:
                        yield {
                            "tokens": self.tokens.index_select(0, idx),
                            "legal_mask": self.legal_mask.index_select(0, idx),
                            "policy_target": self.policy_target.index_select(0, idx),
                            "value_target": self.value_target.index_select(0, idx),
                            "root_q_target": self.root_q_target.index_select(0, idx),
                            "has_root_q": self.has_root_q.index_select(0, idx),
                            "aux_target": self.aux_target.index_select(0, idx),
                        }
                    else:
                        nb = self.device.type == "cuda"
                        yield {
                            "tokens": self.tokens.index_select(0, idx).to(self.device, non_blocking=nb),
                            "legal_mask": self.legal_mask.index_select(0, idx).to(self.device, non_blocking=nb),
                            "policy_target": self.policy_target.index_select(0, idx).to(self.device, non_blocking=nb),
                            "value_target": self.value_target.index_select(0, idx).to(self.device, non_blocking=nb),
                            "root_q_target": self.root_q_target.index_select(0, idx).to(self.device, non_blocking=nb),
                            "has_root_q": self.has_root_q.index_select(0, idx).to(self.device, non_blocking=nb),
                            "aux_target": self.aux_target.index_select(0, idx).to(self.device, non_blocking=nb),
                        }
            else:
                for start in range(0, limit, bs):
                    end = min(start + bs, n)
                    if self.on_gpu:
                        yield {
                            "tokens": self.tokens[start:end],
                            "legal_mask": self.legal_mask[start:end],
                            "policy_target": self.policy_target[start:end],
                            "value_target": self.value_target[start:end],
                            "root_q_target": self.root_q_target[start:end],
                            "has_root_q": self.has_root_q[start:end],
                            "aux_target": self.aux_target[start:end],
                        }
                    else:
                        nb = self.device.type == "cuda"
                        yield {
                            "tokens": self.tokens[start:end].to(self.device, non_blocking=nb),
                            "legal_mask": self.legal_mask[start:end].to(self.device, non_blocking=nb),
                            "policy_target": self.policy_target[start:end].to(self.device, non_blocking=nb),
                            "value_target": self.value_target[start:end].to(self.device, non_blocking=nb),
                            "root_q_target": self.root_q_target[start:end].to(self.device, non_blocking=nb),
                            "has_root_q": self.has_root_q[start:end].to(self.device, non_blocking=nb),
                            "aux_target": self.aux_target[start:end].to(self.device, non_blocking=nb),
                        }

except ImportError:  # pragma: no cover
    UafTorchDataset = None  # type: ignore[misc,assignment]
    UafTensorBatcher = None  # type: ignore[misc,assignment]


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Inspect binary selfplay shards")
    ap.add_argument("path", nargs="?", default=".gemini/selfplay_verify", help="Shard dir or .bin file")
    args = ap.parse_args()
    if os.path.exists(args.path):
        rdr = UafSelfplayShardReader(args.path)
        print(json.dumps(rdr.summary(), indent=2))
    else:
        print(json.dumps({"status": "ready", "header_bytes": HEADER_STRUCT.size, "record_bytes": RECORD_DTYPE.itemsize}))
