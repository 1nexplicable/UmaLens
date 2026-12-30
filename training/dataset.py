"""Binary selfplay shard reader (pure NumPy + optional PyTorch Dataset wrapper)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import glob
import hashlib
import os
import struct
from typing import Dict, List, Sequence, Tuple

import numpy as np

SHARD_MAGIC = b"UAFSP01\x00"
HEADER_STRUCT = struct.Struct("<8sIIIIII")
V1_NUM_TOKENS = 12
V2_NUM_TOKENS = 13
NUM_TOKENS = V2_NUM_TOKENS
TOKEN_DIM = 48
INPUT_FLOATS_V1 = V1_NUM_TOKENS * TOKEN_DIM  # 576
INPUT_FLOATS_V2 = V2_NUM_TOKENS * TOKEN_DIM  # 624
INPUT_FLOATS = INPUT_FLOATS_V2  # 624
POLICY_SIZE = 54

FLAG_HAS_ROOT_Q = 1

RECORD_DTYPE_V1 = np.dtype(
    [
        ("tokens", "<f4", (INPUT_FLOATS_V1,)),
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
        ("tokens", "<f4", (INPUT_FLOATS_V1,)),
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

RECORD_DTYPE_V3 = np.dtype(
    [
        ("tokens", "<f4", (INPUT_FLOATS_V2,)),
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

RECORD_DTYPE = RECORD_DTYPE_V3

assert HEADER_STRUCT.size == 32, f"Expected 32-byte header, got {HEADER_STRUCT.size}"
assert RECORD_DTYPE_V1.itemsize == 2608, f"Expected 2608-byte v1 record, got {RECORD_DTYPE_V1.itemsize}"
assert RECORD_DTYPE_V2.itemsize == 2612, f"Expected 2612-byte v2 record, got {RECORD_DTYPE_V2.itemsize}"
assert RECORD_DTYPE_V3.itemsize == 2804, f"Expected 2804-byte v3 record, got {RECORD_DTYPE_V3.itemsize}"


@dataclass(frozen=True)
class ShardHeader:
    magic: bytes
    version: int
    num_tokens: int
    token_dim: int
    policy_size: int
    num_records: int
    record_bytes: int


def sha256_file(file_path: str, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def resolve_aux_mode(num_tokens: int, aux_mode: str = "auto") -> str:
    mode = str(aux_mode).lower()
    if mode == "auto":
        return "residual" if int(num_tokens) == V2_NUM_TOKENS else "absolute"
    if mode in ("residual", "absolute"):
        return mode
    raise ValueError(f"Unsupported aux_mode {aux_mode!r}; expected 'auto', 'residual', or 'absolute'.")


def read_shard_header(file_path: str) -> ShardHeader:
    with open(file_path, "rb") as f:
        raw = f.read(HEADER_STRUCT.size)
    if len(raw) != HEADER_STRUCT.size:
        raise ValueError(f"Truncated shard header in {file_path}: {len(raw)} bytes")
    magic, version, num_tokens, token_dim, policy_size, num_records, record_bytes = HEADER_STRUCT.unpack(raw)
    if magic != SHARD_MAGIC:
        raise ValueError(f"Invalid shard magic in {file_path}: {magic!r}")
    if token_dim != TOKEN_DIM or policy_size != POLICY_SIZE:
        raise ValueError(
            f"Incompatible shard metadata in {file_path}: version={version}, "
            f"tokens={num_tokens}x{token_dim}, policy={policy_size}"
        )
    if version in (1, 2):
        expected_tokens = V1_NUM_TOKENS
        expected_bytes = RECORD_DTYPE_V1.itemsize if version == 1 else RECORD_DTYPE_V2.itemsize
    elif version == 3:
        expected_tokens = V2_NUM_TOKENS
        expected_bytes = RECORD_DTYPE_V3.itemsize
    else:
        raise ValueError(
            f"Unsupported shard version in {file_path}: version={version}, "
            f"tokens={num_tokens}x{token_dim}, policy={policy_size}"
        )
    if num_tokens != expected_tokens:
        raise ValueError(
            f"Token count mismatch in {file_path}: expected {expected_tokens} for v{version}, got {num_tokens}"
        )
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


def _load_shard_with_optional_hash(file_path: str, compute_hash: bool) -> Tuple[ShardHeader, np.ndarray, str | None]:
    with open(file_path, "rb") as f:
        raw = f.read()
    if len(raw) < HEADER_STRUCT.size:
        raise ValueError(f"Truncated shard header in {file_path}: {len(raw)} bytes")
    magic, version, num_tokens, token_dim, policy_size, num_records, record_bytes = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != SHARD_MAGIC:
        raise ValueError(f"Invalid shard magic in {file_path}: {magic!r}")
    if token_dim != TOKEN_DIM or policy_size != POLICY_SIZE:
        raise ValueError(
            f"Incompatible shard metadata in {file_path}: version={version}, "
            f"tokens={num_tokens}x{token_dim}, policy={policy_size}"
        )
    if version in (1, 2):
        expected_tokens = V1_NUM_TOKENS
        expected_bytes = RECORD_DTYPE_V1.itemsize if version == 1 else RECORD_DTYPE_V2.itemsize
    elif version == 3:
        expected_tokens = V2_NUM_TOKENS
        expected_bytes = RECORD_DTYPE_V3.itemsize
    else:
        raise ValueError(
            f"Unsupported shard version in {file_path}: version={version}, "
            f"tokens={num_tokens}x{token_dim}, policy={policy_size}"
        )
    if num_tokens != expected_tokens:
        raise ValueError(
            f"Token count mismatch in {file_path}: expected {expected_tokens} for v{version}, got {num_tokens}"
        )
    if record_bytes != expected_bytes:
        raise ValueError(
            f"Record size mismatch in {file_path}: expected {expected_bytes} for v{version}, got {record_bytes}"
        )
    hdr = ShardHeader(
        magic=magic,
        version=version,
        num_tokens=num_tokens,
        token_dim=token_dim,
        policy_size=policy_size,
        num_records=num_records,
        record_bytes=record_bytes,
    )
    if version == 1:
        src_dtype = RECORD_DTYPE_V1
    elif version == 2:
        src_dtype = RECORD_DTYPE_V2
    else:
        src_dtype = RECORD_DTYPE_V3

    expected_data_bytes = num_records * src_dtype.itemsize
    avail_data_bytes = len(raw) - HEADER_STRUCT.size
    if avail_data_bytes < expected_data_bytes:
        actual_records = avail_data_bytes // src_dtype.itemsize
        raise ValueError(
            f"Truncated shard records in {file_path}: expected {num_records}, got {actual_records}"
        )
    digest = hashlib.sha256(raw).hexdigest() if compute_hash else None
    arr_view = np.frombuffer(raw, dtype=src_dtype, count=num_records, offset=HEADER_STRUCT.size)
    if version == 1:
        # Read-only legacy compat upgrade v1 -> v2 (12 tokens, NEVER zero-padded to v3).
        out = np.empty(len(arr_view), dtype=RECORD_DTYPE_V2)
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
            out[name] = arr_view[name]
        out["flags"] = 0
        out["root_q_target"] = arr_view["value_target"]
        return hdr, out, digest
    return hdr, arr_view.copy(), digest


def load_shard_numpy(file_path: str) -> Tuple[ShardHeader, np.ndarray]:
    hdr, arr, _ = _load_shard_with_optional_hash(file_path, compute_hash=False)
    return hdr, arr


def _validate_token_slice(shard_num_tokens: int, token_slice: int | None) -> int:
    if token_slice is None or int(token_slice) == 0:
        return shard_num_tokens
    ts = int(token_slice)
    if ts not in (V1_NUM_TOKENS, V2_NUM_TOKENS):
        raise ValueError(f"Unsupported token_slice={ts}; expected 12 or 13.")
    if ts > shard_num_tokens:
        raise ValueError(
            f"Cannot request {ts}-token slice from {shard_num_tokens}-token shards (zero-padding is forbidden)."
        )
    return ts


class UafSelfplayShardReader:
    """Pure NumPy multi-shard dataset loader matching C++ SelfplayRecord byte-for-byte."""

    def __init__(
        self,
        path_or_paths: str | Sequence[str],
        *,
        expected_num_tokens: int | None = None,
        token_slice: int | None = None,
        compute_hashes: bool = True,
    ) -> None:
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
        self.shard_headers: List[ShardHeader] = []
        self.shard_versions: List[int] = []
        self.shard_hashes: Dict[str, str] = {}
        chunks: List[np.ndarray] = []

        basenames = [os.path.basename(p) for p in paths]
        has_dup_basenames = len(set(basenames)) != len(basenames)
        common_root: str | None = None
        if compute_hashes and has_dup_basenames:
            try:
                common_root = os.path.commonpath([os.path.abspath(p) for p in paths])
            except ValueError:
                common_root = None

        if len(paths) >= 4:
            max_workers = min(8, os.cpu_count() or 4, len(paths))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                loaded_items = list(pool.map(lambda p: _load_shard_with_optional_hash(p, compute_hashes), paths))
        else:
            loaded_items = [_load_shard_with_optional_hash(p, compute_hashes) for p in paths]

        for p, base, (hdr, arr, digest) in zip(paths, basenames, loaded_items):
            self.shard_headers.append(hdr)
            self.shard_versions.append(hdr.version)
            if compute_hashes and digest is not None:
                if has_dup_basenames:
                    abs_p = os.path.abspath(p)
                    key = (
                        os.path.relpath(abs_p, common_root).replace(os.sep, "/")
                        if common_root is not None
                        else abs_p.replace(os.sep, "/")
                    )
                else:
                    key = base
                self.shard_hashes[key] = digest
            if len(arr) > 0:
                chunks.append(arr)

        has_v3 = any(v == 3 for v in self.shard_versions)
        has_legacy = any(v in (1, 2) for v in self.shard_versions)
        if has_v3 and has_legacy:
            raise ValueError(
                f"Cannot mix Shard v3 (13-token) with legacy Shard v1/v2 (12-token): versions={self.shard_versions}"
            )

        self.shard_num_tokens: int = V2_NUM_TOKENS if has_v3 else V1_NUM_TOKENS
        self.shard_version: int = max(self.shard_versions)

        if expected_num_tokens is not None and int(expected_num_tokens) != self.shard_num_tokens:
            raise ValueError(
                f"Shard token count mismatch: requested {int(expected_num_tokens)}-token shards, "
                f"got {self.shard_num_tokens}-token shards (v{self.shard_version}). Zero-padding is forbidden."
            )

        self.num_tokens: int = _validate_token_slice(self.shard_num_tokens, token_slice)
        empty_dtype = RECORD_DTYPE_V3 if self.shard_num_tokens == V2_NUM_TOKENS else RECORD_DTYPE_V2
        self.records: np.ndarray = np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=empty_dtype)

    def __len__(self) -> int:
        return int(len(self.records))

    @property
    def tokens(self) -> np.ndarray:
        return self.records["tokens"].reshape(-1, self.shard_num_tokens, TOKEN_DIM)[:, : self.num_tokens, :]

    @property
    def legal_mask(self) -> np.ndarray:
        return self.records["legal_mask"]

    @property
    def goal_mode(self) -> np.ndarray:
        return self.records["goal_mode"]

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
            return {
                "shards": len(self.shard_paths),
                "shard_version": self.shard_version,
                "shard_num_tokens": self.shard_num_tokens,
                "num_tokens": self.num_tokens,
                "records": 0,
            }
        return {
            "shards": len(self.shard_paths),
            "shard_version": self.shard_version,
            "shard_versions": sorted(set(self.shard_versions)),
            "shard_num_tokens": self.shard_num_tokens,
            "num_tokens": self.num_tokens,
            "shard_hashes": dict(self.shard_hashes),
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
    """Split record indices at contiguous game boundaries.

    Defensive split: starts a new game whenever ``turns[i] <= turns[i - 1]`` so
    mid-game pre-injection truncations never merge distinct games/segments.
    """
    n = len(reader)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    turns = reader.tokens[:, 0, 0]
    starts = [0]
    for i in range(1, n):
        if turns[i] <= turns[i - 1]:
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

    def apply_afterstate_mask(tokens: torch.Tensor) -> torch.Tensor:
        """Apply exact V020_ARCHITECTURE §7.4 afterstate mask (non-mutating clone).

        Accepts ``[B, 13, 48]`` or ``[13, 48]`` floating-point tensors and always
        returns a cloned tensor with deal/color-dependent slots zeroed and
        ``Token12[0] = 1.0``. Raises ``ValueError`` on invalid shape or dtype.
        """
        if not torch.is_floating_point(tokens):
            raise ValueError(f"apply_afterstate_mask expects floating-point tensor, got dtype={tokens.dtype}")
        if tokens.dim() not in (2, 3) or tokens.shape[-2] != V2_NUM_TOKENS or tokens.shape[-1] != TOKEN_DIM:
            raise ValueError(
                f"apply_afterstate_mask expects shape (13, 48) or (B, 13, 48), got {tuple(tokens.shape)}"
            )

        out = tokens.clone()
        view = out.unsqueeze(0) if out.dim() == 2 else out

        # Token 0 (Global + Goal): keep all 48 slots (incl. tok[6] aux Pt base, tok[36..42], tok[47]).
        # Tokens 1..6 (6 Support Cards): zero tok[24] (is_hint), tok[25:30] (card_pos), tok[47] (is_card_shining).
        view[:, 1:7, 24:30] = 0.0
        view[:, 1:7, 47] = 0.0
        # Tokens 7..11 (5 Training Facilities):
        # zero tok[0:3], tok[6:18], tok[25:28], tok[38:48];
        # keep tok[3:6], tok[18:25], tok[28:32] (incl. tok[28] raw_stat/2000 aux base), tok[32:38].
        view[:, 7:12, 0:3] = 0.0
        view[:, 7:12, 6:18] = 0.0
        view[:, 7:12, 25:28] = 0.0
        view[:, 7:12, 38:48] = 0.0
        # Token 12 (Meta + Planning): keep tok[1:48] (incl. tok[47] best_opt_race_tier), set tok[0] = 1.0.
        view[:, 12, 0] = 1.0
        return out

    def compute_aux_target(
        tokens: torch.Tensor,
        final_stats: torch.Tensor,
        final_pt: torch.Tensor,
        aux_mode: str = "residual",
    ) -> torch.Tensor:
        """Compute auxiliary final-panel target matching C++ decode_uaf_eval_outputs.

        - ``residual`` (v2): computed strictly from display raw slots
          ``tokens[:, 7:12, 28] * 2000.0`` and ``tokens[:, 0, 6] * 4000.0``
          (never ``Token0[1..5]``), scaled by ``1/1000`` and ``1/2000``.
        - ``absolute`` (v1): ``final_stats / 2000.0`` and ``final_pt / 4000.0``.
        """
        mode = str(aux_mode).lower()
        fs = final_stats.float()
        fp = final_pt.float()
        if fp.dim() == 2 and fp.shape[-1] == 1:
            fp = fp.squeeze(-1)
        if mode == "absolute":
            return torch.cat([fs * (1.0 / 2000.0), (fp * (1.0 / 4000.0)).unsqueeze(-1)], dim=-1)
        if mode == "residual":
            tok = tokens.float().view(tokens.shape[0], -1, TOKEN_DIM) if tokens.dim() == 2 else tokens.float()
            cur_raw_stats = tok[:, 7:12, 28] * 2000.0
            cur_pt = tok[:, 0, 6] * 4000.0
            stat_res = torch.clamp_min(fs - cur_raw_stats, 0.0) * (1.0 / 1000.0)
            pt_res = torch.clamp_min(fp - cur_pt, 0.0) * (1.0 / 2000.0)
            return torch.cat([stat_res, pt_res.unsqueeze(-1)], dim=-1)
        raise ValueError(f"Unsupported aux_mode {aux_mode!r}; expected 'residual' or 'absolute'.")

    class UafTorchDataset(Dataset):
        """PyTorch Dataset wrapper over UafSelfplayShardReader."""

        def __init__(
            self,
            reader: UafSelfplayShardReader,
            indices: np.ndarray | None = None,
            *,
            token_slice: int | None = None,
            aux_mode: str = "auto",
        ) -> None:
            self.reader = reader
            self.indices = indices if indices is not None else np.arange(len(reader), dtype=np.int64)
            self.num_tokens = (
                reader.num_tokens
                if token_slice is None or int(token_slice) == 0
                else _validate_token_slice(reader.shard_num_tokens, token_slice)
            )
            self.aux_mode = resolve_aux_mode(self.num_tokens, aux_mode)

        def __len__(self) -> int:
            return int(len(self.indices))

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            r = self.reader.records[int(self.indices[idx])]
            tok_np = r["tokens"].reshape(self.reader.shard_num_tokens, TOKEN_DIM)[: self.num_tokens, :].copy()
            tok_t = torch.from_numpy(tok_np)
            fs_t = torch.from_numpy(r["final_stats"].copy())
            fp_t = torch.tensor(float(r["final_pt"]), dtype=torch.float32)
            aux_t = compute_aux_target(tok_t.unsqueeze(0), fs_t.unsqueeze(0), fp_t.unsqueeze(0), self.aux_mode).squeeze(0)
            return {
                "tokens": tok_t,
                "legal_mask": torch.from_numpy(r["legal_mask"].astype(np.bool_)),
                "policy_target": torch.from_numpy(r["policy_target"].copy()),
                "value_target": torch.tensor(float(r["value_target"]), dtype=torch.float32),
                "final_stats": fs_t,
                "final_pt": fp_t,
                "aux_target": aux_t,
                "root_q_target": torch.tensor(float(r["root_q_target"]), dtype=torch.float32),
                "has_root_q": torch.tensor(bool((int(r["flags"]) & FLAG_HAS_ROOT_Q) != 0), dtype=torch.bool),
            }

    class UafTensorBatcher:
        """Vectorized contiguous-tensor batch iterator with automatic GPU VRAM residency.

        Stores raw ``final_stats`` and ``final_pt`` (never precomputes an absolute aux
        array that could leak into residual training). Callers should compute residual
        or absolute aux targets via ``compute_aux_target(..., aux_mode)``.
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
            token_slice: int | None = None,
            aux_mode: str = "auto",
            include_aux_target: bool = True,
        ) -> None:
            self.batch_size = max(1, int(batch_size))
            self.shuffle = bool(shuffle)
            self.drop_last = bool(drop_last)
            self.device = torch.device(device)
            self.include_aux_target = bool(include_aux_target)
            self.num_tokens = (
                reader.num_tokens
                if token_slice is None or int(token_slice) == 0
                else _validate_token_slice(reader.shard_num_tokens, token_slice)
            )
            self.aux_mode = resolve_aux_mode(self.num_tokens, aux_mode)

            sub = reader.records if indices is None else reader.records[indices]
            n = int(len(sub))
            self.num_samples = n

            tokens_np = np.ascontiguousarray(
                sub["tokens"].reshape(n, reader.shard_num_tokens, TOKEN_DIM)[:, : self.num_tokens, :],
                dtype=np.float32,
            )
            legal_np = np.ascontiguousarray(sub["legal_mask"].astype(np.bool_, copy=False))
            policy_np = np.ascontiguousarray(sub["policy_target"], dtype=np.float32)
            value_np = np.ascontiguousarray(sub["value_target"], dtype=np.float32)
            root_q_np = np.ascontiguousarray(sub["root_q_target"], dtype=np.float32)
            has_root_q_np = np.ascontiguousarray((sub["flags"] & FLAG_HAS_ROOT_Q) != 0, dtype=np.bool_)
            final_stats_np = np.ascontiguousarray(sub["final_stats"], dtype=np.float32)
            final_pt_np = np.ascontiguousarray(sub["final_pt"], dtype=np.float32)
            del sub

            self.total_bytes = int(
                tokens_np.nbytes
                + legal_np.nbytes
                + policy_np.nbytes
                + value_np.nbytes
                + root_q_np.nbytes
                + has_root_q_np.nbytes
                + final_stats_np.nbytes
                + final_pt_np.nbytes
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
                self.final_stats = torch.from_numpy(final_stats_np).to(self.device)
                self.final_pt = torch.from_numpy(final_pt_np).to(self.device)
            else:
                self.tokens = torch.from_numpy(tokens_np)
                self.legal_mask = torch.from_numpy(legal_np)
                self.policy_target = torch.from_numpy(policy_np)
                self.value_target = torch.from_numpy(value_np)
                self.root_q_target = torch.from_numpy(root_q_np)
                self.has_root_q = torch.from_numpy(has_root_q_np)
                self.final_stats = torch.from_numpy(final_stats_np)
                self.final_pt = torch.from_numpy(final_pt_np)
                if self.device.type == "cuda" and self.total_bytes <= 4 * 1024**3:
                    self.tokens = self.tokens.pin_memory()
                    self.legal_mask = self.legal_mask.pin_memory()
                    self.policy_target = self.policy_target.pin_memory()
                    self.value_target = self.value_target.pin_memory()
                    self.root_q_target = self.root_q_target.pin_memory()
                    self.has_root_q = self.has_root_q.pin_memory()
                    self.final_stats = self.final_stats.pin_memory()
                    self.final_pt = self.final_pt.pin_memory()

            self._gen = torch.Generator(device=self.device if self.on_gpu else "cpu")
            self._gen.manual_seed(int(seed))

        def __len__(self) -> int:
            if self.drop_last:
                return self.num_samples // self.batch_size
            return (self.num_samples + self.batch_size - 1) // self.batch_size

        def _make_batch(
            self,
            tok: torch.Tensor,
            legal: torch.Tensor,
            pol: torch.Tensor,
            val: torch.Tensor,
            rq: torch.Tensor,
            hrq: torch.Tensor,
            fs: torch.Tensor,
            fp: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            if not self.on_gpu:
                nb = self.device.type == "cuda"
                tok = tok.to(self.device, non_blocking=nb)
                legal = legal.to(self.device, non_blocking=nb)
                pol = pol.to(self.device, non_blocking=nb)
                val = val.to(self.device, non_blocking=nb)
                rq = rq.to(self.device, non_blocking=nb)
                hrq = hrq.to(self.device, non_blocking=nb)
                fs = fs.to(self.device, non_blocking=nb)
                fp = fp.to(self.device, non_blocking=nb)
            out = {
                "tokens": tok,
                "legal_mask": legal,
                "policy_target": pol,
                "value_target": val,
                "root_q_target": rq,
                "has_root_q": hrq,
                "final_stats": fs,
                "final_pt": fp,
            }
            if self.include_aux_target:
                out["aux_target"] = compute_aux_target(tok, fs, fp, self.aux_mode)
            return out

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
                    yield self._make_batch(
                        self.tokens.index_select(0, idx),
                        self.legal_mask.index_select(0, idx),
                        self.policy_target.index_select(0, idx),
                        self.value_target.index_select(0, idx),
                        self.root_q_target.index_select(0, idx),
                        self.has_root_q.index_select(0, idx),
                        self.final_stats.index_select(0, idx),
                        self.final_pt.index_select(0, idx),
                    )
            else:
                for start in range(0, limit, bs):
                    end = min(start + bs, n)
                    yield self._make_batch(
                        self.tokens[start:end],
                        self.legal_mask[start:end],
                        self.policy_target[start:end],
                        self.value_target[start:end],
                        self.root_q_target[start:end],
                        self.has_root_q[start:end],
                        self.final_stats[start:end],
                        self.final_pt[start:end],
                    )

except ImportError:  # pragma: no cover
    apply_afterstate_mask = None  # type: ignore[assignment]
    compute_aux_target = None  # type: ignore[assignment]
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
