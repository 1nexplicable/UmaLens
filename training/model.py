"""Compact AlphaZero neural architectures for UAF Scenario (Standard Entity-Attention + Lite MLP)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

V1_NUM_TOKENS = 12
V2_NUM_TOKENS = 13
NUM_TOKENS = V2_NUM_TOKENS
TOKEN_DIM = 48
INPUT_FLOATS_V1 = V1_NUM_TOKENS * TOKEN_DIM  # 576
INPUT_FLOATS_V2 = V2_NUM_TOKENS * TOKEN_DIM  # 624
INPUT_FLOATS = INPUT_FLOATS_V2  # 624
POLICY_SIZE = 54


def estimate_parameter_counts(
    value_hidden: int = 128,
    num_tokens: int = NUM_TOKENS,
    has_afterstate: bool = False,
) -> Dict[str, int]:
    """Exact theoretical parameter counts matching UafStandardNet and UafLiteMlpNet."""
    # UafStandardNet (d_model=128, nhead=4, num_layers=3, ff=384, res_hidden=320, res_blocks=3):
    # token_proj: 48*128 + 128 = 6272; token_norm: 2*128 = 256; token_pos_emb: num_tokens*128
    # 3x TransformerEncoderLayer(d=128, heads=4, ff=384): 496128
    # pool_proj: Linear(256,320)+LN(320) = 82880
    # 3x ResBlock(320): 620160
    # policy_head: 320*54+54 = 17334; aux_head: 320*6+6 = 1926
    # value_head: Linear(320,2)=642 if value_hidden<=0 else Linear(320,vh)+LN(vh)+Linear(vh,2)
    nt = int(num_tokens)
    vh = int(value_hidden)
    value_params = (320 * 2 + 2) if vh <= 0 else ((320 * vh + vh) + (2 * vh) + (vh * 2 + 2))
    total_value_heads = 2 if has_afterstate else 1
    standard_total = (
        6272
        + 256
        + (nt * 128)
        + 496128
        + 82880
        + 620160
        + 17334
        + total_value_heads * value_params
        + 1926
    )

    # UafLiteMlpNet (legacy 12-token pure-MLP student, 576 -> 256 -> 192 -> 128 + heads): 230,910
    lite_total = 148224 + 49728 + 24960 + 7998
    return {"UafStandardNet": standard_total, "UafLiteMlpNet": lite_total}


def build_onnx_metadata(num_tokens: int, has_afterstate: bool, aux_mode: str) -> Dict[str, str]:
    """Canonical custom ONNX ModelMetadata key-value pairs checked by C++ OnnxUafEvaluator."""
    nt = int(num_tokens)
    if nt not in (V1_NUM_TOKENS, V2_NUM_TOKENS):
        raise ValueError(f"Unsupported num_tokens={nt}; expected 12 or 13.")
    aux = str(aux_mode).lower()
    if aux not in ("residual", "absolute"):
        raise ValueError(f"Unsupported aux_mode={aux_mode!r}; expected 'residual' or 'absolute'.")
    has_after = bool(has_afterstate)
    if has_after and nt != V2_NUM_TOKENS:
        raise ValueError("12-token model cannot declare uma_has_afterstate=true.")
    return {
        "uma_schema_version": "2.0" if nt == V2_NUM_TOKENS else "1.0",
        "uma_num_tokens": str(nt),
        "uma_has_afterstate": "true" if has_after else "false",
        "uma_aux_mode": aux,
    }


def infer_ckpt_metadata(ckpt: Any) -> Dict[str, Any]:
    """Extract and cross-check architecture/data metadata from a PyTorch checkpoint."""
    is_dict = isinstance(ckpt, dict)
    sd = ckpt["model"] if is_dict and "model" in ckpt else ckpt
    arch_cfg = dict(ckpt.get("arch_config", {})) if is_dict and isinstance(ckpt.get("arch_config"), dict) else {}

    sd_num_tokens = None
    if isinstance(sd, dict) and "token_pos_emb" in sd:
        tpe = sd["token_pos_emb"]
        if hasattr(tpe, "shape") and len(tpe.shape) == 3:
            sd_num_tokens = int(tpe.shape[1])

    cfg_num_tokens = arch_cfg.get("num_tokens")
    top_num_tokens = ckpt.get("num_tokens") if is_dict else None
    seen_tokens = [int(v) for v in (sd_num_tokens, cfg_num_tokens, top_num_tokens) if v is not None]
    if seen_tokens and len(set(seen_tokens)) > 1:
        raise ValueError(
            f"Checkpoint num_tokens conflict: state_dict={sd_num_tokens}, "
            f"arch_config={cfg_num_tokens}, top_level={top_num_tokens}"
        )
    num_tokens = seen_tokens[0] if seen_tokens else V1_NUM_TOKENS
    if num_tokens not in (V1_NUM_TOKENS, V2_NUM_TOKENS):
        raise ValueError(f"Unsupported checkpoint num_tokens={num_tokens}; expected 12 or 13.")

    sd_has_after = isinstance(sd, dict) and any(k.startswith("afterstate_value_head.") for k in sd)
    cfg_after = arch_cfg.get("has_afterstate")
    top_after = ckpt.get("has_afterstate") if is_dict else None
    if cfg_after is not None and top_after is not None and bool(cfg_after) != bool(top_after):
        raise ValueError(
            f"Checkpoint has_afterstate conflict: arch_config={cfg_after}, top_level={top_after}"
        )
    explicit_after = cfg_after if cfg_after is not None else top_after
    if explicit_after is not None and bool(explicit_after) != sd_has_after:
        raise ValueError(
            f"Checkpoint has_afterstate conflict: metadata={bool(explicit_after)}, "
            f"state_dict_has_afterstate_head={sd_has_after}"
        )
    has_afterstate = bool(explicit_after) if explicit_after is not None else sd_has_after
    if has_afterstate and num_tokens != V2_NUM_TOKENS:
        raise ValueError(
            f"Checkpoint has_afterstate=True requires num_tokens=13, got num_tokens={num_tokens}."
        )

    cfg_aux = arch_cfg.get("aux_mode")
    top_aux = ckpt.get("aux_mode") if is_dict else None
    if cfg_aux is not None and top_aux is not None and str(cfg_aux).lower() != str(top_aux).lower():
        raise ValueError(f"Checkpoint aux_mode conflict: arch_config={cfg_aux!r}, top_level={top_aux!r}")
    raw_aux = cfg_aux if cfg_aux is not None else top_aux
    if raw_aux is None:
        aux_mode = "residual" if num_tokens == V2_NUM_TOKENS else "absolute"
    else:
        aux_mode = str(raw_aux).lower()
    if aux_mode not in ("residual", "absolute"):
        raise ValueError(f"Unsupported checkpoint aux_mode={aux_mode!r}; expected 'residual' or 'absolute'.")

    value_hidden = int(arch_cfg.get("value_hidden", 0))
    arch_cfg.setdefault("value_hidden", value_hidden)
    arch_cfg["num_tokens"] = num_tokens
    arch_cfg["has_afterstate"] = has_afterstate
    arch_cfg["aux_mode"] = aux_mode

    return {
        "num_tokens": num_tokens,
        "has_afterstate": has_afterstate,
        "aux_mode": aux_mode,
        "value_hidden": value_hidden,
        "arch_config": arch_cfg,
    }


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


if HAS_TORCH:

    class _ResBlock(nn.Module):
        def __init__(self, hidden_dim: int = 192) -> None:
            super().__init__()
            self.fc1 = nn.Linear(hidden_dim, hidden_dim)
            self.ln1 = nn.LayerNorm(hidden_dim)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)
            self.ln2 = nn.LayerNorm(hidden_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.ln1(self.fc1(x)))
            h = self.ln2(self.fc2(h))
            return F.silu(x + h)

    class UafStandardNet(nn.Module):
        """
        Entity-Attention + ResMLP primary network.
        Supports 12-token v1 compat (3 outputs), 13-token M1 (3 outputs, residual aux,
        1,268,222 params), and 13-token M2 (4 independent FP32 outputs with
        afterstate_value_head, 1,309,824 params; zero in-graph torch.where).
        """

        def __init__(
            self,
            d_model: int = 128,
            nhead: int = 4,
            num_layers: int = 3,
            dim_feedforward: int = 384,
            res_hidden: int = 320,
            num_res_blocks: int = 3,
            value_hidden: int = 128,
            num_tokens: int = NUM_TOKENS,
            has_afterstate: bool = False,
            aux_mode: str = "residual",
        ) -> None:
            super().__init__()
            nt = int(num_tokens)
            if nt not in (V1_NUM_TOKENS, V2_NUM_TOKENS):
                raise ValueError(f"Unsupported num_tokens={nt}; expected 12 or 13.")
            aux = str(aux_mode).lower()
            if aux not in ("residual", "absolute"):
                raise ValueError(f"Unsupported aux_mode={aux_mode!r}; expected 'residual' or 'absolute'.")
            has_after = bool(has_afterstate)
            if has_after and nt != V2_NUM_TOKENS:
                raise ValueError(
                    f"has_afterstate=True requires num_tokens={V2_NUM_TOKENS}, got {nt}."
                )

            self.num_tokens = nt
            self.has_afterstate = has_after
            self.aux_mode = aux
            self.input_floats = nt * TOKEN_DIM

            self._arch_config: Dict[str, Any] = {
                "d_model": int(d_model),
                "nhead": int(nhead),
                "num_layers": int(num_layers),
                "dim_feedforward": int(dim_feedforward),
                "res_hidden": int(res_hidden),
                "num_res_blocks": int(num_res_blocks),
                "value_hidden": int(value_hidden),
                "num_tokens": nt,
                "has_afterstate": has_after,
                "aux_mode": aux,
            }
            self.token_proj = nn.Linear(TOKEN_DIM, d_model)
            self.token_norm = nn.LayerNorm(d_model)
            self.token_pos_emb = nn.Parameter(torch.zeros(1, nt, d_model))

            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)

            self.pool_proj = nn.Linear(d_model * 2, res_hidden)
            self.pool_norm = nn.LayerNorm(res_hidden)
            self.res_blocks = nn.ModuleList([_ResBlock(res_hidden) for _ in range(num_res_blocks)])

            self.policy_head = nn.Linear(res_hidden, POLICY_SIZE)

            def _make_value_head() -> nn.Module:
                if int(value_hidden) > 0:
                    return nn.Sequential(
                        nn.Linear(res_hidden, int(value_hidden)),
                        nn.LayerNorm(int(value_hidden)),
                        nn.SiLU(),
                        nn.Linear(int(value_hidden), 2),
                    )
                return nn.Linear(res_hidden, 2)

            self.value_head = _make_value_head()
            self.afterstate_value_head: nn.Module | None = _make_value_head() if has_after else None
            self.aux_head = nn.Linear(res_hidden, 6)

            nn.init.normal_(self.token_pos_emb, mean=0.0, std=0.02)

        def config_dict(self) -> Dict[str, Any]:
            return dict(self._arch_config)

        def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            if tokens.dim() == 2:
                if not torch.jit.is_tracing() and tokens.shape[1] != self.input_floats:
                    raise ValueError(
                        f"Expected flattened input width {self.input_floats} ({self.num_tokens}x{TOKEN_DIM}), "
                        f"got {tokens.shape[1]}"
                    )
                tokens = tokens.view(-1, self.num_tokens, TOKEN_DIM)
            elif tokens.dim() == 3:
                if not torch.jit.is_tracing() and (tokens.shape[1] != self.num_tokens or tokens.shape[2] != TOKEN_DIM):
                    raise ValueError(
                        f"Expected token shape (B, {self.num_tokens}, {TOKEN_DIM}), got {tuple(tokens.shape)}"
                    )
            else:
                raise ValueError(f"Expected 2D or 3D tokens tensor, got shape {tuple(tokens.shape)}")

            h = self.token_norm(self.token_proj(tokens)) + self.token_pos_emb
            h = self.encoder(h)
            global_tok = h[:, 0, :]
            mean_tok = h.mean(dim=1)
            z = F.silu(self.pool_norm(self.pool_proj(torch.cat([global_tok, mean_tok], dim=-1))))
            for blk in self.res_blocks:
                z = blk(z)
            val = self.value_head(z)
            val = torch.cat([val[:, :1], val[:, 1:2].clamp(-4.0, 2.5)], dim=-1)
            if self.has_afterstate:
                assert self.afterstate_value_head is not None
                aval = self.afterstate_value_head(z)
                aval = torch.cat([aval[:, :1], aval[:, 1:2].clamp(-4.0, 2.5)], dim=-1)
                return self.policy_head(z), val, aval, self.aux_head(z)
            return self.policy_head(z), val, self.aux_head(z)

    class UafLiteMlpNet(nn.Module):
        """
        Optional/legacy Pure-MLP Student (~230.9k parameters, 12 tokens only, zero Attention ops).
        Inputs: (B, 12, 48) or (B, 576).
        """

        def __init__(self) -> None:
            super().__init__()
            self.num_tokens = V1_NUM_TOKENS
            self.has_afterstate = False
            self.aux_mode = "absolute"
            self.input_floats = INPUT_FLOATS_V1

            self.fc1 = nn.Linear(INPUT_FLOATS_V1, 256)
            self.ln1 = nn.LayerNorm(256)
            self.fc2 = nn.Linear(256, 192)
            self.ln2 = nn.LayerNorm(192)
            self.fc3 = nn.Linear(192, 128)
            self.ln3 = nn.LayerNorm(128)

            self.policy_head = nn.Linear(128, POLICY_SIZE)
            self.value_head = nn.Linear(128, 2)
            self.aux_head = nn.Linear(128, 6)

        def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if tokens.dim() == 3:
                if not torch.jit.is_tracing() and (tokens.shape[1] != V1_NUM_TOKENS or tokens.shape[2] != TOKEN_DIM):
                    raise ValueError(
                        f"UafLiteMlpNet expects (B, {V1_NUM_TOKENS}, {TOKEN_DIM}), got {tuple(tokens.shape)}"
                    )
                x = tokens.reshape(-1, INPUT_FLOATS_V1)
            else:
                if tokens.dim() != 2 or (not torch.jit.is_tracing() and tokens.shape[1] != INPUT_FLOATS_V1):
                    raise ValueError(
                        f"UafLiteMlpNet expects (B, {INPUT_FLOATS_V1}), got {tuple(tokens.shape)}"
                    )
                x = tokens
            h = F.silu(self.ln1(self.fc1(x)))
            h = F.silu(self.ln2(self.fc2(h)))
            h = F.silu(self.ln3(self.fc3(h)))
            val = self.value_head(h)
            val = torch.cat([val[:, :1], val[:, 1:2].clamp(-4.0, 2.5)], dim=-1)
            return self.policy_head(h), val, self.aux_head(h)

    def count_parameters(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

else:

    class UafStandardNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("PyTorch is required to instantiate UafStandardNet.")

    class UafLiteMlpNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("PyTorch is required to instantiate UafLiteMlpNet.")

    def count_parameters(model) -> int:  # type: ignore[no-redef]
        raise RuntimeError("PyTorch is required to count model parameters.")
