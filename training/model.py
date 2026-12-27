"""Compact AlphaZero neural architectures for UAF Scenario (Standard Entity-Attention + Lite MLP)."""

from __future__ import annotations

from typing import Dict, Tuple

NUM_TOKENS = 12
TOKEN_DIM = 48
INPUT_FLOATS = NUM_TOKENS * TOKEN_DIM  # 576
POLICY_SIZE = 54


def estimate_parameter_counts(value_hidden: int = 128) -> Dict[str, int]:
    """Exact theoretical parameter counts matching UafStandardNet and UafLiteMlpNet."""
    # UafStandardNet (d_model=128, nhead=4, num_layers=3, ff=384, res_hidden=320, res_blocks=3):
    # token_proj: 48*128 + 128 = 6272; token_norm: 2*128 = 256; token_pos_emb: 12*128 = 1536
    # 3x TransformerEncoderLayer(d=128, heads=4, ff=384):
    #   per layer: attn(128*384+384 + 128*128+128) + ff(128*384+384 + 384*128+128) + 2*LN(128)
    #            = 66048 + 98816 + 512 = 165376 -> 3 layers = 496128
    # pool_proj: Linear(256,320)+LN(320) = 82240 + 640 = 82880
    # 3x ResBlock(320): 3 * (2 * (320*320 + 320 + 640)) = 620160
    # policy_head: 320*54+54 = 17334; aux_head: 320*6+6 = 1926
    # value_head: Linear(320,2)=642 if value_hidden<=0 else Linear(320,vh)+LN(vh)+Linear(vh,2)
    vh = int(value_hidden)
    value_params = (320 * 2 + 2) if vh <= 0 else ((320 * vh + vh) + (2 * vh) + (vh * 2 + 2))
    standard_total = 6272 + 256 + 1536 + 496128 + 82880 + 620160 + 17334 + value_params + 1926

    # UafLiteMlpNet (optional/legacy pure-MLP student, 576 -> 256 -> 192 -> 128 + heads):
    # (576*256+256+512) + (256*192+192+384) + (192*128+128+256) + (128*62+62)
    # = 148224 + 49728 + 24960 + 7998 = 230,910
    lite_total = 148224 + 49728 + 24960 + 7998
    return {"UafStandardNet": standard_total, "UafLiteMlpNet": lite_total}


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
        Entity-Attention + ResMLP primary network (~1.23M parameters).
        FP16 serves High-tier GPUs (DirectML); INT8 quantized weights serve Balanced/Low-end CPUs.
        Inputs: (B, 12, 48) or (B, 576) float32 entity tokens.
        Outputs:
          - policy_logits: (B, 54)
          - value_mu_logstd: (B, 2) -> [normalized_mu, log_std]
          - aux_final_panel: (B, 6) -> [final_stats[0..4]/2000.0, final_pt/4000.0]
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
        ) -> None:
            super().__init__()
            self._arch_config = {
                "d_model": d_model,
                "nhead": nhead,
                "num_layers": num_layers,
                "dim_feedforward": dim_feedforward,
                "res_hidden": res_hidden,
                "num_res_blocks": num_res_blocks,
                "value_hidden": int(value_hidden),
            }
            self.token_proj = nn.Linear(TOKEN_DIM, d_model)
            self.token_norm = nn.LayerNorm(d_model)
            self.token_pos_emb = nn.Parameter(torch.zeros(1, NUM_TOKENS, d_model))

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
            if int(value_hidden) > 0:
                self.value_head = nn.Sequential(
                    nn.Linear(res_hidden, int(value_hidden)),
                    nn.LayerNorm(int(value_hidden)),
                    nn.SiLU(),
                    nn.Linear(int(value_hidden), 2),
                )
            else:
                self.value_head = nn.Linear(res_hidden, 2)
            self.aux_head = nn.Linear(res_hidden, 6)

            nn.init.normal_(self.token_pos_emb, mean=0.0, std=0.02)

        def config_dict(self) -> Dict[str, int]:
            return dict(self._arch_config)

        def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if tokens.dim() == 2:
                tokens = tokens.view(-1, NUM_TOKENS, TOKEN_DIM)
            h = self.token_norm(self.token_proj(tokens)) + self.token_pos_emb
            h = self.encoder(h)
            global_tok = h[:, 0, :]
            mean_tok = h.mean(dim=1)
            z = F.silu(self.pool_norm(self.pool_proj(torch.cat([global_tok, mean_tok], dim=-1))))
            for blk in self.res_blocks:
                z = blk(z)
            val = self.value_head(z)
            val = torch.cat([val[:, :1], val[:, 1:2].clamp(-4.0, 2.5)], dim=-1)
            return self.policy_head(z), val, self.aux_head(z)

    class UafLiteMlpNet(nn.Module):
        """
        Optional/legacy Pure-MLP Student (~230.9k parameters, zero Attention ops).
        Inputs: (B, 12, 48) or (B, 576).
        """

        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(INPUT_FLOATS, 256)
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
                x = tokens.reshape(-1, INPUT_FLOATS)
            else:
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
