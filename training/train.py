"""AlphaZero multi-head PyTorch training loop for UafStandardNet."""

from __future__ import annotations

import argparse
import math
import os
from typing import Dict

try:
    from training.dataset import UafSelfplayShardReader, UafTorchDataset, split_indices_by_game
    from training.model import UafStandardNet, count_parameters
except ImportError:
    from dataset import UafSelfplayShardReader, UafTorchDataset, split_indices_by_game
    from model import UafStandardNet, count_parameters

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyTorch is required to run training/train.py. See training/requirements.txt.") from exc


def masked_policy_loss(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    policy_target: torch.Tensor,
) -> torch.Tensor:
    logits_f = logits.float()
    masked_logits = logits_f.masked_fill(~legal_mask, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    safe_terms = torch.where(legal_mask, policy_target.float() * log_probs, torch.zeros_like(log_probs))
    return -safe_terms.sum(dim=-1).mean()


def gaussian_value_loss(value_out: torch.Tensor, value_target: torch.Tensor) -> torch.Tensor:
    """Beta-NLL (Seitzer et al., ICLR 2022) + Huber loss to prevent log_std collapse."""
    v_f = value_out.float()
    t_f = value_target.float()
    mu = v_f[:, 0]
    log_std = v_f[:, 1].clamp(-3.0, 2.5)
    var = torch.exp(2.0 * log_std) + 1e-3
    # Detach mu for variance calibration so NLL cannot distort mean prediction,
    # and apply Beta-NLL (beta=0.5) weighting to stop overconfident variance collapse.
    nll = 0.5 * (var.detach() ** 0.5) * (((t_f - mu.detach()) ** 2) / var + torch.log(var))
    huber = F.smooth_l1_loss(mu, t_f, beta=0.20)
    return 0.35 * nll.mean() + huber


def run_epoch(
    model: UafStandardNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_pol = 0.0
    total_val = 0.0
    total_aux = 0.0
    n_batches = 0

    for batch in loader:
        tokens = batch["tokens"].to(device, non_blocking=True)
        legal_mask = batch["legal_mask"].to(device, non_blocking=True)
        policy_target = batch["policy_target"].to(device, non_blocking=True)
        value_target = batch["value_target"].to(device, non_blocking=True)
        aux_target = batch["aux_target"].to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            use_amp = (device.type == "cuda")
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                p_logits, v_out, a_out = model(tokens)

            # Compute all losses strictly in FP32 outside autocast to prevent FP16 overflow/NaN
            l_pol = masked_policy_loss(p_logits.float(), legal_mask, policy_target.float())
            l_val = gaussian_value_loss(v_out.float(), value_target.float())
            l_aux = F.smooth_l1_loss(a_out.float(), aux_target.float(), beta=0.1)
            loss = l_pol + 2.5 * l_val + 0.5 * l_aux

            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()

        total_loss += float(loss.item())
        total_pol += float(l_pol.item())
        total_val += float(l_val.item())
        total_aux += float(l_aux.item())
        n_batches += 1

    denom = max(1, n_batches)
    return {
        "loss": total_loss / denom,
        "policy": total_pol / denom,
        "value": total_val / denom,
        "aux": total_aux / denom,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train UafStandardNet on binary selfplay shards")
    ap.add_argument("--data", required=True, nargs="+", help="One or more directories of .bin selfplay shards")
    ap.add_argument("--out", default="checkpoints/uaf_standard.pt", help="Output checkpoint path")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-3)
    ap.add_argument("--init-ckpt", default="", help="Optional warm-start checkpoint path (.pt)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    data_dirs = args.data if isinstance(args.data, list) else [args.data]
    reader = UafSelfplayShardReader(data_dirs[0] if len(data_dirs) == 1 else data_dirs)
    n = len(reader)
    if n < 16:
        raise SystemExit(f"Need at least 16 records, found {n}")

    train_idx, val_idx = split_indices_by_game(reader, val_frac=args.val_frac, seed=args.seed)

    train_ds = UafTorchDataset(reader, train_idx)
    val_ds = UafTorchDataset(reader, val_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UafStandardNet().to(device)
    if args.init_ckpt and os.path.isfile(args.init_ckpt):
        init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(init_ck["model"] if isinstance(init_ck, dict) and "model" in init_ck else init_ck)
        print(f"Warm-started weights from {args.init_ckpt}")
    print(f"Model UafStandardNet params={count_parameters(model):,}, device={device}, train={len(train_ds)}, val={len(val_ds)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_val = math.inf

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device, scaler)
        va = run_epoch(model, val_loader, None, device, None)
        scheduler.step()
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] "
            f"train_loss={tr['loss']:.4f} (pol={tr['policy']:.4f}, val={tr['value']:.4f}, aux={tr['aux']:.4f}) | "
            f"val_loss={va['loss']:.4f} (pol={va['policy']:.4f}, val={va['value']:.4f}, aux={va['aux']:.4f})"
        )
        if va["loss"] < best_val:
            best_val = va["loss"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "val_loss": best_val,
                    "epoch": epoch,
                    "arch_config": model.config_dict(),
                },
                args.out,
            )
            print(f"  -> saved best checkpoint to {args.out}")


if __name__ == "__main__":
    main()
