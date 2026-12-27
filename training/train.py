"""AlphaZero multi-head PyTorch training loop for UafStandardNet."""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Dict, Iterable

try:
    from training.dataset import UafSelfplayShardReader, UafTensorBatcher, split_indices_by_game
    from training.model import UafStandardNet, count_parameters
except ImportError:
    from dataset import UafSelfplayShardReader, UafTensorBatcher, split_indices_by_game
    from model import UafStandardNet, count_parameters

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyTorch is required to run training/train.py. See training/requirements.txt.") from exc


def resolve_amp_dtype(device: torch.device, amp_mode: str = "auto") -> torch.dtype | None:
    if device.type != "cuda" or amp_mode == "off":
        return None
    if amp_mode == "bf16":
        return torch.bfloat16
    if amp_mode == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def masked_policy_loss(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    policy_target: torch.Tensor,
) -> torch.Tensor:
    logits_f = logits.float()
    masked_logits = logits_f.masked_fill(~legal_mask, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    safe_terms = torch.where(legal_mask, policy_target.float() * log_probs, 0.0)
    return -safe_terms.sum(dim=-1).mean()


def gaussian_value_loss(
    value_out: torch.Tensor,
    value_target: torch.Tensor,
    root_q_target: torch.Tensor | None = None,
    has_root_q: torch.Tensor | None = None,
    root_q_alpha: float = 0.5,
    huber_beta: float = 0.10,
) -> torch.Tensor:
    """Beta-NLL (Seitzer et al., ICLR 2022) + Huber loss with optional Root-Q blended mu target."""
    v_f = value_out.float()
    z_f = value_target.float()
    mu = v_f[:, 0]
    log_std = v_f[:, 1].clamp(-3.0, 2.5)
    var = torch.exp(2.0 * log_std) + 1e-3
    # Detach mu for variance calibration so NLL cannot distort mean prediction,
    # and apply Beta-NLL (beta=0.5) weighting to stop overconfident variance collapse.
    # IMPORTANT: log_std NLL is ALWAYS calibrated against terminal z_f (value_target)
    # so value_sigma continues to reflect true full-run residual uncertainty.
    nll = 0.5 * (var.detach() ** 0.5) * (((z_f - mu.detach()) ** 2) / var + torch.log(var))
    alpha = float(root_q_alpha)
    if root_q_target is not None and alpha > 0.0:
        q_f = root_q_target.float()
        blended = (1.0 - alpha) * z_f + alpha * q_f
        mu_target = torch.where(has_root_q.bool(), blended, z_f) if has_root_q is not None else blended
    else:
        mu_target = z_f
    huber = F.smooth_l1_loss(mu, mu_target, beta=float(huber_beta))
    return 0.35 * nll.mean() + huber


def run_epoch(
    model: torch.nn.Module,
    loader: Iterable[Dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    amp_dtype: torch.dtype | None = None,
    *,
    ref_model: torch.nn.Module | None = None,
    awr_beta: float = 1.0,
    kl_coef: float = 0.05,
    value_loss_weight: float = 8.0,
    root_q_alpha: float = 0.5,
    value_huber_beta: float = 0.10,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_pol = torch.zeros((), device=device, dtype=torch.float32)
    total_kl = torch.zeros((), device=device, dtype=torch.float32)
    total_val = torch.zeros((), device=device, dtype=torch.float32)
    total_aux = torch.zeros((), device=device, dtype=torch.float32)
    n_batches = 0

    use_amp = device.type == "cuda" and amp_dtype is not None
    grad_ctx = torch.enable_grad() if is_train else torch.inference_mode()

    with grad_ctx:
        for batch in loader:
            tokens = batch["tokens"]
            legal_mask = batch["legal_mask"]
            policy_target = batch["policy_target"]
            value_target = batch["value_target"]
            aux_target = batch["aux_target"]
            root_q_target = batch.get("root_q_target")
            has_root_q = batch.get("has_root_q")
            if tokens.device != device:
                tokens = tokens.to(device, non_blocking=True)
                legal_mask = legal_mask.to(device, non_blocking=True)
                policy_target = policy_target.to(device, non_blocking=True)
                value_target = value_target.to(device, non_blocking=True)
                aux_target = aux_target.to(device, non_blocking=True)
                if root_q_target is not None:
                    root_q_target = root_q_target.to(device, non_blocking=True)
                if has_root_q is not None:
                    has_root_q = has_root_q.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                p_logits, v_out, a_out = model(tokens)
                if ref_model is not None:
                    with torch.no_grad():
                        ref_p_logits, ref_v_out, _ = ref_model(tokens)

            # Compute all losses strictly in FP32 outside autocast to prevent FP16 overflow/NaN
            if ref_model is not None:
                adv = (value_target.float() - ref_v_out[:, 0].float()).clamp(-2.0, 2.0)
                w = torch.exp(float(awr_beta) * adv).clamp(0.25, 4.0)
                w = w / w.mean().clamp_min(1e-6)

                masked_logits = p_logits.float().masked_fill(~legal_mask, float("-inf"))
                log_probs = F.log_softmax(masked_logits, dim=-1)
                per_ce = -torch.where(legal_mask, policy_target.float() * log_probs, 0.0).sum(dim=-1)
                l_pol = (w * per_ce).mean()

                ref_masked = ref_p_logits.float().masked_fill(~legal_mask, float("-inf"))
                ref_probs = F.softmax(ref_masked, dim=-1)
                ref_log_probs = F.log_softmax(ref_masked, dim=-1)
                l_kl = torch.where(legal_mask, ref_probs * (ref_log_probs - log_probs), 0.0).sum(dim=-1).mean()
            else:
                l_pol = masked_policy_loss(p_logits.float(), legal_mask, policy_target.float())
                l_kl = torch.zeros((), device=device, dtype=torch.float32)

            l_val = gaussian_value_loss(
                v_out.float(),
                value_target.float(),
                root_q_target=root_q_target.float() if root_q_target is not None else None,
                has_root_q=has_root_q,
                root_q_alpha=root_q_alpha,
                huber_beta=value_huber_beta,
            )
            l_aux = F.smooth_l1_loss(a_out.float(), aux_target.float(), beta=0.1)
            loss = (
                l_pol
                + (float(kl_coef) * l_kl if ref_model is not None else 0.0)
                + float(value_loss_weight) * l_val
                + 0.5 * l_aux
            )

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

            total_loss += loss.detach()
            total_pol += l_pol.detach()
            total_kl += l_kl.detach()
            total_val += l_val.detach()
            total_aux += l_aux.detach()
            n_batches += 1

    denom = max(1, n_batches)
    return {
        "loss": float(total_loss.item()) / denom,
        "policy": float(total_pol.item()) / denom,
        "kl": float(total_kl.item()) / denom,
        "value": float(total_val.item()) / denom,
        "aux": float(total_aux.item()) / denom,
    }


def _make_adamw(model: torch.nn.Module, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train UafStandardNet on binary selfplay shards")
    ap.add_argument("--data", required=True, nargs="+", help="One or more directories of .bin selfplay shards")
    ap.add_argument("--out", default="checkpoints/uaf_standard.pt", help="Output checkpoint path")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warmup-epochs", type=int, default=0, help="Linear LR warmup epochs (0.1x -> 1.0x)")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-3)
    ap.add_argument("--value-hidden", type=int, default=128, help="Hidden dim of 2-layer Value MLP (0=legacy linear)")
    ap.add_argument("--value-loss-weight", type=float, default=8.0, help="Weight on value head loss")
    ap.add_argument("--root-q-alpha", type=float, default=0.5, help="Blend weight on MCTS root Q target for value mu")
    ap.add_argument("--value-huber-beta", type=float, default=0.10, help="Smooth-L1 beta for value mu")
    ap.add_argument("--init-ckpt", default="", help="Optional warm-start checkpoint path (.pt)")
    ap.add_argument("--rl-finetune", action="store_true", help="Enable Tier-1 offline AWR + KL anchor RL fine-tuning")
    ap.add_argument("--awr-beta", type=float, default=1.0, help="AWR advantage temperature beta")
    ap.add_argument("--kl-coef", type=float, default=0.05, help="KL(pi_ref || pi_theta) anchor coefficient")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preload", choices=("auto", "gpu", "cpu"), default="auto", help="Tensor batching placement")
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto", help="CUDA mixed precision mode")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile (requires Triton/inductor support)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    data_dirs = args.data if isinstance(args.data, list) else [args.data]
    reader = UafSelfplayShardReader(data_dirs[0] if len(data_dirs) == 1 else data_dirs)
    n = len(reader)
    if n < 16:
        raise SystemExit(f"Need at least 16 records, found {n}")

    has_root_q_pct = 100.0 * float(reader.has_root_q.mean()) if n > 0 else 0.0
    train_idx, val_idx = split_indices_by_game(reader, val_frac=args.val_frac, seed=args.seed)

    train_loader = UafTensorBatcher(
        reader,
        train_idx,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        device=device,
        preload=args.preload,
        seed=args.seed,
    )
    val_loader = UafTensorBatcher(
        reader,
        val_idx,
        batch_size=max(args.batch_size, 2048),
        shuffle=False,
        drop_last=False,
        device=device,
        preload=args.preload,
        seed=args.seed + 1,
    )
    del reader

    base_model = UafStandardNet(value_hidden=args.value_hidden).to(device)
    ref_model: torch.nn.Module | None = None
    if args.rl_finetune:
        if not args.init_ckpt or not os.path.isfile(args.init_ckpt):
            raise SystemExit("--rl-finetune requires a valid --init-ckpt file for the frozen reference policy.")

    if args.init_ckpt and os.path.isfile(args.init_ckpt):
        init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        sd = init_ck["model"] if isinstance(init_ck, dict) and "model" in init_ck else init_ck
        model_sd = base_model.state_dict()
        filtered_sd = {}
        skipped_value_keys = []
        for k, v in sd.items():
            if k.startswith("value_head.") and (k not in model_sd or model_sd[k].shape != v.shape):
                skipped_value_keys.append(k)
                continue
            filtered_sd[k] = v
        missing_value_keys = [k for k in model_sd.keys() if k.startswith("value_head.") and k not in filtered_sd]
        if skipped_value_keys or missing_value_keys:
            base_model.load_state_dict(filtered_sd, strict=False)
            print(
                f"Warm-started weights from {args.init_ckpt} (reinitialized value_head: "
                f"skipped={skipped_value_keys}, missing={missing_value_keys})"
            )
        else:
            base_model.load_state_dict(sd)
            print(f"Warm-started weights from {args.init_ckpt}")
        if args.rl_finetune:
            ref_arch_cfg = dict(init_ck.get("arch_config", {})) if isinstance(init_ck, dict) else {}
            ref_arch_cfg.setdefault("value_hidden", 0)
            ref_model = UafStandardNet(**ref_arch_cfg).to(device)
            ref_model.load_state_dict(sd)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            print(f"Loaded frozen reference policy for AWR+KL (beta={args.awr_beta}, kl_coef={args.kl_coef})")

    model: torch.nn.Module = base_model
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(base_model)

    amp_dtype = resolve_amp_dtype(device, args.amp)
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and amp_dtype == torch.float16) else None
    optimizer = _make_adamw(base_model, lr=args.lr, weight_decay=args.weight_decay, device=device)
    warmup_ep = max(0, min(int(args.warmup_epochs), max(0, args.epochs - 1)))
    if warmup_ep > 0:
        warm_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_ep
        )
        cos_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs - warmup_ep)
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warm_sched, cos_sched], milestones=[warmup_ep]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    amp_label = str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "fp32"
    residency = "gpu-vram" if train_loader.on_gpu else "cpu-pinned"
    load_s = time.perf_counter() - t_start
    mode_str = f"rl-awr(beta={args.awr_beta},kl={args.kl_coef})" if ref_model is not None else "supervised"
    print(
        f"Model UafStandardNet(vh={args.value_hidden}) params={count_parameters(base_model):,}, mode={mode_str}, device={device}, "
        f"amp={amp_label}, data={residency} ({(train_loader.total_bytes + val_loader.total_bytes) / (1024**2):.1f} MB, "
        f"loaded in {load_s:.2f}s), has_root_q={has_root_q_pct:.1f}%, train={train_loader.num_samples}, val={val_loader.num_samples}, "
        f"bs={args.batch_size}, lr={args.lr}, warmup={warmup_ep}, val_w={args.value_loss_weight}, "
        f"root_q_alpha={args.root_q_alpha}, huber_beta={args.value_huber_beta}, "
        f"fused_adamw={bool(optimizer.defaults.get('fused', False))}"
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_val = math.inf

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        tr = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler,
            amp_dtype=amp_dtype,
            ref_model=ref_model,
            awr_beta=args.awr_beta,
            kl_coef=args.kl_coef,
            value_loss_weight=args.value_loss_weight,
            root_q_alpha=args.root_q_alpha,
            value_huber_beta=args.value_huber_beta,
        )
        va = run_epoch(
            model,
            val_loader,
            None,
            device,
            None,
            amp_dtype=amp_dtype,
            ref_model=ref_model,
            awr_beta=args.awr_beta,
            kl_coef=args.kl_coef,
            value_loss_weight=args.value_loss_weight,
            root_q_alpha=args.root_q_alpha,
            value_huber_beta=args.value_huber_beta,
        )
        scheduler.step()
        ep_dt = time.perf_counter() - ep_t0
        sps = train_loader.num_samples / max(1e-6, ep_dt)
        if ref_model is not None:
            print(
                f"[Epoch {epoch:02d}/{args.epochs:02d}] "
                f"train_loss={tr['loss']:.4f} (pol={tr['policy']:.4f}, kl={tr['kl']:.4f}, val={tr['value']:.4f}, aux={tr['aux']:.4f}) | "
                f"val_loss={va['loss']:.4f} (pol={va['policy']:.4f}, kl={va['kl']:.4f}, val={va['value']:.4f}, aux={va['aux']:.4f}) | "
                f"{ep_dt:.2f}s ({sps:,.0f} rec/s)"
            )
        else:
            print(
                f"[Epoch {epoch:02d}/{args.epochs:02d}] "
                f"train_loss={tr['loss']:.4f} (pol={tr['policy']:.4f}, val={tr['value']:.4f}, aux={tr['aux']:.4f}) | "
                f"val_loss={va['loss']:.4f} (pol={va['policy']:.4f}, val={va['value']:.4f}, aux={va['aux']:.4f}) | "
                f"{ep_dt:.2f}s ({sps:,.0f} rec/s)"
            )
        if va["loss"] < best_val:
            best_val = va["loss"]
            torch.save(
                {
                    "model": base_model.state_dict(),
                    "val_loss": best_val,
                    "epoch": epoch,
                    "arch_config": base_model.config_dict(),
                },
                args.out,
            )
            print(f"  -> saved best checkpoint to {args.out}")

    print(f"Training completed in {time.perf_counter() - t_start:.2f}s (best_val={best_val:.4f})")


if __name__ == "__main__":
    main()
