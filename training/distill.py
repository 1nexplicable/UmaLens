"""Knowledge distillation from trained UafStandardNet teacher into UafLiteMlpNet student."""

from __future__ import annotations

import argparse
import math
import os
import time

try:
    from training.dataset import UafSelfplayShardReader, UafTensorBatcher, split_indices_by_game
    from training.model import UafLiteMlpNet, UafStandardNet, count_parameters
    from training.train import gaussian_value_loss, masked_policy_loss, resolve_amp_dtype
except ImportError:
    from dataset import UafSelfplayShardReader, UafTensorBatcher, split_indices_by_game
    from model import UafLiteMlpNet, UafStandardNet, count_parameters
    from train import gaussian_value_loss, masked_policy_loss, resolve_amp_dtype

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyTorch is required to run training/distill.py. See training/requirements.txt.") from exc


def distill_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    temperature: float = 1.5,
) -> torch.Tensor:
    s_masked = student_logits.float().masked_fill(~legal_mask, float("-inf")) / temperature
    t_masked = teacher_logits.float().masked_fill(~legal_mask, float("-inf")) / temperature
    s_log_probs = F.log_softmax(s_masked, dim=-1)
    t_probs = F.softmax(t_masked, dim=-1)
    kl_terms = torch.where(
        legal_mask & (t_probs > 0),
        t_probs * (torch.log(t_probs.clamp_min(1e-12)) - s_log_probs),
        0.0,
    )
    return (kl_terms.sum(dim=-1) * (temperature ** 2)).mean()


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill UafStandardNet teacher into UafLiteMlpNet student")
    ap.add_argument("--data", required=True, nargs="+", help="One or more directories of .bin selfplay shards")
    ap.add_argument("--teacher", required=True, help="Trained UafStandardNet checkpoint (.pt)")
    ap.add_argument("--out", default="checkpoints/uaf_lite.pt", help="Output student checkpoint path")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--temperature", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preload", choices=("auto", "gpu", "cpu"), default="auto")
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dirs = args.data if isinstance(args.data, list) else [args.data]
    reader = UafSelfplayShardReader(data_dirs[0] if len(data_dirs) == 1 else data_dirs)
    n = len(reader)
    if n < 16:
        raise SystemExit(f"Need at least 16 records, found {n}")

    train_idx, val_idx = split_indices_by_game(reader, val_frac=args.val_frac, seed=args.seed)
    train_loader = UafTensorBatcher(
        reader,
        train_idx,
        batch_size=args.batch_size,
        shuffle=True,
        device=device,
        preload=args.preload,
        seed=args.seed,
    )
    val_loader = UafTensorBatcher(
        reader,
        val_idx,
        batch_size=max(args.batch_size, 2048),
        shuffle=False,
        device=device,
        preload=args.preload,
        seed=args.seed + 1,
    )
    del reader

    teacher = UafStandardNet().to(device)
    ckpt = torch.load(args.teacher, map_location=device, weights_only=True)
    teacher.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = UafLiteMlpNet().to(device)
    amp_dtype = resolve_amp_dtype(device, args.amp)
    use_amp = device.type == "cuda" and amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and amp_dtype == torch.float16) else None

    try:
        optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    except Exception:
        optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    print(
        f"Distilling teacher -> UafLiteMlpNet params={count_parameters(student):,}, device={device}, "
        f"data={'gpu-vram' if train_loader.on_gpu else 'cpu-pinned'}, "
        f"train={train_loader.num_samples}, val={val_loader.num_samples}"
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_val = math.inf

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        student.train()
        tr_loss = torch.zeros((), device=device, dtype=torch.float32)
        for batch in train_loader:
            tokens = batch["tokens"]
            legal_mask = batch["legal_mask"]
            policy_target = batch["policy_target"]
            value_target = batch["value_target"]
            aux_target = batch["aux_target"]

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                with torch.no_grad():
                    tp, tv, ta = teacher(tokens)
                sp, sv, sa = student(tokens)

            loss_pol = 0.7 * distill_kl_loss(sp.float(), tp.float(), legal_mask, args.temperature) + 0.3 * masked_policy_loss(
                sp.float(), legal_mask, policy_target.float()
            )
            loss_val = 0.5 * F.smooth_l1_loss(sv.float(), tv.float(), beta=0.2) + 0.5 * gaussian_value_loss(
                sv.float(), value_target.float()
            )
            loss_aux = 0.5 * F.smooth_l1_loss(sa.float(), ta.float(), beta=0.1) + 0.5 * F.smooth_l1_loss(
                sa.float(), aux_target.float(), beta=0.1
            )
            loss = loss_pol + 1.5 * loss_val + 0.5 * loss_aux

            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                optimizer.step()
            tr_loss += loss.detach()

        scheduler.step()
        student.eval()
        va_loss = torch.zeros((), device=device, dtype=torch.float32)
        with torch.inference_mode():
            for batch in val_loader:
                tokens = batch["tokens"]
                legal_mask = batch["legal_mask"]
                policy_target = batch["policy_target"]
                value_target = batch["value_target"]
                aux_target = batch["aux_target"]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    sp, sv, sa = student(tokens)
                va_loss += (
                    masked_policy_loss(sp.float(), legal_mask, policy_target.float())
                    + 1.5 * gaussian_value_loss(sv.float(), value_target.float())
                    + 0.5 * F.smooth_l1_loss(sa.float(), aux_target.float(), beta=0.1)
                ).detach()

        tr_avg = float(tr_loss.item()) / max(1, len(train_loader))
        va_avg = float(va_loss.item()) / max(1, len(val_loader))
        print(f"[Distill {epoch:02d}/{args.epochs:02d}] train_loss={tr_avg:.4f} | val_loss={va_avg:.4f} | {time.perf_counter() - ep_t0:.2f}s")
        if va_avg < best_val:
            best_val = va_avg
            torch.save({"model": student.state_dict(), "val_loss": best_val, "epoch": epoch}, args.out)
            print(f"  -> saved best student checkpoint to {args.out}")


if __name__ == "__main__":
    main()
