"""AlphaZero multi-head PyTorch training loop for UafStandardNet (v1 compat + v2 M1/M2)."""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Any, Dict, Iterable, Tuple

try:
    from training.dataset import (
        TOKEN_DIM,
        UafSelfplayShardReader,
        UafTensorBatcher,
        V2_NUM_TOKENS,
        apply_afterstate_mask,
        compute_aux_target,
        resolve_aux_mode,
        split_indices_by_game,
    )
    from training.model import UafStandardNet, count_parameters, infer_ckpt_metadata
except ImportError:
    from dataset import (
        TOKEN_DIM,
        UafSelfplayShardReader,
        UafTensorBatcher,
        V2_NUM_TOKENS,
        apply_afterstate_mask,
        compute_aux_target,
        resolve_aux_mode,
        split_indices_by_game,
    )
    from model import UafStandardNet, count_parameters, infer_ckpt_metadata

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


def apply_npc_missingness_aug(
    tokens: torch.Tensor,
    missing_prob: float,
    *,
    generator: torch.Generator | None = None,
    force_mask: bool = False,
) -> torch.Tensor:
    """Non-mutating online NPC missingness augmentation on Token12[36..39].

    Always clones ``tokens`` before modifying so persistent ``UafTensorBatcher`` buffers
    are never mutated in-place.
    - Director group: slot 36 = -1.0; slot 37 = -1.0 where Token12[41] > 0.5, else 0.0.
    - Reporter group: slots 38..39 = -1.0 (independent mask).
    - Preserves at least one full-known sample per batch when B >= 2 and missing_prob < 1.0.
    """
    is_2d = tokens.dim() == 2
    if is_2d:
        if tokens.shape[1] % TOKEN_DIM != 0:
            raise ValueError(f"Expected flattened token width divisible by {TOKEN_DIM}, got {tokens.shape[1]}")
        num_tokens = tokens.shape[1] // TOKEN_DIM
    elif tokens.dim() == 3:
        num_tokens = tokens.shape[1]
    else:
        raise ValueError(f"Expected 2D or 3D tokens tensor, got shape {tuple(tokens.shape)}")

    if num_tokens < V2_NUM_TOKENS or (not force_mask and missing_prob <= 0.0):
        return tokens

    out = tokens.clone()
    out_3d = out.view(out.shape[0], num_tokens, TOKEN_DIM) if is_2d else out
    bsz = out_3d.shape[0]
    device = out_3d.device

    if force_mask:
        dir_mask = torch.ones((bsz,), dtype=torch.bool, device=device)
        rep_mask = torch.ones((bsz,), dtype=torch.bool, device=device)
    else:
        p = float(missing_prob)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"npc_missing_prob must be in [0, 1], got {missing_prob}")
        dir_mask = torch.rand((bsz,), generator=generator, device=device) < p
        rep_mask = torch.rand((bsz,), generator=generator, device=device) < p
        if bsz >= 2 and p < 1.0:
            # Keep row 0 full-known if random draws happened to mask every sample (no host sync).
            all_masked = (dir_mask | rep_mask).all()
            keep_row0 = torch.zeros((bsz,), dtype=torch.bool, device=device)
            keep_row0[0] = all_masked
            dir_mask = dir_mask & (~keep_row0)
            rep_mask = rep_mask & (~keep_row0)

    fanfest_active = out_3d[:, 12, 41] > 0.5
    sentinel = torch.full((bsz,), -1.0, dtype=out_3d.dtype, device=device)
    zero = torch.zeros((bsz,), dtype=out_3d.dtype, device=device)

    out_3d[:, 12, 36] = torch.where(dir_mask, sentinel, out_3d[:, 12, 36])
    masked_slot37 = torch.where(fanfest_active, sentinel, zero)
    out_3d[:, 12, 37] = torch.where(dir_mask, masked_slot37, out_3d[:, 12, 37])
    out_3d[:, 12, 38] = torch.where(rep_mask, sentinel, out_3d[:, 12, 38])
    out_3d[:, 12, 39] = torch.where(rep_mask, sentinel, out_3d[:, 12, 39])
    return out


def validate_init_ckpt_compat(
    init_ck: Any,
    target_num_tokens: int,
    target_aux_mode: str,
    target_has_afterstate: bool = False,
) -> Dict[str, Any]:
    """Fail fast on incompatible warm-start checkpoints (e.g. 12-token -> 13-token or aux mismatch)."""
    meta = infer_ckpt_metadata(init_ck)
    if int(meta["num_tokens"]) != int(target_num_tokens):
        raise ValueError(
            f"Incompatible --init-ckpt: checkpoint has num_tokens={meta['num_tokens']}, "
            f"but target model requires num_tokens={target_num_tokens}. Warm-starting across token schemas is forbidden."
        )
    if str(meta["aux_mode"]).lower() != str(target_aux_mode).lower():
        raise ValueError(
            f"Incompatible --init-ckpt: checkpoint has aux_mode={meta['aux_mode']!r}, "
            f"but target model requires aux_mode={target_aux_mode!r}."
        )
    if bool(meta["has_afterstate"]) != bool(target_has_afterstate):
        raise ValueError(
            f"Incompatible --init-ckpt: checkpoint has has_afterstate={meta['has_afterstate']}, "
            f"but target model requires has_afterstate={target_has_afterstate}."
        )
    return meta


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
    aux_mode: str = "residual",
    npc_missing_prob: float = 0.0,
    force_npc_mask: bool = False,
    aug_generator: torch.Generator | None = None,
    has_afterstate: bool = False,
    afterstate_value_weight: float = 0.5,
    afterstate_huber_beta: float = -1.0,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    resolved_aux = str(aux_mode).lower()
    if resolved_aux not in ("residual", "absolute"):
        raise ValueError(f"Unsupported aux_mode {aux_mode!r}; expected 'residual' or 'absolute'.")
    use_afterstate = bool(has_afterstate)
    w_after = float(afterstate_value_weight)
    if use_afterstate and not (0.0 < w_after < 1.0):
        raise ValueError(f"afterstate_value_weight must be strictly in (0, 1), got {afterstate_value_weight}")
    eff_after_beta = (
        float(value_huber_beta) if float(afterstate_huber_beta) < 0.0 else float(afterstate_huber_beta)
    )
    if use_afterstate and eff_after_beta <= 0.0:
        raise ValueError(f"afterstate_huber_beta must be > 0 (or < 0 to inherit value_huber_beta), got {afterstate_huber_beta}")

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_pol = torch.zeros((), device=device, dtype=torch.float32)
    total_kl = torch.zeros((), device=device, dtype=torch.float32)
    total_val = torch.zeros((), device=device, dtype=torch.float32)
    total_val_dec = torch.zeros((), device=device, dtype=torch.float32)
    total_val_after = torch.zeros((), device=device, dtype=torch.float32)
    total_val_mae = torch.zeros((), device=device, dtype=torch.float32)
    total_val_after_mae = torch.zeros((), device=device, dtype=torch.float32)
    total_after_minus_dec = torch.zeros((), device=device, dtype=torch.float32)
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
            final_stats = batch.get("final_stats")
            final_pt = batch.get("final_pt")
            root_q_target = batch.get("root_q_target")
            has_root_q = batch.get("has_root_q")

            if tokens.device != device:
                tokens = tokens.to(device, non_blocking=True)
                legal_mask = legal_mask.to(device, non_blocking=True)
                policy_target = policy_target.to(device, non_blocking=True)
                value_target = value_target.to(device, non_blocking=True)
                if final_stats is not None:
                    final_stats = final_stats.to(device, non_blocking=True)
                if final_pt is not None:
                    final_pt = final_pt.to(device, non_blocking=True)
                if root_q_target is not None:
                    root_q_target = root_q_target.to(device, non_blocking=True)
                if has_root_q is not None:
                    has_root_q = has_root_q.to(device, non_blocking=True)

            # Online NPC missingness augmentation ONLY on a cloned copy (never mutates batcher buffers).
            if (is_train and npc_missing_prob > 0.0) or force_npc_mask:
                tokens_dec = apply_npc_missingness_aug(
                    tokens,
                    npc_missing_prob if is_train else 0.0,
                    generator=aug_generator,
                    force_mask=force_npc_mask,
                )
            else:
                tokens_dec = tokens

            bsz = int(tokens_dec.shape[0])
            if use_afterstate:
                tokens_after = apply_afterstate_mask(tokens_dec)
                tokens_2b = torch.cat([tokens_dec, tokens_after], dim=0)
            else:
                tokens_2b = tokens_dec

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if use_afterstate:
                    outs_2b = model(tokens_2b)
                    if len(outs_2b) != 4:
                        raise ValueError(
                            f"has_afterstate=True requires a 4-output model, got {len(outs_2b)} outputs."
                        )
                    p_logits_2b, v_dec_2b, v_after_2b, a_out_2b = outs_2b
                    p_logits = p_logits_2b[:bsz]
                    v_out = v_dec_2b[:bsz]
                    v_after_out = v_after_2b[bsz:]
                    a_out_dec = a_out_2b[:bsz]
                    a_out_after = a_out_2b[bsz:]
                else:
                    outs = model(tokens_dec)
                    if len(outs) != 3:
                        raise ValueError(
                            f"has_afterstate=False requires a 3-output model, got {len(outs)} outputs."
                        )
                    p_logits, v_out, a_out = outs
                    v_after_out = None
                    a_out_dec = a_out
                    a_out_after = None

                if ref_model is not None:
                    # §6.2: ref_model receives the exact same augmented tokens_dec;
                    # advantage MUST come strictly from ref_V_dec(tokens_dec), never V_after.
                    with torch.no_grad():
                        ref_outs = ref_model(tokens_dec)
                        ref_p_logits, ref_v_out = ref_outs[0], ref_outs[1]

            # Compute ALL targets and losses strictly in FP32 outside autocast.
            if final_stats is not None and final_pt is not None:
                # Always bypass any precomputed batch["aux_target"] when raw final_stats/final_pt are present.
                aux_target = compute_aux_target(tokens_dec, final_stats, final_pt, resolved_aux)
            elif resolved_aux == "absolute" and "aux_target" in batch:
                aux_target = batch["aux_target"].to(device, non_blocking=True).float()
            else:
                raise ValueError(
                    "Batch missing raw final_stats/final_pt required to compute aux_target in residual mode."
                )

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

            rq_f = root_q_target.float() if root_q_target is not None else None
            l_val_dec = gaussian_value_loss(
                v_out.float(),
                value_target.float(),
                root_q_target=rq_f,
                has_root_q=has_root_q,
                root_q_alpha=root_q_alpha,
                huber_beta=value_huber_beta,
            )
            val_dec_mae = (v_out[:, 0].float() - value_target.float()).abs().mean()
            if use_afterstate:
                assert v_after_out is not None and a_out_after is not None
                l_val_after = gaussian_value_loss(
                    v_after_out.float(),
                    value_target.float(),
                    root_q_target=rq_f,
                    has_root_q=has_root_q,
                    root_q_alpha=root_q_alpha,
                    huber_beta=eff_after_beta,
                )
                l_val = (1.0 - w_after) * l_val_dec + w_after * l_val_after
                val_after_mae = (v_after_out[:, 0].float() - value_target.float()).abs().mean()
                after_minus_dec = (v_after_out[:, 0].float() - v_out[:, 0].float()).mean()
                # §6.2: both dec and after preserve Token7..11[28] & Token0[6], sharing residual target.
                l_aux = 0.5 * (
                    F.smooth_l1_loss(a_out_dec.float(), aux_target.float(), beta=0.1)
                    + F.smooth_l1_loss(a_out_after.float(), aux_target.float(), beta=0.1)
                )
            else:
                l_val_after = torch.zeros((), device=device, dtype=torch.float32)
                l_val = l_val_dec
                val_after_mae = torch.zeros((), device=device, dtype=torch.float32)
                after_minus_dec = torch.zeros((), device=device, dtype=torch.float32)
                l_aux = F.smooth_l1_loss(a_out_dec.float(), aux_target.float(), beta=0.1)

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
            total_val_dec += l_val_dec.detach()
            total_val_after += l_val_after.detach()
            total_val_mae += val_dec_mae.detach()
            total_val_after_mae += val_after_mae.detach()
            total_after_minus_dec += after_minus_dec.detach()
            total_aux += l_aux.detach()
            n_batches += 1

    denom = max(1, n_batches)
    metrics: Dict[str, float] = {
        "loss": float(total_loss.item()) / denom,
        "policy": float(total_pol.item()) / denom,
        "kl": float(total_kl.item()) / denom,
        "value": float(total_val.item()) / denom,
        "val_mae": float(total_val_mae.item()) / denom,
        "aux": float(total_aux.item()) / denom,
    }
    if use_afterstate:
        metrics["val_dec"] = float(total_val_dec.item()) / denom
        metrics["val_after"] = float(total_val_after.item()) / denom
        metrics["val_dec_mae"] = float(total_val_mae.item()) / denom
        metrics["val_after_mae"] = float(total_val_after_mae.item()) / denom
        metrics["after_minus_dec"] = float(total_after_minus_dec.item()) / denom
    return metrics


def _make_adamw(
    model: torch.nn.Module,
    lr: float | torch.Tensor,
    weight_decay: float,
    device: torch.device,
    *,
    capturable: bool = False,
) -> torch.optim.AdamW:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                fused=True,
                capturable=capturable,
            )
        except Exception:
            if capturable:
                return torch.optim.AdamW(
                    model.parameters(),
                    lr=lr,
                    weight_decay=weight_decay,
                    capturable=True,
                )
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def _compute_step_losses(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    legal_mask: torch.Tensor,
    policy_target: torch.Tensor,
    value_target: torch.Tensor,
    final_stats: torch.Tensor | None,
    final_pt: torch.Tensor | None,
    root_q_target: torch.Tensor | None,
    has_root_q: torch.Tensor | None,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_amp: bool,
    is_train: bool,
    ref_model: torch.nn.Module | None,
    awr_beta: float,
    kl_coef: float,
    value_loss_weight: float,
    root_q_alpha: float,
    value_huber_beta: float,
    resolved_aux: str,
    npc_missing_prob: float,
    force_npc_mask: bool,
    aug_generator: torch.Generator | None,
    use_afterstate: bool,
    w_after: float,
    eff_after_beta: float,
    precomputed_aux: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, ...]:
    if (is_train and npc_missing_prob > 0.0) or force_npc_mask:
        tokens_dec = apply_npc_missingness_aug(
            tokens,
            npc_missing_prob if is_train else 0.0,
            generator=aug_generator,
            force_mask=force_npc_mask,
        )
    else:
        tokens_dec = tokens

    bsz = int(tokens_dec.shape[0])
    if use_afterstate:
        tokens_after = apply_afterstate_mask(tokens_dec)
        tokens_2b = torch.cat([tokens_dec, tokens_after], dim=0)
    else:
        tokens_2b = tokens_dec

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        if use_afterstate:
            outs_2b = model(tokens_2b)
            if len(outs_2b) != 4:
                raise ValueError(
                    f"has_afterstate=True requires a 4-output model, got {len(outs_2b)} outputs."
                )
            p_logits_2b, v_dec_2b, v_after_2b, a_out_2b = outs_2b
            p_logits = p_logits_2b[:bsz]
            v_out = v_dec_2b[:bsz]
            v_after_out = v_after_2b[bsz:]
            a_out_dec = a_out_2b[:bsz]
            a_out_after = a_out_2b[bsz:]
        else:
            outs = model(tokens_dec)
            if len(outs) != 3:
                raise ValueError(
                    f"has_afterstate=False requires a 3-output model, got {len(outs)} outputs."
                )
            p_logits, v_out, a_out = outs
            v_after_out = None
            a_out_dec = a_out
            a_out_after = None

        if ref_model is not None:
            with torch.no_grad():
                ref_outs = ref_model(tokens_dec)
                ref_p_logits, ref_v_out = ref_outs[0], ref_outs[1]

    if final_stats is not None and final_pt is not None:
        aux_target = compute_aux_target(tokens_dec, final_stats, final_pt, resolved_aux)
    elif resolved_aux == "absolute" and precomputed_aux is not None:
        aux_target = precomputed_aux.to(device, non_blocking=True).float()
    else:
        raise ValueError(
            "Batch missing raw final_stats/final_pt required to compute aux_target in residual mode."
        )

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

    rq_f = root_q_target.float() if root_q_target is not None else None
    l_val_dec = gaussian_value_loss(
        v_out.float(),
        value_target.float(),
        root_q_target=rq_f,
        has_root_q=has_root_q,
        root_q_alpha=root_q_alpha,
        huber_beta=value_huber_beta,
    )
    val_dec_mae = (v_out[:, 0].float() - value_target.float()).abs().mean()
    if use_afterstate:
        assert v_after_out is not None and a_out_after is not None
        l_val_after = gaussian_value_loss(
            v_after_out.float(),
            value_target.float(),
            root_q_target=rq_f,
            has_root_q=has_root_q,
            root_q_alpha=root_q_alpha,
            huber_beta=eff_after_beta,
        )
        l_val = (1.0 - w_after) * l_val_dec + w_after * l_val_after
        val_after_mae = (v_after_out[:, 0].float() - value_target.float()).abs().mean()
        after_minus_dec = (v_after_out[:, 0].float() - v_out[:, 0].float()).mean()
        l_aux = 0.5 * (
            F.smooth_l1_loss(a_out_dec.float(), aux_target.float(), beta=0.1)
            + F.smooth_l1_loss(a_out_after.float(), aux_target.float(), beta=0.1)
        )
    else:
        l_val_after = torch.zeros((), device=device, dtype=torch.float32)
        l_val = l_val_dec
        val_after_mae = torch.zeros((), device=device, dtype=torch.float32)
        after_minus_dec = torch.zeros((), device=device, dtype=torch.float32)
        l_aux = F.smooth_l1_loss(a_out_dec.float(), aux_target.float(), beta=0.1)

    loss = (
        l_pol
        + (float(kl_coef) * l_kl if ref_model is not None else 0.0)
        + float(value_loss_weight) * l_val
        + 0.5 * l_aux
    )
    return loss, l_pol, l_kl, l_val, l_val_dec, l_val_after, val_dec_mae, val_after_mae, after_minus_dec, l_aux


class CudaGraphTrainRunner:
    """Captures the full GPU-resident training step (gather + aug + fwd + loss + bwd + clip + AdamW) in a CUDA Graph."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: UafTensorBatcher,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None,
        ref_model: torch.nn.Module | None,
        awr_beta: float,
        kl_coef: float,
        value_loss_weight: float,
        root_q_alpha: float,
        value_huber_beta: float,
        aux_mode: str,
        npc_missing_prob: float,
        aug_generator: torch.Generator | None,
        has_afterstate: bool,
        afterstate_value_weight: float,
        afterstate_huber_beta: float,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.optimizer = optimizer
        self.device = device
        self.amp_dtype = amp_dtype
        self.use_amp = device.type == "cuda" and amp_dtype is not None
        self.ref_model = ref_model
        self.awr_beta = float(awr_beta)
        self.kl_coef = float(kl_coef)
        self.value_loss_weight = float(value_loss_weight)
        self.root_q_alpha = float(root_q_alpha)
        self.value_huber_beta = float(value_huber_beta)
        self.resolved_aux = str(aux_mode).lower()
        self.npc_missing_prob = float(npc_missing_prob)
        self.aug_generator = aug_generator
        self.use_afterstate = bool(has_afterstate)
        self.w_after = float(afterstate_value_weight)
        self.eff_after_beta = (
            float(value_huber_beta) if float(afterstate_huber_beta) < 0.0 else float(afterstate_huber_beta)
        )

        bs = int(train_loader.batch_size)
        self.batch_size = bs
        self.static_idx = torch.arange(bs, dtype=torch.long, device=device)

        self.total_loss = torch.zeros((), device=device, dtype=torch.float32)
        self.total_pol = torch.zeros((), device=device, dtype=torch.float32)
        self.total_kl = torch.zeros((), device=device, dtype=torch.float32)
        self.total_val = torch.zeros((), device=device, dtype=torch.float32)
        self.total_val_dec = torch.zeros((), device=device, dtype=torch.float32)
        self.total_val_after = torch.zeros((), device=device, dtype=torch.float32)
        self.total_val_mae = torch.zeros((), device=device, dtype=torch.float32)
        self.total_val_after_mae = torch.zeros((), device=device, dtype=torch.float32)
        self.total_after_minus_dec = torch.zeros((), device=device, dtype=torch.float32)
        self.total_aux = torch.zeros((), device=device, dtype=torch.float32)

        # Pre-initialize AdamW state tensors and parameter gradients so graph capture
        # performs zero lazy allocations and warmup performs zero unwanted weight updates.
        for group in optimizer.param_groups:
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                st = optimizer.state[p]
                if len(st) == 0:
                    st["step"] = torch.zeros((), dtype=torch.float32, device=device)
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                    if group.get("amsgrad", False):
                        st["max_exp_avg_sq"] = torch.zeros_like(p)

        self.model.train(True)
        # Warm up cuBLAS / cuDNN / SDPA workspaces on a side stream (no optimizer.step).
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                self.optimizer.zero_grad(set_to_none=False)
                step_out = self._forward_loss_from_idx(self.static_idx)
                step_out[0].backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            self.optimizer.zero_grad(set_to_none=False)
        torch.cuda.current_stream(device).wait_stream(capture_stream)

        # Capture the complete fixed-shape training step into a single CUDA Graph.
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture_stream):
            with torch.cuda.graph(self.graph, stream=capture_stream):
                self.optimizer.zero_grad(set_to_none=False)
                (
                    loss,
                    l_pol,
                    l_kl,
                    l_val,
                    l_val_dec,
                    l_val_after,
                    val_dec_mae,
                    val_after_mae,
                    after_minus_dec,
                    l_aux,
                ) = self._forward_loss_from_idx(self.static_idx)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                self.optimizer.step()
                self.total_loss.add_(loss.detach())
                self.total_pol.add_(l_pol.detach())
                self.total_kl.add_(l_kl.detach())
                self.total_val.add_(l_val.detach())
                self.total_val_dec.add_(l_val_dec.detach())
                self.total_val_after.add_(l_val_after.detach())
                self.total_val_mae.add_(val_dec_mae.detach())
                self.total_val_after_mae.add_(val_after_mae.detach())
                self.total_after_minus_dec.add_(after_minus_dec.detach())
                self.total_aux.add_(l_aux.detach())
        torch.cuda.current_stream(device).wait_stream(capture_stream)

    def _forward_loss_from_idx(self, idx: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        tl = self.train_loader
        return _compute_step_losses(
            self.model,
            tl.tokens.index_select(0, idx),
            tl.legal_mask.index_select(0, idx),
            tl.policy_target.index_select(0, idx),
            tl.value_target.index_select(0, idx),
            tl.final_stats.index_select(0, idx),
            tl.final_pt.index_select(0, idx),
            tl.root_q_target.index_select(0, idx),
            tl.has_root_q.index_select(0, idx),
            device=self.device,
            amp_dtype=self.amp_dtype,
            use_amp=self.use_amp,
            is_train=True,
            ref_model=self.ref_model,
            awr_beta=self.awr_beta,
            kl_coef=self.kl_coef,
            value_loss_weight=self.value_loss_weight,
            root_q_alpha=self.root_q_alpha,
            value_huber_beta=self.value_huber_beta,
            resolved_aux=self.resolved_aux,
            npc_missing_prob=self.npc_missing_prob,
            force_npc_mask=False,
            aug_generator=self.aug_generator,
            use_afterstate=self.use_afterstate,
            w_after=self.w_after,
            eff_after_beta=self.eff_after_beta,
        )

    def run_epoch(self) -> Dict[str, float]:
        self.model.train(True)
        self.total_loss.zero_()
        self.total_pol.zero_()
        self.total_kl.zero_()
        self.total_val.zero_()
        self.total_val_dec.zero_()
        self.total_val_after.zero_()
        self.total_val_mae.zero_()
        self.total_val_after_mae.zero_()
        self.total_after_minus_dec.zero_()
        self.total_aux.zero_()

        tl = self.train_loader
        n = tl.num_samples
        bs = self.batch_size
        perm = torch.randperm(n, generator=tl._gen, device=self.device)
        full_limit = (n // bs) * bs
        n_batches = 0

        for start in range(0, full_limit, bs):
            self.static_idx.copy_(perm[start : start + bs])
            self.graph.replay()
            n_batches += 1

        if not tl.drop_last and full_limit < n:
            rem_idx = perm[full_limit:n]
            self.optimizer.zero_grad(set_to_none=False)
            (
                loss,
                l_pol,
                l_kl,
                l_val,
                l_val_dec,
                l_val_after,
                val_dec_mae,
                val_after_mae,
                after_minus_dec,
                l_aux,
            ) = self._forward_loss_from_idx(rem_idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            self.optimizer.step()
            self.total_loss.add_(loss.detach())
            self.total_pol.add_(l_pol.detach())
            self.total_kl.add_(l_kl.detach())
            self.total_val.add_(l_val.detach())
            self.total_val_dec.add_(l_val_dec.detach())
            self.total_val_after.add_(l_val_after.detach())
            self.total_val_mae.add_(val_dec_mae.detach())
            self.total_val_after_mae.add_(val_after_mae.detach())
            self.total_after_minus_dec.add_(after_minus_dec.detach())
            self.total_aux.add_(l_aux.detach())
            n_batches += 1

        denom = max(1, n_batches)
        metrics: Dict[str, float] = {
            "loss": float(self.total_loss.item()) / denom,
            "policy": float(self.total_pol.item()) / denom,
            "kl": float(self.total_kl.item()) / denom,
            "value": float(self.total_val.item()) / denom,
            "val_mae": float(self.total_val_mae.item()) / denom,
            "aux": float(self.total_aux.item()) / denom,
        }
        if self.use_afterstate:
            metrics["val_dec"] = float(self.total_val_dec.item()) / denom
            metrics["val_after"] = float(self.total_val_after.item()) / denom
            metrics["val_dec_mae"] = float(self.total_val_mae.item()) / denom
            metrics["val_after_mae"] = float(self.total_val_after_mae.item()) / denom
            metrics["after_minus_dec"] = float(self.total_after_minus_dec.item()) / denom
        return metrics


def _compute_epoch_lr(base_lr: float, epoch_idx: int, total_epochs: int, warmup_epochs: int) -> float:
    """Exact match for LinearLR(0.1 -> 1.0, warmup) + CosineAnnealingLR(T_max=epochs-warmup)."""
    if warmup_epochs > 0 and epoch_idx < warmup_epochs:
        frac = float(epoch_idx) / float(warmup_epochs)
        return float(base_lr) * (0.1 + 0.9 * frac)
    t_max = max(1, total_epochs - warmup_epochs)
    t = max(0, epoch_idx - warmup_epochs)
    return 0.5 * float(base_lr) * (1.0 + math.cos(math.pi * min(t, t_max) / float(t_max)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train UafStandardNet on binary selfplay shards")
    ap.add_argument("--data", required=True, nargs="+", help="One or more directories/files of .bin selfplay shards")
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
    ap.add_argument("--afterstate", action="store_true", help="Enable M2 4-output afterstate_value_head dual-branch training (13 tokens)")
    ap.add_argument(
        "--afterstate-value-weight",
        type=float,
        default=0.5,
        help="Blend weight w_after strictly in (0, 1) inside total value_loss_weight",
    )
    ap.add_argument(
        "--afterstate-huber-beta",
        type=float,
        default=-1.0,
        help="Smooth-L1 beta for afterstate value mu (<0 inherits --value-huber-beta)",
    )
    ap.add_argument("--token-slice", type=int, choices=(0, 12, 13), default=0, help="0=auto from shard, or 12/13")
    ap.add_argument(
        "--aux-mode",
        choices=("auto", "residual", "absolute"),
        default="auto",
        help="Auxiliary target mode (auto: residual for 13-token, absolute for 12-token)",
    )
    ap.add_argument(
        "--npc-missing-prob",
        type=float,
        default=-1.0,
        help="Independent director/reporter mask prob during train (<0: auto 0.35 for 13-token, 0.0 for 12-token)",
    )
    ap.add_argument("--init-ckpt", default="", help="Optional warm-start checkpoint path (.pt)")
    ap.add_argument("--rl-finetune", action="store_true", help="Enable Tier-1 offline AWR + KL anchor RL fine-tuning")
    ap.add_argument("--awr-beta", type=float, default=1.0, help="AWR advantage temperature beta")
    ap.add_argument("--kl-coef", type=float, default=0.05, help="KL(pi_ref || pi_theta) anchor coefficient")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preload", choices=("auto", "gpu", "cpu"), default="auto", help="Tensor batching placement")
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto", help="CUDA mixed precision mode")
    ap.add_argument("--cuda-graph", choices=("auto", "on", "off"), default="auto", help="Capture training step in a CUDA Graph")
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
    token_slice_opt = args.token_slice if args.token_slice > 0 else None
    reader = UafSelfplayShardReader(
        data_dirs[0] if len(data_dirs) == 1 else data_dirs,
        token_slice=token_slice_opt,
        compute_hashes=True,
    )
    n = len(reader)
    if n < 16:
        raise SystemExit(f"Need at least 16 records, found {n}")

    num_tokens = reader.num_tokens
    shard_version = reader.shard_version
    shard_hashes = dict(reader.shard_hashes)
    resolved_aux_mode = resolve_aux_mode(num_tokens, args.aux_mode)
    if args.npc_missing_prob < 0.0:
        resolved_npc_prob = 0.35 if num_tokens == V2_NUM_TOKENS else 0.0
    else:
        resolved_npc_prob = float(args.npc_missing_prob)
    if not (0.0 <= resolved_npc_prob <= 1.0):
        raise ValueError(f"--npc-missing-prob must be in [0, 1], got {resolved_npc_prob}")
    if num_tokens < V2_NUM_TOKENS and resolved_npc_prob > 0.0:
        raise ValueError("--npc-missing-prob > 0 requires 13-token input (Token12 NPC slots 36..39).")
    use_afterstate = bool(args.afterstate)
    w_after = float(args.afterstate_value_weight)
    eff_after_beta = (
        float(args.value_huber_beta) if float(args.afterstate_huber_beta) < 0.0 else float(args.afterstate_huber_beta)
    )
    if use_afterstate:
        if num_tokens != V2_NUM_TOKENS:
            raise ValueError(f"--afterstate requires 13-token input, got num_tokens={num_tokens}.")
        if not (0.0 < w_after < 1.0):
            raise ValueError(f"--afterstate-value-weight must be strictly in (0, 1), got {w_after}.")
        if eff_after_beta <= 0.0:
            raise ValueError(
                f"--afterstate-huber-beta must be > 0 (or < 0 to inherit --value-huber-beta), got {args.afterstate_huber_beta}."
            )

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
        token_slice=num_tokens,
        aux_mode=resolved_aux_mode,
        include_aux_target=False,
    )
    val_loader = UafTensorBatcher(
        reader,
        val_idx,
        batch_size=max(args.batch_size, 4096),
        shuffle=False,
        drop_last=False,
        device=device,
        preload=args.preload,
        seed=args.seed + 1,
        token_slice=num_tokens,
        aux_mode=resolved_aux_mode,
        include_aux_target=False,
    )
    del reader

    base_model = UafStandardNet(
        value_hidden=args.value_hidden,
        num_tokens=num_tokens,
        has_afterstate=use_afterstate,
        aux_mode=resolved_aux_mode,
    ).to(device)
    ref_model: torch.nn.Module | None = None
    if args.rl_finetune:
        if not args.init_ckpt or not os.path.isfile(args.init_ckpt):
            raise SystemExit("--rl-finetune requires a valid --init-ckpt file for the frozen reference policy.")

    if args.init_ckpt:
        if not os.path.isfile(args.init_ckpt):
            raise SystemExit(f"--init-ckpt file not found: {args.init_ckpt}")
        init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        init_meta = validate_init_ckpt_compat(
            init_ck,
            target_num_tokens=num_tokens,
            target_aux_mode=resolved_aux_mode,
            target_has_afterstate=use_afterstate,
        )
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
            ref_arch_cfg = dict(init_meta["arch_config"])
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
    warmup_ep = max(0, min(int(args.warmup_epochs), max(0, args.epochs - 1)))

    want_cuda_graph = (
        args.cuda_graph != "off"
        and device.type == "cuda"
        and train_loader.on_gpu
        and scaler is None
        and not args.compile
        and train_loader.num_samples >= args.batch_size
    )

    lr_tensor: torch.Tensor | None = None
    if want_cuda_graph:
        init_lr = _compute_epoch_lr(args.lr, 0, args.epochs, warmup_ep)
        lr_tensor = torch.tensor(init_lr, dtype=torch.float32, device=device)
        optimizer = _make_adamw(base_model, lr=lr_tensor, weight_decay=args.weight_decay, device=device, capturable=True)
        scheduler = None
    else:
        optimizer = _make_adamw(base_model, lr=args.lr, weight_decay=args.weight_decay, device=device)
        if warmup_ep > 0:
            warm_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_ep
            )
            cos_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - warmup_ep)
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warm_sched, cos_sched], milestones=[warmup_ep]
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    aug_gen = torch.Generator(device=device)
    aug_gen.manual_seed(int(args.seed) + 10007)

    graph_runner: CudaGraphTrainRunner | None = None
    if want_cuda_graph:
        try:
            graph_runner = CudaGraphTrainRunner(
                model,
                train_loader,
                optimizer,
                device,
                amp_dtype=amp_dtype,
                ref_model=ref_model,
                awr_beta=args.awr_beta,
                kl_coef=args.kl_coef,
                value_loss_weight=args.value_loss_weight,
                root_q_alpha=args.root_q_alpha,
                value_huber_beta=args.value_huber_beta,
                aux_mode=resolved_aux_mode,
                npc_missing_prob=resolved_npc_prob,
                aug_generator=aug_gen,
                has_afterstate=use_afterstate,
                afterstate_value_weight=w_after,
                afterstate_huber_beta=args.afterstate_huber_beta,
            )
        except Exception as exc:
            if args.cuda_graph == "on":
                raise
            print(f"Warning: CUDA Graph capture failed ({exc}); falling back to eager training.")
            graph_runner = None

    amp_label = str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "fp32"
    residency = "gpu-vram" if train_loader.on_gpu else "cpu-pinned"
    load_s = time.perf_counter() - t_start
    mode_str = f"rl-awr(beta={args.awr_beta},kl={args.kl_coef})" if ref_model is not None else "supervised"
    after_label = f"True(w={w_after},beta={eff_after_beta})" if use_afterstate else "False"
    print(
        f"Model UafStandardNet(tokens={num_tokens}, aux={resolved_aux_mode}, after={after_label}, vh={args.value_hidden}) "
        f"params={count_parameters(base_model):,}, mode={mode_str}, device={device}, amp={amp_label}, "
        f"cuda_graph={graph_runner is not None}, shard_v={shard_version}, npc_miss_p={resolved_npc_prob:.2f}, "
        f"data={residency} ({(train_loader.total_bytes + val_loader.total_bytes) / (1024**2):.1f} MB, "
        f"loaded in {load_s:.2f}s), has_root_q={has_root_q_pct:.1f}%, train={train_loader.num_samples}, "
        f"val={val_loader.num_samples}, bs={args.batch_size}, lr={args.lr}, warmup={warmup_ep}, "
        f"val_w={args.value_loss_weight}, root_q_alpha={args.root_q_alpha}, huber_beta={args.value_huber_beta}, "
        f"fused_adamw={bool(optimizer.defaults.get('fused', False))}"
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_val = math.inf

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        if lr_tensor is not None:
            lr_tensor.fill_(_compute_epoch_lr(args.lr, epoch - 1, args.epochs, warmup_ep))
        if graph_runner is not None:
            tr = graph_runner.run_epoch()
        else:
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
                aux_mode=resolved_aux_mode,
                npc_missing_prob=resolved_npc_prob,
                force_npc_mask=False,
                aug_generator=aug_gen,
                has_afterstate=use_afterstate,
                afterstate_value_weight=w_after,
                afterstate_huber_beta=args.afterstate_huber_beta,
            )
        va_full = run_epoch(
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
            aux_mode=resolved_aux_mode,
            npc_missing_prob=0.0,
            force_npc_mask=False,
            has_afterstate=use_afterstate,
            afterstate_value_weight=w_after,
            afterstate_huber_beta=args.afterstate_huber_beta,
        )
        va_sim: Dict[str, float] | None = None
        if num_tokens == V2_NUM_TOKENS:
            va_sim = run_epoch(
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
                aux_mode=resolved_aux_mode,
                npc_missing_prob=0.0,
                force_npc_mask=True,
                has_afterstate=use_afterstate,
                afterstate_value_weight=w_after,
                afterstate_huber_beta=args.afterstate_huber_beta,
            )
        if scheduler is not None:
            scheduler.step()
        ep_dt = time.perf_counter() - ep_t0
        sps = train_loader.num_samples / max(1e-6, ep_dt)
        tr_kl_s = f", kl={tr['kl']:.4f}" if ref_model is not None else ""
        va_kl_s = f", kl={va_full['kl']:.4f}" if ref_model is not None else ""

        def _fmt_mae(d: Dict[str, float]) -> str:
            if use_afterstate:
                return (
                    f"dec_mae={d['val_dec_mae']:.4f}, after_mae={d['val_after_mae']:.4f}, "
                    f"after_minus_dec={d['after_minus_dec']:+.4f}"
                )
            return f"mae={d['val_mae']:.4f}"

        msg = (
            f"[Epoch {epoch:02d}/{args.epochs:02d}] "
            f"train_loss={tr['loss']:.4f} (pol={tr['policy']:.4f}{tr_kl_s}, val={tr['value']:.4f}, {_fmt_mae(tr)}, aux={tr['aux']:.4f}) | "
            f"val_full_known={va_full['loss']:.4f} (pol={va_full['policy']:.4f}{va_kl_s}, val={va_full['value']:.4f}, {_fmt_mae(va_full)}, aux={va_full['aux']:.4f})"
        )
        if va_sim is not None:
            msg += (
                f" | val_sim_missing={va_sim['loss']:.4f} (pol={va_sim['policy']:.4f}, "
                f"val={va_sim['value']:.4f}, {_fmt_mae(va_sim)}, aux={va_sim['aux']:.4f})"
            )
        msg += f" | {ep_dt:.2f}s ({sps:,.0f} rec/s)"
        print(msg)
        if va_full["loss"] < best_val:
            best_val = va_full["loss"]
            ckpt_payload: Dict[str, Any] = {
                "model": base_model.state_dict(),
                "val_loss": best_val,
                "val_full_known": dict(va_full),
                "epoch": epoch,
                "arch_config": base_model.config_dict(),
                "num_tokens": num_tokens,
                "has_afterstate": use_afterstate,
                "aux_mode": resolved_aux_mode,
                "shard_version": shard_version,
                "shard_hashes": shard_hashes,
                "token_slice": num_tokens,
                "npc_missing_prob": resolved_npc_prob,
            }
            if use_afterstate:
                ckpt_payload["afterstate_value_weight"] = w_after
                ckpt_payload["afterstate_huber_beta"] = eff_after_beta
            if va_sim is not None:
                ckpt_payload["val_sim_missing"] = dict(va_sim)
            torch.save(ckpt_payload, args.out)
            print(f"  -> saved best checkpoint to {args.out}")

    print(f"Training completed in {time.perf_counter() - t_start:.2f}s (best_val={best_val:.4f})")


if __name__ == "__main__":
    main()
