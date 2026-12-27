"""Core SlotNet trainer, blind KPI evaluator, FP32 dynamic-batch ONNX exporter & smoke test.

Architecture (Vision Pipeline v2.2, Section 3.3):
- Input: ``images`` ``float32[B, 3, 96, 96]`` RGB in ``[0, 1]`` (cropped with asymmetric
  envelope ``SLOT_ENVELOPE_OFFSET = (-50, -54, +58, +54)``).
- Backbone: 4-stage Depthwise-Separable ConvNet -> ``12x12`` spatial feature map (stride 8).
- **Local ROI Partitioned Pooling (NO single GAP)**:
  - ``occupied_logits``    ``[B, 2]``   : global avg + max pooled features
  - ``entity_type_logits`` ``[B, 10]``  : top-left badge ROI (``0:6, 0:6``) + global avg
  - ``rainbow_logits``     ``[B, 2]``   : outer-ring annulus mask on ``12x12`` (avg + max)
  - ``bond_logits``        ``[B, 6]``   : bottom strip ROI (``8:12, 1:11``) (avg + max)
  - ``hint_logits``        ``[B, 2]``   : top-right hint ROI (``0:6, 6:12``) (avg + max)

Loss & Masking (strictly FP32):
- ``entity_type``, ``rainbow``, ``bond``, ``hint`` masked when ``occupied == 0``.
- ``rainbow`` uses ``pos_weight = 2.0`` (class weights ``[1.0, 2.0]``) and masks NPCs (``>= 7``).
- ``bond`` preserves ``director (7)`` and ``reporter (8)`` real bond bars; only masks
  ``rival_npc (9)``.

Anti-Overfitting Augmentations:
- Strong center portrait circle (``radius = 0.55 * R``) occlusion / color jitter / noise
  replacement so the model relies on badge, outer ring, ``!``, and bond bar rather than
  memorizing specific support-card hair or clothing.
- Random shift ``+-4px``, scale ``0.94..1.06``, brightness/contrast/gamma jitter, random
  local radial highlight (simulating rainbow breathing flash frames), and random edge/corner
  Cutout (``5%..12%`` simulating future scenario stickers).

Usage:
    # Smoke test (RTX 5080 + FP32 ONNX export to .gemini/vision_data/slot_net_smoke/ ONLY)
    .gemini\\venv_train\\python.exe training/vision/train_slot_net.py --smoke-test

    # Real training on labeled runs (strict run-level split)
    .gemini\\venv_train\\python.exe training/vision/train_slot_net.py \\
        --labels .gemini/vision_data/slots/uaf/labels.json --val-frac 0.25 --epochs 35

    # Blind test evaluation on held-out runs
    .gemini\\venv_train\\python.exe training/vision/train_slot_net.py \\
        --eval-blind .gemini/vision_data/slots/uaf/labels.json --val-runs run_04,run_05 \\
        --onnx models/vision/core_slot_net.onnx
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SMOKE_DIR = REPO_ROOT / ".gemini" / "vision_data" / "slot_net_smoke"
DEFAULT_CKPT_DIR = REPO_ROOT / ".gemini" / "vision_data" / "slot_net_ckpts"
DEFAULT_ONNX_OUT = REPO_ROOT / "models" / "vision" / "core_slot_net.onnx"


def _load_slot_net_module() -> Any:
    name = "_uma_core_slot_net"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO_ROOT / "client" / "vision" / "core" / "slot_net.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_sn = _load_slot_net_module()
ENTITY_TYPES: tuple[str, ...] = _sn.ENTITY_TYPES
ENTITY_TYPE_TO_ID: dict[str, int] = _sn.ENTITY_TYPE_TO_ID
NPC_ENTITY_TYPES: frozenset[str] = _sn.NPC_ENTITY_TYPES
SLOT_INPUT_SIZE: int = _sn.SLOT_INPUT_SIZE
SLOT_OUTPUT_NAMES: tuple[str, ...] = _sn.SLOT_OUTPUT_NAMES
RIVAL_NPC_ID: int = ENTITY_TYPE_TO_ID["rival_npc"]
DIRECTOR_ID: int = ENTITY_TYPE_TO_ID["director"]
REPORTER_ID: int = ENTITY_TYPE_TO_ID["reporter"]


# --------------------------------------------------------------------------------------
# Model: 4-stage Depthwise-Separable ConvNet (12x12) + 5 local ROI pooled heads
# --------------------------------------------------------------------------------------


class _DSBlock(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(c_in, c_in, kernel_size=3, stride=stride, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )


def _make_outer_ring_mask(size: int = 12) -> torch.Tensor:
    """Create a ``[1, 1, 12, 12]`` outer-ring annulus mask excluding center portrait & corners."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy = (size - 1) * 0.5
    cx = (size - 1) * 0.48
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = ((dist >= 3.3) & (dist <= 5.8)).astype(np.float32)
    return torch.from_numpy(mask[None, None, :, :])


class _HeadMLP(nn.Sequential):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.15):
        super().__init__(
            nn.Linear(in_dim, hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden, out_dim),
        )


class CoreSlotNetModel(nn.Module):
    """Lightweight ~1.1 MB FP32 multi-head slot detector with local ROI partitioned pooling."""

    def __init__(self, num_entity_types: int = len(ENTITY_TYPES), width: int = 224, dropout: float = 0.15):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            _DSBlock(32, 32, stride=1),
        )  # 48x48
        self.stage2 = nn.Sequential(
            _DSBlock(32, 64, stride=2),
            _DSBlock(64, 64, stride=1),
        )  # 24x24
        self.stage3 = nn.Sequential(
            _DSBlock(64, 128, stride=2),
            _DSBlock(128, 128, stride=1),
        )  # 12x12
        self.stage4 = nn.Sequential(
            _DSBlock(128, width, stride=1),
            _DSBlock(width, width, stride=1),
        )  # 12x12

        ring = _make_outer_ring_mask(12)
        self.register_buffer("ring_mask", ring)
        self.register_buffer("ring_area", ring.sum().clamp(min=1.0))

        self.occ_head = _HeadMLP(width * 2, 64, 2, dropout=dropout)
        self.ent_head = _HeadMLP(width * 3, 128, num_entity_types, dropout=dropout)
        self.rbw_head = _HeadMLP(width * 2, 64, 2, dropout=dropout)
        self.bnd_head = _HeadMLP(width * 2, 64, 6, dropout=dropout)
        self.hnt_head = _HeadMLP(width * 2, 64, 2, dropout=dropout)

    @staticmethod
    def _avg_max(x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        return torch.cat([avg, mx], dim=1)

    def forward(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.stage4(self.stage3(self.stage2(self.stage1(images))))  # [B, C, 12, 12]

        g_avg = f.mean(dim=(2, 3))
        g_max = f.amax(dim=(2, 3))
        occ_feat = torch.cat([g_avg, g_max], dim=1)

        # Top-left badge ROI (y=0:6, x=0:6) + global avg
        tl = f[:, :, 0:6, 0:6]
        ent_feat = torch.cat([self._avg_max(tl), g_avg], dim=1)

        # Outer ring annulus mask on 12x12 (avoid dynamic boolean indexing for clean ONNX)
        ring_avg = (f * self.ring_mask).sum(dim=(2, 3)) / self.ring_area
        ring_masked_max = (f * self.ring_mask + (-1e4) * (1.0 - self.ring_mask)).amax(dim=(2, 3))
        rbw_feat = torch.cat([ring_avg, ring_masked_max], dim=1)

        # Bottom bond bar ROI (y=8:12, x=1:11)
        bot = f[:, :, 8:12, 1:11]
        bnd_feat = self._avg_max(bot)

        # Top-right red "!" hint ROI (y=0:6, x=6:12)
        tr = f[:, :, 0:6, 6:12]
        hnt_feat = self._avg_max(tr)

        return (
            self.occ_head(occ_feat),
            self.ent_head(ent_feat),
            self.rbw_head(rbw_feat),
            self.bnd_head(bnd_feat),
            self.hnt_head(hnt_feat),
        )


# --------------------------------------------------------------------------------------
# Multi-task masked loss (FP32)
# --------------------------------------------------------------------------------------


def compute_slot_loss(
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    occupied: torch.Tensor,
    entity_type: torch.Tensor,
    has_rainbow: torch.Tensor,
    bond_level: torch.Tensor,
    has_hint: torch.Tensor,
    rainbow_pos_weight: float = 2.0,
    return_parts: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    occ_l, ent_l, rbw_l, bnd_l, hnt_l = [t.float() for t in outputs]
    device = occ_l.device

    loss_occ = F.cross_entropy(occ_l, occupied)
    zero = occ_l.sum() * 0.0

    occ_mask = occupied == 1
    if occ_mask.any():
        loss_ent = F.cross_entropy(ent_l[occ_mask], entity_type[occ_mask])
        loss_hnt = F.cross_entropy(hnt_l[occ_mask], has_hint[occ_mask])
    else:
        loss_ent = zero
        loss_hnt = zero

    # Rainbow: weighted [1.0, 2.0] and masked on NPCs (entity_type >= 7)
    rbw_mask = occ_mask & (entity_type >= 0) & (entity_type < 7)
    if rbw_mask.any():
        w_rbw = torch.tensor([1.0, float(rainbow_pos_weight)], device=device, dtype=torch.float32)
        loss_rbw = F.cross_entropy(rbw_l[rbw_mask], has_rainbow[rbw_mask], weight=w_rbw)
    else:
        loss_rbw = zero

    # Bond: keep director (7) and reporter (8) real bond loss; ONLY mask rival_npc (9)
    bnd_mask = occ_mask & (entity_type >= 0) & (entity_type != RIVAL_NPC_ID) & (bond_level >= 0)
    if bnd_mask.any():
        loss_bnd = F.cross_entropy(bnd_l[bnd_mask], bond_level[bnd_mask])
    else:
        loss_bnd = zero

    total = loss_occ + 1.2 * loss_ent + 1.5 * loss_rbw + 1.0 * loss_bnd + 1.0 * loss_hnt
    if not return_parts:
        return total, {}
    parts = {
        "total": float(total.detach().cpu()),
        "occ": float(loss_occ.detach().cpu()),
        "ent": float(loss_ent.detach().cpu()),
        "rbw": float(loss_rbw.detach().cpu()),
        "bnd": float(loss_bnd.detach().cpu()),
        "hnt": float(loss_hnt.detach().cpu()),
    }
    return total, parts


# --------------------------------------------------------------------------------------
# Anti-overfitting augmentations (center circle 0.55R occlusion, flash, cutout)
# --------------------------------------------------------------------------------------


def _center_circle_mask(h: int, w: int, ratio: float = 0.55) -> np.ndarray:
    """Boolean mask for inner portrait core (``0.55 * R``) centered on the asymmetric 96x96 crop."""
    # Asymmetric envelope (-50, -54, +58, +54) places portrait center at (50/108, 54/108) of crop.
    cx = (50.0 / 108.0) * (w - 1)
    cy = (54.0 / 108.0) * (h - 1)
    portrait_r = (42.0 / 108.0) * min(h, w)
    r_occ = portrait_r * float(ratio)
    yy, xx = np.ogrid[:h, :w]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_occ * r_occ)


def augment_slot_crop(
    crop_96: np.ndarray,
    rng: np.random.Generator,
    *,
    is_rainbow: bool = False,
    center_occlude_prob: float = 0.90,
) -> np.ndarray:
    """Apply cross-deck & cross-scenario anti-overfitting augmentations to a ``96x96`` RGB crop."""
    img = np.asarray(crop_96, dtype=np.uint8).copy()
    h, w = img.shape[:2]

    # 1. Center portrait circle (0.55 * R) strong occlusion / color-jitter / patch-replace
    if rng.random() < center_occlude_prob:
        mask = _center_circle_mask(h, w, ratio=0.55)
        mode = float(rng.random())
        if mode < 0.40:
            # Solid random color fill (destroys hair/clothes shortcut completely)
            col = rng.integers(0, 256, size=(3,), dtype=np.uint8)
            img[mask] = col
        elif mode < 0.72:
            # Random noise patch replacement
            noise = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            img[mask] = noise[mask]
        else:
            # Aggressive hue/brightness/contrast scramble inside center circle
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            hsv_h = (hsv[:, :, 0].astype(np.int32) + int(rng.integers(30, 150))) % 180
            hsv_s = np.clip(hsv[:, :, 1].astype(np.float32) * float(rng.uniform(0.15, 1.8)), 0, 255)
            hsv_v = np.clip(hsv[:, :, 2].astype(np.float32) * float(rng.uniform(0.3, 1.7)), 0, 255)
            hsv[:, :, 0] = np.where(mask, hsv_h, hsv[:, :, 0]).astype(np.uint8)
            hsv[:, :, 1] = np.where(mask, hsv_s, hsv[:, :, 1]).astype(np.uint8)
            hsv[:, :, 2] = np.where(mask, hsv_v, hsv[:, :, 2]).astype(np.uint8)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # 2. Random shift +-4px & random scale 0.94..1.06
    scale = float(rng.uniform(0.94, 1.06))
    dx = float(rng.uniform(-4.0, 4.0))
    dy = float(rng.uniform(-4.0, 4.0))
    M = np.array(
        [
            [scale, 0.0, (1.0 - scale) * (w * 0.5) + dx],
            [0.0, scale, (1.0 - scale) * (h * 0.5) + dy],
        ],
        dtype=np.float32,
    )
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 3. Brightness / contrast / gamma jitter
    f = img.astype(np.float32) / 255.0
    alpha = float(rng.uniform(0.82, 1.18))
    beta = float(rng.uniform(-0.08, 0.08))
    gamma = float(rng.uniform(0.82, 1.22))
    f = np.power(np.clip(f * alpha + beta, 0.0, 1.0), gamma)

    # 4. Random local radial highlight (simulating rainbow breathing flash frames)
    flash_prob = 0.55 if is_rainbow else 0.25
    if rng.random() < flash_prob:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        fx = float(rng.uniform(0.15, 0.85)) * w
        fy = float(rng.uniform(0.15, 0.85)) * h
        rad = float(rng.uniform(0.18, 0.48)) * min(h, w)
        strength = float(rng.uniform(0.20, 0.65))
        glow = np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / max(1.0, 2.0 * rad * rad))
        f = np.clip(f + strength * glow[:, :, None], 0.0, 1.0)

    # 5. Edge/corner Cutout (5%..12% of patch area, simulating future scenario stickers)
    if rng.random() < 0.45:
        area_frac = float(rng.uniform(0.05, 0.12))
        side = int(round(math.sqrt(area_frac * h * w)))
        cw = max(6, min(w // 2, int(round(side * float(rng.uniform(0.75, 1.35))))))
        ch = max(6, min(h // 2, int(round(area_frac * h * w / max(1, cw)))))
        corner = int(rng.integers(0, 4))
        if corner == 0:
            x0, y0 = 0, 0
        elif corner == 1:
            x0, y0 = w - cw, 0
        elif corner == 2:
            x0, y0 = 0, h - ch
        else:
            x0, y0 = w - cw, h - ch
        val = float(rng.uniform(0.0, 1.0))
        f[y0 : y0 + ch, x0 : x0 + cw] = val

    return np.clip(f * 255.0, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------------------
# Run-level train/val splitting (zero frame leakage)
# --------------------------------------------------------------------------------------


def split_by_run_id(
    records: Sequence[dict[str, Any]],
    *,
    val_runs: Sequence[str] | None = None,
    val_frac: float = 0.25,
    seed: int = 42,
    allow_single_run: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Split slot records strictly by ``run_id`` so no run leaks across train and val."""
    run_ids = sorted({str(r.get("run_id") or "default") for r in records})
    if not run_ids:
        return ([], [], [], [])
    if val_runs:
        val_set = {str(r).strip() for r in val_runs if str(r).strip()}
        train_run_ids = [r for r in run_ids if r not in val_set]
        val_run_ids = [r for r in run_ids if r in val_set]
    elif len(run_ids) < 2:
        if not allow_single_run:
            raise ValueError(
                f"Only 1 run_id ({run_ids[0]!r}) found; refusing per-frame random split to prevent leakage. "
                "Collect >= 2 runs or pass --allow-single-run for smoke testing."
            )
        train_run_ids = list(run_ids)
        val_run_ids = list(run_ids)
    else:
        rng = np.random.default_rng(seed)
        perm = [run_ids[int(i)] for i in rng.permutation(len(run_ids))]
        n_val = max(1, min(len(perm) - 1, int(round(len(perm) * float(val_frac)))))
        val_set = set(perm[:n_val])
        val_run_ids = sorted(val_set)
        train_run_ids = sorted(r for r in run_ids if r not in val_set)

    val_set = set(val_run_ids)
    tr_set = set(train_run_ids)
    train_recs = [r for r in records if str(r.get("run_id") or "default") in tr_set]
    val_recs = [r for r in records if str(r.get("run_id") or "default") in val_set]
    return (train_recs, val_recs, train_run_ids, val_run_ids)


# --------------------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------------------


def load_labels_file(labels_path: Path) -> tuple[list[dict[str, Any]], Path]:
    path = Path(labels_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        records = list(data.get("records") or data.get("samples") or [])
    elif isinstance(data, list):
        records = list(data)
    else:
        raise ValueError(f"unsupported labels JSON structure in {path}")
    return records, path.parent


def _parse_record_targets(rec: dict[str, Any]) -> tuple[int, int, int, int, int, bool]:
    occ = 1 if bool(rec.get("occupied", False)) else 0
    ent_name = str(rec.get("entity_type") or "")
    ent_id = ENTITY_TYPE_TO_ID.get(ent_name, -1)
    if occ == 1 and ent_id < 0:
        # Infer from legacy card_type/npc_role keys if present
        role = rec.get("npc_role") or rec.get("card_type") or "rival_npc"
        ent_id = ENTITY_TYPE_TO_ID.get(str(role), RIVAL_NPC_ID)
    rbw = 1 if bool(rec.get("has_rainbow", False)) and 0 <= ent_id < 7 else 0
    bnd = int(rec.get("bond_level", rec.get("bond_bars", 0)) or 0)
    bnd = max(0, min(5, bnd))
    if ent_id == RIVAL_NPC_ID:
        bnd = 0
    hnt = 1 if bool(rec.get("has_hint", False)) else 0
    is_flash = bool(rec.get("is_hard_flash", False))
    return (occ, ent_id if occ else 0, rbw if occ else 0, bnd if occ else 0, hnt if occ else 0, is_flash)


class SlotDataset(Dataset):
    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        root_dir: Path,
        augment: bool = False,
        seed: int = 0,
        preload: bool = True,
    ):
        self.records = list(records)
        self.root_dir = Path(root_dir)
        self.augment = bool(augment)
        self.base_seed = int(seed)
        self._targets = [_parse_record_targets(rec) for rec in self.records]
        self._images: list[np.ndarray] | None = None
        if preload and self.records:
            imgs: list[np.ndarray] = []
            for rec in self.records:
                img_ref = str(rec["image"])
                img_path = Path(img_ref) if Path(img_ref).is_absolute() else (self.root_dir / img_ref)
                with Image.open(img_path) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if arr.shape[0] != SLOT_INPUT_SIZE or arr.shape[1] != SLOT_INPUT_SIZE:
                    arr = cv2.resize(arr, (SLOT_INPUT_SIZE, SLOT_INPUT_SIZE), interpolation=cv2.INTER_AREA)
                imgs.append(arr)
            self._images = imgs

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int, int, int, int, bool]:
        if self._images is not None:
            arr = self._images[idx]
        else:
            rec = self.records[idx]
            img_ref = str(rec["image"])
            img_path = Path(img_ref) if Path(img_ref).is_absolute() else (self.root_dir / img_ref)
            with Image.open(img_path) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            if arr.shape[0] != SLOT_INPUT_SIZE or arr.shape[1] != SLOT_INPUT_SIZE:
                arr = cv2.resize(arr, (SLOT_INPUT_SIZE, SLOT_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        occ, ent, rbw, bnd, hnt, is_flash = self._targets[idx]
        if self.augment:
            rng = np.random.default_rng()
            arr = augment_slot_crop(arr, rng, is_rainbow=(rbw == 1))
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32) / 255.0)
        return x, occ, ent, rbw, bnd, hnt, is_flash


class SyntheticSlotDataset(Dataset):
    """Tiny synthetic slot generator used strictly for ``--smoke-test`` pipeline verification."""

    def __init__(self, count: int, seed: int = 42, augment: bool = False):
        rng = np.random.default_rng(seed)
        self.images = np.zeros((count, SLOT_INPUT_SIZE, SLOT_INPUT_SIZE, 3), dtype=np.uint8)
        self.targets: list[tuple[int, int, int, int, int, bool]] = []
        badge_colors = [
            (30, 150, 245),   # speed
            (235, 70, 70),    # stamina
            (240, 175, 40),   # power
            (235, 90, 165),   # guts
            (70, 195, 110),   # wit
            (130, 210, 150),  # friend
            (170, 115, 220),  # group
            (70, 130, 190),   # director
            (180, 150, 95),   # reporter
            (145, 145, 155),  # rival_npc
        ]
        for i in range(count):
            img = np.full((SLOT_INPUT_SIZE, SLOT_INPUT_SIZE, 3), rng.integers(90, 170, size=3), dtype=np.uint8)
            occ = 0 if (i % 7 == 0) else 1
            if occ == 0:
                self.images[i] = img
                self.targets.append((0, 0, 0, 0, 0, False))
                continue
            ent = int(rng.integers(0, len(ENTITY_TYPES)))
            rbw = int(rng.random() < 0.35) if ent < 7 else 0
            is_flash = bool(rbw == 1 and rng.random() < 0.30)
            bnd = 0 if ent == RIVAL_NPC_ID else int(rng.integers(0, 6))
            hnt = int(rng.random() < 0.25)
            # Outer rainbow ring
            if rbw:
                col = (245, 245, 250) if is_flash else (255, 215, 80)
                cv2.circle(img, (44, 48), 38, col, thickness=5)
            # Inner portrait circle (random color per sample)
            cv2.circle(img, (44, 48), 30, tuple(int(v) for v in rng.integers(40, 230, size=3)), thickness=-1)
            # Top-left badge
            cv2.rectangle(img, (4, 4), (30, 30), badge_colors[ent], thickness=-1)
            # Top-right red "!" hint
            if hnt:
                cv2.rectangle(img, (68, 4), (90, 28), (235, 40, 55), thickness=-1)
            # Bottom bond strip (keep director/reporter real bars)
            if ent != RIVAL_NPC_ID:
                cv2.rectangle(img, (10, 76), (82, 88), (70, 70, 80), thickness=-1)
                if bnd == 5:
                    cv2.rectangle(img, (12, 78), (80, 86), (255, 210, 45), thickness=-1)
                elif bnd > 0:
                    w_fill = int(round(68 * bnd / 5.0))
                    cv2.rectangle(img, (12, 78), (12 + w_fill, 86), (70, 190, 245), thickness=-1)
            self.images[i] = img
            self.targets.append((occ, ent, rbw, bnd, hnt, is_flash))
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int, int, int, int, bool]:
        arr = self.images[idx]
        occ, ent, rbw, bnd, hnt, is_flash = self.targets[idx]
        if self.augment:
            arr = augment_slot_crop(arr, np.random.default_rng(), is_rainbow=(rbw == 1))
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32) / 255.0)
        return x, occ, ent, rbw, bnd, hnt, is_flash


# --------------------------------------------------------------------------------------
# Metrics & blind evaluation (all 4 KPIs)
# --------------------------------------------------------------------------------------


def _kpi_dict_from_preds(
    preds: Sequence[tuple[int, int, int, int, int]],
    targets: Sequence[tuple[int, int, int, int, int, bool]],
) -> dict[str, Any]:
    occ_ok = occ_n = 0
    ent_ok = ent_n = 0
    rbw_ok = rbw_n = 0
    rbw_tp = rbw_pos = 0
    flash_tp = flash_n = 0
    bnd_ok = bnd_n = 0
    npc_bnd_ok = npc_bnd_n = 0
    hnt_ok = hnt_n = 0

    for (p_occ, p_ent, p_rbw, p_bnd, p_hnt), (t_occ, t_ent, t_rbw, t_bnd, t_hnt, is_flash) in zip(preds, targets):
        occ_n += 1
        occ_ok += int(p_occ == t_occ)
        if t_occ == 1:
            ent_n += 1
            ent_ok += int(p_ent == t_ent)
            hnt_n += 1
            hnt_ok += int(p_hnt == t_hnt)
            if t_ent < 7:
                rbw_n += 1
                rbw_ok += int(p_rbw == t_rbw)
                if t_rbw == 1:
                    rbw_pos += 1
                    rbw_tp += int(p_rbw == 1)
                if is_flash and t_rbw == 1:
                    flash_n += 1
                    flash_tp += int(p_rbw == 1)
            if t_ent != RIVAL_NPC_ID:
                bnd_n += 1
                bnd_ok += int(p_bnd == t_bnd)
                if t_ent in (DIRECTOR_ID, REPORTER_ID):
                    npc_bnd_n += 1
                    npc_bnd_ok += int(p_bnd == t_bnd)

    def _pct(ok: int, n: int) -> float | None:
        return round(100.0 * ok / n, 2) if n > 0 else None

    return {
        "occupied_acc": _pct(occ_ok, occ_n),
        "entity_acc": _pct(ent_ok, ent_n),
        "rainbow_acc": _pct(rbw_ok, rbw_n),
        "rainbow_recall": _pct(rbw_tp, rbw_pos),
        "hard_flash_recall": _pct(flash_tp, flash_n),
        "bond_acc": _pct(bnd_ok, bnd_n),
        "dir_rep_bond_acc": _pct(npc_bnd_ok, npc_bnd_n),
        "hint_acc": _pct(hnt_ok, hnt_n),
        "counts": {"total": occ_n, "occ": ent_n, "rbw": rbw_n, "flash": flash_n, "bnd": bnd_n, "dir_rep": npc_bnd_n},
    }


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    preds: list[tuple[int, int, int, int, int]] = []
    targets: list[tuple[int, int, int, int, int, bool]] = []
    for xs, occ, ent, rbw, bnd, hnt, is_flash in loader:
        xs = xs.to(device, non_blocking=True)
        occ_l, ent_l, rbw_l, bnd_l, hnt_l = model(xs)
        po = occ_l.argmax(dim=1).cpu().tolist()
        pe = ent_l.argmax(dim=1).cpu().tolist()
        pr = rbw_l.argmax(dim=1).cpu().tolist()
        pb = bnd_l.argmax(dim=1).cpu().tolist()
        ph = hnt_l.argmax(dim=1).cpu().tolist()
        for i in range(len(po)):
            preds.append((int(po[i]), int(pe[i]), int(pr[i]), int(pb[i]), int(ph[i])))
            targets.append((int(occ[i]), int(ent[i]), int(rbw[i]), int(bnd[i]), int(hnt[i]), bool(is_flash[i])))
    return _kpi_dict_from_preds(preds, targets)


def eval_blind_onnx(onnx_path: Path, labels_path: Path, val_runs: Sequence[str] | None = None) -> dict[str, Any]:
    records, root_dir = load_labels_file(labels_path)
    if val_runs:
        vset = {str(r).strip() for r in val_runs if str(r).strip()}
        records = [r for r in records if str(r.get("run_id") or "default") in vset]
    net = _sn.CoreSlotNet(model_path=onnx_path)
    if not net.available:
        raise RuntimeError(net.load_error or f"cannot load {onnx_path}")
    crops: list[np.ndarray] = []
    targets: list[tuple[int, int, int, int, int, bool]] = []
    for rec in records:
        p = Path(str(rec["image"]))
        img_path = p if p.is_absolute() else (root_dir / p)
        arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        if arr.shape[0] != SLOT_INPUT_SIZE or arr.shape[1] != SLOT_INPUT_SIZE:
            arr = cv2.resize(arr, (SLOT_INPUT_SIZE, SLOT_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        crops.append(arr)
        targets.append(_parse_record_targets(rec))
    preds: list[tuple[int, int, int, int, int]] = []
    bs = 32
    for i in range(0, len(crops), bs):
        out = net.predict_batch(crops[i : i + bs])
        for p in out:
            if not p.occupied:
                preds.append((0, -1, -1, -1, -1))
            else:
                ent_id = ENTITY_TYPE_TO_ID.get(p.entity_type or "", -1)
                preds.append((1, ent_id, int(p.has_rainbow), int(p.bond_bars), int(p.has_hint)))
    return _kpi_dict_from_preds(preds, targets)


# --------------------------------------------------------------------------------------
# FP32 ONNX export + parity & latency verification
# --------------------------------------------------------------------------------------


def export_slot_onnx(model: nn.Module, out_path: Path, opset: int = 17) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu().float()
    dummy = torch.zeros(2, 3, SLOT_INPUT_SIZE, SLOT_INPUT_SIZE, dtype=torch.float32)
    dynamic_axes: dict[str, dict[int, str]] = {"images": {0: "batch"}}
    for name in SLOT_OUTPUT_NAMES:
        dynamic_axes[name] = {0: "batch"}
    kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["images"],
        "output_names": list(SLOT_OUTPUT_NAMES),
        "dynamic_axes": dynamic_axes,
    }
    try:
        torch.onnx.export(model_cpu, (dummy,), str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, (dummy,), str(out_path), **kwargs)
    return out_path


def verify_and_benchmark_slot_onnx(model: nn.Module, onnx_path: Path) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    model_cpu = model.eval().cpu().float()
    rng = np.random.default_rng(7)
    max_diffs: dict[int, float] = {}
    lat_ms: dict[int, dict[str, float]] = {}

    for bs in (1, 5):
        x = rng.random((bs, 3, SLOT_INPUT_SIZE, SLOT_INPUT_SIZE), dtype=np.float32)
        with torch.no_grad():
            pt_outs = [t.numpy() for t in model_cpu(torch.from_numpy(x))]
        ort_outs = sess.run(list(SLOT_OUTPUT_NAMES), {"images": x})
        worst = 0.0
        for p, o in zip(pt_outs, ort_outs):
            assert p.shape == o.shape, f"shape mismatch {p.shape} vs {o.shape}"
            worst = max(worst, float(np.max(np.abs(p - o))))
        max_diffs[bs] = round(worst, 8)

        for _ in range(10):
            sess.run(list(SLOT_OUTPUT_NAMES), {"images": x})
        times: list[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            sess.run(list(SLOT_OUTPUT_NAMES), {"images": x})
            times.append((time.perf_counter() - t0) * 1000.0)
        lat_ms[bs] = {
            "avg": round(float(np.mean(times)), 3),
            "p95": round(float(np.percentile(times, 95)), 3),
        }

    size_bytes = onnx_path.stat().st_size
    return {
        "onnx_path": str(onnx_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "max_abs_diff": max_diffs,
        "cpu_ort_ms": lat_ms,
    }


# --------------------------------------------------------------------------------------
# Training entrypoints
# --------------------------------------------------------------------------------------


def _train_loop(
    model: CoreSlotNetModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    ckpt_path: Path | None = None,
    rainbow_pos_weight: float = 2.0,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_score = -1.0
    best_kpi: dict[str, Any] = {}
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        n_steps = 0
        for xs, occ, ent, rbw, bnd, hnt, _is_flash in train_loader:
            xs = xs.to(device, non_blocking=True)
            occ = occ.to(device, non_blocking=True)
            ent = ent.to(device, non_blocking=True)
            rbw = rbw.to(device, non_blocking=True)
            bnd = bnd.to(device, non_blocking=True)
            hnt = hnt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(xs)
            loss, _parts = compute_slot_loss(
                outputs, occ, ent, rbw, bnd, hnt, rainbow_pos_weight=rainbow_pos_weight, return_parts=False
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach()
            n_steps += 1

        kpi = evaluate_model(model, val_loader, device)
        score = float(np.mean([v for v in (kpi["occupied_acc"], kpi["entity_acc"], kpi["rainbow_acc"], kpi["bond_acc"], kpi["hint_acc"]) if v is not None]))
        print(
            f"[ep {ep:02d}/{epochs}] loss={float(loss_sum.item())/max(1,n_steps):.4f} "
            f"occ={kpi['occupied_acc']} ent={kpi['entity_acc']} rbw={kpi['rainbow_acc']} "
            f"flash_rec={kpi['hard_flash_recall']} bnd={kpi['bond_acc']} dir_rep_bnd={kpi['dir_rep_bond_acc']} "
            f"hint={kpi['hint_acc']}",
            flush=True,
        )
        if score >= best_score:
            best_score = score
            best_kpi = kpi
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": best_state, "epoch": ep, "kpi": kpi}, str(ckpt_path))

    model.load_state_dict(best_state)
    return best_kpi


def run_smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    """Train briefly on synthetic slots and export ONLY to ``.gemini/vision_data/slot_net_smoke/``."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    smoke_dir = Path(args.smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = smoke_dir / "core_slot_net_smoke.onnx"

    print(f"[smoke] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    model = CoreSlotNetModel(width=args.width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[smoke] params={n_params:,} (~{n_params * 4 / (1024*1024):.3f} MB FP32 weights)", flush=True)

    tr_loader = DataLoader(SyntheticSlotDataset(256, seed=args.seed, augment=True), batch_size=32, shuffle=True)
    va_loader = DataLoader(SyntheticSlotDataset(64, seed=args.seed + 99, augment=False), batch_size=32, shuffle=False)
    kpi = _train_loop(model, tr_loader, va_loader, epochs=args.smoke_epochs, lr=3e-3, weight_decay=1e-4, device=device)

    export_slot_onnx(model, onnx_path, opset=args.opset)
    report = verify_and_benchmark_slot_onnx(model, onnx_path)
    report["smoke_kpi"] = kpi
    report["params"] = n_params
    print(f"[smoke] exported {onnx_path} | {report['size_mb']} MB ({report['size_bytes']} bytes)", flush=True)
    print(f"[smoke] max_abs_diff (PT vs CPU ORT): {report['max_abs_diff']}", flush=True)
    print(f"[smoke] CPU ORT latency (intra=2, inter=1): {report['cpu_ort_ms']}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--smoke-dir", type=Path, default=DEFAULT_SMOKE_DIR)
    ap.add_argument("--smoke-epochs", type=int, default=4)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--eval-blind", type=Path, default=None)
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX_OUT)
    ap.add_argument("--onnx-out", type=Path, default=DEFAULT_ONNX_OUT)
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--ckpt-name", type=str, default="core_slot_net.pt")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--val-runs", type=str, default="")
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--allow-single-run", action="store_true")
    ap.add_argument("--width", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
    ap.add_argument("--rainbow-pos-weight", type=float, default=2.0)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(args)
        return

    val_runs = [s.strip() for s in args.val_runs.split(",") if s.strip()] or None
    if args.eval_blind is not None:
        kpi = eval_blind_onnx(args.onnx, args.eval_blind, val_runs=val_runs)
        print(json.dumps(kpi, ensure_ascii=False, indent=2))
        return

    if args.labels is None:
        ap.error("pass --labels <labels.json>, --eval-blind <labels.json>, or --smoke-test")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    records, root_dir = load_labels_file(args.labels)
    tr_recs, va_recs, tr_runs, va_runs = split_by_run_id(
        records, val_runs=val_runs, val_frac=args.val_frac, seed=args.seed, allow_single_run=args.allow_single_run
    )
    print(f"[train] run-level split: train={tr_runs} ({len(tr_recs)} slots) | val={va_runs} ({len(va_recs)} slots)", flush=True)

    pin = device.type == "cuda"
    nw = max(0, int(args.workers))
    tr_loader = DataLoader(
        SlotDataset(tr_recs, root_dir, augment=True, seed=args.seed, preload=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=(nw > 0),
    )
    va_loader = DataLoader(
        SlotDataset(va_recs, root_dir, augment=False, preload=True),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin,
    )
    model = CoreSlotNetModel(width=args.width).to(device)
    if args.resume_ckpt is not None:
        ckpt = torch.load(str(args.resume_ckpt), map_location=device, weights_only=True)
        model.load_state_dict(ckpt.get("model", ckpt))

    ckpt_path = args.ckpt_dir / args.ckpt_name
    best_kpi = _train_loop(
        model,
        tr_loader,
        va_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        ckpt_path=ckpt_path,
        rainbow_pos_weight=args.rainbow_pos_weight,
    )
    print(f"[train] best KPI: {json.dumps(best_kpi, ensure_ascii=False)}", flush=True)
    export_slot_onnx(model, args.onnx_out, opset=args.opset)
    report = verify_and_benchmark_slot_onnx(model, args.onnx_out)
    print(f"[onnx] {json.dumps(report, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
