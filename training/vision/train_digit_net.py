"""Core DigitNet trainer, FP32 dynamic-batch ONNX exporter, and real-crop spot-checker.

Trains a compact hue-invariant CTC digit recognizer (~800 KB FP32 ONNX) on RTX 5080 using
synthetic crops from ``training/vision/synth_digits.py``, optionally mixed with labelled real
game crops (``--real-dir --resume-ckpt --real-ratio 0.2``) for fast 2-minute fine-tuning when
a new scenario launches.

Architecture:
- Input  ``crops``  : ``float32[B, 3, 32, 96]`` RGB in ``[0, 1]``
- CNN Stem          : ``H: 32 -> 1``, ``W: 96 -> 24``, ``C: 128``
- Sequence Head     : 1-layer ``BiGRU(128, hidden=96)`` (``24 x 192``) + ``Linear(192, 14)``
- Output ``logits`` : ``float32[B, 24, 14]`` raw CTC logits over ``DIGIT_VOCAB``

Always computes ``CTCLoss`` in FP32 and exports strictly FP32 ONNX (``dynamo=False``) with
dynamic batch axis on both input and output.

Usage (synthetic v0 pretrain):
    .gemini\\venv_train\\python.exe training/vision/train_digit_net.py --epochs 25 --spot-check

Usage (future 20% real UAF fine-tune):
    .gemini\\venv_train\\python.exe training/vision/train_digit_net.py \\
        --resume-ckpt .gemini/vision_data/digit_net_ckpts/core_digit_net_v0.pt \\
        --real-dir .gemini/vision_data/real_digits/uaf --real-ratio 0.2 --epochs 12 --lr 3e-4

``--real-dir`` expects ``labels.jsonl`` (lines of ``{"image": "rel/path.png", "label": "+21"}``)
or ``labels.json`` (list of the same dicts) or ``labels.csv`` (header ``image,label``).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYNTH_DIR = REPO_ROOT / ".gemini" / "vision_data" / "synth_digits"
DEFAULT_CKPT_DIR = REPO_ROOT / ".gemini" / "vision_data" / "digit_net_ckpts"
DEFAULT_ONNX_OUT = REPO_ROOT / "models" / "vision" / "core_digit_net.onnx"
DEFAULT_VIDEO2 = Path(
    r"C:/Users/jin/.gemini/antigravity/brain/c3ec9b44-6206-4ed4-92bb-238334101a0e/"
    r".user_uploaded/media_1797709659175_6774d9fe.mp4"
)
CALIB_DIR = REPO_ROOT / ".gemini" / "calibration_samples" / "cn_ura_ui"


def _load_module(name: str, path: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_dn = _load_module("_uma_core_digit_net", REPO_ROOT / "client" / "vision" / "core" / "digit_net.py")
_synth = _load_module("_uma_synth_digits", REPO_ROOT / "training" / "vision" / "synth_digits.py")

DIGIT_VOCAB: tuple[str, ...] = _dn.DIGIT_VOCAB
BLANK_INDEX: int = _dn.BLANK_INDEX
NUM_CLASSES: int = _dn.NUM_CLASSES
CHAR_TO_INDEX: dict[str, int] = _dn.CHAR_TO_INDEX
INPUT_HEIGHT: int = _dn.INPUT_HEIGHT
INPUT_WIDTH: int = _dn.INPUT_WIDTH
OUTPUT_STEPS: int = _dn.OUTPUT_STEPS
STYLES: tuple[str, ...] = _synth.STYLES
ctc_greedy_decode = _dn.ctc_greedy_decode
resize_pad_digit_crop_u8 = _dn.resize_pad_digit_crop_u8
validate_digit_value = _dn.validate_digit_value


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


class _ConvBNSiLU(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, k: int | tuple[int, int] = 3, stride: int | tuple[int, int] = 1, pad: int | tuple[int, int] = 1):
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel_size=k, stride=stride, padding=pad, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )


class _DSConv(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, stride: int | tuple[int, int] = 1):
        super().__init__(
            nn.Conv2d(c_in, c_in, kernel_size=3, stride=stride, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )


class CoreDigitNetModel(nn.Module):
    """Lightweight CNN stem (32x96 -> 1x24) + 1-layer BiGRU(hidden=96) + linear CTC head."""

    def __init__(self, num_classes: int = NUM_CLASSES, gru_hidden: int = 96, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            _ConvBNSiLU(3, 32, k=3, stride=(2, 2), pad=1),   # 16 x 48
            _ConvBNSiLU(32, 64, k=3, stride=(2, 2), pad=1),  # 8 x 24
            _DSConv(64, 96, stride=(2, 1)),                  # 4 x 24
            _DSConv(96, 128, stride=(2, 1)),                 # 2 x 24
            nn.Conv2d(128, 128, kernel_size=(2, 1), stride=(1, 1), padding=0, groups=128, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        self.drop = nn.Dropout(p=dropout)
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(gru_hidden * 2, num_classes)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        feat = self.stem(crops)           # [B, 128, 1, 24]
        seq = feat.squeeze(2).permute(0, 2, 1)  # [B, 24, 128]
        seq = self.drop(seq)
        out, _ = self.gru(seq)            # [B, 24, 2*H]
        return self.head(out)             # [B, 24, num_classes]


# --------------------------------------------------------------------------------------
# Datasets (synthetic + optional real fine-tune mix)
# --------------------------------------------------------------------------------------


def _encode_label(label: str) -> list[int]:
    return [CHAR_TO_INDEX[ch] for ch in str(label) if ch in CHAR_TO_INDEX]


class ArrayDigitDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, styles: np.ndarray | None = None, augment: bool = False):
        self.images = images
        self.labels = [str(x) for x in labels]
        self.styles = styles if styles is not None else np.zeros((len(self.labels),), dtype=np.uint8)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, int]:
        img = self.images[idx].astype(np.float32) / 255.0
        if self.augment:
            # Mild online photometric/noise jitter (brightness/contrast/gamma + tiny pixel shift)
            if np.random.random() < 0.5:
                alpha = float(np.random.uniform(0.85, 1.15))
                beta = float(np.random.uniform(-0.08, 0.08))
                img = np.clip(img * alpha + beta, 0.0, 1.0)
            if np.random.random() < 0.3:
                g = float(np.random.uniform(0.85, 1.18))
                img = np.power(np.clip(img, 0.0, 1.0), g)
            if np.random.random() < 0.25:
                noise = np.random.normal(0.0, float(np.random.uniform(0.005, 0.025)), size=img.shape).astype(np.float32)
                img = np.clip(img + noise, 0.0, 1.0)
            if np.random.random() < 0.2:
                # Replicate-padded 1px vertical jitter
                shift = int(np.random.choice([-1, 1]))
                if shift == 1:
                    img = np.concatenate([img[:1], img[:-1]], axis=0)
                else:
                    img = np.concatenate([img[1:], img[-1:]], axis=0)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return x, self.labels[idx], int(self.styles[idx])


_BOX_PREFIX_TAGS: tuple[str, ...] = (
    "uaf_btn_lv",
    "uaf_consult",
    "uaf_red_",
    "uaf_blue_",
    "uaf_yellow_",
    "fail_rate",
    "skill_pt",
    "bonus",
    "delta",
    "stat",
    "cap",
)


def _infer_box_prefix(image_rel: str) -> str:
    stem = Path(image_rel).stem
    for tag in _BOX_PREFIX_TAGS:
        if stem.rfind(tag) >= 0:
            return tag.rstrip("_")
    return "other"


def load_real_dir_entries(
    real_dir: Path,
    *,
    exclude_box_prefixes: list[str] | tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Load real-crop metadata entries from ``real_dir`` (``labels.jsonl``, ``labels.json``, or ``labels.csv``)."""
    real_dir = Path(real_dir)
    raw_records: list[dict[str, Any]] = []
    if (real_dir / "labels.jsonl").is_file():
        for line in (real_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            raw_records.append(json.loads(line))
    elif (real_dir / "labels.json").is_file():
        data = json.loads((real_dir / "labels.json").read_text(encoding="utf-8"))
        for obj in data:
            raw_records.append(dict(obj))
    elif (real_dir / "labels.csv").is_file():
        with (real_dir / "labels.csv").open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_records.append(dict(row))
    else:
        raise FileNotFoundError(f"no labels.jsonl / labels.json / labels.csv in {real_dir}")

    excluded = {str(p).strip().rstrip("_") for p in exclude_box_prefixes if str(p).strip()}
    entries: list[dict[str, Any]] = []
    for obj in raw_records:
        rel = str(obj["image"])
        box_prefix = _infer_box_prefix(rel)
        if box_prefix in excluded:
            continue
        p = Path(rel) if Path(rel).is_absolute() else (real_dir / rel)
        if not p.is_file():
            continue
        entries.append(
            {
                "image": rel,
                "path": p,
                "label": str(obj.get("label", "")),
                "run_id": str(obj.get("run_id") or "default"),
                "field_kind": str(obj.get("field_kind") or "generic"),
                "box_prefix": box_prefix,
            }
        )
    if not entries:
        raise ValueError(f"loaded 0 valid images from {real_dir}")
    return entries


def _entries_to_arrays(entries: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    imgs: list[np.ndarray] = []
    labels: list[str] = []
    for entry in entries:
        with Image.open(entry["path"]) as im:
            imgs.append(resize_pad_digit_crop_u8(im.convert("RGB")))
        labels.append(str(entry["label"]))
    return np.stack(imgs, axis=0), np.array(labels, dtype="<U8"), np.full((len(labels),), len(STYLES), dtype=np.uint8)


def load_real_dir(real_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load labelled real crops from ``real_dir`` (``labels.jsonl``, ``labels.json``, or ``labels.csv``)."""
    return _entries_to_arrays(load_real_dir_entries(real_dir))


def eval_real_blind(onnx_path: Path, entries: list[dict[str, Any]], *, conf_threshold: float = 0.75) -> dict[str, Any]:
    """Evaluate exported ``CoreDigitNet`` ONNX on held-out real crops grouped by kind and box."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from client.vision.core.digit_net import CoreDigitNet

    net = CoreDigitNet(model_path=onnx_path)
    if not net.available:
        raise RuntimeError(net.load_error or f"cannot load {onnx_path}")

    total = len(entries)
    exact = 0
    hi_tot = 0
    hi_ok = 0
    kind_tot: dict[str, int] = {}
    kind_ok: dict[str, int] = {}
    box_tot: dict[str, int] = {}
    box_ok: dict[str, int] = {}
    misses: list[dict[str, Any]] = []

    bs = 64
    for start in range(0, total, bs):
        chunk = entries[start : start + bs]
        crops = []
        kinds = []
        for entry in chunk:
            with Image.open(entry["path"]) as im:
                crops.append(im.convert("RGB").copy())
            kinds.append(str(entry["field_kind"]))
        readings = net.read_batch(crops, field_kinds=kinds, ocr_fallback=None, conf_threshold=0.0)
        for entry, r in zip(chunk, readings):
            truth = str(entry["label"])
            fk = str(entry["field_kind"])
            bp = str(entry["box_prefix"])
            kind_tot[fk] = kind_tot.get(fk, 0) + 1
            box_tot[bp] = box_tot.get(bp, 0) + 1
            hit = r.text == truth
            if not hit and truth.isdigit():
                hit = r.value == int(truth)
            if hit:
                exact += 1
                kind_ok[fk] = kind_ok.get(fk, 0) + 1
                box_ok[bp] = box_ok.get(bp, 0) + 1
            elif len(misses) < 15:
                misses.append(
                    {
                        "image": entry["image"],
                        "kind": fk,
                        "box": bp,
                        "gt": truth,
                        "pred": r.text,
                        "val": r.value,
                        "conf": round(float(r.conf), 4),
                    }
                )
            if float(r.conf) >= float(conf_threshold):
                hi_tot += 1
                if hit:
                    hi_ok += 1

    return {
        "total": total,
        "exact_acc": round(100.0 * exact / max(1, total), 2),
        "accepted_count": hi_tot,
        "accepted_precision": round(100.0 * hi_ok / max(1, hi_tot), 2) if hi_tot > 0 else None,
        "fallback_rate": round(100.0 * (total - hi_tot) / max(1, total), 2),
        "per_kind_exact": {k: round(100.0 * kind_ok.get(k, 0) / max(1, kind_tot[k]), 2) for k in sorted(kind_tot)},
        "per_kind_counts": dict(sorted(kind_tot.items())),
        "per_box_exact": {k: round(100.0 * box_ok.get(k, 0) / max(1, box_tot[k]), 2) for k in sorted(box_tot)},
        "per_box_counts": dict(sorted(box_tot.items())),
        "sample_misses": misses,
    }


def mix_real_and_synth(
    synth_tr: dict[str, np.ndarray],
    real_imgs: np.ndarray,
    real_labels: np.ndarray,
    real_styles: np.ndarray,
    real_ratio: float,
    seed: int,
) -> dict[str, np.ndarray]:
    """Combine synthetic and real training arrays so real crops make up ``real_ratio`` of each epoch."""
    n_synth = len(synth_tr["labels"])
    ratio = float(np.clip(real_ratio, 0.01, 0.95))
    target_real = max(len(real_labels), int(round(n_synth * ratio / (1.0 - ratio))))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(real_labels), size=target_real)
    return {
        "images": np.concatenate([synth_tr["images"], real_imgs[idx]], axis=0),
        "labels": np.concatenate([synth_tr["labels"], real_labels[idx]], axis=0),
        "styles": np.concatenate([synth_tr["styles"], real_styles[idx]], axis=0),
    }


def ctc_collate(batch: list[tuple[torch.Tensor, str, int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str], list[int]]:
    xs = torch.stack([b[0] for b in batch], dim=0)
    labels = [b[1] for b in batch]
    styles = [b[2] for b in batch]
    encoded: list[int] = []
    lengths: list[int] = []
    for lbl in labels:
        ids = _encode_label(lbl)
        encoded.extend(ids)
        lengths.append(len(ids))
    targets = torch.tensor(encoded, dtype=torch.long)
    target_lengths = torch.tensor(lengths, dtype=torch.long)
    return xs, targets, target_lengths, labels, styles


# --------------------------------------------------------------------------------------
# Evaluation & ONNX export
# --------------------------------------------------------------------------------------


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    total = 0
    exact = 0
    short_total = 0
    short_exact = 0
    style_tot: dict[int, int] = {}
    style_ok: dict[int, int] = {}
    char_edits = 0
    char_total = 0
    examples: list[tuple[str, str, float]] = []

    for xs, _targets, _tlen, labels, styles in loader:
        xs = xs.to(device, non_blocking=True)
        logits = model(xs).float().cpu().numpy()
        decoded = ctc_greedy_decode(logits, min_conf=0.0)
        for (pred, conf), truth, sidx in zip(decoded, labels, styles):
            total += 1
            style_tot[sidx] = style_tot.get(sidx, 0) + 1
            ok = pred == truth
            if ok:
                exact += 1
                style_ok[sidx] = style_ok.get(sidx, 0) + 1
            elif len(examples) < 12:
                examples.append((truth, pred, round(conf, 3)))
            if truth in ("+1", "+7", "0%", "100%") or (len(truth) <= 2 and truth != ""):
                short_total += 1
                if ok:
                    short_exact += 1
            # Lightweight char mismatch count for reporting
            char_total += max(len(truth), 1)
            char_edits += abs(len(truth) - len(pred)) + sum(a != b for a, b in zip(truth, pred))

    per_style = {}
    for sidx in sorted(style_tot):
        name = STYLES[sidx] if sidx < len(STYLES) else "real"
        per_style[name] = round(100.0 * style_ok.get(sidx, 0) / max(1, style_tot[sidx]), 2)
    return {
        "total": total,
        "exact_acc": 100.0 * exact / max(1, total),
        "short_acc": 100.0 * short_exact / max(1, short_total),
        "char_approx_acc": 100.0 * max(0, char_total - char_edits) / max(1, char_total),
        "per_style": per_style,
        "errors": examples,
    }


def export_onnx(model: nn.Module, out_path: Path, opset: int = 17) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu().float()
    dummy = torch.zeros(2, 3, INPUT_HEIGHT, INPUT_WIDTH, dtype=torch.float32)
    kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["crops"],
        "output_names": ["logits"],
        "dynamic_axes": {"crops": {0: "batch"}, "logits": {0: "batch"}},
    }
    try:
        torch.onnx.export(model_cpu, (dummy,), str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, (dummy,), str(out_path), **kwargs)
    return out_path


def verify_and_benchmark_onnx(model: nn.Module, onnx_path: Path) -> dict[str, Any]:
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
    rng = np.random.default_rng(123)
    diffs: dict[int, float] = {}
    lat_ms: dict[int, dict[str, float]] = {}

    for bs in (1, 8, 24):
        x_np = rng.random((bs, 3, INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)
        with torch.no_grad():
            pt_out = model_cpu(torch.from_numpy(x_np)).numpy()
        ort_out = sess.run(None, {"crops": x_np})[0]
        assert ort_out.shape == (bs, OUTPUT_STEPS, NUM_CLASSES), f"bad shape {ort_out.shape}"
        diffs[bs] = float(np.max(np.abs(pt_out - ort_out)))

        # Warmup + timed CPU ORT benchmark
        for _ in range(10):
            sess.run(None, {"crops": x_np})
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            sess.run(None, {"crops": x_np})
            times.append((time.perf_counter() - t0) * 1000.0)
        lat_ms[bs] = {
            "avg": round(float(np.mean(times)), 3),
            "p95": round(float(np.percentile(times, 95)), 3),
        }

    size_bytes = onnx_path.stat().st_size
    return {
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 1),
        "max_abs_diff": {k: round(v, 8) for k, v in diffs.items()},
        "cpu_ort_ms": lat_ms,
    }


# --------------------------------------------------------------------------------------
# Optional in-memory real-crop zero-shot spot-check (never saves frames into repo)
# --------------------------------------------------------------------------------------


def _extract_real_crops_from_frame(
    img: Image.Image,
    cfg: dict[str, Any],
    tag: str,
    tab: str | None = None,
) -> list[tuple[str, str, Image.Image]]:
    crops: list[tuple[str, str, Image.Image]] = []
    sb = cfg["stats_bar"]
    for i, b in enumerate(sb["stat_values"]):
        crops.append((f"{tag}:stat{i}", "stat", img.crop(tuple(int(v) for v in b))))
    for i, b in enumerate(sb["stat_caps"]):
        crops.append((f"{tag}:cap{i}", "cap", img.crop(tuple(int(v) for v in b))))
    crops.append((f"{tag}:skill_pt", "skill_pt", img.crop(tuple(int(v) for v in sb["skill_pt"]))))
    if "training" in cfg:
        t = cfg["training"]
        for i, b in enumerate(t["deltas"]):
            crops.append((f"{tag}:delta{i}", "delta", img.crop(tuple(int(v) for v in b))))
        for i, b in enumerate(t.get("star_deltas", [])):
            crops.append((f"{tag}:star{i}", "delta", img.crop(tuple(int(v) for v in b))))
        fb = t["fail_rate"]
        if tab and isinstance(t.get("fail_rate_by_tab"), dict) and tab in t["fail_rate_by_tab"]:
            fb = t["fail_rate_by_tab"][tab]
        crops.append((f"{tag}:fail_rate", "fail_rate", img.crop(tuple(int(v) for v in fb))))
    return crops


def spot_check_real_crops(onnx_path: Path, video_path: Path = DEFAULT_VIDEO2) -> None:
    """Compare CoreDigitNet zero-shot predictions against known ground truth & RapidOCR."""
    sys.path.insert(0, str(REPO_ROOT))
    from client.vision.common_parser import load_layout, load_layout_for_scenario, _parse_training_delta_col, _parse_star_delta_col
    from client.vision.core.digit_net import CoreDigitNet, is_empty_digit_crop, is_max_label_crop

    net = CoreDigitNet(model_path=onnx_path)
    items: list[tuple[str, str, Image.Image, int | None]] = []

    # 1. cn_ura_ui frames (known ground truth from test_step4a / visually verified crops)
    ura_cfg = load_layout("720x1280_common.json")
    ura_gt: dict[str, dict[str, int]] = {
        "train_post_debut_3cards_rainbow.jpg": {
            "stat0": 238, "stat1": 176, "stat2": 305, "stat3": 192, "stat4": 163, "skill_pt": 284,
            "cap0": 1432, "cap1": 1409, "cap2": 1425, "cap3": 1400, "cap4": 1409,
            "delta0": 43, "delta2": 28, "delta5": 13, "fail_rate": 0,
        },
        "train_pre_debut_1card.jpg": {
            "delta0": 15, "delta2": 7, "delta5": 6,
        },
    }
    for fname, gt_map in ura_gt.items():
        p = CALIB_DIR / fname
        if not p.is_file():
            continue
        im = Image.open(p).convert("RGB")
        if im.size != (720, 1280):
            im = im.resize((720, 1280), Image.Resampling.LANCZOS)
        for name, kind, crop in _extract_real_crops_from_frame(im, ura_cfg, fname.split(".")[0]):
            key = name.split(":")[-1]
            if key in gt_map:
                items.append((name, kind, crop, gt_map[key]))

    # 2. video2 L'Arc frames (read-only, ground truth visually verified in #35)
    if video_path.is_file():
        import cv2

        larc_cfg = load_layout_for_scenario("larc")
        v2_gt: dict[int, dict[str, int]] = {
            10: {
                "stat0": 192, "stat1": 94, "stat2": 212, "stat3": 119, "stat4": 105, "skill_pt": 145,
                "cap0": 1632, "cap1": 1609, "cap2": 1525, "cap3": 1500, "cap4": 1309,
                "delta0": 21, "delta2": 6, "delta5": 13, "star0": 1, "fail_rate": 0,
            },
            89: {"delta1": 10, "delta3": 4, "delta5": 7, "fail_rate": 0},
            129: {"delta1": 5, "delta2": 13, "delta5": 6},
            177: {"delta0": 4, "delta2": 2, "delta3": 12, "delta5": 7},
            226: {"delta0": 2, "delta4": 9, "delta5": 6},
        }
        v2_tabs = {10: "speed", 89: "stamina", 129: "power", 177: "guts", 226: "wit"}
        cap = cv2.VideoCapture(str(video_path))
        for fidx, gt_map in v2_gt.items():
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, fr = cap.read()
            if not ok:
                continue
            im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            for name, kind, crop in _extract_real_crops_from_frame(im, larc_cfg, f"v2_{fidx}", tab=v2_tabs.get(fidx)):
                key = name.split(":")[-1]
                if key in gt_map:
                    items.append((name, kind, crop, gt_map[key]))
        cap.release()

    if not items:
        print("[spot-check] no real frames available")
        return

    crops = [it[2] for it in items]
    kinds = [it[1] for it in items]
    readings = net.read_batch(crops, field_kinds=kinds, ocr_fallback=None, conf_threshold=0.0)
    ok_n = 0
    hi_ok = 0
    hi_tot = 0
    misses: list[str] = []
    for (name, kind, _c, gt), r in zip(items, readings):
        hit = r.value == gt
        if hit:
            ok_n += 1
        else:
            misses.append(f"  MISS {name} ({kind}): gt={gt} pred={r.text!r} val={r.value} conf={r.conf:.3f} src={r.source}")
        if r.conf >= 0.75:
            hi_tot += 1
            if hit:
                hi_ok += 1
    print(f"[spot-check] real crops exact: {ok_n}/{len(items)} ({100.0 * ok_n / len(items):.1f}%)")
    print(f"[spot-check] conf>=0.75 accepted: {hi_ok}/{hi_tot} ({100.0 * hi_ok / max(1, hi_tot):.1f}% precision, {len(items) - hi_tot} routed to OCR fallback)")
    for line in misses:
        print(line)


# --------------------------------------------------------------------------------------
# Main training loop
# --------------------------------------------------------------------------------------


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(f"[train] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    synth_tr = _synth.load_or_generate("train", args.synth_train, args.synth_seed, args.synth_dir, args.workers)
    synth_va = _synth.load_or_generate("val", args.synth_val, args.val_seed, args.synth_dir, args.workers)

    real_val_entries: list[dict[str, Any]] = []
    if args.real_dir is not None:
        excl_prefixes = [s.strip() for s in args.exclude_box_prefixes.split(",") if s.strip()]
        val_runs_set = {s.strip() for s in args.val_runs.split(",") if s.strip()}
        all_real = load_real_dir_entries(args.real_dir, exclude_box_prefixes=excl_prefixes)
        if val_runs_set:
            real_val_entries = [e for e in all_real if e["run_id"] in val_runs_set]
            real_train_entries = [e for e in all_real if e["run_id"] not in val_runs_set]
            if not real_train_entries:
                raise ValueError(f"all real crops fell into --val-runs={sorted(val_runs_set)}; 0 left for training")
            print(
                f"[train] run-level real split: train={len(real_train_entries)} | "
                f"val={len(real_val_entries)} (val_runs={sorted(val_runs_set)}) | excluded={excl_prefixes}",
                flush=True,
            )
        else:
            real_train_entries = all_real
            print(f"[train] loaded {len(real_train_entries)} real crops from {args.real_dir} (excluded={excl_prefixes})", flush=True)
        r_img, r_lbl, r_sty = _entries_to_arrays(real_train_entries)
        print(f"[train] mixing {len(r_lbl)} real train crops (ratio={args.real_ratio:.2f})", flush=True)
        tr_data = mix_real_and_synth(synth_tr, r_img, r_lbl, r_sty, args.real_ratio, args.seed)
    else:
        tr_data = synth_tr

    train_ds = ArrayDigitDataset(tr_data["images"], tr_data["labels"], tr_data["styles"], augment=True)
    val_ds = ArrayDigitDataset(synth_va["images"], synth_va["labels"], synth_va["styles"], augment=False)
    lw = max(0, int(getattr(args, "loader_workers", 0)))
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=lw,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(lw > 0),
        collate_fn=ctc_collate,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=ctc_collate,
    )

    model = CoreDigitNetModel(num_classes=NUM_CLASSES, gru_hidden=args.gru_hidden, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] params={n_params:,} (~{n_params * 4 / 1024:.1f} KB FP32 weights)", flush=True)

    if args.resume_ckpt is not None:
        ckpt = torch.load(str(args.resume_ckpt), map_location=device, weights_only=True)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state)
        print(f"[train] resumed weights from {args.resume_ckpt}", flush=True)

    criterion = nn.CTCLoss(blank=BLANK_INDEX, reduction="mean", zero_infinity=True)
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=True)
        except Exception:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.ckpt_dir / args.ckpt_name
    best_acc = -1.0
    best_stats: dict[str, Any] = {}
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        n_steps = 0
        e0 = time.perf_counter()
        for xs, targets, target_lengths, _labels, _styles in train_loader:
            xs = xs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xs)
            # ALWAYS compute CTCLoss in FP32 for numerical stability.
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # [T, B, C]
            input_lengths = torch.full((xs.size(0),), log_probs.size(0), dtype=torch.long, device=device)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach()
            n_steps += 1

        avg_loss = float(loss_sum.item()) / max(1, n_steps)
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            stats = evaluate(model, val_loader, device)
            dt = time.perf_counter() - e0
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"[ep {epoch:02d}/{args.epochs}] loss={avg_loss:.4f} "
                f"val_exact={stats['exact_acc']:.2f}% short={stats['short_acc']:.2f}% "
                f"lr={lr_now:.2e} {dt:.1f}s | {stats['per_style']}",
                flush=True,
            )
            if stats["exact_acc"] > best_acc:
                best_acc = stats["exact_acc"]
                best_stats = stats
                torch.save({"model": model.state_dict(), "epoch": epoch, "val": stats, "gru_hidden": args.gru_hidden}, str(best_path))
        else:
            dt = time.perf_counter() - e0
            print(f"[ep {epoch:02d}/{args.epochs}] loss={avg_loss:.4f} {dt:.1f}s", flush=True)

    print(
        f"[train] finished in {time.perf_counter() - t_start:.1f}s | "
        f"best val_exact={best_acc:.2f}% short={best_stats.get('short_acc', 0.0):.2f}% -> {best_path}",
        flush=True,
    )
    if best_stats.get("errors"):
        print(f"[train] sample val errors: {best_stats['errors'][:8]}", flush=True)

    # Reload best weights, export FP32 ONNX, verify ORT parity & benchmark latency
    ckpt = torch.load(str(best_path), map_location="cpu", weights_only=True)
    model.cpu().load_state_dict(ckpt["model"])
    export_onnx(model, args.onnx_out, opset=args.opset)
    report = verify_and_benchmark_onnx(model, args.onnx_out)
    print(f"[onnx] exported {args.onnx_out} | {report['size_kb']} KB ({report['size_bytes']} bytes)", flush=True)
    print(f"[onnx] max_abs_diff (PT vs CPU ORT): {report['max_abs_diff']}", flush=True)
    print(f"[onnx] CPU ORT latency (intra=2, inter=1): {report['cpu_ort_ms']}", flush=True)

    if real_val_entries:
        blind_report = eval_real_blind(args.onnx_out, real_val_entries, conf_threshold=0.75)
        print(f"[real-blind] {json.dumps(blind_report, ensure_ascii=False, indent=2)}", flush=True)

    if args.spot_check:
        spot_check_real_crops(args.onnx_out, args.video_path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth-dir", type=Path, default=DEFAULT_SYNTH_DIR)
    ap.add_argument("--synth-train", type=int, default=50000)
    ap.add_argument("--synth-val", type=int, default=3000)
    ap.add_argument("--synth-seed", type=int, default=20261219)
    ap.add_argument("--val-seed", type=int, default=777)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--loader-workers", type=int, default=0)
    ap.add_argument("--real-dir", type=Path, default=None)
    ap.add_argument("--real-ratio", type=float, default=0.2)
    ap.add_argument("--val-runs", type=str, default="")
    ap.add_argument("--exclude-box-prefixes", type=str, default="")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--ckpt-name", type=str, default="core_digit_net_v0.pt")
    ap.add_argument("--onnx-out", type=Path, default=DEFAULT_ONNX_OUT)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--gru-hidden", type=int, default=96)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--spot-check", action="store_true")
    ap.add_argument("--video-path", type=Path, default=DEFAULT_VIDEO2)
    return ap.parse_args()


if __name__ == "__main__":
    train(parse_args())
