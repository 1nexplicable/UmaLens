"""Export pretrained MobileNetV3-Small portrait embedder to FP32 ONNX.

Usage:
    .gemini\\venv_train\\python.exe training\\vision\\export_embedder.py
    .gemini\\venv_train\\python.exe training\\vision\\export_embedder.py --head multistage --verify

Design notes:
- Input: float32 NCHW RGB tensor ``input`` of shape ``[B, 3, 96, 96]`` normalized
  with ImageNet mean ``[0.485, 0.456, 0.406]`` and std ``[0.229, 0.224, 0.225]``.
- Spatial analysis at ``96x96``:
  - ``features[:9]`` outputs ``(B, 48, 6, 6)`` (true spatial resolution >= 4x4,
    capturing top hair / mid face / bottom collar layout without upsampling).
  - ``features[:12]`` outputs ``(B, 96, 3, 3)``.
  - ``features[:13]`` (full backbone) outputs ``(B, 576, 3, 3)``.
- Default head ``multistage`` combines:
  - ``features[:9] -> AdaptiveAvgPool2d((4, 4)) -> flatten (768) -> L2 normalize``
  - ``features[:13] -> AdaptiveAvgPool2d((1, 1)) -> flatten (576) -> L2 normalize``
  Concatenated with equal weights and L2-normalized to ``[B, 1344]``, preserving
  true ``4x4`` spatial layout while keeping full MobileNetV3-Small semantics,
  zero random projection weights, ~3.7 MB FP32 ONNX size, and <5 ms CPU B=5 latency.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "models" / "vision" / "portrait_embed_mnv3.onnx"

HeadMode = Literal["multistage", "spatial9", "full13_4x4", "full13_3x3", "stage12_3x3"]


class PortraitEmbedNet(nn.Module):
    """Pretrained MobileNetV3-Small spatial-preserving L2-normalized embedder."""

    def __init__(
        self,
        head: HeadMode = "multistage",
        *,
        pretrained: bool = True,
        spatial_weight: float = 1.0,
        global_weight: float = 1.0,
    ) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.head = head
        self.spatial_weight = float(spatial_weight)
        self.global_weight = float(global_weight)

        if head == "spatial9":
            self.stage_low = backbone.features[:9]
            self.stage_high = None
        elif head == "stage12_3x3":
            self.stage_low = backbone.features[:12]
            self.stage_high = None
        elif head in ("full13_4x4", "full13_3x3"):
            self.stage_low = backbone.features
            self.stage_high = None
        elif head == "multistage":
            self.stage_low = backbone.features[:9]
            self.stage_high = backbone.features[9:]
        else:
            raise ValueError(f"Unsupported head mode: {head}")

        self.pool_4x4 = nn.AvgPool2d(kernel_size=3, stride=1)  # exact 6x6 -> 4x4, ONNX-native
        self.pool_1x1 = nn.AdaptiveAvgPool2d((1, 1))

    @property
    def embed_dim(self) -> int:
        if self.head == "spatial9":
            return 48 * 4 * 4
        if self.head == "stage12_3x3":
            return 96 * 3 * 3
        if self.head == "full13_3x3":
            return 576 * 3 * 3
        if self.head == "full13_4x4":
            return 576 * 4 * 4
        return 48 * 4 * 4 + 576

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.head == "spatial9":
            feat = self.stage_low(x)
            vec = self.pool_4x4(feat).flatten(1)
            return F.normalize(vec, p=2, dim=1, eps=1e-6)

        if self.head == "stage12_3x3":
            feat = self.stage_low(x)
            vec = feat.flatten(1)
            return F.normalize(vec, p=2, dim=1, eps=1e-6)

        if self.head == "full13_3x3":
            feat = self.stage_low(x)
            vec = feat.flatten(1)
            return F.normalize(vec, p=2, dim=1, eps=1e-6)

        if self.head == "full13_4x4":
            feat = self.stage_low(x)
            vec = F.interpolate(feat, size=(4, 4), mode="bilinear", align_corners=False).flatten(1)
            return F.normalize(vec, p=2, dim=1, eps=1e-6)

        # multistage: true 4x4 layout from stage 8 (48x6x6) + global semantics from stage 12 (576x3x3)
        f_low = self.stage_low(x)
        f_high = self.stage_high(f_low)
        v_spatial = F.normalize(self.pool_4x4(f_low).flatten(1), p=2, dim=1, eps=1e-6)
        v_global = F.normalize(self.pool_1x1(f_high).flatten(1), p=2, dim=1, eps=1e-6)
        merged = torch.cat(
            [v_spatial * self.spatial_weight, v_global * self.global_weight],
            dim=1,
        )
        return F.normalize(merged, p=2, dim=1, eps=1e-6)


def export_onnx(
    out_path: Path,
    head: HeadMode = "multistage",
    *,
    opset: int = 17,
    spatial_weight: float = 1.0,
    global_weight: float = 1.0,
) -> tuple[PortraitEmbedNet, Path]:
    """Build pretrained embedder and export FP32 ONNX with dynamic batch axis."""
    model = PortraitEmbedNet(
        head=head,
        pretrained=True,
        spatial_weight=spatial_weight,
        global_weight=global_weight,
    )
    model.eval()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 96, 96, dtype=torch.float32)

    export_kwargs: dict[str, object] = {
        "input_names": ["input"],
        "output_names": ["embedding"],
        "dynamic_axes": {
            "input": {0: "batch"},
            "embedding": {0: "batch"},
        },
        "opset_version": int(opset),
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(model, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(out_path), **export_kwargs)

    return model, out_path


def verify_onnx_parity_and_latency(
    model: PortraitEmbedNet,
    onnx_path: Path,
    *,
    batches: tuple[int, ...] = (1, 5, 8),
    warmup: int = 10,
    iters: int = 60,
) -> dict[str, object]:
    """Verify CPU ORT (intra=2, inter=1) parity against PyTorch and measure B=5 latency."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    max_diff = 0.0
    norms: dict[int, tuple[float, float]] = {}
    rng = np.random.default_rng(42)

    with torch.no_grad():
        for b in batches:
            inp = rng.standard_normal((b, 3, 96, 96), dtype=np.float32)
            pt_out = model(torch.from_numpy(inp)).cpu().numpy()
            ort_out = session.run(None, {"input": inp})[0]
            diff = float(np.max(np.abs(pt_out - ort_out)))
            max_diff = max(max_diff, diff)
            l2 = np.linalg.norm(ort_out, axis=1)
            norms[b] = (float(l2.min()), float(l2.max()))
            if pt_out.shape != ort_out.shape:
                raise RuntimeError(f"Shape mismatch for B={b}: PT={pt_out.shape}, ORT={ort_out.shape}")

    bench_inp = rng.standard_normal((5, 3, 96, 96), dtype=np.float32)
    for _ in range(warmup):
        session.run(None, {"input": bench_inp})
    t0 = time.perf_counter()
    for _ in range(iters):
        session.run(None, {"input": bench_inp})
    avg_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)

    return {
        "onnx_path": str(onnx_path),
        "head": model.head,
        "embed_dim": model.embed_dim,
        "size_mb": size_mb,
        "max_abs_diff": max_diff,
        "norms": norms,
        "cpu_b5_ms": avg_ms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export MobileNetV3-Small portrait embedder to ONNX.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output ONNX file path.")
    parser.add_argument(
        "--head",
        choices=("multistage", "spatial9", "full13_4x4", "full13_3x3", "stage12_3x3"),
        default="spatial9",
        help="Feature pooling head configuration (default: spatial9, best Step 2.0 margin).",
    )
    parser.add_argument("--spatial-weight", type=float, default=1.0)
    parser.add_argument("--global-weight", type=float, default=1.0)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify", action="store_true", default=True)
    args = parser.parse_args(argv)

    model, onnx_path = export_onnx(
        args.out,
        head=args.head,
        opset=args.opset,
        spatial_weight=args.spatial_weight,
        global_weight=args.global_weight,
    )
    if args.verify:
        report = verify_onnx_parity_and_latency(model, onnx_path)
        print(
            f"Exported {report['onnx_path']} | head={report['head']} | dim={report['embed_dim']} | "
            f"size={report['size_mb']:.2f} MB | max_abs_diff={report['max_abs_diff']:.2e} | "
            f"CPU B=5 avg={report['cpu_b5_ms']:.2f} ms | norms={report['norms']}"
        )
        if float(report["max_abs_diff"]) >= 1e-4:
            print("WARNING: max_abs_diff >= 1e-4!", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
