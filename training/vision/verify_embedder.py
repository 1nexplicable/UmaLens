"""Step 2.0 Pre-Verification for zero-shot MobileNetV3-Small portrait embeddings.

Strictly read-only: evaluates local CN crops already on disk without copying,
deleting, or modifying any game image assets.

Evaluates:
1. Same-card vs different-card cosine distributions across ``user_data/portraits/``
   (support cards + legacy NPCs treated as distinct characters for stress testing).
2. Synthetic hard augmentations on real portrait crops:
   - Rainbow border glow / warm tint flash
   - Brightness / contrast shifts (+/-22%)
   - Spatial jitter (+/-3 px crop shift)
   - Different cards with most-similar color/hair (hardest negative pairs)
3. Rectangular ``user_data/card_thumbs/`` cross-pair separability (same card
   jittered/lit vs different card, plus cross-domain check against circular inner crops
   when portrait crops exist from `.gemini/calibration_samples/cn_ura_ui/`).
4. Optional head comparison (``multistage`` vs ``spatial9`` vs ``stage12_3x3`` vs ``full13_3x3``).

Usage:
    .gemini\\venv_train\\python.exe training\\vision\\verify_embedder.py
    .gemini\\venv_train\\python.exe training\\vision\\verify_embedder.py --compare-heads
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PORTRAITS_DIR = REPO_ROOT / "user_data" / "portraits"
CARD_THUMBS_DIR = REPO_ROOT / "user_data" / "card_thumbs"
CALIB_DIR = REPO_ROOT / ".gemini" / "calibration_samples" / "cn_ura_ui"
COMMON_LAYOUT = REPO_ROOT / "client" / "layouts" / "720x1280_common.json"
DEFAULT_ONNX = REPO_ROOT / "models" / "vision" / "portrait_embed_mnv3.onnx"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _apply_circular_mask_96(rgb: np.ndarray, *, mask_inset_px: float = 2.0, out_size: int = 96) -> np.ndarray:
    """Resize RGB crop to 96x96 and apply circular mask matching ``extract_inner_portrait_crop``."""
    img = cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:out_size, :out_size]
    c = (out_size - 1) * 0.5
    r = max(1.0, (out_size * 0.5) - float(mask_inset_px))
    mask = ((xx - c) ** 2 + (yy - c) ** 2) <= (r * r)
    out = np.full((out_size, out_size, 3), 128, dtype=np.uint8)
    out[mask] = img[mask]
    return out


def _extract_inner_from_frame(frame_rgb: np.ndarray, cx: int, cy: int, radius: int, inner_ratio: float = 0.62) -> np.ndarray:
    r_in = max(4.0, float(radius) * float(inner_ratio))
    h, w = frame_rgb.shape[:2]
    x0 = int(round(float(cx) - r_in))
    y0 = int(round(float(cy) - r_in))
    x1 = int(round(float(cx) + r_in))
    y1 = int(round(float(cy) + r_in))
    side = max(1, x1 - x0, y1 - y0)
    patch = np.full((side, side, 3), 128, dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0 : sy0 - y0 + (sy1 - sy0), sx0 - x0 : sx0 - x0 + (sx1 - sx0)] = frame_rgb[sy0:sy1, sx0:sx1]
    return _apply_circular_mask_96(patch, mask_inset_px=2.0, out_size=96)


def _preprocess_batch(imgs_96: list[np.ndarray]) -> np.ndarray:
    arr = np.stack(imgs_96, axis=0).astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN[None, None, None, :]) / IMAGENET_STD[None, None, None, :]
    return np.transpose(arr, (0, 3, 1, 2)).astype(np.float32)


def _embed_ort(session: ort.InferenceSession, imgs_96: list[np.ndarray]) -> np.ndarray:
    if not imgs_96:
        return np.zeros((0, 0), dtype=np.float32)
    inp = _preprocess_batch(imgs_96)
    return session.run(None, {"input": inp})[0].astype(np.float32)


def _augment_hard(rgb_96: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Create hard same-card perturbations (rainbow flash, brightness/contrast, +/-3px shift)."""
    out: list[tuple[str, np.ndarray]] = []
    f = rgb_96.astype(np.float32)

    # Brightness +22% / -22% and mild contrast shift
    out.append(("bright_up", np.clip(f * 1.22 + 8.0, 0, 255).astype(np.uint8)))
    out.append(("bright_dn", np.clip(f * 0.78 - 6.0, 0, 255).astype(np.uint8)))

    # Rainbow flash: luminous multi-hue tint near outer ring + slight bloom inside
    yy, xx = np.ogrid[:96, :96]
    dist = np.sqrt((xx - 47.5) ** 2 + (yy - 47.5) ** 2)
    ang = np.arctan2(yy - 47.5, xx - 47.5)
    rainbow_rgb = np.stack(
        [
            0.5 + 0.5 * np.sin(ang),
            0.5 + 0.5 * np.sin(ang + 2.094),
            0.5 + 0.5 * np.sin(ang + 4.188),
        ],
        axis=-1,
    ) * 255.0
    alpha = np.clip((dist - 24.0) / 22.0, 0.0, 1.0) * 0.55
    rb = np.clip(f * (1.0 - alpha[:, :, None]) + rainbow_rgb * alpha[:, :, None] + 10.0, 0, 255).astype(np.uint8)
    # Re-apply neutral gray outer corners as the runtime circular mask would (2 px inset)
    mask = dist <= 46.0
    rb_masked = np.full_like(rb, 128)
    rb_masked[mask] = rb[mask]
    out.append(("rainbow_flash", rb_masked))

    # Spatial jitter (+/-3 px)
    for name, dx, dy in (("shift_+3_0", 3, 0), ("shift_-3_+2", -3, 2), ("shift_0_-3", 0, -3)):
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(rgb_96, mat, (96, 96), borderValue=(128, 128, 128))
        smask = dist <= 46.0
        s_out = np.full_like(shifted, 128)
        s_out[smask] = shifted[smask]
        out.append((name, s_out))

    return out


def _load_portraits() -> tuple[list[str], list[dict[str, Any]], list[np.ndarray]]:
    idx_path = PORTRAITS_DIR / "index.json"
    if not idx_path.is_file():
        return [], [], []
    raw = json.loads(idx_path.read_text(encoding="utf-8"))
    ids, metas, imgs = [], [], []
    for pid, meta in raw.items():
        if not isinstance(meta, dict):
            continue
        p = PORTRAITS_DIR / str(meta.get("file", f"{pid}.png"))
        if not p.is_file():
            continue
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        # Cached portraits in user_data/portraits/ are 48x48 from radius*0.68 -> crop center slightly for 0.62*R
        h, w = arr.shape[:2]
        pad_x = max(0, int(round(w * 0.044)))
        pad_y = max(0, int(round(h * 0.044)))
        inner = arr[pad_y : h - pad_y, pad_x : w - pad_x] if h > 2 * pad_y + 8 else arr
        ids.append(pid)
        metas.append(meta)
        imgs.append(_apply_circular_mask_96(inner, mask_inset_px=2.0, out_size=96))
    return ids, metas, imgs


def _load_card_thumbs() -> tuple[list[str], list[dict[str, Any]], list[np.ndarray]]:
    idx_path = CARD_THUMBS_DIR / "index.json"
    if not idx_path.is_file():
        return [], [], []
    raw = json.loads(idx_path.read_text(encoding="utf-8"))
    ids, metas, imgs = [], [], []
    for key, meta in raw.items():
        if not isinstance(meta, dict):
            continue
        p = CARD_THUMBS_DIR / str(meta.get("file", f"{key}.png"))
        if not p.is_file():
            continue
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        ids.append(key)
        metas.append(meta)
        imgs.append(cv2.resize(arr, (96, 96), interpolation=cv2.INTER_AREA))
    return ids, metas, imgs


def _load_calib_training_crops() -> list[tuple[str, np.ndarray]]:
    """Extract occupied inner circular crops in memory from local calibration training JPGs."""
    if not CALIB_DIR.is_dir() or not COMMON_LAYOUT.is_file():
        return []
    layout = json.loads(COMMON_LAYOUT.read_text(encoding="utf-8"))
    pcfg = layout["training"]["portraits"]
    cx = int(pcfg["cx"])
    cy_start = int(pcfg["cy_start"])
    cy_step = int(pcfg["cy_step"])
    radius = int(pcfg["circle_radius"])
    crops: list[tuple[str, np.ndarray]] = []
    # Known real calibration training shots (read-only)
    targets = [
        ("train_pre_debut_1card.jpg", [0]),
        ("train_post_debut_3cards_rainbow.jpg", [0, 1, 2]),
    ]
    for fname, slot_indices in targets:
        p = CALIB_DIR / fname
        if not p.is_file():
            continue
        arr = np.asarray(Image.open(p).convert("RGB").resize((720, 1280)), dtype=np.uint8)
        for s_idx in slot_indices:
            cy = cy_start + s_idx * cy_step
            crops.append((f"{p.stem}#slot{s_idx}", _extract_inner_from_frame(arr, cx, cy, radius, inner_ratio=0.62)))
    return crops


def _stats(vals: list[float]) -> str:
    if not vals:
        return "n=0"
    a = np.asarray(vals, dtype=np.float32)
    return f"n={len(a)} min={a.min():.4f} p10={np.percentile(a, 10):.4f} med={np.median(a):.4f} p90={np.percentile(a, 90):.4f} max={a.max():.4f}"


def evaluate_embed_fn(name: str, embed_fn) -> dict[str, Any]:
    p_ids, p_metas, p_imgs = _load_portraits()
    t_ids, t_metas, t_imgs = _load_card_thumbs()
    c_crops = _load_calib_training_crops()

    print(f"\n=== Embedder Evaluation: {name} ===")
    print(f"Loaded: {len(p_imgs)} portraits ({sum(1 for m in p_metas if not m.get('is_npc'))} cards, "
          f"{sum(1 for m in p_metas if m.get('is_npc'))} legacy NPCs), "
          f"{len(t_imgs)} card_thumbs, {len(c_crops)} calib frame slots")

    results: dict[str, Any] = {"name": name}

    # 1) Portrait same-card (hard augs) vs different-card
    if len(p_imgs) >= 2:
        p_emb = embed_fn(p_imgs)
        sim_mat = p_emb @ p_emb.T
        diff_all: list[float] = []
        diff_same_type: list[float] = []
        hardest_neg: tuple[float, str, str] = (-1.0, "", "")
        for i in range(len(p_imgs)):
            for j in range(i + 1, len(p_imgs)):
                s = float(sim_mat[i, j])
                diff_all.append(s)
                if s > hardest_neg[0]:
                    hardest_neg = (s, p_ids[i], p_ids[j])
                ti = p_metas[i].get("card_type")
                tj = p_metas[j].get("card_type")
                if ti is not None and ti == tj:
                    diff_same_type.append(s)

        same_by_aug: dict[str, list[float]] = {}
        same_all: list[float] = []
        aug_imgs: list[np.ndarray] = []
        aug_meta: list[tuple[int, str]] = []
        for idx, img in enumerate(p_imgs):
            for aug_name, aug_img in _augment_hard(img):
                aug_imgs.append(aug_img)
                aug_meta.append((idx, aug_name))
        aug_emb = embed_fn(aug_imgs)
        for k, (src_idx, aug_name) in enumerate(aug_meta):
            s = float(np.dot(p_emb[src_idx], aug_emb[k]))
            same_by_aug.setdefault(aug_name, []).append(s)
            same_all.append(s)

        margin = min(same_all) - max(diff_all)
        p_margin = float(np.percentile(same_all, 10) - np.percentile(diff_all, 90))
        print(f"  [portraits] same-card (all hard augs): {_stats(same_all)}")
        for aname, vals in same_by_aug.items():
            print(f"    - {aname:12s}: {_stats(vals)}")
        print(f"  [portraits] diff-card (all pairs)   : {_stats(diff_all)}")
        if diff_same_type:
            print(f"  [portraits] diff-card (same color)  : {_stats(diff_same_type)}")
        print(f"  [portraits] hardest negative pair   : {hardest_neg[0]:.4f} ({hardest_neg[1]} vs {hardest_neg[2]})")
        print(f"  [portraits] worst-case margin (min_same - max_diff) = {margin:+.4f} | p10-p90 margin = {p_margin:+.4f}")

        # Card-only subset (no NPCs)
        card_idx = [i for i, m in enumerate(p_metas) if not m.get("is_npc")]
        if len(card_idx) >= 2:
            c_diff = [
                float(sim_mat[card_idx[a], card_idx[b]])
                for a in range(len(card_idx))
                for b in range(a + 1, len(card_idx))
            ]
            c_same = [
                float(np.dot(p_emb[src_idx], aug_emb[k]))
                for k, (src_idx, _) in enumerate(aug_meta)
                if not p_metas[src_idx].get("is_npc")
            ]
            print(f"  [cards only] same={_stats(c_same)}")
            print(f"  [cards only] diff={_stats(c_diff)}")
            print(f"  [cards only] worst-case margin = {min(c_same) - max(c_diff):+.4f}")
            results["cards_margin"] = min(c_same) - max(c_diff)
            results["cards_same_min"] = min(c_same)
            results["cards_diff_max"] = max(c_diff)

        results["portrait_margin"] = margin
        results["portrait_p10_p90"] = p_margin

    # 2) Rectangular card_thumbs self vs cross-card
    if len(t_imgs) >= 2:
        t_emb = embed_fn(t_imgs)
        t_mat = t_emb @ t_emb.T
        t_diff = [float(t_mat[i, j]) for i in range(len(t_imgs)) for j in range(i + 1, len(t_imgs))]
        t_same_list: list[float] = []
        t_hardest = (-1.0, "", "")
        for i in range(len(t_imgs)):
            for j in range(i + 1, len(t_imgs)):
                if t_mat[i, j] > t_hardest[0]:
                    t_hardest = (float(t_mat[i, j]), t_ids[i], t_ids[j])
        t_aug_imgs = []
        t_aug_src = []
        for idx, img in enumerate(t_imgs):
            f = img.astype(np.float32)
            t_aug_imgs.append(np.clip(f * 1.18 + 6.0, 0, 255).astype(np.uint8))
            t_aug_src.append(idx)
            mat = np.float32([[1, 0, 2], [0, 1, -2]])
            t_aug_imgs.append(cv2.warpAffine(img, mat, (96, 96), borderMode=cv2.BORDER_REPLICATE))
            t_aug_src.append(idx)
        t_aug_emb = embed_fn(t_aug_imgs)
        for k, src_idx in enumerate(t_aug_src):
            t_same_list.append(float(np.dot(t_emb[src_idx], t_aug_emb[k])))
        print(f"  [card_thumbs] same (bright/jitter): {_stats(t_same_list)}")
        print(f"  [card_thumbs] diff (all pairs)    : {_stats(t_diff)}")
        print(f"  [card_thumbs] hardest negative    : {t_hardest[0]:.4f} ({t_hardest[1]} vs {t_hardest[2]})")
        print(f"  [card_thumbs] worst-case margin   = {min(t_same_list) - max(t_diff):+.4f}")
        results["thumb_margin"] = min(t_same_list) - max(t_diff)

    # 3) Cross-domain diagnostic: circular calib frame crops vs rectangular card_thumbs
    if c_crops and t_imgs:
        c_names = [x[0] for x in c_crops]
        c_emb = embed_fn([x[1] for x in c_crops])
        t_emb = embed_fn(t_imgs)
        cross = c_emb @ t_emb.T
        print("  [cross-domain calib-circle vs card_thumb] top-2 per training slot:")
        for i, cname in enumerate(c_names):
            order = np.argsort(-cross[i])[:2]
            top_str = ", ".join(f"{t_ids[j]}({t_metas[j].get('card_type')})={cross[i, j]:.3f}" for j in order)
            print(f"    - {cname}: {top_str}")

    return results


def compare_heads_torch() -> None:
    import torch
    from training.vision.export_embedder import PortraitEmbedNet

    for head in ("spatial9", "multistage", "stage12_3x3", "full13_3x3", "full13_4x4"):
        model = PortraitEmbedNet(head=head, pretrained=True)
        model.eval()

        def _fn(imgs: list[np.ndarray], m=model) -> np.ndarray:
            with torch.no_grad():
                x = torch.from_numpy(_preprocess_batch(imgs))
                return m(x).cpu().numpy()

        evaluate_embed_fn(f"torch:{head} (dim={model.embed_dim})", _fn)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step 2.0 pre-verification of portrait embedder.")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--compare-heads", action="store_true")
    args = parser.parse_args(argv)

    if args.compare_heads:
        compare_heads_torch()
        return 0

    if not args.onnx.is_file():
        print(f"ONNX file not found: {args.onnx}", file=sys.stderr)
        return 1

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    res = evaluate_embed_fn(f"ort:{args.onnx.name}", lambda imgs: _embed_ort(session, imgs))

    margin = float(res.get("portrait_margin", 0.0))
    cards_margin = float(res.get("cards_margin", margin))
    print("\n=== Step 2.0 Conclusion ===")
    if margin >= 0.15 and cards_margin >= 0.15:
        print(f"PASS (zero-shot sufficient): portrait worst-case margin={margin:+.4f}, cards={cards_margin:+.4f}. "
              "Proceed directly with frozen pretrained MobileNetV3-Small ONNX.")
    elif margin >= 0.0:
        print(f"MARGINAL (usable with soft constraints): portrait worst-case margin={margin:+.4f}, cards={cards_margin:+.4f}. "
              "Recommend relying on soft-constraint matcher + EMA prototypes now, and revisit a lightweight projection head once UAF frames arrive.")
    else:
        print(f"TIGHT/OVERLAP: portrait worst-case margin={margin:+.4f}, cards={cards_margin:+.4f}. "
              "Zero-shot alone has overlap on worst-case synthetic augmentations; soft-constraint matcher helps, and a lightweight metric-learning projection head is recommended once real multi-turn UAF frames are collected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
