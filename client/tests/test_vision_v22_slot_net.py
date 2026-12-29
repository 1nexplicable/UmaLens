"""Step 3 unit tests for Core SlotNet (client wrapper, trainer, and label_slots_ui)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from client.vision.common_parser import load_layout, load_layout_for_scenario
from client.vision.core.slot_net import (
    BOND_BAR_EST,
    ENTITY_TYPES,
    NPC_ENTITY_TYPES,
    SLOT_ENVELOPE_OFFSET,
    SLOT_INPUT_SIZE,
    SLOT_OUTPUT_NAMES,
    CoreSlotNet,
    decode_slot_outputs,
    extract_slot_crops,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_ONNX = REPO_ROOT / ".gemini" / "vision_data" / "slot_net_smoke" / "core_slot_net_smoke.onnx"


def _load_training_mod(name: str, rel_path: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_training_frame(layout: dict[str, Any], *, selected_idx: int = 0) -> np.ndarray:
    """Synthetic 720x1280 training frame with a golden decide chevron and 5 distinct slots."""
    arr = np.full((1280, 720, 3), 210, dtype=np.uint8)
    tcfg = layout["training"]
    if "decide_chevron_y" in tcfg:
        y0, y1 = [int(v) for v in tcfg["decide_chevron_y"]]
        cx_btn = int(tcfg["button_centers_x"][selected_idx])
        # Golden chevron (HSV H~25, S~200, V~240 -> RGB approx (240, 200, 50))
        arr[y0 + 5 : y1 - 5, cx_btn - 25 : cx_btn + 25] = (240, 200, 50)

    pcfg = tcfg["portraits"]
    cx = int(pcfg["cx"])
    cy_start = int(pcfg["cy_start"])
    cy_step = int(pcfg["cy_step"])
    for idx in range(int(pcfg.get("max_slots", 5))):
        cy = cy_start + idx * cy_step
        # Paint distinctive bright colors at hint (cy-52) and bond (cy+48) markers
        cv2.circle(arr, (cx, cy), 38, (60 + idx * 35, 110, 190 - idx * 20), thickness=-1)
        arr[max(0, cy - 52) : cy - 42, cx + 30 : cx + 52] = (235, 30, 45)
        arr[cy + 40 : cy + 52, cx - 38 : cx + 38] = (255, 205, 40)
    return arr


def test_slot_envelope_geometry_and_crop_coverage() -> None:
    assert SLOT_ENVELOPE_OFFSET == (-50, -54, 58, 54)
    dx0, dy0, dx1, dy1 = SLOT_ENVELOPE_OFFSET
    env_w = dx1 - dx0
    env_h = dy1 - dy0
    assert env_w == 108
    assert env_h == 108

    # L'Arc geometry: strictly avoids star_gauge_x [545, 592], covers cy-52 & cy+52, no overlap
    larc = load_layout_for_scenario("larc")
    l_pcfg = larc["training"]["portraits"]
    l_cx = int(l_pcfg["cx"])
    l_step = int(l_pcfg["cy_step"])
    star_x1 = int(larc["larc_training"]["star_gauge_x"][1])
    assert l_cx + dx0 >= star_x1, f"envelope intrudes into star_gauge_x: {l_cx + dx0} < {star_x1}"
    assert env_h < l_step, f"envelope overlaps adjacent slot: {env_h} >= {l_step}"
    assert dy0 <= -52 and dy1 >= 52

    frame = _make_training_frame(larc)
    # Paint star gauge magenta strictly inside [545, 592] to verify crops never touch it
    frame[:, 545:592] = (255, 0, 255)
    crops = extract_slot_crops(frame, larc)
    assert len(crops) == 5
    for idx, bbox, crop in crops:
        assert idx == crops[idx][0]
        assert crop.shape == (SLOT_INPUT_SIZE, SLOT_INPUT_SIZE, 3)
        assert crop.dtype == np.uint8
        assert bbox[0] >= star_x1
        # Zero magenta leakage from star_gauge_x
        magenta = (crop[:, :, 0] > 230) & (crop[:, :, 1] < 25) & (crop[:, :, 2] > 230)
        assert int(magenta.sum()) == 0
        # Top-right red hint marker and bottom yellow bond marker are preserved inside the crop
        red_tr = (crop[:20, 60:, 0] > 200) & (crop[:20, 60:, 1] < 80)
        yel_bot = (crop[75:, 10:85, 0] > 210) & (crop[75:, 10:85, 1] > 170) & (crop[75:, 10:85, 2] < 90)
        assert int(red_tr.sum()) >= 10
        assert int(yel_bot.sum()) >= 20

    # Also works on common/URA layout
    ura = load_layout("720x1280_common.json")
    assert len(extract_slot_crops(_make_training_frame(ura), ura)) == 5


def test_decode_npc_rainbow_forced_false_and_director_reporter_bond_preserved() -> None:
    def _onehot(n: int, k: int) -> np.ndarray:
        v = np.full((n,), -5.0, dtype=np.float32)
        v[k] = 5.0
        return v

    # Batch of 4: speed+rainbow+b4, director+rainbow(must clear)+b3(must keep), reporter+b2(must keep), rival_npc+b5(must zero)
    occ = np.stack([_onehot(2, 1)] * 4, axis=0)
    ent = np.stack(
        [
            _onehot(len(ENTITY_TYPES), ENTITY_TYPES.index("speed")),
            _onehot(len(ENTITY_TYPES), ENTITY_TYPES.index("director")),
            _onehot(len(ENTITY_TYPES), ENTITY_TYPES.index("reporter")),
            _onehot(len(ENTITY_TYPES), ENTITY_TYPES.index("rival_npc")),
        ],
        axis=0,
    )
    rbw = np.stack([_onehot(2, 1)] * 4, axis=0)  # all logits scream "rainbow"
    bnd = np.stack([_onehot(6, 4), _onehot(6, 3), _onehot(6, 2), _onehot(6, 5)], axis=0)
    hnt = np.stack([_onehot(2, 1), _onehot(2, 0), _onehot(2, 1), _onehot(2, 0)], axis=0)

    preds = decode_slot_outputs((occ, ent, rbw, bnd, hnt))
    assert preds[0].card_type == "speed" and not preds[0].is_npc and preds[0].has_rainbow
    assert preds[0].bond_bars == 4 and preds[0].bond_est == BOND_BAR_EST[4] and preds[0].has_hint

    assert preds[1].is_npc and preds[1].npc_role == "director"
    assert preds[1].has_rainbow is False
    assert preds[1].bond_bars == 3 and preds[1].bond_est == BOND_BAR_EST[3]

    assert preds[2].is_npc and preds[2].npc_role == "reporter"
    assert preds[2].has_rainbow is False
    assert preds[2].bond_bars == 2 and preds[2].bond_est == BOND_BAR_EST[2]

    assert preds[3].is_npc and preds[3].npc_role == "rival_npc"
    assert preds[3].has_rainbow is False
    assert preds[3].bond_bars == 0 and preds[3].bond_est == 0


def test_missing_onnx_graceful_fallback(tmp_path: Path) -> None:
    net = CoreSlotNet(model_path=tmp_path / "missing_slot_net.onnx")
    assert not net.available
    assert net.load_error
    with pytest.raises(RuntimeError):
        net.predict_batch([np.zeros((96, 96, 3), dtype=np.uint8)])

    # When live models/vision/core_slot_net.onnx is present, it must load cleanly (never a corrupt stub).
    live_path = REPO_ROOT / "models" / "vision" / "core_slot_net.onnx"
    if live_path.is_file():
        live_net = CoreSlotNet(model_path=live_path)
        assert live_net.available, f"live core_slot_net.onnx failed to load: {live_net.load_error}"


def test_analyze_slots_with_embeddings_skips_npc_and_never_caches() -> None:
    class _FakeSlotSession:
        def get_inputs(self) -> list[Any]:
            return [type("Inp", (), {"name": "images"})()]

        def get_outputs(self) -> list[Any]:
            return [type("Out", (), {"name": n})() for n in SLOT_OUTPUT_NAMES]

        def run(self, _names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert feed["images"].shape == (5, 3, 96, 96)
            b = 5
            occ = np.tile(np.array([[-5.0, 5.0]], dtype=np.float32), (b, 1))
            occ[3:] = np.array([5.0, -5.0], dtype=np.float32)  # slots 3,4 empty
            ent = np.full((b, len(ENTITY_TYPES)), -5.0, dtype=np.float32)
            ent[0, 0] = 5.0  # speed
            ent[1, 7] = 5.0  # director (NPC)
            ent[2, 4] = 5.0  # wit
            rbw = np.tile(np.array([[-5.0, 5.0]], dtype=np.float32), (b, 1))
            bnd = np.full((b, 6), -5.0, dtype=np.float32)
            bnd[:, 4] = 5.0
            hnt = np.tile(np.array([[5.0, -5.0]], dtype=np.float32), (b, 1))
            return [occ, ent, rbw, bnd, hnt]

    class _FakeEmbedder:
        available = True

        def __init__(self) -> None:
            self.calls = 0

        def embed_batch(self, crops: list[np.ndarray]) -> np.ndarray:
            self.calls += 1
            assert len(crops) == 2  # only speed + wit (director NPC skipped!)
            return np.ones((2, 8), dtype=np.float32) / np.sqrt(8.0)

    larc = load_layout_for_scenario("larc")
    emb = _FakeEmbedder()
    net = CoreSlotNet(session=_FakeSlotSession())
    slots, vecs = net.analyze_slots_with_embeddings(_make_training_frame(larc), larc, embedder=emb)
    assert len(slots) == 3
    assert len(vecs) == 3
    assert emb.calls == 1
    assert slots[0].card_type == "speed" and slots[0].has_rainbow and vecs[0] is not None
    assert slots[1].is_npc and slots[1].npc_role == "director" and not slots[1].has_rainbow and slots[1].bond_bars == 4 and vecs[1] is None
    assert slots[2].card_type == "wit" and vecs[2] is not None


def test_smoke_onnx_dynamic_batch_and_ort_threads() -> None:
    if not SMOKE_ONNX.is_file():
        pytest.skip(f"smoke ONNX not generated at {SMOKE_ONNX}")

    net = CoreSlotNet(model_path=SMOKE_ONNX)
    assert net.available
    assert net.session is not None
    opts = net.session.get_session_options()
    assert opts.intra_op_num_threads == 2
    assert opts.inter_op_num_threads == 1
    size_mb = SMOKE_ONNX.stat().st_size / (1024.0 * 1024.0)
    assert 0.5 <= size_mb <= 1.8, f"unexpected smoke ONNX size: {size_mb:.3f} MB"

    rng = np.random.default_rng(1)
    for bs in (1, 5):
        crops = [rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8) for _ in range(bs)]
        preds = net.predict_batch(crops)
        assert len(preds) == bs
        for p in preds:
            if p.is_npc:
                assert not p.has_rainbow


def test_train_slot_net_occlusion_and_run_level_split() -> None:
    pytest.importorskip("torch")
    train_mod = _load_training_mod("_test_train_slot_net", "training/vision/train_slot_net.py")

    # Center-circle 0.55R occlusion modifies center while keeping outer border pixels untouched when geometric jitter bypassed
    base = np.full((96, 96, 3), 120, dtype=np.uint8)
    mask = train_mod._center_circle_mask(96, 96, ratio=0.55)
    assert mask[48, 44]  # portrait center
    assert not mask[5, 5]   # top-left badge
    assert not mask[5, 90]  # top-right hint
    assert not mask[90, 48] # bottom bond bar
    aug = train_mod.augment_slot_crop(base, np.random.default_rng(0), is_rainbow=True, center_occlude_prob=1.0)
    assert aug.shape == (96, 96, 3)
    assert not np.array_equal(aug[mask], base[mask])

    # Run-level split: ZERO run_id overlap, refuses single run by default
    records = [{"run_id": f"run_{i // 10}", "image": f"img_{i}.png"} for i in range(40)]
    tr, va, tr_runs, va_runs = train_mod.split_by_run_id(records, val_frac=0.25, seed=1)
    assert set(tr_runs).isdisjoint(set(va_runs))
    assert len(tr) + len(va) == 40
    assert {r["run_id"] for r in tr}.isdisjoint({r["run_id"] for r in va})

    single_run = [{"run_id": "run_0", "image": f"img_{i}.png"} for i in range(5)]
    with pytest.raises(ValueError):
        train_mod.split_by_run_id(single_run)


def test_label_slots_ui_extract_digits_save_and_offscreen_qt(tmp_path: Path) -> None:
    label_mod = _load_training_mod("_test_label_slots_ui", "training/vision/label_slots_ui.py")
    larc = load_layout_for_scenario("larc")

    # Build 2 synthetic runs under tmp raw dir
    raw_dir = tmp_path / "raw"
    for rid in ("run_01", "run_02"):
        rdir = raw_dir / rid
        rdir.mkdir(parents=True)
        Image.fromarray(_make_training_frame(larc, selected_idx=0)).save(rdir / "f001.png")

    slots_dir = tmp_path / "slots"
    res = label_mod.extract_slots_dataset("larc", raw_dir=raw_dir, out_dir=slots_dir, layout=larc)
    assert res["frames_used"] == 2
    assert res["slots_written"] == 10
    labels_path = Path(res["labels_path"])
    assert labels_path.is_file()
    assert len(res["split_preview"]["train_runs"]) == 1
    assert len(res["split_preview"]["val_runs"]) == 1

    # Headless --extract-digits with stub OCR (no RapidOCR cold start in unit test)
    class _StubOcr:
        def read_line_with_score(self, _crop: Image.Image, upscale: float = 2.0, min_score: float = 0.0) -> tuple[str, float]:
            return ("+15", 0.98)

    digits_dir = tmp_path / "real_digits"
    # Add a non-training frame (no golden chevron) with high-contrast noise to prove extract_digits skips it
    non_train = np.zeros((1280, 720, 3), dtype=np.uint8)
    non_train[::20, :] = (255, 255, 255)
    Image.fromarray(non_train).save(raw_dir / "run_01" / "home_ignored.png")
    dres = label_mod.extract_digits_dataset("larc", raw_dir=raw_dir, out_dir=digits_dir, layout=larc, ocr=_StubOcr())
    assert dres["frames_used"] == 2
    assert Path(dres["labels_path"]).is_file()
    assert Path(dres["review_path"]).is_file()
    for line in Path(dres["labels_path"]).read_text(encoding="utf-8").splitlines():
        assert "home_ignored" not in line

    # UAF calibrated training frame MUST NOT slice uaf_detail_grid boxes
    uaf_cfg = load_layout_for_scenario("uaf")
    uaf_cfg["calibrated"] = True
    t_boxes = label_mod._collect_digit_boxes(uaf_cfg, "uaf", include_stats=True, include_training=True, include_uaf_detail=False)
    assert all(not name.startswith("uaf_blue_") for name, _k, _b in t_boxes)

    # Offscreen PySide6 grid reviewer: pagination past page 1, filter reset, NPC invariants, save & reload
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = label_mod.build_grid_reviewer_window(labels_path, page_size=4)
    assert win.total_pages == 3  # 10 slots / 4 per page -> 3 pages
    assert list(win.tile_buttons.keys()) == [0, 1, 2, 3]
    assert win.page_label.text() == "Page 1/3"
    win.next_page()
    assert list(win.tile_buttons.keys()) == [4, 5, 6, 7]
    assert win.page_label.text() == "Page 2/3"
    win.next_page()
    assert list(win.tile_buttons.keys()) == [8, 9]
    assert win.page_label.text() == "Page 3/3"
    win.filter_combo.setCurrentText("unreviewed")
    assert win.page_idx == 0
    win.next_page()
    assert win.page_idx == 1
    win.filter_combo.setCurrentText("all")
    assert win.page_idx == 0

    # Direct NPC invariant enforcement on toggles
    win.select(1)
    win.chk_occ.setChecked(True)
    win.cmb_ent.setCurrentText("rival_npc")
    win.chk_rbw.setChecked(True)
    win.spn_bond.setValue(4)
    assert win.records[1]["has_rainbow"] is False
    assert win.chk_rbw.isChecked() is False
    assert win.records[1]["bond_level"] == 0
    assert win.spn_bond.value() == 0

    win.select(0)
    win.chk_occ.setChecked(True)
    win.cmb_ent.setCurrentText("speed")
    win.chk_rbw.setChecked(True)
    win.spn_bond.setValue(4)
    win.chk_flash.setChecked(True)
    win.btn_rev.click()
    win.save()
    win.close()

    reloaded = json.loads(labels_path.read_text(encoding="utf-8"))
    rec0 = reloaded["records"][0]
    assert rec0["occupied"] is True
    assert rec0["entity_type"] == "speed"
    assert rec0["has_rainbow"] is True
    assert rec0["bond_level"] == 4
    assert rec0["is_hard_flash"] is True
    assert rec0["reviewed"] is True
    assert 0 in label_mod.filter_slot_records(reloaded["records"], "rainbow")
    assert 0 not in label_mod.filter_slot_records(reloaded["records"], "unreviewed")


def test_eval_blind_onnx_no_free_credit_for_missed_occupied(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    train_mod = _load_training_mod("_test_train_slot_net", "training/vision/train_slot_net.py")
    from client.vision.core.slot_net import SlotPrediction

    img_p = tmp_path / "slot.png"
    Image.fromarray(np.zeros((96, 96, 3), dtype=np.uint8)).save(img_p)
    labels_p = tmp_path / "labels.json"
    labels_p.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "image": img_p.name,
                        "run_id": "blind_1",
                        "occupied": True,
                        "entity_type": "speed",
                        "has_rainbow": False,
                        "bond_level": 0,
                        "has_hint": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    class _AlwaysEmptyNet:
        available = True
        load_error = None

        def __init__(self, model_path: Any = None) -> None:
            pass

        def predict_batch(self, crops: Any) -> list[SlotPrediction]:
            return [SlotPrediction(slot_index=0, occupied=False, occupied_conf=0.99, bbox=(0, 0, 96, 96))]

    monkeypatch.setattr(train_mod._sn, "CoreSlotNet", _AlwaysEmptyNet)
    kpi = train_mod.eval_blind_onnx(tmp_path / "dummy.onnx", labels_p, val_runs=["blind_1"])
    assert kpi["occupied_acc"] == 0.0
    assert kpi["entity_acc"] == 0.0
    assert kpi["rainbow_acc"] == 0.0
    assert kpi["bond_acc"] == 0.0
    assert kpi["hint_acc"] == 0.0


def test_v020_slot_net_npc_max_bond_protection_and_diag_out() -> None:
    uaf = load_layout_for_scenario("uaf")
    pcfg = uaf["training"]["portraits"]
    canvas = np.full((1280, 720, 3), 240, dtype=np.uint8)

    # Slot 0 (director): standard 5-segment bond bar with 5th segment only ~55% filled -> MUST downgrade 5 -> 4
    cy0 = int(pcfg["cy_start"])
    bx0, bx1 = [int(v) for v in pcfg["bond_border_x"]]
    top_y = cy0 + int(pcfg["bond_bar_top_dy"])
    bot_y = cy0 + int(pcfg["bond_bar_bot_dy"])
    mid_y0, mid_y1 = [cy0 + int(d) for d in pcfg["bond_bar_mid_dy"]]
    canvas[top_y : bot_y + 1, bx0:bx1] = (45, 45, 45)
    for i, (sx0, sx1) in enumerate(pcfg["bond_segments_x"]):
        if i < 4:
            canvas[mid_y0:mid_y1, int(sx0) : int(sx1)] = (250, 172, 38)
        else:
            canvas[mid_y0:mid_y1, int(sx0) : int(sx0) + 6] = (250, 172, 38)
            canvas[mid_y0:mid_y1, int(sx0) + 6 : int(sx1)] = (165, 160, 155)

    # Slot 1 (reporter): bright gold/cream MAX pill (no dark top border) -> MUST stay 5 (100)
    cy1 = int(pcfg["cy_start"]) + int(pcfg["cy_step"])
    top_y1 = cy1 + int(pcfg["bond_bar_top_dy"])
    bot_y1 = cy1 + int(pcfg["bond_bar_bot_dy"])
    canvas[top_y1 - 2 : bot_y1 + 3, bx0:bx1] = (255, 224, 90)
    canvas[bot_y1 - 2 : bot_y1 + 3, bx0 + 2 : bx1 - 2] = (120, 75, 25)  # bottom shadow so bot_min < 155 and std >= 40

    class _FakeNpcMaxSession:
        def get_inputs(self) -> list[Any]:
            return [type("Inp", (), {"name": "images"})()]

        def get_outputs(self) -> list[Any]:
            return [type("Out", (), {"name": n})() for n in SLOT_OUTPUT_NAMES]

        def run(self, _names: Any, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            b = 5
            occ = np.tile(np.array([[5.0, -5.0]], dtype=np.float32), (b, 1))
            occ[:2] = np.array([-5.0, 5.0], dtype=np.float32)
            ent = np.full((b, len(ENTITY_TYPES)), -5.0, dtype=np.float32)
            ent[0, ENTITY_TYPES.index("director")] = 5.0
            ent[1, ENTITY_TYPES.index("reporter")] = 5.0
            rbw = np.tile(np.array([[5.0, -5.0]], dtype=np.float32), (b, 1))
            bnd = np.full((b, 6), -5.0, dtype=np.float32)
            bnd[:2, 5] = 5.0  # Both NPCs predicted as 5-bar / MAX
            hnt = np.tile(np.array([[5.0, -5.0]], dtype=np.float32), (b, 1))
            return [occ, ent, rbw, bnd, hnt]

    net = CoreSlotNet(session=_FakeNpcMaxSession())
    diags: list[dict[str, Any]] = []
    slots, _vecs = net.analyze_slots_with_embeddings(canvas, uaf, diag_out=diags)
    assert len(slots) == 2 and len(diags) == 2

    # Director downgraded 5 -> 4 (85)
    assert slots[0].is_npc is True and slots[0].npc_role == "director"
    assert slots[0].bond_bars == 4 and slots[0].bond_est == 85 and slots[0].bond_color == "orange"
    assert diags[0]["raw_bond_bars"] == 5 and diags[0]["adopted_bond_bars"] == 4
    assert diags[0]["max_guard_checked"] is True and diags[0]["max_guard_downgraded"] is True
    assert diags[0]["entity_conf"] > 0.9 and diags[0]["bond_conf"] > 0.9

    # Reporter genuine MAX pill stays 5 (100)
    assert slots[1].is_npc is True and slots[1].npc_role == "reporter"
    assert slots[1].bond_bars == 5 and slots[1].bond_est == 100 and slots[1].bond_color == "max"
    assert diags[1]["max_guard_checked"] is True and diags[1]["max_guard_is_pill"] is True
    assert diags[1]["max_guard_downgraded"] is False


def _make_uaf_training_frame(cfg: dict[str, Any], *, selected_idx: int = 3) -> np.ndarray:
    arr = np.full((1280, 720, 3), 160, dtype=np.uint8)
    arr[:400, :] = (165, 205, 240)
    arr[400:900, :] = (115, 165, 105)
    ecfg = cfg["header"]["energy_bar"]
    arr[ecfg["y0"] : ecfg["y1"], ecfg["x0"] : ecfg["x1"]] = (60, 200, 90)
    arr[1184:1236, 18:142] = (248, 248, 248)  # opaque white 返回 button
    arr[850:908, 30:690] = (248, 248, 248)  # opaque white stats bar
    tcfg = cfg["training"]
    y0, y1 = [int(v) for v in tcfg["decide_chevron_y"]]
    cx_btn = int(tcfg["button_centers_x"][selected_idx])
    arr[y0 + 5 : y1 - 5, cx_btn - 25 : cx_btn + 25] = (240, 200, 50)
    pill_cols = [(255, 195, 177), (171, 224, 255), (255, 240, 152), (255, 195, 177), (171, 224, 255)]
    for box, col in zip(cfg["uaf_training"]["facility_color_pills"], pill_cols):
        x0, py0, x1, py1 = [int(v) for v in box]
        arr[py0:py1, x0:x1] = col
    pcfg = tcfg["portraits"]
    cx = int(pcfg["cx"])
    for i in range(5):
        cy = int(pcfg["cy_start"]) + i * int(pcfg["cy_step"])
        cv2.circle(arr, (cx, cy), 38, (70 + i * 25, 110, 180 - i * 15), thickness=-1)
    return arr


def test_label_slots_ui_fast_page_gate_and_smart_slot_dedupe(tmp_path: Path) -> None:
    label_mod = _load_training_mod("_test_label_slots_ui", "training/vision/label_slots_ui.py")
    uaf = load_layout_for_scenario("uaf")
    assert uaf["calibrated"] is True

    raw_dir = tmp_path / "raw"
    r1 = raw_dir / "run_01"
    r2 = raw_dir / "run_02"
    r1.mkdir(parents=True)
    r2.mkdir(parents=True)

    # 1) Training base + near-static duplicate + single-slot rainbow-flash frame + cross-run identical frame
    base = _make_uaf_training_frame(uaf, selected_idx=3)
    dup = base.copy()
    dup[:, :] = np.clip(dup.astype(np.int16) + ((np.arange(720)[None, :, None] % 2) * 1), 0, 255).astype(np.uint8)
    flash = base.copy()
    pcfg = uaf["training"]["portraits"]
    cx0, cy0 = int(pcfg["cx"]), int(pcfg["cy_start"])
    # Brighten only a small patch in slot 0 so overall slot_mad < 1.8 while slot 0 patch MAD >= 3.5 -> MUST keep!
    flash[cy0 - 10 : cy0 + 10, cx0 - 18 : cx0 + 18] = np.clip(
        flash[cy0 - 10 : cy0 + 10, cx0 - 18 : cx0 + 18].astype(np.int16) + 95, 0, 255
    ).astype(np.uint8)
    sig_base = label_mod._slot_column_signature(Image.fromarray(base), uaf)
    sig_flash = label_mod._slot_column_signature(Image.fromarray(flash), uaf)
    assert sig_base is not None and sig_flash is not None
    overall_mad = float(np.abs(sig_flash[0].astype(np.float32) - sig_base[0].astype(np.float32)).mean())
    patch0_mad = float(np.abs(sig_flash[2][0].astype(np.float32) - sig_base[2][0].astype(np.float32)).mean())
    assert overall_mad < 1.8 and patch0_mad >= 3.5

    # 2) Non-training UAF screens that MUST be rejected: home (with golden 外出), uaf_consult, event, transition
    ecfg = uaf["header"]["energy_bar"]
    home = np.full((1280, 720, 3), 130, dtype=np.uint8)
    home[ecfg["y0"] : ecfg["y1"], ecfg["x0"] : ecfg["x1"]] = (60, 200, 90)
    home[1100:1170, 210:345] = (250, 200, 35)  # golden 外出 overlapping decide_chevron_y
    home[960:1190, 20:300] = np.where(home[960:1190, 20:300] == 130, 245, home[960:1190, 20:300])
    home[960:1040, 50:180] = (90, 195, 70)  # green rest button

    consult = np.full((1280, 720, 3), 245, dtype=np.uint8)
    mx0, my0, mx1, my1 = uaf["page_anchors"]["detail_modal_title"]
    consult[my0:my1, mx0:mx1] = (90, 195, 60)
    consult[830:865, 30:235] = (60, 165, 245)
    consult[830:865, 255:465] = (245, 80, 85)
    consult[830:865, 485:690] = (250, 200, 50)

    event = np.full((1280, 720, 3), 120, dtype=np.uint8)
    event[ecfg["y0"] : ecfg["y1"], ecfg["x0"] : ecfg["x1"]] = (60, 200, 90)
    ex0, ey0, ex1, ey1 = uaf["page_anchors"]["event_category"]
    event[ey0:ey1, ex0:ex1] = (245, 130, 160)
    for sx0, sy0, sx1, sy1 in uaf["event"]["option_slots"][3:5]:
        event[sy0:sy1, sx0:sx1] = (252, 252, 252)

    trans = np.zeros((1280, 720, 3), dtype=np.uint8)

    Image.fromarray(base).save(r1 / "01_base.png")
    Image.fromarray(dup).save(r1 / "02_dup.png")
    Image.fromarray(flash).save(r1 / "03_flash.png")
    Image.fromarray(home).save(r1 / "04_home.png")
    Image.fromarray(consult).save(r1 / "05_consult.png")
    Image.fromarray(event).save(r1 / "06_event.png")
    Image.fromarray(trans).save(r1 / "07_trans.png")
    Image.fromarray(base).save(r2 / "01_base.png")  # identical to r1, different run_id -> MUST keep!

    res = label_mod.extract_slots_dataset("uaf", raw_dir=raw_dir, out_dir=tmp_path / "slots", layout=uaf, dedupe_slot_mad=1.8)
    assert res["raw_frames"] == 8
    assert res["training_frames"] == 4
    assert res["skipped_duplicates"] == 1
    assert res["frames_used"] == 3  # r1/01_base, r1/03_flash, r2/01_base
    assert res["slots_written"] == 15
    assert res["page_type_counts"] == {
        "training": 4,
        "home": 1,
        "uaf_consult": 1,
        "event": 1,
        "transition": 1,
    }
    labels_payload = json.loads(Path(res["labels_path"]).read_text(encoding="utf-8"))
    assert labels_payload["skipped_duplicates"] == 1
    assert labels_payload["page_type_counts"]["uaf_consult"] == 1
    used_keys = {(r["run_id"], r["frame_name"]) for r in labels_payload["records"]}
    assert used_keys == {("run_01", "01_base.png"), ("run_01", "03_flash.png"), ("run_02", "01_base.png")}

    # dedupe_slot_mad=0.0 keeps the static duplicate too.
    res_nodup = label_mod.extract_slots_dataset("uaf", raw_dir=raw_dir, out_dir=tmp_path / "slots_nodup", layout=uaf, dedupe_slot_mad=0.0)
    assert res_nodup["skipped_duplicates"] == 0
    assert res_nodup["frames_used"] == 4


def test_label_slots_ui_uaf_bonus_deltas_fail_rate_by_tab_and_btn_levels(tmp_path: Path) -> None:
    label_mod = _load_training_mod("_test_label_slots_ui", "training/vision/label_slots_ui.py")
    uaf = load_layout_for_scenario("uaf")

    boxes = label_mod._collect_digit_boxes(uaf, "uaf", selected_tab="guts", include_stats=True, include_training=True)
    by_name = {name: (kind, box) for name, kind, box in boxes}
    assert by_name["fail_rate"] == ("fail_rate", uaf["training"]["fail_rate_by_tab"]["guts"])
    assert by_name["bonus3"] == ("delta", uaf["training"]["bonus_deltas"][3])
    assert by_name["uaf_btn_lv3"] == ("uaf_level", uaf["uaf_training"]["button_level_boxes"][3]["raised"])
    assert by_name["uaf_btn_lv0"] == ("uaf_level", uaf["uaf_training"]["button_level_boxes"][0]["normal"])
    assert by_name["uaf_consult"] == ("uaf_consult", uaf["uaf_training"]["consultations_left_box"])

    assert label_mod._clean_digit_label("Lv 32", "uaf_level") == "32"
    assert label_mod._clean_digit_label("等级1", "uaf_level") == "1"
    assert label_mod._clean_digit_label("③", "uaf_consult") == "3"

    # Build 1 UAF training frame with bonus3 pill + pink consult badge (other bonus boxes empty).
    arr = _make_uaf_training_frame(uaf, selected_idx=3)
    bx0, by0, bx1, by1 = uaf["training"]["bonus_deltas"][3]
    arr[by0 + 6 : by1 - 6, bx0 + 12 : bx1 - 12] = (252, 252, 252)  # white body
    arr[by0 + 6 : by0 + 11, bx0 + 12 : bx1 - 12] = (250, 200, 35)  # gold border
    arr[by0 + 14 : by1 - 14, bx0 + 40 : bx0 + 65] = (248, 120, 20)  # orange +N core
    cx0, cy0, cx1, cy1 = uaf["uaf_training"]["consultations_left_box"]
    arr[cy0 + 10 : cy1 - 12, cx0 + 4 : cx1 - 4] = (245, 55, 125)
    lx0, ly0, lx1, ly1 = uaf["uaf_training"]["button_level_boxes"][3]["raised"]
    arr[ly0 + 4 : ly1 - 4, lx0 + 4 : lx1 - 4] = (240, 180, 40)
    arr[ly0 + 10 : ly1 - 10, lx0 + 16 : lx0 + 50] = (255, 255, 255)

    # Also paint unselected tab 2 linked (连携) box so normal misses ("LVT") and linked succeeds ("Lv9").
    l2x0, l2y0, l2x1, l2y1 = uaf["uaf_training"]["button_level_boxes"][2]["normal"]
    arr[l2y0 + 4 : l2y1 - 4, l2x0 + 4 : l2x1 - 4] = (240, 190, 45)
    arr[l2y0 + 10 : l2y1 - 10, l2x0 + 16 : l2x0 + 50] = (255, 255, 255)
    lk2x0, lk2y0, lk2x1, lk2y1 = uaf["uaf_training"]["button_level_boxes"][2]["linked"]
    arr[lk2y0 + 4 : lk2y1 - 4, lk2x0 + 4 : lk2x1 - 4] = (240, 190, 45)
    arr[lk2y0 + 10 : lk2y1 - 10, lk2x0 + 16 : lk2x0 + 50] = (255, 255, 255)

    raw_dir = tmp_path / "raw" / "run_01"
    raw_dir.mkdir(parents=True)
    Image.fromarray(arr).save(raw_dir / "t1.png")

    seen_calls: list[tuple[tuple[int, int], float]] = []
    lv_calls = 0

    class _StubOcr:
        def read_line_with_score(self, crop: Image.Image, upscale: float = 2.0, min_score: float = 0.0) -> tuple[str, float]:
            nonlocal lv_calls
            seen_calls.append((crop.size, float(upscale)))
            if upscale == 3.0:
                return ("③", 0.99)
            if crop.size == (80, 32):
                lv_calls += 1
                if lv_calls == 1:
                    return ("LVT", 0.72)  # tab 2 normal fails strict "Lv N"
                if lv_calls == 2:
                    return ("Lv9", 0.98)  # tab 2 linked succeeds!
                return ("Lv 32", 0.99)
            return ("+5", 0.98)

    dres = label_mod.extract_digits_dataset("uaf", raw_dir=tmp_path / "raw", out_dir=tmp_path / "digits", layout=uaf, ocr=_StubOcr())
    assert dres["page_type_counts"] == {"training": 1}
    rows = [json.loads(ln) for ln in Path(dres["labels_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    names = {Path(r["image"]).stem.split("t1_", 1)[1]: r for r in rows}
    assert "bonus3" in names and names["bonus3"]["label"] == "+5"
    assert all(f"bonus{i}" not in names for i in (0, 1, 2, 4, 5))
    assert all(f"delta{i}" not in names for i in range(6))  # empty base deltas pre-gated out!
    assert "uaf_consult" in names and names["uaf_consult"]["label"] == "3" and names["uaf_consult"]["field_kind"] == "uaf_consult"
    assert any(up == 3.0 for _sz, up in seen_calls)
    assert "uaf_btn_lv2" in names and names["uaf_btn_lv2"]["label"] == "9"
    assert "uaf_btn_lv3" in names and names["uaf_btn_lv3"]["label"] == "32"


@pytest.mark.skipif(
    not os.environ.get("UMA_UAF_LIVE_DIR"),
    reason="Set UMA_UAF_LIVE_DIR to run live 7-screenshot label_slots_ui filtering checks.",
)
def test_label_slots_ui_live_7_uaf_filtering(tmp_path: Path) -> None:
    import shutil

    label_mod = _load_training_mod("_test_label_slots_ui", "training/vision/label_slots_ui.py")
    src = Path(os.environ["UMA_UAF_LIVE_DIR"])
    raw_dir = tmp_path / "raw" / "run_live"
    raw_dir.mkdir(parents=True)
    for fname in (
        "media_1798035595499_3033bd99.jpg",
        "media_1798035595521_0dcb5da4.jpg",
        "media_1798035595514_403b7ed0.jpg",
        "media_1798035595544_3b142eaa.jpg",
        "media_1798035595541_ccd25921.jpg",
        "media_1798035595561_8bfb9160.jpg",
        "media_1798035595584_f09f1578.jpg",
    ):
        shutil.copy2(src / fname, raw_dir / fname)

    sres = label_mod.extract_slots_dataset("uaf", raw_dir=tmp_path / "raw", out_dir=tmp_path / "slots", dedupe_slot_mad=1.8)
    assert sres["raw_frames"] == 7
    assert sres["training_frames"] == 3
    assert sres["frames_used"] == 3
    assert sres["skipped_duplicates"] == 0
    assert sres["page_type_counts"] == {"training": 3, "home": 1, "uaf_detail": 1, "uaf_consult": 1, "event": 1}

    class _StubOcr:
        def read_line_with_score(self, _crop: Image.Image, upscale: float = 2.0, min_score: float = 0.0) -> tuple[str, float]:
            return ("1", 0.99)

    dres = label_mod.extract_digits_dataset(
        "uaf", raw_dir=tmp_path / "raw", out_dir=tmp_path / "digits", ocr=_StubOcr(), include_uaf_detail=True
    )
    assert dres["frames_used"] == 4  # 3 training + 1 uaf_detail
    assert dres["page_type_counts"] == {"training": 3, "home": 1, "uaf_detail": 1, "uaf_consult": 1, "event": 1}
    drows = [json.loads(ln) for ln in Path(dres["labels_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    detail_row = next(r for r in drows if r["image"].endswith("uaf_blue_0.png"))
    with Image.open(tmp_path / "digits" / detail_row["image"]) as dc:
        assert dc.width < 40  # saved digits-only right slice matching runtime uaf_plugin.py
