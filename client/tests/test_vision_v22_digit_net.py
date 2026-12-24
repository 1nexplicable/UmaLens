"""Unit tests for Vision v2.2 Core DigitNet (client wrapper + ONNX parity + synth checks)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from client.vision.core.digit_net import (
    DIGIT_VOCAB,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    NUM_CLASSES,
    OUTPUT_STEPS,
    CoreDigitNet,
    ctc_greedy_decode,
    default_digit_model_path,
    is_empty_digit_crop,
    is_max_label_crop,
    preprocess_digit_batch,
    preprocess_digit_crop,
    validate_digit_value,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_font(size: int = 36) -> Any:
    for name in ("ARLRDBD.TTF", "arialbd.ttf", "msyhbd.ttc"):
        p = Path("C:/Windows/Fonts") / name
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _render_box(text: str, bg: tuple[int, int, int], fg: tuple[int, int, int], size: tuple[int, int] = (120, 48)) -> Image.Image:
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    font = _load_font(int(size[1] * 0.72))
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
    tx = (size[0] - (x1 - x0)) // 2 - x0
    ty = (size[1] - (y1 - y0)) // 2 - y0
    d.text((tx, ty), text, font=font, fill=fg)
    return im


def _logits_for_sequence(seq: list[int], prob: float = 0.96) -> np.ndarray:
    """Build deterministic [T, C] raw logits peaking on the given class index sequence."""
    hi = float(np.log(prob * (NUM_CLASSES - 1) / max(1e-6, 1.0 - prob)))
    logits = np.zeros((OUTPUT_STEPS, NUM_CLASSES), dtype=np.float32)
    for t, k in enumerate(seq):
        logits[t, k] = hi
    for t in range(len(seq), OUTPUT_STEPS):
        logits[t, 0] = hi
    return logits


def test_vocab_and_ctc_greedy_decode() -> None:
    assert DIGIT_VOCAB == ("", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "%", "/")
    assert NUM_CLASSES == 14

    # Collapse repeated non-blank tokens; separate repeats with blank (0).
    # '+'=11, '1'=2, '0'=1, '0'=1, '%'=12 -> "+100%"
    seq_plus100 = [0, 11, 11, 0, 2, 0, 1, 0, 1, 1, 0, 12]
    # All blank -> ("", 0.0)
    seq_blank = [0] * OUTPUT_STEPS
    # Low confidence (< 0.55) -> ("", 0.0)
    seq_low = _logits_for_sequence([2, 3], prob=0.35)

    batch = np.stack([_logits_for_sequence(seq_plus100, prob=0.95), _logits_for_sequence(seq_blank, prob=0.95), seq_low], axis=0)
    decoded = ctc_greedy_decode(batch)
    assert decoded[0][0] == "+100%"
    assert decoded[0][1] > 0.90
    assert decoded[1] == ("", 0.0)
    assert decoded[2] == ("", 0.0)


def test_preprocess_height_preserving_pad() -> None:
    # Narrow tall crop (e.g. single digit "7") -> scaled to H=32, right-edge replicated to W=96
    narrow = Image.new("RGB", (20, 64), (255, 255, 255))
    narrow.paste((20, 120, 240), (15, 0, 20, 64))
    t_narrow = preprocess_digit_crop(narrow)
    assert t_narrow.shape == (3, INPUT_HEIGHT, INPUT_WIDTH)
    assert t_narrow.dtype == np.float32
    assert 0.0 <= float(t_narrow.min()) <= float(t_narrow.max()) <= 1.0
    # Right-edge padded columns should replicate the blue edge stripe.
    assert np.allclose(t_narrow[:, :, 50], t_narrow[:, :, -1], atol=1e-3)

    # Wide crop -> squashed horizontally to W=96
    wide = Image.new("RGB", (240, 40), (10, 20, 30))
    t_wide = preprocess_digit_crop(wide)
    assert t_wide.shape == (3, INPUT_HEIGHT, INPUT_WIDTH)

    # Empty batch
    empty = preprocess_digit_batch([])
    assert empty.shape == (0, 3, INPUT_HEIGHT, INPUT_WIDTH)


def test_empty_and_max_interceptors() -> None:
    # Pure uniform background & gentle gradient -> empty
    assert is_empty_digit_crop(Image.new("RGB", (100, 40), (240, 242, 245)))
    grad = np.tile(np.linspace(120, 150, 100, dtype=np.uint8)[None, :, None], (40, 1, 3))
    assert is_empty_digit_crop(grad)

    # Numeric crop -> NOT empty and NOT MAX
    num_crop = _render_box("1200", bg=(255, 255, 255), fg=(110, 70, 35))
    slash_crop = _render_box("/1400", bg=(255, 255, 255), fg=(160, 110, 35))
    pct_crop = _render_box("100%", bg=(20, 145, 245), fg=(255, 255, 255))
    for c in (num_crop, slash_crop, pct_crop):
        assert not is_empty_digit_crop(c)
        assert not is_max_label_crop(c)

    # MAX crops (dark-on-light and white-on-dark) -> intercepted by is_max_label_crop
    max_light = _render_box("MAX", bg=(255, 255, 255), fg=(130, 80, 25))
    max_dark = _render_box("MAX", bg=(235, 130, 20), fg=(255, 255, 255))
    assert not is_empty_digit_crop(max_light)
    assert is_max_label_crop(max_light)
    assert is_max_label_crop(max_dark)


def test_validate_digit_value_ranges() -> None:
    assert validate_digit_value("238", "stat") == 238
    assert validate_digit_value("2500", "stat") == 2500
    assert validate_digit_value("2501", "stat") is None
    assert validate_digit_value("+21", "stat") is None

    assert validate_digit_value("/1632", "cap") == 1632
    assert validate_digit_value("1200", "cap") == 1200
    assert validate_digit_value("/900", "cap") is None
    assert validate_digit_value("/2600", "cap") is None

    assert validate_digit_value("9999", "skill_pt") == 9999
    assert validate_digit_value("10000", "skill_pt") is None

    assert validate_digit_value("+43", "delta") == 43
    assert validate_digit_value("0", "delta") == 0
    assert validate_digit_value("+251", "delta") is None
    assert validate_digit_value("43%", "delta") is None

    assert validate_digit_value("0%", "fail_rate") == 0
    assert validate_digit_value("100%", "fail_rate") == 100
    assert validate_digit_value("101%", "fail_rate") is None

    assert validate_digit_value("1", "facility_level") == 1
    assert validate_digit_value("5", "facility_level") == 5
    assert validate_digit_value("0", "facility_level") is None
    assert validate_digit_value("6", "facility_level") is None

    assert validate_digit_value("0", "uaf_level") == 0
    assert validate_digit_value("100", "uaf_level") == 100
    assert validate_digit_value("101", "uaf_level") is None

    assert validate_digit_value("0", "turn") == 0
    assert validate_digit_value("78", "turn") == 78
    assert validate_digit_value("79", "turn") is None


def test_single_box_low_conf_and_invalid_ocr_fallback() -> None:
    class _FakeSession:
        def __init__(self) -> None:
            self.calls = 0

        def get_inputs(self) -> list[Any]:
            return [type("Inp", (), {"name": "crops"})()]

        def run(self, _outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.calls += 1
            x = feed["crops"]
            assert x.shape[0] == 3  # empty + MAX filtered before ORT
            return [
                np.stack(
                    [
                        _logits_for_sequence([3, 2, 9], prob=0.98),  # "218" high conf stat -> net
                        _logits_for_sequence([11, 2], prob=0.62),    # "+1" low conf (< 0.75) -> ocr
                        _logits_for_sequence([10, 0, 10, 1], prob=0.98), # "990" invalid fail_rate -> ocr
                    ],
                    axis=0,
                )
            ]

    class _FakeOcr:
        def __init__(self) -> None:
            self.calls = 0

        def read_line(self, _img: Image.Image) -> str:
            self.calls += 1
            return "+7" if self.calls == 1 else "12%"

    fake_sess = _FakeSession()
    fake_ocr = _FakeOcr()
    net = CoreDigitNet(session=fake_sess, conf_threshold=0.75)

    crops = [
        Image.new("RGB", (80, 32), (245, 245, 245)),                # empty
        _render_box("MAX", (255, 255, 255), (120, 75, 25)),         # MAX
        _render_box("218", (255, 255, 255), (110, 65, 30)),         # net
        _render_box("+7", (60, 180, 60), (255, 255, 255)),          # low conf -> ocr
        _render_box("12%", (20, 145, 245), (255, 255, 255)),        # invalid range -> ocr
    ]
    kinds = ["stat", "cap", "stat", "delta", "fail_rate"]
    res = net.read_batch(crops, field_kinds=kinds, ocr_fallback=fake_ocr)

    assert fake_sess.calls == 1  # single batched call
    assert fake_ocr.calls == 2   # only the 2 bad boxes fell back
    assert [(r.source, r.value) for r in res] == [
        ("empty", None),
        ("max", None),
        ("net", 218),
        ("ocr", 7),
        ("ocr", 12),
    ]


def test_missing_onnx_graceful_fallback(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.onnx"
    net = CoreDigitNet(model_path=missing)
    assert not net.available
    assert net.load_error

    class _Ocr:
        def read_line(self, _img: Image.Image) -> str:
            return "+21"

    crop = _render_box("+21", (60, 180, 60), (255, 255, 255))
    res = net.read_batch([crop], field_kinds=["delta"], ocr_fallback=_Ocr())
    assert len(res) == 1
    assert res[0].source == "ocr"
    assert res[0].value == 21

    res_no_ocr = net.read_batch([crop], field_kinds=["delta"], ocr_fallback=None)
    assert res_no_ocr[0].source == "unavailable"
    assert res_no_ocr[0].value is None


def test_onnx_dynamic_batch_threads_and_v0_accuracy() -> None:
    model_path = default_digit_model_path()
    if not model_path.is_file():
        pytest.skip(f"Core DigitNet ONNX not present at {model_path}")

    net = CoreDigitNet(model_path=model_path)
    assert net.available
    assert net.session is not None
    opts = net.session.get_session_options()
    assert opts.intra_op_num_threads == 2
    assert opts.inter_op_num_threads == 1
    assert model_path.stat().st_size < int(1.5 * 1024 * 1024)

    # Dynamic batch shapes B=1, 8, 24
    rng = np.random.default_rng(7)
    for bs in (1, 8, 24):
        x = rng.random((bs, 3, INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)
        out = net.infer_logits(x)
        assert out.shape == (bs, OUTPUT_STEPS, NUM_CLASSES)
        assert np.isfinite(out).all()

    # Held-out synthetic batch accuracy (using synth_digits.py with a fresh seed)
    synth_path = REPO_ROOT / "training" / "vision" / "synth_digits.py"
    spec = importlib.util.spec_from_file_location("_test_synth_digits", synth_path)
    assert spec is not None and spec.loader is not None
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)
    imgs, labels, _styles = synth.generate_dataset(200, seed=99123, workers=1)
    decoded = net.read_texts([imgs[i] for i in range(len(labels))])
    exact = sum(1 for (pred, _conf), truth in zip(decoded, labels) if pred == str(truth))
    acc = exact / len(labels)
    assert acc >= 0.96, f"v0 synthetic batch accuracy too low: {exact}/{len(labels)} ({acc:.3f})"
