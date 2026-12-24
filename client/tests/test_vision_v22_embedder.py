"""Unit tests for Vision v2.2 Step 2: PortraitEmbedder, soft 6-card matcher, and NPC cleanup."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from client.core.state_tracker import DeckSlotState, StateTracker
from client.paths import get_vision_models_dir
from client.vision.core import (
    NEUTRAL_GRAY_RGB,
    PortraitEmbedder,
    build_slot_cost_matrix,
    cleanup_legacy_npc_portraits,
    extract_inner_portrait_crop,
    match_slots_to_deck_soft,
    update_prototype_ema,
)
from client.vision.core import portrait_embed as pe_mod
from client.vision.formation_parser import CardThumbMatcher

MODEL_PATH = get_vision_models_dir() / "portrait_embed_mnv3.onnx"


def _unit_vec(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return arr / float(np.linalg.norm(arr))


def test_extract_inner_portrait_crop_masks_outer_ring_and_corners() -> None:
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    # Fill outer border region bright magenta (simulates rainbow glow + badge + hint)
    frame[:, :] = (255, 0, 255)
    yy, xx = np.ogrid[:200, :200]
    cx, cy, radius = 100, 100, 40
    inner_r = int(round(radius * 0.62))
    inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (inner_r * inner_r)
    frame[inside] = (40, 120, 200)

    out_np = extract_inner_portrait_crop(frame, cx, cy, radius, inner_ratio=0.62, out_size=96)
    out_pil = extract_inner_portrait_crop(Image.fromarray(frame), cx, cy, radius, inner_ratio=0.62, out_size=96)

    assert out_np.shape == (96, 96, 3)
    assert out_np.dtype == np.uint8
    assert np.array_equal(out_np, out_pil)

    # All 4 square corners MUST be exact neutral gray (128, 128, 128).
    for r, c in ((0, 0), (0, 95), (95, 0), (95, 95)):
        assert tuple(out_np[r, c].tolist()) == NEUTRAL_GRAY_RGB

    # Center pixel matches inner blue color, and no bright outer magenta leaks in.
    assert tuple(out_np[48, 48].tolist()) == (40, 120, 200)
    magenta_mask = (out_np[:, :, 0] > 230) & (out_np[:, :, 1] < 20) & (out_np[:, :, 2] > 230)
    assert int(magenta_mask.sum()) == 0

    # Near-edge center does not raise and keeps neutral gray padding.
    edge_out = extract_inner_portrait_crop(frame, 4, 4, 40, inner_ratio=0.62, out_size=96)
    assert edge_out.shape == (96, 96, 3)
    assert tuple(edge_out[0, 0].tolist()) == NEUTRAL_GRAY_RGB


def test_portrait_embedder_dynamic_batch_norms_and_thread_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    if not MODEL_PATH.is_file():
        pytest.skip("portrait_embed_mnv3.onnx not exported locally")

    import onnxruntime as ort

    recorded: dict[str, int] = {}
    orig_session_cls = ort.InferenceSession

    class _SpySession:
        def __new__(cls, path, sess_options=None, providers=None):
            assert sess_options is not None
            recorded["intra"] = int(sess_options.intra_op_num_threads)
            recorded["inter"] = int(sess_options.inter_op_num_threads)
            recorded["providers"] = list(providers or [])
            return orig_session_cls(path, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(ort, "InferenceSession", _SpySession)

    embedder = PortraitEmbedder(model_path=MODEL_PATH)
    assert embedder.available is True
    assert recorded["intra"] == 2
    assert recorded["inter"] == 1
    assert recorded["providers"] == ["CPUExecutionProvider"]

    empty = embedder.embed_batch([])
    assert empty.shape[0] == 0

    rng = np.random.default_rng(7)
    for b in (1, 5, 8):
        batch = rng.integers(0, 256, size=(b, 96, 96, 3), dtype=np.uint8)
        embs = embedder.embed_batch(batch)
        assert embs.shape == (b, embedder.embed_dim)
        assert embs.dtype == np.float32
        norms = np.linalg.norm(embs, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)

    # Same image embedded alone vs inside batch matches tightly.
    sample = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    one = embedder.embed_one(sample)
    assert one is not None
    five = embedder.embed_batch([sample] * 5)
    assert np.allclose(one, five[0], atol=1e-4)


def test_portrait_embedder_missing_model_graceful_fallback(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.onnx"
    embedder = PortraitEmbedder(model_path=missing)
    assert embedder.available is False
    assert embedder.load_error is not None
    dummy = np.full((96, 96, 3), 128, dtype=np.uint8)
    assert embedder.embed_one(dummy) is None
    assert embedder.try_embed_batch([dummy]) is None
    with pytest.raises(RuntimeError):
        embedder.embed_batch([dummy])


def test_portrait_embed_module_has_no_scipy_dependency() -> None:
    tree = ast.parse(Path(pe_mod.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "scipy" not in imported


def test_update_prototype_ema_normalizes_and_blends() -> None:
    v0 = _unit_vec([1.0, 0.0, 0.0, 0.0])
    v1 = _unit_vec([0.0, 1.0, 0.0, 0.0])

    init = update_prototype_ema(None, v0 * 5.0, alpha=0.25)
    assert np.allclose(init, v0, atol=1e-5)
    assert np.isclose(np.linalg.norm(init), 1.0, atol=1e-5)

    blended = update_prototype_ema(init, v1, alpha=0.25)
    expected = _unit_vec([0.75, 0.25, 0.0, 0.0])
    assert np.allclose(blended, expected, atol=1e-5)
    assert np.isclose(np.linalg.norm(blended), 1.0, atol=1e-5)


def test_soft_matcher_6card_disambiguation_global_assignment() -> None:
    e_spd0 = _unit_vec([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    e_spd1 = _unit_vec([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    e_wit0 = _unit_vec([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    e_wit1 = _unit_vec([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    e_guts = _unit_vec([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    e_grp = _unit_vec([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    deck = [
        DeckSlotState(slot_index=0, card_id=30028, lb=4, card_type=0, bond=40),
        DeckSlotState(slot_index=1, card_id=30161, lb=4, card_type=0, bond=40),
        DeckSlotState(slot_index=2, card_id=30088, lb=4, card_type=4, bond=40),
        DeckSlotState(slot_index=3, card_id=30172, lb=4, card_type=4, bond=40),
        DeckSlotState(slot_index=4, card_id=30019, lb=4, card_type=3, bond=40),
        DeckSlotState(slot_index=5, card_id=30188, lb=4, card_type=6, bond=40),
    ]
    prototypes = {0: e_spd0, 1: e_spd1, 2: e_wit0, 3: e_wit1, 4: e_guts, 5: e_grp}

    observed = [
        {"is_npc": True, "npc_role": "director"},
        {"is_npc": False, "card_type": "wit", "embedding": _unit_vec([0.0, 0.0, 0.1, 0.99, 0.0, 0.0])},
        {"is_npc": False, "card_type": "speed", "embedding": _unit_vec([0.1, 0.99, 0.0, 0.0, 0.0, 0.0])},
        {"is_npc": False, "card_type": "speed", "embedding": _unit_vec([0.98, 0.15, 0.0, 0.0, 0.0, 0.0])},
        {"is_npc": False, "card_type": "wit", "embedding": _unit_vec([0.0, 0.0, 0.99, 0.1, 0.0, 0.0])},
    ]

    assigned = match_slots_to_deck_soft(observed, deck, "speed", prototypes=prototypes)
    # NPC at index 0 is skipped; 2 speeds and 2 wits disambiguated exactly.
    assert assigned == {1: 3, 2: 1, 3: 0, 4: 2}


def test_soft_matcher_group_card_rainbow_exempt_and_stat_soft_penalty() -> None:
    vec = _unit_vec([1.0, 0.0, 0.0, 0.0])
    grp_deck = [DeckSlotState(slot_index=0, card_id=30188, lb=4, card_type=6, bond=60)]
    spd_deck = [DeckSlotState(slot_index=0, card_id=30028, lb=4, card_type=0, bond=60)]

    obs_no_rb = [{"is_npc": False, "card_type": "group", "has_rainbow": False, "embedding": vec}]
    obs_rb = [{"is_npc": False, "card_type": "group", "has_rainbow": True, "embedding": vec}]

    # Group card (type 6) is EXEMPT from rainbow mismatch penalty on every tab.
    for tab in ("speed", "stamina", "power", "guts", "wit"):
        c0 = build_slot_cost_matrix(obs_no_rb, grp_deck, tab, prototypes={0: vec})[0, 0]
        c1 = build_slot_cost_matrix(obs_rb, grp_deck, tab, prototypes={0: vec})[0, 0]
        assert np.isclose(c0, c1, atol=1e-9)

    # Normal stat card (type 0 = speed) gets soft penalty on non-speed tab when has_rainbow=True.
    obs_spd_no = [{"is_npc": False, "card_type": "speed", "has_rainbow": False, "embedding": vec}]
    obs_spd_rb = [{"is_npc": False, "card_type": "speed", "has_rainbow": True, "embedding": vec}]
    c_on_speed = build_slot_cost_matrix(obs_spd_rb, spd_deck, "speed", prototypes={0: vec})[0, 0]
    c_on_guts = build_slot_cost_matrix(obs_spd_rb, spd_deck, "guts", prototypes={0: vec})[0, 0]
    c_on_guts_no_rb = build_slot_cost_matrix(obs_spd_no, spd_deck, "guts", prototypes={0: vec})[0, 0]
    assert np.isclose(c_on_speed, c_on_guts_no_rb, atol=1e-9)
    assert np.isclose(c_on_guts - c_on_guts_no_rb, 0.12, atol=1e-6)

    # Soft penalty does NOT break a strong visual match (cos_diff > 0.12).
    deck_two_spd = [
        DeckSlotState(slot_index=0, card_id=30028, lb=4, card_type=0, bond=60),
        DeckSlotState(slot_index=1, card_id=30161, lb=4, card_type=0, bond=60),
    ]
    p0 = _unit_vec([1.0, 0.0])
    p1 = _unit_vec([0.0, 1.0])
    obs_strong = [{"is_npc": False, "card_type": "speed", "has_rainbow": True, "embedding": _unit_vec([0.99, 0.1])}]
    assert match_slots_to_deck_soft(obs_strong, deck_two_spd, "guts", prototypes={0: p0, 1: p1}) == {0: 0}


def test_soft_matcher_bond_is_weak_tiebreaker_and_friend_group_tolerant() -> None:
    p_same = _unit_vec([1.0, 0.0])
    deck = [
        DeckSlotState(slot_index=0, card_id=30028, lb=4, card_type=0, bond=10),
        DeckSlotState(slot_index=1, card_id=30161, lb=4, card_type=0, bond=90),
    ]
    # Identical embeddings: weak bond tie-breaker picks slot 1 (bond=90) for bars=4 / bond_est=85.
    obs_tie = [{"is_npc": False, "card_type": "speed", "bond_bars": 4, "bond_est": 85, "embedding": p_same}]
    assert match_slots_to_deck_soft(obs_tie, deck, "speed", prototypes={0: p_same, 1: p_same}) == {0: 1}

    # Strong embedding difference overrides bond mismatch (single misread never locks out).
    p0 = _unit_vec([1.0, 0.0])
    p1 = _unit_vec([0.0, 1.0])
    obs_strong = [{"is_npc": False, "card_type": "speed", "bond_bars": 4, "bond_est": 85, "embedding": _unit_vec([0.98, 0.2])}]
    assert match_slots_to_deck_soft(obs_strong, deck, "speed", prototypes={0: p0, 1: p1}) == {0: 0}

    # Friend (5) vs Group (6) cross-tolerance penalty < regular mismatch penalty.
    fg_deck = [
        DeckSlotState(slot_index=0, card_id=30188, lb=4, card_type=6, bond=50),
        DeckSlotState(slot_index=1, card_id=30028, lb=4, card_type=0, bond=50),
    ]
    obs_friend = [{"is_npc": False, "card_type": "friend", "embedding": p0}]
    costs = build_slot_cost_matrix(obs_friend, fg_deck, "speed", prototypes={0: p0, 1: p0})
    assert costs[0, 0] < costs[0, 1]
    assert match_slots_to_deck_soft(obs_friend, fg_deck, "speed", prototypes={0: p0, 1: p0}) == {0: 0}


def test_cleanup_legacy_npc_portraits_isolated_tmp_path(tmp_path: Path) -> None:
    pdir = tmp_path / "portraits"
    pdir.mkdir()

    # Support card files & metadata (must be preserved)
    card_file = pdir / "speed_abc123.png"
    card_file.write_bytes(b"card")
    # Legacy NPC files (indexed + orphan)
    npc_indexed = pdir / "npc_111111.png"
    npc_indexed.write_bytes(b"npc1")
    npc_flag_only = pdir / "weird_role.png"
    npc_flag_only.write_bytes(b"npc2")
    npc_orphan = pdir / "npc_orphan.png"
    npc_orphan.write_bytes(b"npc3")

    idx_path = pdir / "index.json"
    idx_path.write_text(
        json.dumps(
            {
                "speed_abc123": {"file": "speed_abc123.png", "is_npc": False, "card_type": "speed"},
                "npc_111111": {"file": "npc_111111.png", "is_npc": True, "npc_role": "director"},
                "weird_role": {"file": "weird_role.png", "is_npc": True, "npc_role": "reporter"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    stats = cleanup_legacy_npc_portraits(pdir)
    assert stats["removed_files"] == 3
    assert stats["removed_index_entries"] == 2

    assert card_file.is_file()
    assert not npc_indexed.exists()
    assert not npc_flag_only.exists()
    assert not npc_orphan.exists()

    remaining = json.loads(idx_path.read_text(encoding="utf-8"))
    assert list(remaining.keys()) == ["speed_abc123"]

    # Non-existent dir is a safe no-op.
    assert cleanup_legacy_npc_portraits(tmp_path / "missing") == {"removed_files": 0, "removed_index_entries": 0}


def test_state_tracker_soft_matcher_prototypes_swap_and_reset() -> None:
    tracker = StateTracker(
        scenario="uaf",
        deck_cards=[(30028, 4), (30161, 4), (30088, 4), (30172, 4), (30019, 4), (30188, 4)],
    )
    # Configure two speed slots (0, 1) explicitly for deterministic test
    tracker.state.deck[0].card_type = 0
    tracker.state.deck[1].card_type = 0
    e0 = _unit_vec([1.0, 0.0, 0.0, 0.0])
    e1 = _unit_vec([0.0, 1.0, 0.0, 0.0])

    tracker.set_slot_prototype(0, e0)
    tracker.set_slot_prototype(1, e1)
    tracker.state.deck[0].portrait_id = "spd_a"
    tracker.state.deck[1].portrait_id = "spd_b"

    # Deliberately pass portrait_id matching slot 0 with embedding matching slot 1 -> soft matcher trusts embedding!
    tracker._map_portraits_to_tab(
        "speed",
        [
            {"is_npc": False, "card_type": "speed", "portrait_id": "spd_a", "bond_bars": 2, "bond_est": 45, "embedding": _unit_vec([0.05, 0.99, 0.0, 0.0])},
            {"is_npc": False, "card_type": "speed", "portrait_id": "spd_b", "bond_bars": 3, "bond_est": 65, "embedding": _unit_vec([0.99, 0.05, 0.0, 0.0])},
        ],
    )
    assert tracker.state.training_distribution["speed"]["cards"] == [1, 0]

    # Prototype for slot 0 updated via EMA (stays unit-normalized and moves slightly toward [0.99, 0.05]).
    p0_after = tracker.get_slot_prototype(0)
    assert p0_after is not None
    assert np.isclose(np.linalg.norm(p0_after), 1.0, atol=1e-5)
    assert p0_after[1] > 0.0

    # Swap helper swaps both portrait_ids and prototypes.
    p1_before = tracker.get_slot_prototype(1)
    tracker.swap_deck_slot_prototypes(0, 1)
    assert tracker.state.deck[0].portrait_id == "spd_b"
    assert tracker.state.deck[1].portrait_id == "spd_a"
    assert np.allclose(tracker.get_slot_prototype(0), p1_before, atol=1e-6)
    assert np.allclose(tracker.get_slot_prototype(1), p0_after, atol=1e-6)

    # Backward compatibility: no embeddings still maps via portrait_id.
    tracker._map_portraits_to_tab(
        "power",
        [{"is_npc": False, "card_type": "speed", "portrait_id": "spd_a", "bond_bars": 2, "bond_est": 50}],
    )
    assert tracker.state.training_distribution["power"]["cards"] == [1]

    # set_deck_ids resets prototypes.
    tracker.set_deck_ids([(30028, 4), (30161, 4), (30088, 4), (30172, 4), (30019, 4), (30188, 4)])
    assert tracker.get_slot_prototype(0) is None
    assert tracker.get_slot_prototype(1) is None


def test_card_thumb_matcher_embedder_path_and_fallback(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    crop_a = np.zeros((48, 64, 3), dtype=np.uint8)
    crop_a[:, :32] = (20, 140, 240)
    crop_a[:, 32:] = (240, 220, 180)
    crop_a[10:38, 18:46] = (rng.integers(40, 220, size=(28, 28, 3), dtype=np.uint8))

    crop_b = np.zeros((48, 64, 3), dtype=np.uint8)
    crop_b[:24, :] = (230, 70, 90)
    crop_b[24:, :] = (40, 50, 90)

    # 1) Fake embedder path (deterministic unit vectors) + npz persistence.
    class _StubEmbedder:
        def __init__(self) -> None:
            self.available = True
            self.embed_dim = 4
            self.calls = 0

        def _vec(self, img: np.ndarray) -> np.ndarray:
            arr = np.asarray(img, dtype=np.float32)
            # Separate crop_a vs crop_b decisively by blue vs red mean.
            if float(arr[:, :, 2].mean()) > float(arr[:, :, 0].mean()):
                return _unit_vec([1.0, 0.0, 0.0, 0.0])
            return _unit_vec([0.0, 1.0, 0.0, 0.0])

        def embed_one(self, img: np.ndarray) -> np.ndarray:
            self.calls += 1
            return self._vec(img)

        def try_embed_batch(self, imgs):
            self.calls += 1
            return np.stack([self._vec(im) for im in imgs], axis=0)

    cache_emb = tmp_path / "thumbs_emb"
    stub = _StubEmbedder()
    m1 = CardThumbMatcher(cache_dir=cache_emb, embedder=stub)
    assert m1.register(30028, crop_a, card_type_id=0, cn_name="CardA") == "30028"
    assert m1.register(30019, crop_b, card_type_id=3, cn_name="CardB") == "30019"
    assert (cache_emb / CardThumbMatcher.EMBEDDINGS_FILENAME).is_file()
    assert m1.match(crop_a, expected_card_type_id=0)[0] == 30028
    assert m1.match(crop_b, expected_card_type_id=3)[0] == 30019

    # Reload into a fresh matcher -> reuses embeddings.npz without calling try_embed_batch.
    stub2 = _StubEmbedder()
    m2 = CardThumbMatcher(cache_dir=cache_emb, embedder=stub2)
    m2._ensure_loaded()
    assert stub2.calls == 0
    assert m2.match(crop_a, expected_card_type_id=0) == (30028, 1.0)

    # 2) Unavailable ONNX fallback uses RGB+Sobel+HSV matcher transparently.
    cache_fb = tmp_path / "thumbs_fb"
    missing_embedder = PortraitEmbedder(model_path=tmp_path / "absent.onnx")
    assert missing_embedder.available is False
    m_fb = CardThumbMatcher(cache_dir=cache_fb, embedder=missing_embedder)
    assert m_fb.register(30028, crop_a, card_type_id=0, cn_name="CardA") == "30028"
    assert m_fb.register(30019, crop_b, card_type_id=3, cn_name="CardB") == "30019"
    assert not (cache_fb / CardThumbMatcher.EMBEDDINGS_FILENAME).exists()
    cid, score = m_fb.match(crop_a, expected_card_type_id=0)
    assert cid == 30028
    assert score >= 0.99

    # 3) Real ONNX integration smoke check when exported locally.
    if MODEL_PATH.is_file():
        cache_real = tmp_path / "thumbs_real"
        m_real = CardThumbMatcher(cache_dir=cache_real)
        assert m_real.register(30028, crop_a, card_type_id=0, cn_name="CardA") == "30028"
        assert m_real.register(30019, crop_b, card_type_id=3, cn_name="CardB") == "30019"
        bright_a = np.clip(crop_a.astype(np.float32) * 1.12, 0, 255).astype(np.uint8)
        cid_r, score_r = m_real.match(bright_a, expected_card_type_id=0)
        assert cid_r == 30028
        assert score_r >= 0.90
