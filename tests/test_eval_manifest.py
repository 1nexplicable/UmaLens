"""Unit tests for the frozen v0.2.0 Track B evaluation manifest."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_EVAL_DIR = REPO_ROOT / "tools" / "eval"
if str(TOOLS_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_EVAL_DIR))

from generate_v020_manifest import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT,
    DEFAULT_SEED_BASE,
    RYOKA_CARD_ID,
    generate_manifest,
)

REQUIRED_CASE_KEYS = {
    "case_id",
    "seed",
    "goal_mode",
    "uma_id",
    "uma_stars",
    "card_ids",
    "card_lbs",
    "inheritance_blue",
    "inheritance_extra",
    "stat_targets",
    "stratum_blue",
    "stratum_difficulty",
}


def _load_db():
    with (DEFAULT_DATA_DIR / "umas.json").open("r", encoding="utf-8") as f:
        umas = {int(k): v for k, v in json.load(f).items()}
    with (DEFAULT_DATA_DIR / "support_cards.json").open("r", encoding="utf-8") as f:
        cards = {int(k): v for k, v in json.load(f).items()}
    return umas, cards


def test_manifest_determinism_and_frozen_file():
    m1 = generate_manifest(DEFAULT_DATA_DIR)
    m2 = generate_manifest(DEFAULT_DATA_DIR)
    assert m1 == m2

    assert DEFAULT_OUTPUT.exists(), f"Frozen manifest missing at {DEFAULT_OUTPUT}"
    on_disk = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    assert on_disk == m1

    b1 = json.dumps(m1, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    assert hashlib.sha256(DEFAULT_OUTPUT.read_bytes()).hexdigest() == hashlib.sha256(
        b1.encode("utf-8")
    ).hexdigest()


def test_manifest_schema_ids_blue_factors_and_seeds():
    umas, cards = _load_db()
    manifest = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    cases = manifest["cases"]

    assert manifest["counts"] == {"total": 600, "mode_a": 300, "mode_b": 300}
    assert len(cases) == 600

    seen_ids = set()
    seen_seeds = set()
    mode_counts = Counter()

    for case in cases:
        assert REQUIRED_CASE_KEYS.issubset(case.keys())
        cid = case["case_id"]
        assert cid not in seen_ids
        seen_ids.add(cid)

        seed = case["seed"]
        assert isinstance(seed, int)
        assert seed >= DEFAULT_SEED_BASE
        assert seed not in seen_seeds
        seen_seeds.add(seed)

        mode = case["goal_mode"]
        assert mode in ("rating", "custom_weights")
        mode_counts[mode] += 1

        uid = case["uma_id"]
        stars = case["uma_stars"]
        assert uid in umas
        assert 3 <= stars <= 5
        assert str(stars) in umas[uid]["initial_stats_by_star"]
        trainee_chara = int(umas[uid]["chara_id"])

        cids = case["card_ids"]
        lbs = case["card_lbs"]
        assert len(cids) == 6 and len(lbs) == 6
        assert len(set(cids)) == 6
        charas = set()
        for card_id, lb in zip(cids, lbs):
            assert card_id in cards
            assert 0 <= lb <= 4
            ch = int(cards[card_id]["chara_id"])
            assert ch != trainee_chara
            assert ch not in charas
            charas.add(ch)

        blue = case["inheritance_blue"]
        assert len(blue) == 5
        assert all(isinstance(v, int) and 0 <= v <= 18 for v in blue)
        assert sum(blue) <= 18

        extra = case["inheritance_extra"]
        assert len(extra) == 6
        assert all(isinstance(v, int) and v >= 0 for v in extra)

        targets = case["stat_targets"]
        assert len(targets) == 5
        assert all(isinstance(v, int) and 600 <= v <= 2000 for v in targets)

        assert case["stratum_blue"] in ("high_power_meta", "balanced", "weak_offmeta")
        assert case["stratum_difficulty"] in ("normal", "adverse")

    assert mode_counts["rating"] == 300
    assert mode_counts["custom_weights"] == 300


def test_manifest_stratum_balance_and_diversity():
    manifest = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    cases = manifest["cases"]

    for mode in ("rating", "custom_weights"):
        sub = [c for c in cases if c["goal_mode"] == mode]
        assert len(sub) == 300

        blue_counts = Counter(c["stratum_blue"] for c in sub)
        assert set(blue_counts.keys()) == {"high_power_meta", "balanced", "weak_offmeta"}
        assert blue_counts["high_power_meta"] >= 100
        assert blue_counts["balanced"] >= 80
        assert blue_counts["weak_offmeta"] >= 60

        diff_counts = Counter(c["stratum_difficulty"] for c in sub)
        assert diff_counts["normal"] == 210
        assert diff_counts["adverse"] == 90

        surfaces = Counter(c["surface"] for c in sub)
        assert surfaces["turf"] >= 200
        assert surfaces["dirt"] >= 30

        dists = Counter(c["distance_group"] for c in sub)
        assert set(dists.keys()) == {"short", "mile", "medium", "long"}
        assert all(v >= 40 for v in dists.values())

        stars = Counter(c["uma_stars"] for c in sub)
        assert set(stars.keys()) == {3, 4, 5}
        assert all(v >= 50 for v in stars.values())

        with_ryoka = sum(1 for c in sub if RYOKA_CARD_ID in c["card_ids"])
        without_ryoka = 300 - with_ryoka
        assert with_ryoka >= 150
        assert without_ryoka >= 80

        assert sum(1 for c in sub if min(c["card_lbs"]) == 4) >= 100
        assert sum(1 for c in sub if max(c["card_lbs"]) <= 2) >= 50
        assert len({c["uma_id"] for c in sub}) >= 80

        if mode == "custom_weights":
            assert len({tuple(c["stat_targets"]) for c in sub}) >= 8

        # Every adverse case should actually carry at least one adverse condition
        for c in sub:
            if c["stratum_difficulty"] == "adverse":
                has_low_lb = max(c["card_lbs"]) <= 3 and (sum(c["card_lbs"]) / 6.0) <= 2.5
                no_ryoka = RYOKA_CARD_ID not in c["card_ids"]
                weak_blue = c["stratum_blue"] == "weak_offmeta"
                assert has_low_lb or no_ryoka or weak_blue
