#!/usr/bin/env python3
"""Deterministic generator for the frozen Umalens v0.2.0 Track B evaluation manifest.

Reads data/umas.json and data/support_cards.json to validate every generated ID,
enforces legal blue factor bounds (0..18 each, sum <= 18) and unique card/chara
constraints, uses seeds strictly disjoint from selfplay seeds, and stratifies
300 Mode A + 300 Mode B = 600 cases across umas, decks, blue factors, targets,
and normal/adverse difficulty strata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUTPUT = REPO_ROOT / ".gemini" / "v020_eval" / "track_b_manifest_v020.json"

SCHEMA_VERSION = "v0.2.0-eval-manifest-v1"
RYOKA_CARD_ID = 30188
DEFAULT_SEED_BASE = 900_000_000
MODE_B_SEED_OFFSET = 1_000_000
SEED_STRIDE = 97
DEFAULT_RNG_SEED = 20261229
DEFAULT_CASES_PER_MODE = 300

# Classic UAF meta templates (matching src/nn/selfplay.cpp)
META_DECK_TEMPLATES: tuple[tuple[int, ...], ...] = (
    (30161, 30186, 30183, 30187, 30172, 30188),
    (30161, 30134, 30183, 30187, 30147, 30188),
    (30028, 30107, 30186, 30187, 30172, 30188),
    (30161, 30186, 30016, 30183, 30172, 30188),
)

# Legal blue-factor pools: every entry has 5 ints in [0, 18] and sum <= 18.
BLUE_POOLS: dict[str, tuple[tuple[int, ...], ...]] = {
    "high_power_meta": (
        (0, 0, 18, 0, 0),
        (9, 0, 9, 0, 0),
        (0, 9, 9, 0, 0),
        (9, 3, 6, 0, 0),
        (6, 0, 12, 0, 0),
        (0, 0, 15, 3, 0),
        (3, 3, 12, 0, 0),
        (0, 6, 12, 0, 0),
    ),
    "balanced": (
        (6, 6, 6, 0, 0),
        (6, 0, 6, 6, 0),
        (9, 0, 3, 0, 6),
        (6, 3, 3, 3, 3),
        (3, 6, 6, 3, 0),
        (3, 3, 6, 3, 3),
        (0, 6, 6, 0, 6),
        (6, 3, 6, 0, 3),
    ),
    "weak_offmeta": (
        (3, 0, 0, 3, 0),
        (0, 3, 0, 6, 0),
        (6, 0, 0, 0, 3),
        (0, 0, 0, 9, 0),
        (3, 3, 0, 0, 3),
        (0, 0, 3, 3, 6),
        (0, 0, 0, 0, 9),
        (3, 0, 3, 0, 0),
        (0, 3, 0, 3, 3),
        (0, 0, 0, 6, 6),
    ),
}

MODE_A_DEFAULT_TARGETS: list[int] = [1400, 1000, 1200, 1000, 1200]

MODE_B_TARGET_TEMPLATES: dict[str, tuple[tuple[int, ...], ...]] = {
    "short": (
        (1700, 800, 1350, 1150, 1250),
        (1650, 850, 1300, 1100, 1200),
        (1650, 1100, 1250, 1150, 1200),
        (1500, 800, 1200, 1000, 1150),
    ),
    "mile": (
        (1700, 900, 1300, 1100, 1250),
        (1650, 950, 1300, 1050, 1200),
        (1650, 1100, 1250, 1150, 1200),
        (1600, 1000, 1200, 1250, 1200),
    ),
    "medium": (
        (1650, 1100, 1250, 1150, 1200),
        (1600, 1150, 1250, 1050, 1200),
        (1550, 1250, 1200, 1000, 1150),
        (1600, 1050, 1200, 1150, 1200),
    ),
    "long": (
        (1550, 1300, 1200, 1000, 1150),
        (1500, 1350, 1150, 1000, 1150),
        (1600, 1250, 1200, 1000, 1200),
        (1450, 1300, 1100, 950, 1100),
    ),
}

ADVERSE_MODE_B_TARGETS: tuple[tuple[int, ...], ...] = (
    (1400, 950, 1100, 950, 1100),
    (1450, 900, 1150, 1000, 1100),
    (1500, 1050, 1150, 950, 1100),
    (1350, 1100, 1050, 900, 1050),
)


def _load_db(data_dir: Path) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    with (data_dir / "umas.json").open("r", encoding="utf-8") as f:
        raw_umas = json.load(f)
    with (data_dir / "support_cards.json").open("r", encoding="utf-8") as f:
        raw_cards = json.load(f)
    umas = {int(k): v for k, v in raw_umas.items()}
    cards = {int(k): v for k, v in raw_cards.items()}
    return umas, cards


def _uma_surface(uma: dict[str, Any]) -> str:
    apts = uma.get("aptitudes", {})
    if apts.get("dirt") in ("A", "B"):
        return "dirt"
    return "turf"


def _uma_distances(uma: dict[str, Any]) -> list[str]:
    apts = uma.get("aptitudes", {})
    dists = [d for d in ("short", "mile", "medium", "long") if apts.get(d) in ("A", "B")]
    return dists if dists else ["medium"]


def _build_uma_pools(
    umas: dict[int, dict[str, Any]],
) -> tuple[dict[tuple[str, str], list[int]], list[int], list[int]]:
    valid_ids = sorted(
        uid
        for uid, u in umas.items()
        if u.get("is_cn_live", True)
        and all(str(st) in u.get("initial_stats_by_star", {}) for st in (3, 4, 5))
    )
    if not valid_ids:
        raise ValueError("No valid CN-live 3..5 star umas found in data/umas.json")

    by_bucket: dict[tuple[str, str], list[int]] = {}
    dirt_ids: list[int] = []
    turf_ids: list[int] = []
    for uid in valid_ids:
        u = umas[uid]
        surf = _uma_surface(u)
        if surf == "dirt":
            dirt_ids.append(uid)
        else:
            turf_ids.append(uid)
        for d in _uma_distances(u):
            by_bucket.setdefault((surf, d), []).append(uid)
    return by_bucket, turf_ids, dirt_ids


def _build_card_pools(
    cards: dict[int, dict[str, Any]],
) -> tuple[dict[int, list[int]], list[int]]:
    stat_pools: dict[int, list[int]] = {t: [] for t in range(5)}
    all_stat: list[int] = []
    for cid in sorted(cards):
        c = cards[cid]
        if not c.get("is_cn_live", True):
            continue
        if cid < 30000:
            continue
        ctype = int(c.get("card_type", -1))
        if 0 <= ctype <= 4:
            stat_pools[ctype].append(cid)
            all_stat.append(cid)
    if RYOKA_CARD_ID not in cards:
        raise ValueError(f"Ryoka SSR card_id {RYOKA_CARD_ID} missing from data/support_cards.json")
    for t in range(5):
        if not stat_pools[t]:
            raise ValueError(f"No valid CN-live stat SSR cards found for card_type={t}")
    return stat_pools, all_stat


def _pick_stratified_umas(
    count: int,
    by_bucket: dict[tuple[str, str], list[int]],
    turf_ids: list[int],
    dirt_ids: list[int],
    rng: random.Random,
) -> list[tuple[int, str, str]]:
    """Return list of (uma_id, surface, distance_group) with rich surface/distance coverage."""
    # Target ~15% dirt, ~85% turf; within turf balance short/mile/medium/long evenly.
    dirt_count = max(1, round(count * 0.15)) if dirt_ids else 0
    turf_count = count - dirt_count

    picks: list[tuple[int, str, str]] = []
    turf_dists = ("short", "mile", "medium", "long")
    turf_cursors: dict[str, list[int]] = {}
    for d in turf_dists:
        pool = list(by_bucket.get(("turf", d), turf_ids))
        rng.shuffle(pool)
        turf_cursors[d] = pool

    for i in range(turf_count):
        d = turf_dists[i % len(turf_dists)]
        pool = turf_cursors[d]
        uid = pool[(i // len(turf_dists)) % len(pool)]
        picks.append((uid, "turf", d))

    dirt_dists = [d for d in ("short", "mile", "medium", "long") if ("dirt", d) in by_bucket]
    if not dirt_dists:
        dirt_dists = ["mile"]
    dirt_pool = list(dirt_ids)
    rng.shuffle(dirt_pool)
    for i in range(dirt_count):
        d = dirt_dists[i % len(dirt_dists)]
        bucket = by_bucket.get(("dirt", d), dirt_pool)
        uid = bucket[(i // len(dirt_dists)) % len(bucket)]
        picks.append((uid, "dirt", d))

    rng.shuffle(picks)
    return picks


def _sample_deck(
    uma_chara_id: int,
    cards: dict[int, dict[str, Any]],
    stat_pools: dict[int, list[int]],
    all_stat: list[int],
    with_ryoka: bool,
    lb_profile: str,
    use_meta_template: bool,
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    used_charas: set[int] = {uma_chara_id}
    card_ids: list[int] = []

    if use_meta_template and with_ryoka:
        templates = list(META_DECK_TEMPLATES)
        rng.shuffle(templates)
        for tmpl in templates:
            if all(cid in cards and int(cards[cid]["chara_id"]) not in used_charas for cid in tmpl):
                card_ids = list(tmpl)
                break

    if not card_ids:
        if with_ryoka and int(cards[RYOKA_CARD_ID]["chara_id"]) not in used_charas:
            ryoka_first = True
            used_charas.add(int(cards[RYOKA_CARD_ID]["chara_id"]))
        else:
            ryoka_first = False

        needed = 5 if ryoka_first else 6
        if needed == 5:
            slot_types = [0, 0, 4, rng.choice([1, 2, 3]), rng.choice([0, 1, 2, 3, 4])]
        else:
            slot_types = [0, 0, 4, 2, 3, rng.choice([0, 1, 2, 3, 4])]
        rng.shuffle(slot_types)

        for st in slot_types:
            pool = stat_pools[st]
            chosen = None
            for _ in range(48):
                cand = rng.choice(pool)
                ch = int(cards[cand]["chara_id"])
                if ch not in used_charas and cand not in card_ids:
                    chosen = cand
                    break
            if chosen is None:
                for cand in all_stat:
                    ch = int(cards[cand]["chara_id"])
                    if ch not in used_charas and cand not in card_ids:
                        chosen = cand
                        break
            if chosen is None:
                raise RuntimeError("Unable to construct valid unique 6-card deck")
            card_ids.append(chosen)
            used_charas.add(int(cards[chosen]["chara_id"]))

        if ryoka_first:
            card_ids.append(RYOKA_CARD_ID)

    # Limit-break profiles
    if lb_profile == "mlb":
        lbs = [4] * 6
    elif lb_profile == "high_mix":
        lbs = [rng.choices([4, 3, 2], weights=[0.60, 0.30, 0.10], k=1)[0] for _ in range(6)]
    elif lb_profile == "mid_mix":
        lbs = [rng.choices([3, 2, 1, 0], weights=[0.25, 0.45, 0.20, 0.10], k=1)[0] for _ in range(6)]
    elif lb_profile == "low":
        lbs = [rng.choices([2, 1, 0], weights=[0.40, 0.35, 0.25], k=1)[0] for _ in range(6)]
    else:
        raise ValueError(f"Unknown lb_profile: {lb_profile}")

    return card_ids, lbs


def _build_mode_strata_plan(count: int, rng: random.Random) -> list[tuple[str, str, bool, str, bool]]:
    """Build deterministic plan of (stratum_difficulty, stratum_blue, with_ryoka, lb_profile, use_meta).

    For count=300:
      - normal: 210 (70%) -> 120 high_power_meta + 90 balanced
      - adverse: 90 (30%) -> 75 weak_offmeta + 15 balanced
        - 30 low-LB + non-Ryoka + weak_offmeta
        - 30 low-LB + Ryoka + (15 weak_offmeta + 15 balanced)
        - 30 mid-LB + non-Ryoka + weak_offmeta
    """
    n_adverse = round(count * 0.30)
    n_normal = count - n_adverse
    n_norm_high = round(n_normal * (120.0 / 210.0))
    n_norm_bal = n_normal - n_norm_high

    n_adv_a = n_adverse // 3
    n_adv_b = n_adverse // 3
    n_adv_c = n_adverse - n_adv_a - n_adv_b
    n_adv_b_bal = n_adv_b // 2
    n_adv_b_weak = n_adv_b - n_adv_b_bal

    plan: list[tuple[str, str, bool, str, bool]] = []

    for i in range(n_norm_high):
        with_ryoka = (i % 5 != 0)  # 80% Ryoka
        use_meta = with_ryoka and (i % 2 == 0)
        lb_prof = "mlb" if (i % 3 != 0) else "high_mix"
        plan.append(("normal", "high_power_meta", with_ryoka, lb_prof, use_meta))

    for i in range(n_norm_bal):
        with_ryoka = (i % 4 != 0)  # 75% Ryoka
        use_meta = with_ryoka and (i % 3 == 0)
        lb_prof = "mlb" if (i % 2 == 0) else "high_mix"
        plan.append(("normal", "balanced", with_ryoka, lb_prof, use_meta))

    for _ in range(n_adv_a):
        plan.append(("adverse", "weak_offmeta", False, "low", False))

    for i in range(n_adv_b):
        blue = "balanced" if i < n_adv_b_bal else "weak_offmeta"
        plan.append(("adverse", blue, True, "low", False))

    for _ in range(n_adv_c):
        plan.append(("adverse", "weak_offmeta", False, "mid_mix", False))

    assert len(plan) == count
    rng.shuffle(plan)
    return plan


def _sample_inheritance_extra(difficulty: str, rng: random.Random) -> list[int]:
    if difficulty == "adverse":
        stats = [rng.randint(5, 35) for _ in range(5)]
        pt = rng.randint(40, 100)
    else:
        stats = [rng.randint(15, 60) for _ in range(5)]
        pt = rng.randint(70, 140)
    return stats + [pt]


def _pick_mode_b_targets(distance_group: str, difficulty: str, idx: int, rng: random.Random) -> list[int]:
    if difficulty == "adverse" and (idx % 2 == 0):
        return list(rng.choice(ADVERSE_MODE_B_TARGETS))
    pool = MODE_B_TARGET_TEMPLATES.get(distance_group, MODE_B_TARGET_TEMPLATES["medium"])
    return list(pool[idx % len(pool)])


def generate_manifest(
    data_dir: Path = DEFAULT_DATA_DIR,
    cases_per_mode: int = DEFAULT_CASES_PER_MODE,
    seed_base: int = DEFAULT_SEED_BASE,
    rng_seed: int = DEFAULT_RNG_SEED,
) -> dict[str, Any]:
    if cases_per_mode <= 0:
        raise ValueError("cases_per_mode must be > 0")
    if seed_base < 100_000_000:
        raise ValueError("seed_base must stay far from legacy/selfplay seed ranges (>= 100_000_000)")

    umas, cards = _load_db(data_dir)
    by_bucket, turf_ids, dirt_ids = _build_uma_pools(umas)
    stat_pools, all_stat = _build_card_pools(cards)

    rng = random.Random(rng_seed)
    cases: list[dict[str, Any]] = []

    for mode_idx, (mode_prefix, goal_mode, mode_seed_offset) in enumerate(
        (
            ("A", "rating", 0),
            ("B", "custom_weights", MODE_B_SEED_OFFSET),
        )
    ):
        uma_picks = _pick_stratified_umas(cases_per_mode, by_bucket, turf_ids, dirt_ids, rng)
        strata_plan = _build_mode_strata_plan(cases_per_mode, rng)
        star_cycle = [3, 3, 4, 5]
        rng.shuffle(star_cycle)

        for i in range(cases_per_mode):
            uma_id, surface, distance_group = uma_picks[i]
            uma_chara_id = int(umas[uma_id]["chara_id"])
            difficulty, stratum_blue, with_ryoka, lb_profile, use_meta = strata_plan[i]
            uma_stars = star_cycle[(i + mode_idx) % len(star_cycle)]

            card_ids, card_lbs = _sample_deck(
                uma_chara_id=uma_chara_id,
                cards=cards,
                stat_pools=stat_pools,
                all_stat=all_stat,
                with_ryoka=with_ryoka,
                lb_profile=lb_profile,
                use_meta_template=use_meta,
                rng=rng,
            )

            blue_pool = BLUE_POOLS[stratum_blue]
            inheritance_blue = list(rng.choice(blue_pool))
            inheritance_extra = _sample_inheritance_extra(difficulty, rng)

            if goal_mode == "custom_weights":
                stat_targets = _pick_mode_b_targets(distance_group, difficulty, i, rng)
            else:
                stat_targets = list(MODE_A_DEFAULT_TARGETS)

            seed = seed_base + mode_seed_offset + i * SEED_STRIDE
            case = {
                "case_id": f"{mode_prefix}_{i:03d}",
                "seed": seed,
                "goal_mode": goal_mode,
                "uma_id": uma_id,
                "uma_stars": uma_stars,
                "card_ids": card_ids,
                "card_lbs": card_lbs,
                "inheritance_blue": inheritance_blue,
                "inheritance_extra": inheritance_extra,
                "stat_targets": stat_targets,
                "stratum_blue": stratum_blue,
                "stratum_difficulty": difficulty,
                "surface": surface,
                "distance_group": distance_group,
                "has_ryoka": RYOKA_CARD_ID in card_ids,
                "avg_lb": round(sum(card_lbs) / 6.0, 3),
            }
            cases.append(case)

    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "tools/eval/generate_v020_manifest.py",
        "seed_base": seed_base,
        "mode_b_seed_offset": MODE_B_SEED_OFFSET,
        "seed_stride": SEED_STRIDE,
        "rng_seed": rng_seed,
        "counts": {
            "total": len(cases),
            "mode_a": cases_per_mode,
            "mode_b": cases_per_mode,
        },
        "cases": cases,
    }


def summarize_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    cases = manifest["cases"]
    summary: dict[str, Any] = {}
    for mode in ("rating", "custom_weights"):
        sub = [c for c in cases if c["goal_mode"] == mode]
        summary[mode] = {
            "count": len(sub),
            "stratum_blue": dict(sorted(Counter(c["stratum_blue"] for c in sub).items())),
            "stratum_difficulty": dict(sorted(Counter(c["stratum_difficulty"] for c in sub).items())),
            "surface": dict(sorted(Counter(c["surface"] for c in sub).items())),
            "distance_group": dict(sorted(Counter(c["distance_group"] for c in sub).items())),
            "uma_stars": dict(sorted(Counter(c["uma_stars"] for c in sub).items())),
            "has_ryoka": dict(sorted(Counter(str(c["has_ryoka"]) for c in sub).items())),
            "unique_umas": len({c["uma_id"] for c in sub}),
            "low_lb_cases": sum(1 for c in sub if max(c["card_lbs"]) <= 2),
            "mlb_cases": sum(1 for c in sub if min(c["card_lbs"]) == 4),
            "unique_stat_targets": len({tuple(c["stat_targets"]) for c in sub}),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate frozen Track B v0.2.0 eval manifest")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="Path to data/ directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Output manifest JSON path")
    parser.add_argument("--cases-per-mode", type=int, default=DEFAULT_CASES_PER_MODE)
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)
    parser.add_argument("--rng-seed", type=int, default=DEFAULT_RNG_SEED)
    args = parser.parse_args()

    manifest = generate_manifest(
        data_dir=args.data,
        cases_per_mode=args.cases_per_mode,
        seed_base=args.seed_base,
        rng_seed=args.rng_seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    args.out.write_text(payload, encoding="utf-8", newline="\n")

    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    summary = summarize_manifest(manifest)
    print(f"Wrote manifest: {args.out}")
    print(f"SHA-256: {digest}")
    print(f"Total cases: {manifest['counts']['total']} (mode_a={manifest['counts']['mode_a']}, mode_b={manifest['counts']['mode_b']})")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
