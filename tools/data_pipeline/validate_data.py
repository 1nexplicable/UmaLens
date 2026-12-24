#!/usr/bin/env python3
"""
Phase 1 data integrity, schema, SSR-only policy, and compliance validator.
"""

import json
import pathlib
import sys
from typing import Any, List

VALID_APTITUDES = {"S", "A", "B", "C", "D", "E", "F", "G"}
REQUIRED_APT_KEYS = {"turf", "dirt", "short", "mile", "medium", "long", "runner", "leader", "betweener", "chaser"}
VALID_TACTICS = {"nige", "senko", "sashi", "oikomi"}


def load_json(p: pathlib.Path) -> Any:
    assert p.exists(), f"Missing required data file: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def validate_all(repo_root: pathlib.Path) -> List[str]:
    errors: List[str] = []
    data_dir = repo_root / "data"

    # 1. Compliance & repo hygiene
    if not (repo_root / ".gitignore").exists():
        errors.append("Missing .gitignore")
    else:
        gi = (repo_root / ".gitignore").read_text(encoding="utf-8")
        for pat in (".gemini/", "master.mdb", "*.mdb"):
            if pat not in gi:
                errors.append(f".gitignore missing pattern: {pat}")
    if not (repo_root / "THIRD_PARTY_NOTICES.md").exists():
        errors.append("Missing THIRD_PARTY_NOTICES.md")

    # Ensure no .mdb or text_data.json leaked into data/
    for leaked in data_dir.rglob("*.mdb"):
        errors.append(f"Raw .mdb file leaked into data/: {leaked}")
    if (data_dir / "text_data.json").exists():
        errors.append("Raw text_data.json leaked into data/")

    # 2. core_constants.json
    core = load_json(data_dir / "core_constants.json")
    rt = core["stat_rating_table"]
    if len(rt) != 2801:
        errors.append(f"stat_rating_table length={len(rt)} (expected 2801)")
    if any(rt[i] > rt[i + 1] for i in range(len(rt) - 1)):
        errors.append("stat_rating_table is not monotonically non-decreasing")
    if core.get("card_type_enum", {}).get("5") != "friend" or core.get("card_type_enum", {}).get("6") != "group":
        errors.append("core_constants card_type_enum must define 5=friend and 6=group")
    for req_key in ("card_distribution_weights", "npc_training_bonuses", "unique_skill_upgrade_rules"):
        if req_key not in core:
            errors.append(f"core_constants missing {req_key}")

    # 3. scenarios/ura.json & scenarios/uaf.json
    ura = load_json(data_dir / "scenarios/ura.json")
    ut = ura["training_basic_values"]
    if len(ut) != 5 or any(len(t) != 5 or any(len(lv) != 7 for lv in t) for t in ut):
        errors.append("URA training_basic_values shape must be [5][5][7]")

    uaf = load_json(data_dir / "scenarios/uaf.json")
    ft = uaf["training_basic_values"]
    if len(ft) != 3 or any(len(c) != 5 or any(len(t) != 5 or any(len(lv) != 7 for lv in t) for t in c) for c in ft):
        errors.append("UAF training_basic_values shape must be [3][5][5][7]")
    if not uaf.get("bwiki_table_cross_verified"):
        errors.append("UAF table was not cross-verified against BWIKI 模块:UAF基础能力提升")

    # 4. support_cards.json (STRICT SSR-only check!)
    cards = load_json(data_dir / "support_cards.json")
    if len(cards) < 180:
        errors.append(f"Too few SSR support cards: {len(cards)}")
    for cid_s, c in cards.items():
        if c.get("rarity") != 3:
            errors.append(f"Non-SSR card leaked into support_cards.json: {cid_s} rarity={c.get('rarity')}")
            break
        if int(cid_s) < 30000:
            errors.append(f"Card ID < 30000 in SSR-only support_cards.json: {cid_s}")
            break
        if c.get("card_type") not in range(7):
            errors.append(f"Invalid card_type on {cid_s}: {c.get('card_type')}")
        cname = c.get("cn_name", "")
        if cname.startswith("[友]") and c.get("card_type") != 5:
            errors.append(f"Friend card {cid_s} ({cname}) must have card_type=5, got {c.get('card_type')}")
            break
        if cname.startswith("[团]") and c.get("card_type") != 6:
            errors.append(f"Group card {cid_s} ({cname}) must have card_type=6, got {c.get('card_type')}")
            break
    if "30137" in cards and not cards["30137"].get("unique_effect_extra_params"):
        errors.append("Card 30137 missing second dynamic unique slot in unique_effect_extra_params")
        lbs = c.get("lb_values", [])
        if len(lbs) != 5:
            errors.append(f"Card {cid_s} does not have 5 LB entries")
        else:
            for lb_idx, lv in enumerate(lbs):
                if len(lv.get("stat_bonus", [])) != 6 or len(lv.get("initial_stat", [])) != 6 or len(lv.get("hint_bonus", [])) != 6:
                    errors.append(f"Card {cid_s} LB{lb_idx} vector length != 6")
                    break

    # 5. umas.json
    umas = load_json(data_dir / "umas.json")
    if len(umas) < 150:
        errors.append(f"Too few umas: {len(umas)}")
    for uid_s, u in umas.items():
        if len(u.get("growth_rates", [])) != 5 or len(u.get("initial_stats_5star", [])) != 5:
            errors.append(f"Uma {uid_s} stat vector length != 5")
            break
        if sum(u["growth_rates"]) not in (20, 30):
            errors.append(f"Uma {uid_s} unexpected growth_rates sum: {u['growth_rates']}")
        if 11 not in u.get("mandatory_race_turns", []):
            errors.append(f"Uma {uid_s} missing debut race turn 11")
            break
        if u.get("default_tactic") not in VALID_TACTICS:
            errors.append(f"Uma {uid_s} invalid default_tactic: {u.get('default_tactic')}")
            break
        usid = int(u.get("unique_skill_id", 0) or 0)
        if not (100000 <= usid <= 199999):
            errors.append(f"Uma {uid_s} invalid unique_skill_id: {usid}")
            break
        apts = u.get("aptitudes", {})
        if apts:
            if set(apts.keys()) != REQUIRED_APT_KEYS or any(v not in VALID_APTITUDES for v in apts.values()):
                errors.append(f"Uma {uid_s} invalid aptitudes: {apts}")
                break

    # 6. races.json, skills_cn.json & skill_optimizer_schema.json
    races = load_json(data_dir / "races.json")
    if len(races) < 100:
        errors.append(f"Too few CN races: {len(races)}")
    for r in races:
        if not r.get("valid_turns"):
            errors.append(f"Race {r.get('program_id')} has empty valid_turns")
            break
        if not r.get("optimizer_course"):
            errors.append(f"Race {r.get('program_id')} missing optimizer_course")
            break
    opt_schema = load_json(data_dir / "skill_optimizer_schema.json")
    if "example_payload" not in opt_schema or "baseSkills" not in opt_schema["example_payload"]:
        errors.append("skill_optimizer_schema.json missing verified upstream baseSkills payload")
    skills = load_json(data_dir / "skills_cn.json")
    if len(skills) < 500:
        errors.append(f"Too few CN skills: {len(skills)}")
    for s in list(skills.values())[:20]:
        if "description" in s:
            errors.append("Skill description/flavor text leaked into skills_cn.json")
            break

    # 7. events_catalog.json & events.json
    catalog = load_json(data_dir / "events_catalog.json")
    for sid, rec in catalog.items():
        if rec["category"] == "ssr_support_card" and int(rec["owner_id"]) < 30000:
            errors.append(f"Non-SSR support card event leaked into events_catalog.json: {sid}")
            break

    events = load_json(data_dir / "events.json")
    if len(events) < 10:
        errors.append(f"Too few events in events.json: {len(events)}")
    for eid, ev in events.items():
        if "options" not in ev or not ev["options"]:
            errors.append(f"Event {eid} has no options")
            continue
        for opt in ev["options"]:
            if "label" in opt and len(str(opt["label"])) > 40:
                errors.append(f"Event {eid} may contain narrative prose in option label")
            outcomes = opt.get("outcomes", [])
            if not outcomes:
                errors.append(f"Event {eid} option {opt.get('index')} has no outcomes")
                continue
            prob_sum = sum(o["prob"] for o in outcomes)
            if abs(prob_sum - 1.0) > 1e-2:
                errors.append(f"Event {eid} prob sum={prob_sum} != 1.0")
            for o in outcomes:
                if len(o.get("stats", [])) != 5:
                    errors.append(f"Event {eid} outcome stats len != 5")

    return errors


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    errors = validate_all(repo_root)
    if errors:
        print("[validate] FAILED with errors:", file=sys.stderr)
        for e in errors:
            print("  -", e, file=sys.stderr)
        sys.exit(1)
    manifest = load_json(repo_root / "data/manifest.json")
    print("[validate] ALL CHECKS PASSED!")
    print(f"  SSR support cards : {manifest['support_cards']['total_ssr_cards']} (CN live: {manifest['support_cards']['cn_live_ssr_cards']}, LB4 cross-diffs: {manifest['support_cards']['bwiki_cn_vs_umaai_lb4_diff_count']})")
    print(f"  Playable Umas     : {manifest['umas']['total_umas']} (CN live: {manifest['umas']['cn_live_umas']}, with aptitudes: {manifest['umas']['with_aptitudes']})")
    print(f"  CN Races          : {manifest['races']['total_races']}")
    print(f"  CN Skills         : {manifest['skills_cn']['total_skills']}")
    print(f"  Events Catalog    : {manifest['events_catalog']['total']} (SSR+Uma+Scenario)")
    print(f"  Events Deltas     : {manifest['events_option_deltas']['total_parsed']} (core seeded: {manifest['events_option_deltas']['core_verified_seeded']}, bwiki parsed: {manifest['events_option_deltas']['bwiki_wikitext_parsed']})")


if __name__ == "__main__":
    main()
