#!/usr/bin/env python3
"""
Sanitized pure-numeric event parser for `wrrwrr111/pretty-derby` (`public/db.json`).

Key guarantees:
  1. SSR-only support card policy: R/SR-only support card events are excluded.
  2. Zero dialogue / narrative / option-button text: `choice[0]` prompts are completely discarded.
  3. Joins against local CN `master.mdb` (`data/events_catalog.json` & `data/skills_cn.json`)
     to attach official CN `story_id`, official CN event titles (`cn_title`), and official CN skill IDs.
  4. Records `owner_card_ids` and `owner_uma_ids` for O(1) active-deck event lookup in Phase 4.
"""

import argparse
import collections
import json
import pathlib
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from parse_bwiki_events import STATUS_ALIASES, make_empty_outcome

# Additional JP status aliases specific to pretty-derby's notation (`『練習下手』になる`, `『なまけ癖』になる`, etc.)
EXTRA_STATUS_ALIASES: List[Tuple[str, List[str]]] = STATUS_ALIASES + [
    ("practice_poor", ["練習下手", "练习下手"]),
    ("practice_perfect", ["練習上手", "练习上手"]),
    ("slacker", ["なまけ癖"]),
    ("night_owl", ["夜ふかし気味"]),
    ("migraine", ["片頭痛"]),
    ("slow_metabolism", ["太り気味"]),
    ("skin_outbreak", ["肌荒れ"]),
    ("charming", ["愛嬌"]),
    ("hot_topic", ["注目株"]),
    ("fast_learner", ["切れ者"]),
    ("positive_thinking", ["ポジティブ思考"]),
]

MANUAL_SUPPORT_NAME_TO_ID = {
    "この先も！": 30180,
    "我が学び舎へ、愛を込めて": 30216,
    "KNOK'EM DOWN!": 30222,
    "王を統べて覆す者": 30231,
    "導きの光": 30241,
}

MANUAL_UMA_COSTUME_TO_ID = {
    "柳緑小夜": 102502,
    "茶の子雪ん子": 102902,
    "ネガイノカサネ": 106003,
    "With a Twist": 108402,
    "Tap! Tap! Tap!": 110702,
    "Sugary Wind": 107802,
    "溶けない砂糖菓子": 108702,
    "雅号・墨龍": 110402,
    "絢爛花道歌舞く君": 105702,
    "Glacialis Vega": 103302,
    "Celestial Road": 107702,
    "ろっきん☆MewMeow": 102403,
    "Be♪Wiched": 104202,
    "Like ZEER": 110502,
    "パステルマリン・ロコドル": 109902,
    "Reines Plätschern": 103703,
    "リアライズ・ルーン": 104403,
    "Evergreen Identity": 106103,
    "Joyful Jamboree!": 106502,
    "Flowing Blue": 108502,
}


def resolve_support_id(s: Dict[str, Any]) -> int:
    if s.get("db_id"):
        return int(s["db_id"])
    nm = s.get("name") or ""
    if nm in MANUAL_SUPPORT_NAME_TO_ID:
        return MANUAL_SUPPORT_NAME_TO_ID[nm]
    m = re.search(r"(\d{5})", s.get("imgUrl") or "")
    return int(m.group(1)) if m else 0


def resolve_uma_id(p: Dict[str, Any]) -> int:
    v = int(p["db_id"]) if p.get("db_id") else 0
    if v > 9000000:
        v -= 9000000
    if v >= 100000:
        return v
    nm = p.get("name") or ""
    if nm in MANUAL_UMA_COSTUME_TO_ID:
        return MANUAL_UMA_COSTUME_TO_ID[nm]
    m = re.search(r"chr_icon_\d+_(\d{6})_", p.get("imgUrl") or "")
    if m:
        return int(m.group(1))
    return 0


def _parse_int_or_avg(expr: str) -> int:
    """
    Parse signed integers supporting:
      - Friend card LB range `+20~32` -> base value `20`
      - Discrete `or` choices `-10or-30` or `+35or45` -> rounded average
    """
    if "or" in expr:
        nums = [int(x) for x in re.findall(r"[+-]?\d+", expr)]
        if nums:
            # Propagate leading sign if subsequent numbers omit sign (e.g. `+35or45` or `-15or25`)
            sign = -1 if expr.lstrip().startswith("-") else 1
            fixed = [n if (i == 0 or n < 0 or "+" in expr) else sign * abs(n) for i, n in enumerate(nums)]
            return int(round(sum(fixed) / len(fixed)))
    m = re.search(r"([+-]?\d+)(?:~\d+)?", expr)
    return int(m.group(1)) if m else 0


def parse_pd_effect_lines(
    lines: List[str],
    jp_skill_to_cn: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Parse pretty-derby `choice[1]` effect lines into 1+ probabilistic pure-numeric outcomes."""
    if not lines:
        return []

    # Group lines into outcome blocks split on `大成功時：`, `成功時：`, `失敗時：`, or standalone `または`
    blocks: List[Tuple[Optional[float], List[str]]] = []
    cur_lines: List[str] = []
    cur_prob: Optional[float] = None
    in_race_grade_sub = False

    for raw_ln in lines:
        ln = raw_ln.strip()
        if not ln:
            continue
        # Skip race grade sub-headers other than G1/common so generic race templates stay clean
        if re.match(r"^(?:G2~G3|G2|G3|OP|op|Pre-OP)\s*[:：]$", ln):
            in_race_grade_sub = True
            continue
        if re.match(r"^(?:G1|共通)\s*[:：]$", ln):
            in_race_grade_sub = False
            continue
        if in_race_grade_sub:
            continue

        if re.match(r"^(?:大成功時|成功時|失敗時|大失敗時)\s*[:：]?$", ln):
            if cur_lines:
                blocks.append((cur_prob, cur_lines))
                cur_lines = []
                cur_prob = None
            continue
        if ln in ("または", "あるいは", "もしくは"):
            if cur_lines:
                blocks.append((cur_prob, cur_lines))
                cur_lines = []
                cur_prob = None
            continue

        cur_lines.append(ln)

    if cur_lines:
        blocks.append((cur_prob, cur_lines))
    if not blocks:
        return [make_empty_outcome(1.0)]

    outcomes: List[Dict[str, Any]] = []
    for _, b_lines in blocks:
        out = make_empty_outcome(1.0)
        for ln in b_lines:
            ln_norm = ln.replace("＋", "+").replace("－", "-").replace("−", "-")

            # 1. Chain end
            if any(k in ln_norm for k in ("連続イベントが終了", "連続イベント終了", "お出かけに誘えなくなる", "打ち切り")):
                out["chain_end"] = True
                continue

            # 2. Skill hint (`『SKILL』のヒントLv+N`)
            m_hint = re.search(r"『([^』]+)』のヒントLv\s*([+-]?\d+)", ln_norm)
            if m_hint:
                jp_sk = m_hint.group(1).strip()
                lv = abs(int(m_hint.group(2)))
                sk_info = (jp_skill_to_cn or {}).get(jp_sk)
                if sk_info:
                    out["skill_hints"].append(
                        {"skill_id": sk_info["skill_id"], "name": sk_info["cn_name"], "level": lv}
                    )
                else:
                    out["skill_hints"].append({"name": jp_sk, "level": lv})
                continue

            # 3. Clear negative status
            if any(k in ln_norm for k in ("バッドコンディションが治る", "バッドコンディションを解消", "すべてのバッドコンディション", "不良状态解除")):
                if "all_negative" not in out["remove_statuses"]:
                    out["remove_statuses"].append("all_negative")
                continue

            # 4. Status add/remove (`『練習下手』になる`, `『愛嬌◯』になる`, etc.)
            matched_status = False
            for canonical, aliases in EXTRA_STATUS_ALIASES:
                if any(a in ln_norm for a in aliases):
                    if any(k in ln_norm for k in ("治る", "解消", "解除", "回復")):
                        if canonical not in out["remove_statuses"]:
                            out["remove_statuses"].append(canonical)
                    else:
                        if canonical not in out["add_statuses"]:
                            out["add_statuses"].append(canonical)
                    matched_status = True
            # Note: lines like `ランダムでやる気ダウンまたは『なまけ癖』になる` may also mention mood
            if matched_status and "やる気" not in ln_norm and not re.search(r"[+-]\d+", ln_norm):
                continue

            # 5. Max energy (`体力の最大値+4`, `体力最大値+4`)
            m_max_e = re.search(r"体力の?最大値\s*([+-]?\d+(?:~\d+)?)", ln_norm)
            if m_max_e:
                out["max_energy"] += _parse_int_or_avg(m_max_e.group(1))
                continue

            # 6. Energy (`体力+20`, `体力+20~32`, `体力-10or-30`)
            m_e = re.search(r"^体力\s*([+-]\d+(?:~\d+)?(?:or[+-]?\d+)*)", ln_norm)
            if m_e:
                out["energy"] += _parse_int_or_avg(m_e.group(1))
                continue

            # 7. Mood (`やる気(干劲)アップ`, `やる気(干劲)3段階ダウン`)
            if "やる気" in ln_norm or "干劲" in ln_norm:
                m_step = re.search(r"(\d+)\s*段階", ln_norm)
                step = int(m_step.group(1)) if m_step else 1
                if any(k in ln_norm for k in ("ダウン", "下降")):
                    out["mood"] -= step
                elif any(k in ln_norm for k in ("アップ", "提升", "上昇")):
                    out["mood"] += step
                continue

            # 8. Bond (`...の絆ゲージ+5`)
            if "絆ゲージ" in ln_norm or "羁绊" in ln_norm:
                m_b = re.search(r"([+-]\d+(?:~\d+)?)", ln_norm)
                if m_b and "NPC" not in ln_norm and "理事長" not in ln_norm and "記者" not in ln_norm:
                    out["bond"] += _parse_int_or_avg(m_b.group(1))
                continue

            # 9. Fans (`ファン+N` / `ファン数+N`)
            if "ファン" in ln_norm:
                m_f = re.search(r"([+-]\d+)", ln_norm.replace(",", ""))
                if m_f:
                    out["fans"] += int(m_f.group(1))
                continue

            # 10. Skill Pt (`スキルPt(技能点数)+20`, `スキルPt+35or45`, `スキルpt+20`)
            m_pt = re.search(r"スキル[Pp]t(?:\([^)]*\))?\s*(?:を)?([+-]\d+(?:~\d+)?(?:or[+-]?\d+)*)", ln_norm)
            if m_pt:
                out["skill_pt"] += _parse_int_or_avg(m_pt.group(1))
                continue

            # 11. Random K of 5 stats (`5種ステータス(能力)からランダムに(随机)2種を-10`)
            m_rand_stat = re.search(
                r"5種ステータス(?:\([^)]*\))?からランダムに(?:\([^)]*\))?\s*(\d+)種を?\s*([+-]\d+(?:~\d+)?)",
                ln_norm,
            )
            if m_rand_stat:
                k_picks = min(5, max(1, int(m_rand_stat.group(1))))
                delta = _parse_int_or_avg(m_rand_stat.group(2))
                # Distribute expected value across 5 stats (preserves exact total stat sum!)
                base_each = int(round(delta * k_picks / 5.0))
                if base_each != 0:
                    for i in range(5):
                        out["stats"][i] += base_each
                else:
                    # e.g. 1 pick of +5 -> assign +1 each so sum=+5
                    sign = 1 if delta >= 0 else -1
                    total = abs(delta) * k_picks
                    for i in range(5):
                        out["stats"][i] += sign * ((total // 5) + (1 if i < (total % 5) else 0))
                continue

            # 12. All 5 stats (`5種ステータス(能力)を+5`, `5種ステータス(能力)+10`, `全ステータス+5`)
            m_all_stat = re.search(r"(?:5種ステータス|全ステータス)(?:\([^)]*\))?\s*を?([+-]\d+(?:~\d+)?)", ln_norm)
            if m_all_stat:
                v = _parse_int_or_avg(m_all_stat.group(1))
                for i in range(5):
                    out["stats"][i] += v
                continue

            # 13. Individual 5 stats
            indiv_pats = [
                (0, r"スピード(?:\([^)]*\))?\s*を?([+-]\d+(?:~\d+)?(?:or[+-]?\d+)*)"),
                (1, r"スタミナ(?:\([^)]*\))?\s*を?([+-]\d+(?:~\d+)?(?:or[+-]?\d+)*)"),
                (2, r"パワー(?:\([^)]*\))?\s*を?([+-]\d+(?:~\d+)?(?:or[+-]?\d+)*)"),
                (3, r"根性(?:\([^)]*\))?\s*を?([+-]\d+(?:~\d+)?(?:or[+-]?\d+)*)"),
                (4, r"賢さ(?:\([^)]*\))?\s*を?([+-]\d+(?:~\d+)?(?:or[+-]?\d+)*)"),
            ]
            for s_idx, pat in indiv_pats:
                m_s = re.search(pat, ln_norm)
                if m_s:
                    out["stats"][s_idx] += _parse_int_or_avg(m_s.group(1))

        outcomes.append(out)

    # Assign uniform probabilities across split blocks (e.g., 大成功/成功 -> 0.5/0.5 when exact odds unspecified)
    n = len(outcomes)
    acc = 0.0
    for i, o in enumerate(outcomes):
        if i == n - 1:
            o["prob"] = round(max(0.0, 1.0 - acc), 4)
        else:
            p = round(1.0 / n, 4)
            o["prob"] = p
            acc += p
    return outcomes


def _cjk_char_set(s: str) -> Set[str]:
    return {ch for ch in s if "\u4e00" <= ch <= "\u9fff" or "0" <= ch <= "9" or "A" <= ch <= "z"}


def _best_catalog_match(
    candidates: List[Tuple[int, str]],
    zh_title: str,
    jp_title: str,
    used_sids: Set[int],
) -> Optional[Tuple[int, str]]:
    """Match an event against a small owner-scoped candidate pool `(story_id, cn_title)`."""
    avail = [(sid, ct) for sid, ct in candidates if sid not in used_sids and ct]
    if not avail:
        return None
    for q in (zh_title, jp_title):
        if not q:
            continue
        for sid, ct in avail:
            if ct == q:
                return sid, ct

    q_chars = _cjk_char_set(zh_title) | _cjk_char_set(jp_title)
    if not q_chars:
        return None

    best_score = 0.0
    best_item = None
    for sid, ct in avail:
        c_chars = _cjk_char_set(ct)
        if not c_chars:
            continue
        inter = len(q_chars & c_chars)
        if inter == 0:
            continue
        score = inter / max(1, min(len(c_chars), len(_cjk_char_set(zh_title) or q_chars)))
        if score > best_score:
            best_score = score
            best_item = (sid, ct)

    return best_item if best_score >= 0.45 else None


def parse_pretty_derby_db(
    pd_db_path: pathlib.Path,
    pd_zh_path: Optional[pathlib.Path],
    support_cards: Dict[str, Any],
    umas: Dict[str, Any],
    skills_cn: Dict[str, Any],
    catalog: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Convert pretty-derby `public/db.json` into sanitized pure-numeric Phase 1/4 events."""
    pd = json.loads(pd_db_path.read_text(encoding="utf-8-sig"))
    zh_map: Dict[str, str] = {}
    if pd_zh_path and pd_zh_path.exists():
        zh_map = json.loads(pd_zh_path.read_text(encoding="utf-8-sig"))

    # Build JP skill name -> CN skill info via `db_id`
    jp_skill_to_cn: Dict[str, Dict[str, Any]] = {}
    for sk in pd.get("skills", []):
        sid = sk.get("db_id")
        jp_name = sk.get("name")
        if sid and jp_name and str(sid) in skills_cn:
            jp_skill_to_cn[jp_name] = {
                "skill_id": int(sid),
                "cn_name": skills_cn[str(sid)]["cn_name"],
            }

    ev_by_pd_id: Dict[str, Dict[str, Any]] = {e["id"]: e for e in pd.get("events", [])}

    # Index catalog by (category, owner_id)
    cat_by_owner: Dict[Tuple[str, int], List[Tuple[int, str]]] = collections.defaultdict(list)
    global_cn_titles: Dict[str, int] = {}
    for sid_s, rec in catalog.items():
        sid = int(sid_s)
        ct = rec.get("cn_title", "")
        cat_by_owner[(rec["category"], int(rec["owner_id"]))].append((sid, ct))
        if ct and ct not in global_cn_titles:
            global_cn_titles[ct] = sid
    for k in cat_by_owner:
        cat_by_owner[k].sort(key=lambda x: x[0])

    # Track owner associations & deterministic SSR chain mappings across `supports` and `players`
    ssr_ids = {int(k) for k in support_cards.keys()}
    pd_eid_cards: Dict[str, Set[int]] = collections.defaultdict(set)
    pd_eid_umas: Dict[str, Set[int]] = collections.defaultdict(set)
    pd_eid_non_ssr: Set[str] = set()
    pd_eid_chain_info: Dict[str, Tuple[int, int, int, str]] = {}  # pd_eid -> (card_id, step, story_id, cn_title)
    pd_eid_matched_cat: Dict[str, Tuple[int, str, str, int]] = {}  # pd_eid -> (story_id, cn_title, category, owner_id)

    for s in pd.get("supports", []):
        cid = resolve_support_id(s)
        ev_list = s.get("eventList") or []
        if 0 < cid < 30000:
            pd_eid_non_ssr.update(ev_list)
            continue
        if cid not in ssr_ids:
            continue
        card_info = support_cards[str(cid)]
        chara_id = int(card_info["chara_id"])
        ctype = int(card_info["card_type"])
        for eid in ev_list:
            pd_eid_cards[eid].add(cid)

        # Standard stat SSR cards (card_type 0..4): first 3 events are deterministically 830xxx001..003!
        if ctype < 5 and len(ev_list) >= 3:
            for step_idx in range(3):
                eid = ev_list[step_idx]
                target_sid = 800000000 + cid * 1000 + (step_idx + 1)
                cat_rec = catalog.get(str(target_sid))
                cn_t = cat_rec["cn_title"] if cat_rec else ""
                pd_eid_chain_info[eid] = (cid, step_idx + 1, target_sid, cn_t)

            # Match remaining character random events against `ssr_support_chara` pool for `chara_id`
            used: Set[int] = set()
            pool = cat_by_owner.get(("ssr_support_chara", chara_id), [])
            for eid in ev_list[3:]:
                e_obj = ev_by_pd_id.get(eid)
                if not e_obj:
                    continue
                jp_t = e_obj.get("name", "")
                zh_t = zh_map.get(jp_t, "")
                hit = _best_catalog_match(pool, zh_t, jp_t, used)
                if hit:
                    used.add(hit[0])
                    pd_eid_matched_cat[eid] = (hit[0], hit[1], "ssr_support_chara", chara_id)
        else:
            # Friend / Group SSR cards: match against combined card + chara pool
            pool = cat_by_owner.get(("ssr_support_card", cid), []) + cat_by_owner.get(("ssr_support_chara", chara_id), [])
            used = set()
            for eid in ev_list:
                e_obj = ev_by_pd_id.get(eid)
                if not e_obj:
                    continue
                jp_t = e_obj.get("name", "")
                zh_t = zh_map.get(jp_t, "")
                hit = _best_catalog_match(pool, zh_t, jp_t, used)
                if hit:
                    used.add(hit[0])
                    pd_eid_matched_cat[eid] = (hit[0], hit[1], "ssr_support_card", cid)

    # Associate Uma events (eventList0 = choice events, eventList1/4/hideEvent = story/secret)
    common_eids: Set[str] = set()
    for p in pd.get("players", []):
        uid = resolve_uma_id(p)
        chara_id = uid // 100 if uid >= 100000 else 0
        common_eids.update(p.get("eventList2") or [])
        common_eids.update(p.get("eventList3") or [])
        uma_own_lists = (
            (p.get("eventList0") or [])
            + (p.get("eventList1") or [])
            + (p.get("eventList4") or [])
            + (p.get("hideEvent") or [])
        )
        if uid >= 100000:
            for eid in uma_own_lists:
                pd_eid_umas[eid].add(uid)
            pool = cat_by_owner.get(("uma_costume", uid), []) + cat_by_owner.get(("uma_chara", chara_id), [])
            used = set()
            for eid in p.get("eventList0") or []:
                if eid in pd_eid_matched_cat:
                    continue
                e_obj = ev_by_pd_id.get(eid)
                if not e_obj:
                    continue
                jp_t = e_obj.get("name", "")
                zh_t = zh_map.get(jp_t, "")
                hit = _best_catalog_match(pool, zh_t, jp_t, used)
                if hit:
                    used.add(hit[0])
                    cat_type = "uma_costume" if str(hit[0]) in catalog and catalog[str(hit[0])]["category"] == "uma_costume" else "uma_chara"
                    owner_val = uid if cat_type == "uma_costume" else chara_id
                    pd_eid_matched_cat[eid] = (hit[0], hit[1], cat_type, owner_val)

    # Build sanitized pure-numeric records
    results: List[Dict[str, Any]] = []
    official_cn_matched = 0
    multi_choice_count = 0

    for e in pd.get("events", []):
        pd_id = e["id"]
        # Drop events belonging exclusively to R/SR support cards
        if pd_id in pd_eid_non_ssr and pd_id not in pd_eid_cards:
            continue

        choice_list = e.get("choiceList") or []
        if not choice_list:
            continue

        options: List[Dict[str, Any]] = []
        for ch in choice_list:
            if not isinstance(ch, list) or len(ch) < 2:
                continue
            # Strictly discard ch[0] (option button narrative text)!
            eff_lines = ch[1] if isinstance(ch[1], list) else [str(ch[1])]
            outcomes = parse_pd_effect_lines(eff_lines, jp_skill_to_cn)
            if outcomes:
                options.append({"index": len(options), "outcomes": outcomes})

        if not options:
            continue

        if len(options) >= 2:
            multi_choice_count += 1

        jp_title = (e.get("name") or "").strip()
        zh_fan_title = zh_map.get(jp_title, "").strip()

        story_id = 0
        cn_title = ""
        category = "scenario_common"
        owner_id = 0
        chain_step = 0
        ev_type = "choice" if len(options) >= 2 else "single"

        if pd_id in pd_eid_chain_info:
            cid, step, sid, ct = pd_eid_chain_info[pd_id]
            story_id = sid
            cn_title = ct
            category = "ssr_support_card"
            owner_id = cid
            chain_step = step
            ev_type = "chain"
        elif pd_id in pd_eid_matched_cat:
            sid, ct, category, owner_id = pd_eid_matched_cat[pd_id]
            story_id = sid
            cn_title = ct
        elif pd_id in pd_eid_cards:
            cid0 = min(pd_eid_cards[pd_id])
            category = "ssr_support_card"
            owner_id = cid0
        elif pd_id in pd_eid_umas and pd_id not in common_eids:
            uid0 = min(pd_eid_umas[pd_id])
            category = "uma_costume" if len(pd_eid_umas[pd_id]) == 1 else "uma_chara"
            owner_id = uid0 if category == "uma_costume" else (uid0 // 100)
        else:
            # Try exact match on common/scenario title
            if zh_fan_title in global_cn_titles:
                story_id = global_cn_titles[zh_fan_title]
                cn_title = zh_fan_title
            elif jp_title in global_cn_titles:
                story_id = global_cn_titles[jp_title]
                cn_title = jp_title

        is_cn_live = bool(cn_title)
        if is_cn_live:
            official_cn_matched += 1
        display_cn_title = cn_title or zh_fan_title or jp_title

        event_id = f"evt_{story_id}" if story_id > 0 else f"evt_pd_{pd_id}"
        rec: Dict[str, Any] = {
            "event_id": event_id,
            "story_id": story_id,
            "cn_title": display_cn_title,
            "category": category,
            "owner_id": owner_id,
            "event_type": ev_type,
            "chain_step": chain_step,
            "is_cn_live": is_cn_live,
            "source": "pretty_derby_numeric",
            "options": options,
        }
        if zh_fan_title and zh_fan_title != display_cn_title:
            rec["zh_alt_title"] = zh_fan_title
        if pd_eid_cards.get(pd_id):
            rec["owner_card_ids"] = sorted(pd_eid_cards[pd_id])
        if pd_eid_umas.get(pd_id) and pd_id not in common_eids:
            rec["owner_uma_ids"] = sorted(pd_eid_umas[pd_id])
        results.append(rec)

    stats = {
        "total_parsed": len(results),
        "multi_choice_events": multi_choice_count,
        "official_cn_title_matched": official_cn_matched,
        "ssr_chain_events_mapped": len(pd_eid_chain_info),
    }
    return results, stats


def run_self_test() -> None:
    # 1. Random 2 of 5 stats -10 vs All 5 stats +5
    o_rand = parse_pd_effect_lines(["5種ステータス(能力)からランダムに(随机)2種を-10"])
    assert len(o_rand) == 1 and sum(o_rand[0]["stats"]) == -20, o_rand
    o_all = parse_pd_effect_lines(["5種ステータス(能力)を+5"])
    assert o_all[0]["stats"] == [5, 5, 5, 5, 5], o_all

    # 2. Multi-step mood down, LB range energy, `or` Pt, status, skill hint, chain end
    o_mix = parse_pd_effect_lines(
        [
            "体力+20~32",
            "体力の最大値+4",
            "やる気(干劲)3段階ダウン(下降)",
            "スキルPt(技能点数)+35or45",
            "『練習下手』になる",
            "『神速』のヒントLv+2",
            "オルフェーヴルの絆ゲージ+5",
            "※連続イベントが終了する",
        ],
        {"神速": {"skill_id": 201601, "cn_name": "神速"}},
    )
    m0 = o_mix[0]
    assert m0["energy"] == 20 and m0["max_energy"] == 4 and m0["mood"] == -3, m0
    assert m0["skill_pt"] == 40 and m0["bond"] == 5 and m0["chain_end"] is True, m0
    assert "practice_poor" in m0["add_statuses"], m0
    assert m0["skill_hints"] == [{"skill_id": 201601, "name": "神速", "level": 2}], m0

    # 3. 大成功 / 成功 split
    o_split = parse_pd_effect_lines(["大成功時：", "体力+40~64", "スピード(速度)+30~37", "成功時：", "体力+35~56", "スピード(速度)+15~18"])
    assert len(o_split) == 2 and o_split[0]["prob"] == 0.5 and o_split[1]["prob"] == 0.5, o_split
    assert o_split[0]["energy"] == 40 and o_split[0]["stats"][0] == 30
    assert o_split[1]["energy"] == 35 and o_split[1]["stats"][0] == 15
    print("[self-test] parse_pretty_derby_events.py PASSED all assertions!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse pretty-derby event DB into pure numeric deltas.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
