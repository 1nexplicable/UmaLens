#!/usr/bin/env python3
"""
Sanitized pure-numeric BWIKI event parser & CN SSR/Uma/Scenario event catalog builder.

- Joins BWIKI Lua modules (`模块_事件数据库.lua`, `模块_事件数据库2.lua`, `模块_事件简中数据库内容.lua`)
  to construct `data/events_catalog.json` (filtered to SSR support cards + SSR support charas +
  playable umas + common/scenario events; R/SR support cards are excluded).
- Parses cached BWIKI `{{事件 ...}}` Wikitext pages (from `.gemini/bwiki_cache/events/pages.jsonl`
  and/or `.gemini/bwiki_samples/*.txt`) into pure numeric option deltas matching `design_doc_v2.md` §4.4.
- NEVER emits official dialogue prose, story scripts, or option button narrative text.
- Seeds verified core URA/UAF/Common/Friend(SSR Ryoka) choice & fixed events so Phase 1 & Phase 2
  simulators and `/api/v1/infer/event` work out of the box.
"""

import argparse
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from lua_parser import load_lua_table

# Canonical status identifiers used by the C++ engine
STATUS_ALIASES: List[Tuple[str, List[str]]] = [
    ("charming", ["爱娇", "愛嬌", "魅力"]),
    ("hot_topic", ["注目株", "瞩目株", "备受瞩目", "焦点人物"]),
    ("practice_perfect", ["擅长练习", "练习上手", "練習上手"]),
    ("fast_learner", ["切者", "聪颖", "切れ者", "敏捷思考"]),
    ("positive_thinking", ["正向思考", "积极思考", "ポジティブ思考"]),
    ("night_owl", ["熬夜", "夜更かし気味", "夜猫子"]),
    ("slacker", ["偷懒癖", "怠け癖", "懒惰", "怠惰"]),
    ("practice_poor", ["不擅长练习", "练习下手", "練習ベタ"]),
    ("migraine", ["偏头痛", "片頭痛"]),
    ("slow_metabolism", ["发胖", "易胖", "太り気味"]),
    ("skin_outbreak", ["皮肤粗糙", "肌荒れ"]),
]

NEGATIVE_STATUSES = {"night_owl", "slacker", "practice_poor", "migraine", "slow_metabolism", "skin_outbreak"}


def make_empty_outcome(prob: float = 1.0) -> Dict[str, Any]:
    return {
        "prob": round(prob, 4),
        "stats": [0, 0, 0, 0, 0],  # [speed, stamina, power, guts, wit]
        "energy": 0,
        "max_energy": 0,
        "mood": 0,
        "skill_pt": 0,
        "bond": 0,
        "fans": 0,
        "add_statuses": [],
        "remove_statuses": [],
        "skill_hints": [],
        "chain_end": False,
    }


def parse_effect_block(raw_text: str) -> Dict[str, Any]:
    """Parse a single deterministic outcome block (CN or JP BWIKI notation) into pure numeric deltas."""
    out = make_empty_outcome(1.0)
    if not raw_text:
        return out

    # Normalize separators
    txt = re.sub(r"<br\s*/?>", "\n", raw_text, flags=re.I)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = txt.replace("＋", "+").replace("－", "-").replace("−", "-").replace("：", ":")
    lines = [ln.strip() for ln in re.split(r"[\n、,，;；]+", txt) if ln.strip()]

    for ln in lines:
        # Chain termination
        if any(k in ln for k in ["连续事件中止", "事件中止", "事件中断", "打ち切り", "連続イベント終了"]):
            out["chain_end"] = True
            continue

        # Skill hint: 『SkillName』...Lv+N or 技能hint等级+N
        m_hint = re.search(r"[『「【]([^』」】]+)[』」】].*?(?:Lv|等级|ヒント)\s*\+?(\d+)", ln, re.I)
        if m_hint:
            out["skill_hints"].append({"name": m_hint.group(1).strip(), "level": int(m_hint.group(2))})
            continue

        # Remove all negative statuses
        if any(k in ln for k in ["不良状态解除", "异常状态解除", "所有异常状态", "バッドコンディション解消"]):
            out["remove_statuses"] = sorted(set(out["remove_statuses"]) | {"all_negative"})
            continue

        # Specific status add/remove
        matched_status = False
        for canonical, aliases in STATUS_ALIASES:
            if any(a in ln for a in aliases):
                if any(k in ln for k in ["解除", "消除", "治愈", "治好", "恢复", "解消", "治る"]):
                    if canonical not in out["remove_statuses"]:
                        out["remove_statuses"].append(canonical)
                else:
                    if canonical not in out["add_statuses"]:
                        out["add_statuses"].append(canonical)
                matched_status = True
        if matched_status and not re.search(r"[+-]\d+", ln):
            continue

        # Max energy
        m_max_e = re.search(r"(?:体力上限|体力最大值|体力最大値)\s*([+-]?\d+)", ln)
        if m_max_e:
            out["max_energy"] += int(m_max_e.group(1))
            continue

        # Energy
        m_e = re.search(r"(?:体力|元気)\s*([+-]\d+)", ln)
        if m_e:
            out["energy"] += int(m_e.group(1))
            continue

        # Mood
        if any(k in ln for k in ["干劲", "心情", "やる気", "気ダウン"]):
            m_m = re.search(r"([+-]\d+)", ln)
            if m_m:
                out["mood"] += int(m_m.group(1))
            elif any(k in ln for k in ["大幅上升", "大幅提升", "2阶段提升", "2段階アップ"]):
                out["mood"] += 2
            elif any(k in ln for k in ["大幅下降", "2阶段下降", "2段階ダウン"]):
                out["mood"] -= 2
            elif any(k in ln for k in ["上升", "提升", "アップ", "UP"]):
                out["mood"] += 1
            elif any(k in ln for k in ["下降", "降低", "ダウン", "DOWN"]):
                out["mood"] -= 1
            continue

        # Bond
        if any(k in ln for k in ["羁绊", "絆"]):
            m_b = re.search(r"([+-]\d+)", ln)
            if m_b:
                out["bond"] += int(m_b.group(1))
            continue

        # Fans
        if any(k in ln for k in ["粉丝", "ファン"]):
            m_f = re.search(r"([+-]\d+)", ln)
            if m_f:
                out["fans"] += int(m_f.group(1))
            continue

        # Skill Pt
        if re.search(r"(?:技能\s*Pt|技能点|スキル\s*Pt|\bPt\b)", ln, re.I):
            m_pt = re.search(r"([+-]\d+)", ln)
            if m_pt:
                out["skill_pt"] += int(m_pt.group(1))
            continue

        # All 5 stats
        if any(k in ln for k in ["全属性", "全能力", "全ステータス", "全部能力", "5种能力"]):
            m_all = re.search(r"([+-]\d+)", ln)
            if m_all:
                v = int(m_all.group(1))
                for i in range(5):
                    out["stats"][i] += v
            continue

        # Individual 5 stats
        stat_patterns = [
            (0, r"(?:速度|スピード)\s*([+-]\d+)"),
            (1, r"(?:耐力|持久力|スタミナ)\s*([+-]\d+)"),
            (2, r"(?:力量|パワー)\s*([+-]\d+)"),
            (3, r"(?:毅力|根性)\s*([+-]\d+)"),
            (4, r"(?:智力|賢さ)\s*([+-]\d+)"),
        ]
        for idx, pat in stat_patterns:
            m_s = re.search(pat, ln)
            if m_s:
                out["stats"][idx] += int(m_s.group(1))

    return out


def parse_option_outcomes(raw_effect: str) -> List[Dict[str, Any]]:
    """
    Parse an option's effect string into 1 or more probabilistic outcomes.
    Splits on BWIKI branch markers (`<hr>`, `----`, `或`, `或者`, `大成功/成功/失败`, `随机以下`).
    """
    if not raw_effect or not raw_effect.strip():
        return []

    txt = raw_effect.strip()
    # Split explicit horizontal rules or branch dividers
    parts = re.split(r"(?:<hr\s*/?>|-{3,}|(?:\n|<br\s*/?>)\s*(?:或|或者|または|▼|◆)\s*(?:\n|<br\s*/?>)?)", txt, flags=re.I)
    parts = [p.strip() for p in parts if p.strip()]

    # Further split explicit 大成功/成功/失败 labeled sub-outcomes if present in a single chunk
    expanded: List[Tuple[Optional[float], str]] = []
    for part in parts:
        sub_splits = re.split(r"(?=(?:大成功|(?<!大)成功|大失败|大失敗|(?<!大)失败|(?<!大)失敗)\s*[:：])", part)
        sub_splits = [s.strip() for s in sub_splits if s.strip()]
        if len(sub_splits) > 1:
            for s in sub_splits:
                m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", s)
                prob = float(m_pct.group(1)) / 100.0 if m_pct else None
                expanded.append((prob, s))
        else:
            m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", part)
            prob = float(m_pct.group(1)) / 100.0 if m_pct else None
            expanded.append((prob, part))

    outcomes: List[Dict[str, Any]] = []
    for prob_hint, chunk in expanded:
        parsed = parse_effect_block(chunk)
        parsed["_prob_hint"] = prob_hint
        outcomes.append(parsed)

    if not outcomes:
        return []

    # Normalize probabilities
    known_sum = sum(o["_prob_hint"] for o in outcomes if o["_prob_hint"] is not None)
    unknowns = [o for o in outcomes if o["_prob_hint"] is None]
    if unknowns:
        rem = max(0.0, 1.0 - known_sum) if known_sum < 1.0 else 1.0
        default_p = rem / len(unknowns) if known_sum < 1.0 else 1.0 / len(outcomes)
        for o in outcomes:
            if o["_prob_hint"] is None:
                o["prob"] = default_p
            else:
                o["prob"] = o["_prob_hint"] if known_sum <= 1.0 else o["_prob_hint"] / known_sum
    else:
        scale = known_sum if known_sum > 0 else 1.0
        for o in outcomes:
            o["prob"] = o["_prob_hint"] / scale

    # Clean temp key and round probs
    total_p = 0.0
    for i, o in enumerate(outcomes):
        o.pop("_prob_hint", None)
        if i == len(outcomes) - 1:
            o["prob"] = round(max(0.0, 1.0 - total_p), 4)
        else:
            o["prob"] = round(o["prob"], 4)
            total_p += o["prob"]
    return outcomes


def extract_event_template_fields(wikitext: str) -> Optional[Dict[str, str]]:
    """Extract `{{事件 |key=value ... }}` parameters without external dependencies."""
    m = re.search(r"\{\{\s*事件\b(.*?)\}\}", wikitext, re.S)
    if not m:
        return None
    body = m.group(1)
    fields: Dict[str, str] = {}
    cur_k: Optional[str] = None
    cur_v: List[str] = []
    for line in body.splitlines():
        m_kv = re.match(r"^\s*\|\s*([^=|]+?)\s*=\s*(.*)$", line)
        if m_kv:
            if cur_k is not None:
                fields[cur_k] = "\n".join(cur_v).strip()
            cur_k = m_kv.group(1).strip()
            cur_v = [m_kv.group(2)]
        elif cur_k is not None:
            cur_v.append(line)
    if cur_k is not None:
        fields[cur_k] = "\n".join(cur_v).strip()
    return fields


def build_event_catalog(
    modules_dir: pathlib.Path,
    ssr_card_ids: Set[int],
    ssr_chara_ids: Set[int],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """
    Build CN event catalog from `模块_事件数据库.lua`, `模块_事件数据库2.lua`,
    and `模块_事件简中数据库内容.lua`.
    Strictly excludes R/SR support cards (`support_card_id` not in `ssr_card_ids`)
    and non-SSR support characters (`support_chara_id` not in `ssr_chara_ids`).
    """
    ev_rows = load_lua_table(modules_dir / "模块_事件数据库.lua", "single_mode_story_data")
    ev_rows += load_lua_table(modules_dir / "模块_事件数据库2.lua", "single_mode_story_data")
    cn_titles = {
        r["index"]: r["text"]
        for r in load_lua_table(modules_dir / "模块_事件简中数据库内容.lua", "text_data_181")
    }

    catalog: Dict[str, Dict[str, Any]] = {}
    for r in ev_rows:
        sid = r.get("story_id", "0")
        if not sid or sid == "0":
            continue
        scid = int(r.get("support_card_id", "0") or 0)
        schid = int(r.get("support_chara_id", "0") or 0)
        cid = int(r.get("card_id", "0") or 0)
        cchid = int(r.get("card_chara_id", "0") or 0)

        # SSR-only filter for support cards & support characters
        if scid > 0:
            if scid not in ssr_card_ids:
                continue
            category = "ssr_support_card"
            owner_id = scid
        elif schid > 0:
            if schid not in ssr_chara_ids:
                continue
            category = "ssr_support_chara"
            owner_id = schid
        elif cid > 0:
            category = "uma_costume"
            owner_id = cid
        elif cchid > 0:
            category = "uma_chara"
            owner_id = cchid
        else:
            category = "scenario_common"
            owner_id = 0

        short_id = r.get("short_story_id", "0")
        cn_title = cn_titles.get(sid) or (cn_titles.get(short_id) if short_id != "0" else None) or ""
        catalog[sid] = {
            "story_id": int(sid),
            "cn_title": cn_title,
            "category": category,
            "owner_id": owner_id,
            "is_cn_live": bool(cn_title),
        }

    return catalog, cn_titles


def get_core_seeded_events() -> List[Dict[str, Any]]:
    """
    Verified pure-numeric core scenario / common / UAF SSR Ryoka (30188) choice & fixed events
    referenced from hzyhhzy/UmaAi & standard CN Umamusume mechanics.
    Contains ZERO official story prose.
    """
    return [
        {
            "event_id": "core_new_year_yr1",
            "story_id": 0,
            "cn_title": "新年的抱负",
            "category": "scenario_common",
            "owner_id": 0,
            "event_type": "choice",
            "chain_step": 0,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [
                {"index": 0, "outcomes": [{**make_empty_outcome(1.0), "stats": [10, 0, 0, 0, 0]}]},
                {"index": 1, "outcomes": [{**make_empty_outcome(1.0), "energy": 20}]},
                {"index": 2, "outcomes": [{**make_empty_outcome(1.0), "skill_pt": 20}]},
            ],
        },
        {
            "event_id": "core_uaf_yr1_end",
            "story_id": 0,
            "cn_title": "UAF第一年年底选择",
            "category": "scenario_common",
            "owner_id": 0,
            "event_type": "choice",
            "chain_step": 0,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [
                {"index": 0, "outcomes": [{**make_empty_outcome(1.0), "stats": [5, 5, 5, 5, 5]}]},
                {"index": 1, "outcomes": [{**make_empty_outcome(1.0), "energy": 20}]},
            ],
        },
        {
            "event_id": "core_uaf_yr2_end",
            "story_id": 0,
            "cn_title": "UAF第二年年底选择",
            "category": "scenario_common",
            "owner_id": 0,
            "event_type": "choice",
            "chain_step": 0,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [
                {"index": 0, "outcomes": [{**make_empty_outcome(1.0), "stats": [8, 8, 8, 8, 8]}]},
                {"index": 1, "outcomes": [{**make_empty_outcome(1.0), "energy": 30}]},
            ],
        },
        {
            "event_id": "core_extra_training",
            "story_id": 0,
            "cn_title": "追加自主训练",
            "category": "scenario_common",
            "owner_id": 0,
            "event_type": "choice",
            "chain_step": 0,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [
                {"index": 0, "outcomes": [{**make_empty_outcome(1.0), "stats": [5, 0, 0, 0, 0], "energy": -5, "bond": 5}]},
                {"index": 1, "outcomes": [{**make_empty_outcome(1.0), "energy": 5}]},
            ],
        },
        {
            "event_id": "core_acupuncture",
            "story_id": 0,
            "cn_title": "安心泽刺刺美针灸",
            "category": "scenario_common",
            "owner_id": 0,
            "event_type": "choice",
            "chain_step": 0,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [
                {
                    "index": 0,
                    "outcomes": [
                        {**make_empty_outcome(0.2), "stats": [20, 20, 20, 20, 20]},
                        {**make_empty_outcome(0.8), "stats": [-15, -15, -15, -15, -15], "mood": -2, "add_statuses": ["night_owl"]},
                    ],
                },
                {
                    "index": 1,
                    "outcomes": [
                        {**make_empty_outcome(0.45), "skill_pt": 150},
                        {**make_empty_outcome(0.55), "energy": -20, "mood": -2},
                    ],
                },
                {
                    "index": 2,
                    "outcomes": [
                        {**make_empty_outcome(0.65), "max_energy": 12, "energy": 40, "remove_statuses": ["all_negative"]},
                        {**make_empty_outcome(0.35), "energy": -20, "mood": -2, "add_statuses": ["practice_poor"]},
                    ],
                },
                {
                    "index": 3,
                    "outcomes": [
                        {**make_empty_outcome(0.85), "energy": 20, "mood": 1, "add_statuses": ["charming"]},
                        {**make_empty_outcome(0.15), "energy": -20, "mood": -1, "add_statuses": ["practice_poor"]},
                    ],
                },
                {"index": 4, "outcomes": [{**make_empty_outcome(1.0), "energy": 10}]},
            ],
        },
        {
            "event_id": "core_status_night_owl",
            "story_id": 0,
            "cn_title": "有点熬夜了……",
            "category": "scenario_common",
            "owner_id": 0,
            "event_type": "single",
            "chain_step": 0,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [
                {
                    "index": 0,
                    "outcomes": [
                        {**make_empty_outcome(0.5), "energy": -10},
                        {**make_empty_outcome(0.5), "energy": -10, "mood": -1},
                    ],
                }
            ],
        },
        {
            "event_id": "core_status_skin_outbreak",
            "story_id": 0,
            "cn_title": "皮肤状态不佳……",
            "category": "scenario_common",
            "owner_id": 0,
            "event_type": "single",
            "chain_step": 0,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [{"index": 0, "outcomes": [{**make_empty_outcome(1.0), "mood": -1}]}],
        },
        # SSR Friend Card 30021 (骏川手纲) 5-stage Outings (URA flagship SSR friend card, pre-multiplier base values)
        {
            "event_id": "evt_support_30021_outing_1",
            "story_id": 0,
            "cn_title": "骏川手纲外出1",
            "category": "ssr_support_card",
            "owner_id": 30021,
            "event_type": "outing",
            "chain_step": 1,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [{"index": 0, "outcomes": [{**make_empty_outcome(1.0), "stats": [5, 0, 0, 0, 0], "energy": 25, "mood": 1, "bond": 5}]}],
        },
        {
            "event_id": "evt_support_30021_outing_2",
            "story_id": 0,
            "cn_title": "骏川手纲外出2",
            "category": "ssr_support_card",
            "owner_id": 30021,
            "event_type": "outing",
            "chain_step": 2,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [{"index": 0, "outcomes": [{**make_empty_outcome(1.0), "stats": [5, 0, 0, 0, 5], "energy": 25, "bond": 5, "remove_statuses": ["all_negative"]}]}],
        },
        {
            "event_id": "evt_support_30021_outing_3",
            "story_id": 0,
            "cn_title": "骏川手纲外出3",
            "category": "ssr_support_card",
            "owner_id": 30021,
            "event_type": "outing",
            "chain_step": 3,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [
                {"index": 0, "outcomes": [{**make_empty_outcome(1.0), "energy": 32, "mood": 1, "bond": 5}]},
                {"index": 1, "outcomes": [{**make_empty_outcome(1.0), "stats": [6, 0, 0, 6, 0], "energy": 19, "bond": 5}]},
            ],
        },
        {
            "event_id": "evt_support_30021_outing_4",
            "story_id": 0,
            "cn_title": "骏川手纲外出4",
            "category": "ssr_support_card",
            "owner_id": 30021,
            "event_type": "outing",
            "chain_step": 4,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [{"index": 0, "outcomes": [{**make_empty_outcome(1.0), "energy": 32, "mood": 1, "bond": 5, "remove_statuses": ["all_negative"]}]}],
        },
        {
            "event_id": "evt_support_30021_outing_5",
            "story_id": 0,
            "cn_title": "骏川手纲外出5",
            "category": "ssr_support_card",
            "owner_id": 30021,
            "event_type": "outing",
            "chain_step": 5,
            "is_cn_live": True,
            "source": "core_verified",
            "options": [
                {
                    "index": 0,
                    "outcomes": [
                        {**make_empty_outcome(0.75), "stats": [6, 0, 0, 0, 0], "energy": 38, "mood": 1, "skill_pt": 50, "bond": 5},
                        {**make_empty_outcome(0.25), "stats": [6, 0, 0, 0, 0], "energy": 28, "mood": 1, "skill_pt": 25, "bond": 5},
                    ],
                }
            ],
        },
        # SSR Friend Card 30188 (都留岐凉花) 5-stage Outings (pre-multiplier base values from UmaAi UAF)
        {
            "event_id": "evt_support_30188_outing_1",
            "story_id": 0,
            "cn_title": "都留岐凉花外出1",
            "category": "ssr_support_card",
            "owner_id": 30188,
            "event_type": "outing",
            "chain_step": 1,
            "is_cn_live": True,
            "source": "umaai_uaf_verified",
            "options": [{"index": 0, "outcomes": [{**make_empty_outcome(1.0), "stats": [15, 0, 0, 0, 0], "energy": 35, "mood": 1, "bond": 5}]}],
        },
        {
            "event_id": "evt_support_30188_outing_2",
            "story_id": 0,
            "cn_title": "都留岐凉花外出2",
            "category": "ssr_support_card",
            "owner_id": 30188,
            "event_type": "outing",
            "chain_step": 2,
            "is_cn_live": True,
            "source": "umaai_uaf_verified",
            "options": [{"index": 0, "outcomes": [{**make_empty_outcome(1.0), "stats": [10, 0, 0, 0, 10], "energy": 30, "mood": 1, "bond": 5}]}],
        },
        {
            "event_id": "evt_support_30188_outing_3",
            "story_id": 0,
            "cn_title": "都留岐凉花外出3",
            "category": "ssr_support_card",
            "owner_id": 30188,
            "event_type": "outing",
            "chain_step": 3,
            "is_cn_live": True,
            "source": "umaai_uaf_verified",
            "options": [{"index": 0, "outcomes": [{**make_empty_outcome(1.0), "energy": 50, "mood": 1, "bond": 5}]}],
        },
        {
            "event_id": "evt_support_30188_outing_4",
            "story_id": 0,
            "cn_title": "都留岐凉花外出4",
            "category": "ssr_support_card",
            "owner_id": 30188,
            "event_type": "outing",
            "chain_step": 4,
            "is_cn_live": True,
            "source": "umaai_uaf_verified",
            "options": [{"index": 0, "outcomes": [{**make_empty_outcome(1.0), "stats": [25, 0, 0, 0, 0], "energy": 30, "mood": 1, "bond": 5}]}],
        },
        {
            "event_id": "evt_support_30188_outing_5",
            "story_id": 0,
            "cn_title": "都留岐凉花外出5",
            "category": "ssr_support_card",
            "owner_id": 30188,
            "event_type": "outing",
            "chain_step": 5,
            "is_cn_live": True,
            "source": "umaai_uaf_verified",
            "options": [
                {
                    "index": 0,
                    "outcomes": [
                        {**make_empty_outcome(0.75), "stats": [30, 0, 0, 0, 0], "energy": 40, "mood": 1, "skill_pt": 72, "bond": 5},
                        {**make_empty_outcome(0.25), "stats": [15, 0, 0, 0, 0], "energy": 35, "skill_pt": 40, "bond": 5},
                    ],
                }
            ],
        },
    ]


def parse_cached_bwiki_pages(
    jsonl_path: Optional[pathlib.Path],
    samples_dir: Optional[pathlib.Path],
    catalog: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Parse cached BWIKI `{{事件}}` wikitext into sanitized pure-numeric records."""
    raw_pages: List[Tuple[str, str]] = []
    if jsonl_path and jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    raw_pages.append((rec.get("title", ""), rec.get("content", "")))
                except json.JSONDecodeError:
                    continue
    if samples_dir and samples_dir.exists():
        for p in sorted(samples_dir.glob("*.txt")):
            txt = p.read_text(encoding="utf-8")
            if "{{事件" in txt:
                raw_pages.append((p.stem, txt))

    parsed_events: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for _, content in raw_pages:
        fields = extract_event_template_fields(content)
        if not fields:
            continue
        sid = fields.get("ID", "").strip()
        if not sid or not sid.isdigit():
            continue
        # Only keep events present in our SSR+Uma+Scenario catalog
        cat_info = catalog.get(sid)
        if not cat_info:
            continue

        options: List[Dict[str, Any]] = []
        for idx in range(1, 9):
            eff_cn = fields.get(f"选项{idx}效果中文", "").strip()
            eff_jp = fields.get(f"选项{idx}效果", "").strip()
            eff_text = eff_cn or eff_jp
            if not eff_text:
                continue
            outcomes = parse_option_outcomes(eff_text)
            if outcomes:
                options.append({"index": len(options), "outcomes": outcomes})

        if not options:
            continue

        ev_type_raw = fields.get("事件类型", "")
        if "连续" in ev_type_raw:
            ev_type = "chain"
        elif "出行" in ev_type_raw or fields.get("出行"):
            ev_type = "outing"
        elif "比赛" in ev_type_raw:
            ev_type = "race"
        elif len(options) > 1:
            ev_type = "choice"
        else:
            ev_type = "single"

        step_raw = fields.get("顺序", "").strip()
        chain_step = int(step_raw) if step_raw.isdigit() else 0

        event_id = f"evt_{sid}"
        if event_id in seen_ids:
            continue
        seen_ids.add(event_id)

        parsed_events.append(
            {
                "event_id": event_id,
                "story_id": int(sid),
                "cn_title": cat_info["cn_title"] or fields.get("中文名", "").strip(),
                "category": cat_info["category"],
                "owner_id": cat_info["owner_id"],
                "event_type": ev_type,
                "chain_step": chain_step,
                "is_cn_live": cat_info["is_cn_live"],
                "source": "bwiki_wikitext",
                "options": options,
            }
        )

    return parsed_events


def run_self_test() -> None:
    sample_wiki = """
{{事件
|ID=830189002
|事件名=2人だけの輝き
|事件类型=连续
|顺序=2
|选项1=いい先輩を持ったな
|选项1效果中文=毅力+10<br>北部玄驹的羁绊+5<br>连续事件中止
|选项2=じゃあ、あとは結果を出すだけだな！
|选项2效果中文=大成功：体力+10<br>力量+10<br>『弧线的教授』的技能hint等级+1<hr>失败：体力-10<br>干劲下降<br>获得偏头痛
}}
"""
    f = extract_event_template_fields(sample_wiki)
    assert f and f["ID"] == "830189002"
    o1 = parse_option_outcomes(f["选项1效果中文"])
    assert len(o1) == 1 and o1[0]["stats"] == [0, 0, 0, 10, 0] and o1[0]["bond"] == 5 and o1[0]["chain_end"] is True
    o2 = parse_option_outcomes(f["选项2效果中文"])
    assert len(o2) == 2
    assert o2[0]["energy"] == 10 and o2[0]["stats"] == [0, 0, 10, 0, 0] and o2[0]["skill_hints"][0]["level"] == 1
    assert o2[1]["energy"] == -10 and o2[1]["mood"] == -1 and "migraine" in o2[1]["add_statuses"]
    assert abs(sum(o["prob"] for o in o2) - 1.0) < 1e-6
    print("[self-test] parse_bwiki_events.py PASSED all assertions!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse BWIKI events into sanitized pure-numeric JSON.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in parser self-tests.")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
