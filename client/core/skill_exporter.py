"""Native ``mioX-9527/uma-skill-optimizer`` JSON exporter.

Output aligns with ``uma-skill-optimizer`` (``src/cli.ts`` & ``examples/input.example.json``)
so exported runner panels, aptitudes, budget, and unique/background skills can be
imported directly by the optimizer.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .state_tracker import RunState

VALID_TACTICS: tuple[str, ...] = ("nige", "senko", "sashi", "oikomi")
MOTIVATION_BY_MOOD: dict[int, str] = {
    1: "worst",
    2: "bad",
    3: "normal",
    4: "good",
    5: "best",
}


def _infer_course_aptitudes(course: str, aptitudes: dict[str, str]) -> tuple[str, str]:
    surface_key = "dirt" if ("泥" in course or "dirt" in course.lower()) else "turf"
    surface_apt = aptitudes.get(surface_key, "A")

    m = re.search(r"(\d{3,4})\s*m", course, re.I)
    dist_key = "medium"
    if m:
        dist = int(m.group(1))
        if dist <= 1400:
            dist_key = "short"
        elif dist <= 1800:
            dist_key = "mile"
        elif dist <= 2400:
            dist_key = "medium"
        else:
            dist_key = "long"
    dist_apt = aptitudes.get(dist_key, "A")
    return (surface_apt, dist_apt)


def to_skill_optimizer_dict(
    state: RunState,
    course: str = "东京 草 2400m",
    tactic: str | None = None,
    ground_condition: int = 0,
    weather: int = 1,
    season: int = 1,
    skills: list[dict[str, Any]] | None = None,
    base_skills: list[dict[str, Any]] | None = None,
    use_expected_final: bool = True,
) -> dict[str, Any]:
    """Build a ``uma-skill-optimizer`` compatible payload from ``RunState``."""
    use_stats = (
        state.expected_final_stats
        if (use_expected_final and state.expected_final_stats and len(state.expected_final_stats) == 5)
        else state.stats
    )
    budget = (
        int(state.expected_final_pt)
        if (use_expected_final and state.expected_final_pt is not None)
        else int(state.skill_pt)
    )

    chosen_tactic = tactic or state.default_tactic or "senko"
    if chosen_tactic not in VALID_TACTICS:
        chosen_tactic = "senko"

    surface_apt, dist_apt = _infer_course_aptitudes(course, state.aptitudes)
    motivation = MOTIVATION_BY_MOOD.get(int(state.mood), "normal")

    bg: list[dict[str, Any]] = []
    if state.unique_skill_id:
        bg.append({"id": str(state.unique_skill_id)})
    if base_skills:
        bg.extend(base_skills)

    payload: dict[str, Any] = {
        "course": course,
        "budget": max(0, int(budget)),
        "runner": {
            "stats": {
                "speed": max(0, int(use_stats[0])),
                "stamina": max(0, int(use_stats[1])),
                "power": max(0, int(use_stats[2])),
                "guts": max(0, int(use_stats[3])),
                "wisdom": max(0, int(use_stats[4])),
            },
            "tactic": chosen_tactic,
            "distanceAptitude": dist_apt,
            "surfaceAptitude": surface_apt,
            "motivation": motivation,
            "groundCondition": max(0, min(3, int(ground_condition))),
            "weather": max(1, min(4, int(weather))),
            "season": max(1, min(5, int(season))),
        },
        "skills": list(skills or []),
    }
    if bg:
        payload["baseSkills"] = bg
    return payload


def export_skill_optimizer_json(
    out_path: str | Path,
    state: RunState,
    **kwargs: Any,
) -> Path:
    """Serialize ``to_skill_optimizer_dict`` to a UTF-8 JSON file."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = to_skill_optimizer_dict(state, **kwargs)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target
