"""Scenario-specific vision plugin registry for Vision Pipeline v2.2."""

from __future__ import annotations

from .base import ScenarioVisionPlugin
from .larc_plugin import LarcVisionPlugin
from .uaf_plugin import UafVisionPlugin

_REGISTRY: dict[str, type[ScenarioVisionPlugin]] = {
    "larc": LarcVisionPlugin,
    "uaf": UafVisionPlugin,
}


def get_scenario_plugin(scenario: str) -> ScenarioVisionPlugin | None:
    """Return a scenario vision plugin instance for ``larc`` / ``uaf``, or ``None`` for ``ura``."""
    key = (scenario or "").strip().lower()
    cls = _REGISTRY.get(key)
    return cls() if cls is not None else None


__all__ = [
    "LarcVisionPlugin",
    "ScenarioVisionPlugin",
    "UafVisionPlugin",
    "get_scenario_plugin",
]
