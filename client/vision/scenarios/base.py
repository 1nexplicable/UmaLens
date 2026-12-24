"""Abstract plugin protocol and registry for scenario-specific vision overlays."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from PIL import Image


class ScenarioVisionPlugin(ABC):
    """Lightweight plugin hook layered on top of Core Vision."""

    scenario_name: str = ""

    def classify_page_override(
        self,
        image_rgb: np.ndarray,
        layout: dict[str, Any],
    ) -> str | None:
        """Optionally return a scenario-specific page type override (0 OCR)."""
        return None

    @abstractmethod
    def parse_training_overlay(
        self,
        image: Image.Image,
        layout: dict[str, Any],
        *,
        digit_net: Any | None = None,
        ocr: Any | None = None,
        selected_training: str | None = None,
        skip_turn_static: bool = False,
    ) -> Any:
        """Parse scenario-specific overlay fields from a 720x1280 training frame."""

    @abstractmethod
    def apply_to_tracker(self, tracker: Any, overlay_state: Any) -> None:
        """Write parsed overlay state into the active ``StateTracker``."""


__all__ = ["ScenarioVisionPlugin"]
