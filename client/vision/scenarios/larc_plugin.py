"""Project L'Arc (凯旋门) ScenarioVisionPlugin."""

from __future__ import annotations

from typing import Any

from PIL import Image

from client.vision.larc_parser import LarcTrainingState, parse_larc_overlay

from .base import ScenarioVisionPlugin


class LarcVisionPlugin(ScenarioVisionPlugin):
    """Delegates L'Arc overlay parsing cleanly to ``parse_larc_overlay``."""

    scenario_name = "larc"

    def parse_training_overlay(
        self,
        image: Image.Image,
        layout: dict[str, Any],
        *,
        digit_net: Any | None = None,
        ocr: Any | None = None,
        selected_training: str | None = None,
        skip_turn_static: bool = False,
    ) -> LarcTrainingState:
        # Delegate to calibrated L'Arc parser (100% parity with legacy domestic/abroad/SS/SSS).
        state = parse_larc_overlay(
            image,
            ocr=ocr,
            larc_layout=layout,
            selected_training=selected_training,
            skip_turn_static=skip_turn_static,
        )
        return state

    def apply_to_tracker(self, tracker: Any, overlay_state: Any) -> None:
        if overlay_state is None or not getattr(overlay_state, "calibrated", False):
            return
        extra = overlay_state.to_scenario_extra()
        if extra:
            tracker.override_larc_extra(extra)
            if int(tracker.state.turn) < 2:
                tracker.state.larc_extra["ss_persons_count"] = 0
                tracker.state.larc_extra["is_sss"] = False


__all__ = ["LarcVisionPlugin"]
