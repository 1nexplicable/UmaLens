"""Cross-scenario Core Vision modules for Vision Pipeline v2.2."""

from .anchor_align import (
    CANVAS_HEIGHT,
    CANVAS_SIZE,
    CANVAS_WIDTH,
    AlignedFrame,
    AnchorAlign,
    ContentRect,
    detect_content_rect,
    unmap_canvas_to_touch,
)
from .digit_net import CoreDigitNet, DigitReading
from .page_gate import FastPageGate, PageGateResult, classify_mood_hsv
from .pipeline import CoreVisionPipeline
from .portrait_embed import (
    EMBEDDER_MODEL_FILENAME,
    NEUTRAL_GRAY_RGB,
    PortraitEmbedder,
    build_slot_cost_matrix,
    cleanup_legacy_npc_portraits,
    extract_inner_portrait_crop,
    match_slots_to_deck_soft,
    update_prototype_ema,
)
from .slot_net import (
    ENTITY_TYPES,
    SLOT_ENVELOPE_OFFSET,
    CoreSlotNet,
    SlotPrediction,
    extract_slot_crops,
)

__all__ = [
    "CANVAS_HEIGHT",
    "CANVAS_SIZE",
    "CANVAS_WIDTH",
    "EMBEDDER_MODEL_FILENAME",
    "ENTITY_TYPES",
    "NEUTRAL_GRAY_RGB",
    "SLOT_ENVELOPE_OFFSET",
    "AlignedFrame",
    "AnchorAlign",
    "ContentRect",
    "CoreDigitNet",
    "CoreSlotNet",
    "CoreVisionPipeline",
    "DigitReading",
    "FastPageGate",
    "PageGateResult",
    "PortraitEmbedder",
    "SlotPrediction",
    "build_slot_cost_matrix",
    "classify_mood_hsv",
    "cleanup_legacy_npc_portraits",
    "detect_content_rect",
    "extract_inner_portrait_crop",
    "extract_slot_crops",
    "match_slots_to_deck_soft",
    "unmap_canvas_to_touch",
    "update_prototype_ema",
]
