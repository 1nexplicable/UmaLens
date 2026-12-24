"""Runtime path resolution for source and PyInstaller portable builds.

All runtime user data (portrait crops, presets, logs, caches) lives under
``user_data/`` relative to the workspace root (source mode) or executable
directory (frozen mode). Never references any local dev-only directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running from a PyInstaller/frozen executable."""
    return bool(getattr(sys, "frozen", False))


def get_app_dir() -> Path:
    """Return the writable application root directory."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_bundle_root() -> Path:
    """Return the read-only bundled resource root (handles PyInstaller _MEIPASS)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_client_dir() -> Path:
    """Return the ``client/`` package directory."""
    if is_frozen():
        bundled = get_bundle_root() / "client"
        if bundled.is_dir():
            return bundled
    return Path(__file__).resolve().parent


def get_layouts_dir() -> Path:
    """Return the directory containing ``720x1280_*.json`` ROI layouts."""
    candidate = get_client_dir() / "layouts"
    if candidate.is_dir():
        return candidate
    return Path(__file__).resolve().parent / "layouts"


def get_data_dir() -> Path:
    """Return the read-only ``data/`` directory (events, umas, support_cards, etc.)."""
    app_data = get_app_dir() / "data"
    if app_data.is_dir():
        return app_data
    bundle_data = get_bundle_root() / "data"
    if bundle_data.is_dir():
        return bundle_data
    return app_data


def get_models_dir() -> Path:
    """Return the ``models/`` directory for exported ONNX weights."""
    app_models = get_app_dir() / "models"
    if app_models.is_dir():
        return app_models
    bundle_models = get_bundle_root() / "models"
    if bundle_models.is_dir():
        return bundle_models
    return app_models


def get_assets_dir() -> Path:
    """Return the read-only ``assets/`` directory for bundled open-source tools."""
    app_assets = get_app_dir() / "assets"
    if app_assets.is_dir():
        return app_assets
    bundle_assets = get_bundle_root() / "assets"
    if bundle_assets.is_dir():
        return bundle_assets
    return app_assets


def get_maatouch_path() -> Path:
    """Return the path to the bundled Apache-2.0 ``assets/bin/maatouch`` binary."""
    for root in (get_app_dir() / "assets", get_bundle_root() / "assets"):
        cand = root / "bin" / "maatouch"
        if cand.is_file():
            return cand
    return get_assets_dir() / "bin" / "maatouch"


def get_vision_models_dir() -> Path:
    """Return the ``models/vision/`` directory for v2.2 Core Vision ONNX weights."""
    for root in (get_app_dir() / "models", get_bundle_root() / "models"):
        cand = root / "vision"
        if cand.is_dir():
            return cand
    return get_models_dir() / "vision"


def find_default_model(scenario: str, tier: str) -> Path | None:
    """Locate default ``models/<scenario>_standard_<fp16|int8>.onnx`` if present."""
    suffix = "fp16" if tier == "high" else "int8"
    fname = f"{scenario}_standard_{suffix}.onnx"
    for root in (get_app_dir() / "models", get_bundle_root() / "models"):
        cand = root / fname
        if cand.is_file():
            return cand
    return None


def get_user_data_dir() -> Path:
    """Return the writable ``user_data/`` root (or ``UMA_AI_USER_DATA_DIR`` override)."""
    override = os.environ.get("UMA_AI_USER_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return get_app_dir() / "user_data"


def get_portraits_dir() -> Path:
    """Return the directory for runtime cropped support/NPC portrait caches."""
    return get_user_data_dir() / "portraits"


def get_card_thumbs_dir() -> Path:
    """Return the directory for local self-learned support card thumbnail fingerprints."""
    return get_user_data_dir() / "card_thumbs"


def get_presets_dir() -> Path:
    """Return the directory for saved deck and race presets."""
    return get_user_data_dir() / "presets"


def get_cache_dir() -> Path:
    """Return the directory for runtime client caches."""
    return get_user_data_dir() / "cache"


def get_logs_dir() -> Path:
    """Return the directory for client logs."""
    return get_user_data_dir() / "logs"


def get_debug_out_dir() -> Path:
    """Return the default directory for visual calibration debug overlays."""
    return get_user_data_dir() / "debug_out"


def ensure_user_dirs() -> dict[str, Path]:
    """Create all writable ``user_data/`` subdirectories if they do not exist."""
    dirs = {
        "user_data": get_user_data_dir(),
        "portraits": get_portraits_dir(),
        "card_thumbs": get_card_thumbs_dir(),
        "presets": get_presets_dir(),
        "cache": get_cache_dir(),
        "logs": get_logs_dir(),
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def get_user_presets_file() -> Path:
    """Return the persistent user deck presets JSON path under ``user_data/``."""
    return get_user_data_dir() / "presets.json"


def get_session_config_file() -> Path:
    """Return the persistent last-session configuration JSON path under ``user_data/``."""
    return get_user_data_dir() / "session_config.json"


def get_engine_executable() -> Path | None:
    """Locate ``uma_engine.exe`` (or ``uma_engine``) via env override, app/bin dir, or PATH."""
    import shutil

    env_path = os.environ.get("UMA_ENGINE_PATH", "").strip()
    if env_path:
        cand = Path(env_path).expanduser()
        if cand.is_file():
            return cand

    names = ("uma_engine.exe", "uma_engine") if os.name == "nt" else ("uma_engine",)
    search_roots = (
        get_app_dir(),
        get_app_dir() / "bin",
        get_bundle_root(),
        get_bundle_root() / "bin",
        get_app_dir() / "build",
        get_app_dir() / "out" / "Release",
    )
    for root in search_roots:
        for name in names:
            cand = root / name
            if cand.is_file():
                return cand

    for name in names:
        which = shutil.which(name)
        if which:
            return Path(which)
    return None
