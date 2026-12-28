"""Single-entry GUI launcher for the CN Uma Musume offline AI assistant."""

from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path
from typing import Sequence

# Guard against pythonw / frozen --noconsole having None streams.
if sys.stdout is None:
    sys.stdout = io.StringIO()
if sys.stderr is None:
    sys.stderr = io.StringIO()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m client",
        description="国服《闪耀！优俊少女》离线育成 AI 助手悬浮窗",
    )
    p.add_argument("--engine", default=None, help="uma_engine.exe 可执行文件路径")
    p.add_argument("--port", type=int, default=18765, help="本地引擎监听端口 (默认 18765, 0 为自动分配)")
    p.add_argument(
        "--profile",
        choices=("auto", "high", "balanced"),
        default=None,
        help="覆盖引擎性能档位 (auto / high / balanced)",
    )
    p.add_argument("--model-high", default=None, help="High 档 FP16 ONNX 模型路径")
    p.add_argument("--model-balanced", default=None, help="Balanced 档 INT8 ONNX 模型路径")
    p.add_argument(
        "--no-auto-engine",
        action="store_true",
        help="启动时不自动拉起 uma_engine.exe (适用于调试或外部手动启动)",
    )
    p.add_argument("--url", default=None, help="连接外部已启动引擎 URL (如 http://127.0.0.1:18765)")
    p.add_argument("--scenario", choices=("uaf", "ura"), default=None, help="初始剧本 (uaf / ura)")
    p.add_argument("--no-device-scan", action="store_true", help="启动时不自动扫描 ADB/模拟器设备")
    p.add_argument(
        "--self-check",
        action="store_true",
        help="无界面自检打包资源、视觉模型与可选引擎启动状态后退出",
    )
    p.add_argument(
        "--self-check-engine",
        action="store_true",
        help="配合 --self-check 拉起 uma_engine.exe 校验 /api/v1/health（需允许本地回环）",
    )
    p.add_argument(
        "--self-check-out",
        default=None,
        help="将 --self-check JSON 报告写入指定路径",
    )
    return p


def run_self_check(
    *,
    check_engine: bool = False,
    out_path: str | Path | None = None,
) -> int:
    """Verify bundled data, layouts, OCR, vision ONNX models, GUI creation, and optional engine."""
    import json

    from PySide6.QtWidgets import QApplication

    from client import __version__
    from client.core.engine_client import EngineProcessManager, resolve_engine_models
    from client.core.presets import SupportCardCatalog, UmaCatalog
    from client.paths import (
        get_app_dir,
        get_bundle_root,
        get_data_dir,
        get_engine_executable,
        get_layouts_dir,
        get_maatouch_path,
        get_models_dir,
        get_vision_models_dir,
        is_frozen,
    )
    from client.ui.theme import apply_theme
    from client.vision.common_parser import load_layout_for_scenario
    from client.vision.core.digit_net import CoreDigitNet
    from client.vision.core.portrait_embed import PortraitEmbedder
    from client.vision.core.slot_net import CoreSlotNet
    from client.vision.ocr import OcrEngine

    errors: list[str] = []
    report: dict[str, object] = {
        "version": __version__,
        "frozen": is_frozen(),
        "app_dir": str(get_app_dir()),
        "bundle_root": str(get_bundle_root()),
        "data_dir": str(get_data_dir()),
        "layouts_dir": str(get_layouts_dir()),
        "models_dir": str(get_models_dir()),
        "vision_models_dir": str(get_vision_models_dir()),
        "maatouch_exists": get_maatouch_path().is_file(),
        "engine_executable": str(get_engine_executable() or ""),
    }

    if not report["maatouch_exists"]:
        errors.append(f"missing maatouch: {get_maatouch_path()}")
    if not report["engine_executable"]:
        errors.append("missing uma_engine executable")

    cards = SupportCardCatalog.load()
    umas = UmaCatalog.load()
    report["support_cards_count"] = len(cards.cards)
    report["umas_count"] = len(umas.umas)
    if len(cards.cards) == 0 or len(umas.umas) == 0:
        errors.append("failed to load data/support_cards.json or data/umas.json")

    for scen in ("uaf",):
        layout = load_layout_for_scenario(scen)
        if not isinstance(layout, dict) or not layout:
            errors.append(f"failed to load layout for {scen}")

    resolved_models = resolve_engine_models(scenario="uaf")
    report["policy_models"] = {k: (str(v) if v else None) for k, v in resolved_models.items()}
    if is_frozen():
        if not resolved_models.get("model_high"):
            errors.append("missing bundled UAF High (FP16) model")
        if not resolved_models.get("model_balanced"):
            errors.append("missing bundled UAF Balanced (INT8) model")

    try:
        ocr = OcrEngine()
        ocr.warmup()
        report["rapidocr_ok"] = True
    except Exception as exc:
        report["rapidocr_ok"] = False
        errors.append(f"rapidocr warmup failed: {exc}")

    digit_net = CoreDigitNet()
    slot_net = CoreSlotNet()
    embedder = PortraitEmbedder()
    report["vision_models"] = {
        "core_digit_net": {"available": bool(digit_net.available), "error": digit_net.load_error},
        "core_slot_net": {"available": bool(slot_net.available), "error": slot_net.load_error},
        "portrait_embedder": {"available": bool(embedder.available), "error": embedder.load_error},
    }

    try:
        app = QApplication.instance()
        if app is None:
            app = QApplication([sys.argv[0]])
        apply_theme(app=app)
        report["qt_ok"] = True
    except Exception as exc:
        report["qt_ok"] = False
        errors.append(f"Qt initialization failed: {exc}")

    if check_engine:
        exe = get_engine_executable()
        if exe is None:
            errors.append("cannot check engine: uma_engine executable not found")
        else:
            mgr = EngineProcessManager(
                executable=exe,
                port=0,
                profile="auto",
                scenario="uaf",
                model_high=resolved_models["model_high"],
                model_balanced=resolved_models["model_balanced"],
                startup_timeout_s=20.0,
            )
            try:
                client = mgr.start()
                health = client.health(timeout_s=3.0)
                report["engine_health"] = health
                scenarios = health.get("scenarios") or []
                models_info = health.get("models") or {}
                if "larc" in scenarios or "larc_high_ready" in models_info or "larc_balanced_ready" in models_info:
                    errors.append("engine health unexpectedly exposes L'Arc scenario/models")
                if resolved_models.get("model_high") and not models_info.get("uaf_high_ready"):
                    errors.append("UAF High model failed to load in engine")
                if resolved_models.get("model_balanced") and not models_info.get("uaf_balanced_ready"):
                    errors.append("UAF Balanced model failed to load in engine")
            except Exception as exc:
                errors.append(f"engine health check failed: {exc}")
            finally:
                mgr.stop()

    report["errors"] = errors
    report["ok"] = len(errors) == 0
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload + "\n", encoding="utf-8")
    try:
        print(payload)
    except Exception:
        pass
    return 0 if not errors else 1


def create_overlay_window(
    args: argparse.Namespace,
    config_store: "PresetStore | None" = None,
) -> "UmaOverlayWindow":
    """Construct :class:`UmaOverlayWindow` from parsed CLI args and persisted session config."""
    from client.core.engine_client import EngineProcessManager, resolve_engine_models
    from client.core.presets import PresetStore
    from client.paths import ensure_user_dirs
    from client.ui.main_window import UmaOverlayWindow

    ensure_user_dirs()
    store = config_store or PresetStore()
    cfg = store.load_session_config()

    dirty = False
    if args.scenario:
        cfg.scenario = args.scenario
        dirty = True
    if args.profile:
        cfg.performance_profile = args.profile
        dirty = True
    if args.engine:
        cfg.engine_executable = str(Path(args.engine))
        dirty = True
    if args.model_high:
        cfg.model_high = str(Path(args.model_high))
        dirty = True
    if args.model_balanced:
        cfg.model_balanced = str(Path(args.model_balanced))
        dirty = True
    if dirty:
        store.save_session_config(cfg)

    exe_path = args.engine or cfg.engine_executable or None
    model_high = args.model_high or cfg.model_high or None
    model_balanced = args.model_balanced or cfg.model_balanced or None
    profile = args.profile or cfg.performance_profile or "auto"
    scenario = args.scenario or cfg.scenario or "uaf"

    manager = None
    if not args.no_auto_engine and not args.url:
        resolved = resolve_engine_models(
            scenario=scenario,
            model_high=model_high,
            model_balanced=model_balanced,
        )
        manager = EngineProcessManager(
            executable=exe_path,
            port=int(args.port),
            profile=profile,
            scenario="uaf",
            model_high=resolved["model_high"],
            model_balanced=resolved["model_balanced"],
        )

    return UmaOverlayWindow(
        config_store=store,
        engine_manager=manager,
        external_engine_url=args.url,
        auto_start_engine=not args.no_auto_engine,
        auto_discover_devices=not args.no_device_scan,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_check:
        return run_self_check(
            check_engine=bool(args.self_check_engine),
            out_path=args.self_check_out,
        )

    from PySide6.QtWidgets import QApplication
    from client.ui.theme import apply_theme

    app = QApplication.instance()
    if app is None:
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
        app = QApplication([sys.argv[0], *(list(argv) if argv is not None else [])])
    apply_theme(app=app)
    app.setApplicationName("UmaTools CN Assistant")
    app.setOrganizationName("UmaTools")

    window = create_overlay_window(args)
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
