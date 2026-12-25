"""Phase 4 CLI: device discovery, capture doctor, frame grab, offline image parse, and ROI overlays.

Usage examples:
    python -m client.cli devices
    python -m client.cli doctor [--backend auto|ldplayer|mumu_ipc|adb]
    python -m client.cli grab -o frame.png [--backend auto]
    python -m client.cli parse-image -i path/to/frame.jpg
    python -m client.cli calibrate-overlay -i path/to/dir_or_file -o path/to/debug_out
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from client.core import (
    BUILTIN_GOAL_TEMPLATES,
    EngineClient,
    EngineError,
    EngineProcessManager,
    StateTracker,
    TurnScanner,
    export_skill_optimizer_json,
)
from client.device import (
    CANVAS_SIZE,
    Adb,
    AdbError,
    CaptureError,
    create_capture_backend,
    discover_devices,
    normalize_to_canvas,
    probe as adb_probe,
    select_device,
)
from client.paths import get_data_dir, get_debug_out_dir
from client.vision import (
    TRAINING_NAMES,
    EventIndex,
    OcrEngine,
    PortraitMatcher,
    UmaIndex,
    is_event_option_slot,
    load_layout,
    parse_frame,
)

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
)


def _load_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in FONT_CANDIDATES:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _say(msg: str = "") -> None:
    print(msg, flush=True)


def cmd_devices(args: argparse.Namespace) -> int:
    devs = discover_devices(connect=not args.no_sweep)
    if args.json:
        _say(json.dumps([asdict(d) for d in devs], ensure_ascii=False, indent=2))
        return 0
    if not devs:
        _say("No running LDPlayer 9, MuMu 12, or ADB devices found.")
        return 0
    for d in devs:
        uma_tag = " [UMA]" if d.is_uma else ""
        app_str = f" app={d.foreground_app}" if d.foreground_app else ""
        hwnd_str = f" hwnd={d.render_hwnd or d.top_hwnd}" if (d.render_hwnd or d.top_hwnd) else ""
        _say(
            f"{d.device_id:<14} kind={d.kind:<8} backend={d.recommended_backend:<8} "
            f"adb={d.adb_serial or '-':<20} size={d.size or '-':<9} title={d.title}{app_str}{hwnd_str}{uma_tag}"
        )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    devs = discover_devices(connect=not args.no_sweep)
    if not devs:
        _say("[FAIL] No running emulator or ADB device detected.")
        return 1
    try:
        dev = select_device(devs, device_id=args.device, serial=args.serial)
    except RuntimeError as exc:
        _say(f"[FAIL] {exc}")
        return 1

    _say(f"Selected device: {dev.device_id} ({dev.kind}, title={dev.title}, adb={dev.adb_serial})")
    if dev.adb_serial:
        try:
            adb_info = adb_probe(dev.adb_serial)
            _say(f"ADB probe: {json.dumps(adb_info, ensure_ascii=False)}")
        except AdbError as exc:
            _say(f"[WARN] ADB probe failed: {exc}")

    try:
        with create_capture_backend(dev, backend=args.backend) as cap:
            t0 = time.perf_counter()
            img = cap.grab()
            ms = round((time.perf_counter() - t0) * 1000, 1)
            active = getattr(cap, "active_backend_name", cap.backend_name)
            degraded = getattr(cap, "is_degraded", cap.last_used_fallback)
            _say(
                f"Capture OK: backend={active}, requested={cap.backend_name}, "
                f"degraded={degraded}, fallback={cap.last_used_fallback}, "
                f"canvas={img.size[0]}x{img.size[1]}, time={ms}ms"
            )
            probe_log = getattr(cap, "probe_log", None)
            if probe_log:
                _say(f"Probe trail: {' | '.join(probe_log)}")
    except (CaptureError, ValueError) as exc:
        _say(f"[FAIL] Capture failed: {exc}")
        return 1

    data_dir = get_data_dir()
    _say(f"Data dir: {data_dir} (exists={data_dir.is_dir()})")
    return 0


def cmd_grab(args: argparse.Namespace) -> int:
    devs = discover_devices(connect=not args.no_sweep)
    try:
        dev = select_device(devs, device_id=args.device, serial=args.serial)
        with create_capture_backend(dev, backend=args.backend) as cap:
            img = cap.grab()
    except (RuntimeError, CaptureError, ValueError) as exc:
        _say(f"[FAIL] {exc}")
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    _say(f"Saved {img.width}x{img.height} normalized frame to {out_path}")
    return 0


def cmd_parse_image(args: argparse.Namespace) -> int:
    path = Path(args.image)
    if not path.is_file():
        _say(f"[FAIL] Image not found: {path}")
        return 1

    ocr = OcrEngine()
    ocr.warmup()
    img = Image.open(path)
    parsed = parse_frame(
        img,
        ocr=ocr,
        update_portrait_cache=not args.no_cache,
    )
    _say(json.dumps(parsed.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _draw_box(
    draw: ImageDraw.ImageDraw,
    box: list[int] | tuple[int, int, int, int],
    color: tuple[int, int, int],
    label: str = "",
    font: Any = None,
    width: int = 2,
    label_pos: str = "top",
) -> None:
    x0, y0, x1, y1 = [int(v) for v in box]
    draw.rectangle((x0, y0, x1, y1), outline=color, width=width)
    if label:
        est_w = max(48, int(sum(13 if ord(ch) > 127 else 7.5 for ch in label)) + 6)
        lx = max(0, min(720 - est_w, x0))
        ly = (y1 + 2) if label_pos == "bottom" else max(0, y0 - 15)
        draw.rectangle((lx, ly, min(720, lx + est_w), ly + 14), fill=(15, 15, 20))
        draw.text((lx + 2, ly), label, fill=color, font=font)


def render_calibration_overlay(
    image_path: Path,
    out_path: Path,
    ocr: OcrEngine,
    layout: dict[str, Any],
    event_index: EventIndex,
    uma_index: UmaIndex,
) -> dict[str, Any]:
    """Parse an image, draw calibrated 720x1280 ROI boxes + labels, and save overlay PNG."""
    raw = Image.open(image_path)
    canvas = normalize_to_canvas(raw, CANVAS_SIZE)
    parsed = parse_frame(
        canvas,
        ocr=ocr,
        layout=layout,
        portrait_matcher=PortraitMatcher(cache_enabled=False),
        event_index=event_index,
        uma_index=uma_index,
        update_portrait_cache=False,
    )

    vis = canvas.copy()
    draw = ImageDraw.Draw(vis)
    font = _load_font(12)

    pa = layout["page_anchors"]
    if parsed.page_type != "detail":
        _draw_box(draw, pa["header_badge"], (0, 220, 255), f"page:{parsed.page_type}", font)

    if parsed.page_type in ("home", "training", "event"):
        hcfg = layout["header"]
        hdr = parsed.header
        _draw_box(draw, hcfg["date"], (0, 255, 140), f"date:{hdr.get('date_text')} (t={hdr.get('turn')})", font)
        _draw_box(draw, hcfg["turns_left"], (0, 255, 140), f"rem:{hdr.get('turns_left')}", font)
        _draw_box(draw, hcfg["goal_box"], (80, 180, 255), f"fans_rem:{hdr.get('fans_remaining')}", font)
        eb = hcfg["energy_bar"]
        _draw_box(
            draw,
            (eb["x0"], eb["y0"] - 4, eb["x1"], eb["y1"] + 4),
            (255, 210, 0),
            f"energy:{hdr.get('energy_pct')}%",
            font,
        )
        _draw_box(draw, hcfg["mood"], (255, 120, 220), f"mood:{hdr.get('mood_text')}({hdr.get('mood')})", font)

    if parsed.page_type in ("home", "training"):
        scfg = layout["stats_bar"]
        data = parsed.home if parsed.page_type == "home" else parsed.training
        stats = data.get("stats", [])
        caps = data.get("stat_caps", [])
        for i, box in enumerate(scfg["stat_values"]):
            val = stats[i] if i < len(stats) else "?"
            cap = caps[i] if i < len(caps) else "?"
            _draw_box(draw, box, (0, 220, 255), f"{val}/{cap}", font)
            _draw_box(draw, scfg["stat_caps"][i], (0, 160, 200), "", font, width=1)
        _draw_box(draw, scfg["skill_pt"], (255, 210, 0), f"pt:{data.get('skill_pt')}", font)

    if parsed.page_type == "training":
        tcfg = layout["training"]
        tr = parsed.training
        _draw_box(
            draw,
            tcfg["facility_banner"],
            (0, 255, 120),
            f"{tr.get('selected_training')} Lv{tr.get('facility_level')}",
            font,
        )
        _draw_box(draw, tcfg["fail_rate"], (255, 80, 80), f"fail:{tr.get('fail_rate_pct')}%", font)
        deltas = tr.get("deltas", [])
        for i, box in enumerate(tcfg["deltas"]):
            dv = deltas[i] if i < len(deltas) else 0
            color = (255, 140, 0) if dv > 0 else (130, 130, 130)
            _draw_box(draw, box, color, f"+{dv}" if dv > 0 else "", font)

        # Training button hint boxes
        hints = tr.get("button_hints", [])
        sel_name = tr.get("selected_training")
        sel_idx = TRAINING_NAMES.index(sel_name) if sel_name in TRAINING_NAMES else -1
        dx0, dx1 = tcfg["button_hint_dx"]
        for i, cx in enumerate(tcfg["button_centers_x"]):
            yr = tcfg["button_hint_y_ranges"]["raised"] if (i == sel_idx) else tcfg["button_hint_y_ranges"]["normal"]
            has_h = hints[i] if i < len(hints) else False
            if has_h:
                _draw_box(draw, (cx + dx0, yr[0], cx + dx1, yr[1]), (255, 40, 120), "btn!", font)

        # Portraits
        pcfg = tcfg["portraits"]
        for p in tr.get("portraits", []):
            bx0, by0, bx1, by1 = p["bbox"]
            cx = (bx0 + bx1) // 2
            cy = (by0 + by1) // 2
            role = "NPC:" + str(p.get("npc_role")) if p.get("is_npc") else str(p.get("card_type"))
            tag = f"s{p['slot_index']}:{role} b={p['bond_bars']}({p['bond_color']})"
            if p.get("has_rainbow"):
                tag += " [RB]"
            if p.get("has_hint"):
                tag += " [!]"
            _draw_box(draw, (bx0, by0, bx1, by1), (255, 255, 0) if p.get("has_rainbow") else (0, 255, 255), tag, font)
            bdx0, bdy0, bdx1, bdy1 = pcfg["badge_box_offset"]
            _draw_box(draw, (cx + bdx0, cy + bdy0, cx + bdx1, cy + bdy1), (255, 0, 200), "", font, width=1)
            hdx0, hdy0, hdx1, hdy1 = pcfg["hint_box_offset"]
            _draw_box(draw, (cx + hdx0, cy + hdy0, cx + hdx1, cy + hdy1), (255, 60, 60), "", font, width=1)
            bbx0, bbx1 = pcfg["bond_border_x"]
            _draw_box(
                draw,
                (bbx0, cy + pcfg["bond_bar_top_dy"], bbx1, cy + pcfg["bond_bar_bot_dy"]),
                (0, 255, 160),
                "",
                font,
                width=1,
            )

    if parsed.page_type == "event":
        ecfg = layout["event"]
        ev = parsed.event
        _draw_box(draw, ecfg["category"], (0, 220, 255), str(ev.get("event_category")), font)
        matched = ev.get("matched_event") or {}
        m_id = matched.get("event_id", "unmatched")
        _draw_box(draw, ecfg["title"], (255, 210, 0), f"{ev.get('event_title')} -> {m_id}", font)
        opt_boxes = [
            box for box in ecfg["option_slots"]
            if is_event_option_slot(canvas.crop((box[0], box[1], box[2], box[3])))
        ]
        for i, box in enumerate(opt_boxes):
            if i < len(ev.get("options", [])):
                _draw_box(draw, box, (0, 255, 120), f"opt{i}: {ev['options'][i][:18]}", font)

    if parsed.page_type == "detail":
        dcfg = layout["detail"]
        dt = parsed.detail
        _draw_box(draw, dcfg["modal_title"], (0, 255, 140), "page:detail", font)
        _draw_box(draw, dcfg["uma_name"], (255, 210, 0), f"{dt.get('uma_name')} (id={dt.get('matched_uma_id')})", font)
        _draw_box(
            draw,
            dcfg["awakening"],
            (0, 220, 255),
            f"awake:{dt.get('awakening_level')} stars:{dt.get('uma_stars')}",
            font,
            label_pos="bottom",
        )
        y0, y1 = dcfg["stars_y"]
        for sx0, sx1 in dcfg["stars_x"]:
            _draw_box(draw, (sx0, y0, sx1, y1), (255, 200, 0), "", font, width=1)
        for i, box in enumerate(dcfg["stat_values"]):
            _draw_box(draw, box, (0, 220, 255), f"{dt['stats'][i]}/{dt['stat_caps'][i]}", font)
            _draw_box(draw, dcfg["stat_caps"][i], (0, 160, 200), "", font, width=1)
        for k, box in dcfg["aptitudes"].items():
            _draw_box(draw, box, (255, 120, 220), f"{k}:{dt['aptitudes'].get(k)}", font, width=1)
        for i, box in enumerate(dcfg["growth_rates"]):
            _draw_box(draw, box, (80, 255, 140), f"+{dt['growth_rates'][i]}%", font)
        st_names = ",".join(s["cn_name"] for s in dt.get("statuses", []))
        _draw_box(draw, dcfg["status_area"], (255, 160, 0), f"statuses:{st_names}", font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path)
    return parsed.to_dict()


def cmd_calibrate_overlay(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.out) if args.out else get_debug_out_dir()
    if not in_path.exists():
        _say(f"[FAIL] Input path not found: {in_path}")
        return 1

    if in_path.is_file():
        files = [in_path]
    else:
        files = sorted(
            p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
        )
    if not files:
        _say(f"[FAIL] No image files found in {in_path}")
        return 1

    ocr = OcrEngine()
    ocr.warmup()
    layout = load_layout("720x1280_common.json")
    event_index = EventIndex.load()
    uma_index = UmaIndex.load()

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for fp in files:
        out_img = out_dir / f"overlay_{fp.stem}.png"
        parsed_dict = render_calibration_overlay(fp, out_img, ocr, layout, event_index, uma_index)
        summary[fp.name] = parsed_dict
        _say(f"Rendered {out_img} -> page={parsed_dict['page_type']}")

    summary_path = out_dir / "parsed_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _say(f"Wrote summary JSON to {summary_path}")
    return 0


def cmd_engine_health(args: argparse.Namespace) -> int:
    if args.url:
        try:
            with EngineClient(args.url) as client:
                _say(json.dumps(client.health(), ensure_ascii=False, indent=2))
            return 0
        except EngineError as exc:
            _say(f"[FAIL] {exc}")
            return 1

    mgr = EngineProcessManager(
        executable=args.exe,
        port=args.port,
        profile=args.profile,
        model_high=args.model_high,
        model_balanced=args.model_balanced,
    )
    try:
        with mgr:
            client = mgr.client()
            _say(json.dumps(client.health(), ensure_ascii=False, indent=2))
        return 0
    except EngineError as exc:
        _say(f"[FAIL] {exc}")
        return 1


def cmd_export_skill_json(args: argparse.Namespace) -> int:
    in_path = Path(args.image)
    if not in_path.is_file():
        _say(f"[FAIL] Image not found: {in_path}")
        return 1

    ocr = OcrEngine()
    ocr.warmup()
    tracker = StateTracker(scenario=args.scenario)
    parsed = parse_frame(Image.open(in_path), ocr=ocr, update_portrait_cache=False)
    tracker.ingest_frame(parsed)

    out_path = export_skill_optimizer_json(
        args.out,
        tracker.state,
        course=args.course,
        tactic=args.tactic,
        use_expected_final=False,
    )
    _say(f"Exported skill-optimizer JSON to {out_path}")
    return 0


def cmd_scan_turn(args: argparse.Namespace) -> int:
    ocr = OcrEngine()
    ocr.warmup()
    tracker = StateTracker(scenario=args.scenario)

    if args.dry_run:
        if not args.image:
            _say("[FAIL] --dry-run requires -i/--image")
            return 1
        img_path = Path(args.image)
        if not img_path.is_file():
            _say(f"[FAIL] Image not found: {img_path}")
            return 1
        raw_img = Image.open(img_path)
        scanner = TurnScanner(
            grab_fn=lambda: raw_img,
            tap_fn=None,
            ocr=ocr,
            tracker=tracker,
        )
        res = scanner.scan_turn(allow_home_enter=False, update_portrait_cache=False)
        tpl = BUILTIN_GOAL_TEMPLATES.get(args.goal, BUILTIN_GOAL_TEMPLATES["cm_medium"])
        payload = {
            "scan_status": res.status,
            "taps_performed": res.taps_performed,
            "scanned_tabs": res.scanned_tabs,
            "sync_status": res.state.sync_status,
            "turn_request": tracker.build_turn_request(tpl.to_goal_dict()),
        }
        _say(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    devs = discover_devices(connect=not args.no_sweep)
    try:
        dev = select_device(devs, device_id=args.device, serial=args.serial)
        if not dev.adb_serial:
            _say("[FAIL] Safe 5-tab scan requires an ADB serial for read-only tab switching.")
            return 1
        adb = Adb(dev.adb_serial)
        with create_capture_backend(dev, backend=args.backend) as cap:
            scanner = TurnScanner.from_backend(
                cap,
                tap_fn=adb.tap,
                ocr=ocr,
                tracker=tracker,
                settle_s=args.settle_ms / 1000.0,
            )
            res = scanner.scan_turn(allow_home_enter=True, update_portrait_cache=True)
        _say(
            json.dumps(
                {
                    "status": res.status,
                    "taps_performed": res.taps_performed,
                    "scanned_tabs": res.scanned_tabs,
                    "sync_status": res.state.sync_status,
                    "training_distribution": res.state.training_distribution,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except (RuntimeError, CaptureError, AdbError, ValueError) as exc:
        _say(f"[FAIL] {exc}")
        return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="client.cli", description="CN Uma Musume Phase 4 Client CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dev = sub.add_parser("devices", help="Discover LDPlayer 9, MuMu 12, and deduplicated ADB devices")
    p_dev.add_argument("--no-sweep", action="store_true", help="Skip parallel ADB candidate port sweep")
    p_dev.add_argument("--json", action="store_true", help="Print JSON output")
    p_dev.set_defaults(func=cmd_devices)

    p_doc = sub.add_parser("doctor", help="Check emulator connection, capture backend, and 720x1280 frame")
    p_doc.add_argument("--device", default=None, help="Device id (e.g. ldplayer:0, mumu:0, adb:127.0.0.1:5555)")
    p_doc.add_argument("--serial", default=None, help="Explicit ADB serial")
    p_doc.add_argument("--backend", default="auto", choices=("auto", "ldopengl", "wgc", "ldplayer", "mumu_ipc", "adb"))
    p_doc.add_argument("--no-sweep", action="store_true")
    p_doc.set_defaults(func=cmd_doctor)

    p_grab = sub.add_parser("grab", help="Capture one 720x1280 RGB frame from the selected device")
    p_grab.add_argument("-o", "--out", default="frame.png")
    p_grab.add_argument("--device", default=None)
    p_grab.add_argument("--serial", default=None)
    p_grab.add_argument("--backend", default="auto", choices=("auto", "ldopengl", "wgc", "ldplayer", "mumu_ipc", "adb"))
    p_grab.add_argument("--no-sweep", action="store_true")
    p_grab.set_defaults(func=cmd_grab)

    p_parse = sub.add_parser("parse-image", help="Parse an offline image file on the 720x1280 canvas")
    p_parse.add_argument("-i", "--image", required=True)
    p_parse.add_argument("--no-cache", action="store_true", help="Do not write portrait crops to user_data/portraits")
    p_parse.set_defaults(func=cmd_parse_image)

    p_cal = sub.add_parser("calibrate-overlay", help="Render annotated ROI overlay images for visual inspection")
    p_cal.add_argument("-i", "--input", required=True, help="Image file or directory of images")
    p_cal.add_argument("-o", "--out", default=None, help="Output directory (defaults to user_data/debug_out)")
    p_cal.set_defaults(func=cmd_calibrate_overlay)

    p_eng = sub.add_parser("engine-health", help="Query local uma_engine /api/v1/health")
    p_eng.add_argument("--url", default=None, help="Connect to an already running engine base URL")
    p_eng.add_argument("--exe", default=None, help="Explicit path to uma_engine.exe")
    p_eng.add_argument("--port", type=int, default=0, help="Port when spawning uma_engine (0=ephemeral)")
    p_eng.add_argument("--profile", default="auto", choices=("auto", "high", "balanced"))
    p_eng.add_argument("--model-high", default=None)
    p_eng.add_argument("--model-balanced", default=None)
    p_eng.set_defaults(func=cmd_engine_health)

    p_exp = sub.add_parser("export-skill-json", help="Export parsed runner panel to uma-skill-optimizer JSON")
    p_exp.add_argument("-i", "--image", required=True, help="Input screenshot (e.g. uma_detail or home/training)")
    p_exp.add_argument("-o", "--out", required=True, help="Output plan JSON path")
    p_exp.add_argument("--scenario", default="uaf", choices=("ura", "uaf"))
    p_exp.add_argument("--course", default="东京 草 2400m")
    p_exp.add_argument("--tactic", default=None, choices=("nige", "senko", "sashi", "oikomi"))
    p_exp.set_defaults(func=cmd_export_skill_json)

    p_scan = sub.add_parser("scan-turn", help="Safely scan training tabs without confirming training")
    p_scan.add_argument("--dry-run", action="store_true", help="Parse an offline frame without touching an emulator")
    p_scan.add_argument("-i", "--image", default=None, help="Input image for --dry-run")
    p_scan.add_argument("--scenario", default="uaf", choices=("ura", "uaf"))
    p_scan.add_argument("--goal", default="cm_medium")
    p_scan.add_argument("--device", default=None)
    p_scan.add_argument("--serial", default=None)
    p_scan.add_argument("--backend", default="auto", choices=("auto", "ldopengl", "wgc", "ldplayer", "mumu_ipc", "adb"))
    p_scan.add_argument("--settle-ms", type=int, default=350)
    p_scan.add_argument("--no-sweep", action="store_true")
    p_scan.set_defaults(func=cmd_scan_turn)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
