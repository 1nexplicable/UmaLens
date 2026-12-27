"""Build a clean, self-contained Windows x64 portable release package for Umalens.

Usage (from repo root, using the client Python environment with PyInstaller installed):
    python tools/release/build_portable.py --version 0.1.3

Outputs (under ``.gemini/release_dist/`` by default):
    - ``Umalens-v<version>-win64/``           staged portable directory
    - ``Umalens-v<version>-win64.zip``        distributable archive
    - ``SHA256SUMS.txt``                       SHA-256 checksums for release assets
    - ``RELEASE_NOTES_v<version>.md``          GitHub Release notes draft
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = Path(__file__).resolve().parent / "uma_tools.spec"

EXPECTED_MAATOUCH_SHA256 = "4EA8590CD0349CE900F39AB16EF3751DAD2356286B465B4293F80F9858C995D0"

ENGINE_RUNTIME_FILES = (
    "uma_engine.exe",
    "onnxruntime.dll",
    "DirectML.dll",
    "onnxruntime_providers_shared.dll",
)

VC_REDIST_DLLS = (
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
)

EXPECTED_RELEASE_MODELS = (
    "uaf_standard_fp16.onnx",
    "uaf_standard_int8.onnx",
    "larc_standard_fp16.onnx",
    "larc_standard_int8.onnx",
    "vision/core_digit_net.onnx",
    "vision/core_slot_net.onnx",
    "vision/portrait_embed_mnv3.onnx",
)

FORBIDDEN_PATH_PARTS = {
    ".gemini",
    "user_data",
    "__pycache__",
    ".pytest_cache",
    ".git",
}

FORBIDDEN_SUFFIXES = {
    ".pdb",
    ".lib",
    ".obj",
    ".mdb",
    ".pt",
    ".pth",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def read_default_version() -> str:
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from client import __version__

        return str(__version__)
    except Exception:
        return "0.1.0"


def find_engine_dir(explicit: Path | None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend(
        [
            REPO_ROOT / ".gemini" / "build_ort",
            REPO_ROOT / "build",
            REPO_ROOT / "out" / "Release",
            REPO_ROOT / "bin",
        ]
    )
    for cand in candidates:
        if (cand / "uma_engine.exe").is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"uma_engine.exe not found in any candidate directory: {searched}")


def run_pyinstaller(work_dir: Path, dist_dir: Path, console: bool) -> Path:
    env = os.environ.copy()
    env["UMATOOLS_PYINSTALLER_CONSOLE"] = "1" if console else "0"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--workpath",
        str(work_dir),
        "--distpath",
        str(dist_dir),
        str(SPEC_PATH),
    ]
    print(f"[build_portable] Running PyInstaller: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"PyInstaller failed with exit code {proc.returncode}")
    out_dir = dist_dir / "Umalens"
    if not (out_dir / "Umalens.exe").is_file():
        raise RuntimeError(f"Expected frozen executable missing: {out_dir / 'Umalens.exe'}")
    return out_dir


def copy_engine_runtime(engine_dir: Path, stage_dir: Path) -> list[Path]:
    bin_dir = stage_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for fname in ENGINE_RUNTIME_FILES:
        src = engine_dir / fname
        if src.is_file():
            dst = bin_dir / fname
            shutil.copy2(src, dst)
            copied.append(dst)
        elif fname == "uma_engine.exe":
            raise FileNotFoundError(f"Required engine binary missing: {src}")

    # Bundle VC++ runtime DLLs alongside bin/uma_engine.exe for clean Windows machines
    vc_search_dirs = [
        engine_dir,
        Path(sys.prefix) / "Library" / "bin",
        Path(sys.prefix),
        stage_dir / "_internal",
    ]
    for dll_name in VC_REDIST_DLLS:
        if (bin_dir / dll_name).is_file():
            continue
        for sdir in vc_search_dirs:
            cand = sdir / dll_name
            if cand.is_file():
                shutil.copy2(cand, bin_dir / dll_name)
                break
    return copied


def copy_data_dir(stage_dir: Path) -> int:
    src_data = REPO_ROOT / "data"
    dst_data = stage_dir / "data"
    count = 0
    for src in sorted(src_data.rglob("*.json")):
        rel = src.relative_to(src_data)
        dst = dst_data / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        count += 1
    if count == 0:
        raise RuntimeError(f"No JSON files found under {src_data}")
    return count


def copy_assets(stage_dir: Path) -> Path:
    src = REPO_ROOT / "assets" / "bin" / "maatouch"
    if not src.is_file():
        raise FileNotFoundError(f"Missing MaaTouch binary: {src}")
    actual_sha = sha256_file(src)
    if actual_sha != EXPECTED_MAATOUCH_SHA256:
        raise RuntimeError(
            f"MaaTouch SHA256 mismatch: expected {EXPECTED_MAATOUCH_SHA256}, got {actual_sha}"
        )
    dst = stage_dir / "assets" / "bin" / "maatouch"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def copy_models(
    models_dir: Path,
    stage_dir: Path,
    include_fp32: bool = False,
    strict_models: bool = False,
) -> tuple[list[tuple[str, int, str]], list[str]]:
    dst_models = stage_dir / "models"
    dst_models.mkdir(parents=True, exist_ok=True)
    bundled: list[tuple[str, int, str]] = []

    if models_dir.is_dir():
        for src in sorted(models_dir.rglob("*.onnx")):
            rel = src.relative_to(models_dir).as_posix()
            # Skip unquantized FP32 policy weights (*_standard.onnx) unless explicitly requested
            if (
                not include_fp32
                and "/" not in rel
                and rel.endswith("_standard.onnx")
            ):
                continue
            dst = dst_models / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            bundled.append((rel, dst.stat().st_size, sha256_file(dst)))

    bundled_names = {rel for rel, _, _ in bundled}
    missing = [m for m in EXPECTED_RELEASE_MODELS if m not in bundled_names]
    if strict_models and missing:
        raise RuntimeError(
            "Strict model check failed; missing expected ONNX weights: " + ", ".join(missing)
        )
    return bundled, missing


def copy_docs(stage_dir: Path) -> list[str]:
    copied: list[str] = []
    for fname in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        src = REPO_ROOT / fname
        if not src.is_file():
            raise FileNotFoundError(f"Required release document missing: {src}")
        shutil.copy2(src, stage_dir / fname)
        copied.append(fname)
    return copied


def copy_third_party_licenses(stage_dir: Path) -> list[str]:
    """Bundle full third-party license/notice texts required for portable redistribution."""
    lic_dir = stage_dir / "licenses"
    lic_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    ort_dir = REPO_ROOT / ".gemini" / "onnxruntime"
    static_sources = (
        (ort_dir / "LICENSE", "LICENSE-ONNXRuntime.txt"),
        (ort_dir / "LICENSE-DirectML.txt", "LICENSE-DirectML.txt"),
        (ort_dir / "ThirdPartyNotices-DirectML.txt", "ThirdPartyNotices-DirectML.txt"),
    )
    for src, dst_name in static_sources:
        if src.is_file():
            shutil.copy2(src, lic_dir / dst_name)
            copied.append(f"licenses/{dst_name}")

    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    for geos_lic in sorted(site_packages.glob("shapely-*.dist-info/licenses/LICENSE_GEOS")):
        if geos_lic.is_file():
            shutil.copy2(geos_lic, lic_dir / "LICENSE-GEOS-LGPL2.1.txt")
            copied.append("licenses/LICENSE-GEOS-LGPL2.1.txt")
            break

    pyside_notice = lic_dir / "NOTICE-PySide6-LGPL3.txt"
    pyside_notice.write_text(
        "PySide6 / shiboken6 (Qt for Python)\n"
        "===================================\n\n"
        "This portable distribution bundles unmodified Qt for Python (PySide6 and shiboken6)\n"
        "shared libraries dynamically inside `_internal/` under the terms of the GNU Lesser\n"
        "General Public License v3.0 (LGPL-3.0).\n\n"
        "License text: https://www.gnu.org/licenses/lgpl-3.0.txt\n"
        "Source code:  https://code.qt.io/cgit/pyside/pyside-setup.git/\n"
        "Documentation: https://doc.qt.io/qtforpython-6/\n\n"
        "Because this build uses PyInstaller onedir mode with dynamically linked shared modules,\n"
        "recipients may inspect or replace compatible Qt shared libraries in accordance with LGPL-3.0.\n",
        encoding="utf-8",
    )
    copied.append("licenses/NOTICE-PySide6-LGPL3.txt")
    return copied


def verify_stage_hygiene(stage_dir: Path) -> None:
    violations: list[str] = []
    for path in stage_dir.rglob("*"):
        rel = path.relative_to(stage_dir)
        for part in rel.parts:
            if part in FORBIDDEN_PATH_PARTS:
                violations.append(f"forbidden path component '{part}': {rel.as_posix()}")
        if path.is_file():
            if path.suffix.lower() in FORBIDDEN_SUFFIXES:
                violations.append(f"forbidden suffix '{path.suffix}': {rel.as_posix()}")
            if path.name.lower() in ("uma_tests.exe", "uma_engine.old.exe", "master.mdb"):
                violations.append(f"forbidden file '{path.name}': {rel.as_posix()}")
    if violations:
        raise RuntimeError("Stage hygiene check failed:\n  - " + "\n  - ".join(violations[:20]))


def create_zip(stage_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    parent_dir = stage_dir.parent
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(stage_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(parent_dir).as_posix()
                zf.write(file_path, arcname)


def format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def write_checksums_and_notes(
    out_dir: Path,
    version: str,
    zip_path: Path,
    bundled_models: list[tuple[str, int, str]],
    missing_models: list[str],
    engine_files: list[Path],
) -> tuple[Path, Path]:
    zip_sha = sha256_file(zip_path)
    zip_size = zip_path.stat().st_size

    checksum_lines = [f"{zip_sha}  {zip_path.name}"]
    for rel, _, sha in bundled_models:
        checksum_lines.append(f"{sha}  models/{rel}")
    checksum_lines.append(f"{EXPECTED_MAATOUCH_SHA256}  assets/bin/maatouch")
    checksums_path = out_dir / "SHA256SUMS.txt"
    checksums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    model_rows = (
        "\n".join(
            f"| `models/{rel}` | {format_mb(sz)} | `{sha[:16]}...` |"
            for rel, sz, sha in bundled_models
        )
        or "| *(无)* | - | - |"
    )
    missing_note = ""
    if missing_models:
        missing_list = ", ".join(f"`models/{m}`" for m in missing_models)
        missing_note = (
            "\n> **构建提示（待补齐权重）**：本次构建时以下权重尚未放入 `models/`："
            f"{missing_list}。正式发布前请导出全部权重并使用 `--strict-models` 重新打包。\n"
        )

    engine_list = ", ".join(f"`bin/{p.name}`" for p in engine_files)
    notes = f"""# Umalens CN Assistant v{version}

国服《闪耀！优俊少女》离线育成只读 AI 助手（Windows x64 便携版）。

> **免责声明**：本项目为非官方的个人技术与算法研究项目，与 Cygames, Inc. 及国服运营方无任何关联，严禁用于任何商业用途。程序严格遵循只读分析原则，不读写游戏内存、不改包、不代点任何确认按钮。
{missing_note}
## 下载与快速使用

1. 下载下方 **`{zip_path.name}`**（{format_mb(zip_size)}）并解压到任意常规目录。
2. 将雷电 9 或 MuMu 12 模拟器分辨率设置为 **`720×1280`**（DPI `320`）并开启 ADB 调试。
3. 双击 **`Umalens.exe`** 启动，程序会自动拉起本地引擎并自动加载 `models/` 下对应剧本权重。
4. 游戏「编成信息」界面可按 `F6` 或点击「从编成信息读取」导入卡组；育成过程中可开启「自动跟随」或按 `F6` 触发只读 5 页签扫描。
5. 如遇识别偏差或推荐异常，点击界面右下角 **「导出诊断包」** 可一键打包当前局日志、脱敏配置与最近一次扫描截图（`.zip`，平时零图片落盘）。

## v{version} 核心更新

- **UAF 15 项运动每 2 回合自动校对**：主动 5 页签扫描每 2 回合及大赛前关键回合（`T22/34/46/58/70`）自动只读打开详情弹窗校对 15 项运动等级并关闭，全程零重试、异常即止，`Auto-Watch` 零点击，并同步写入诊断日志追踪字段。
- **CUDA 13 双轨交错自博弈与 G3/CRN/动态 FPU/PW 搜索重构**：新增 `CUDAExecutionProvider` 双轨引擎与每线程多局交错大批次自博弈（UAF FP16 吞吐约 `40 万+ sims/s`）；引入真 CRN 随机流拆分、KataGo 风格动态 FPU（`0.8`）、收紧 Progressive Widening（`pw_c=0.8, pw_alpha=0.35`）、加深搜索树（`max_depth=6, c_puct=2.5`）与 `visits` 根选择（G3 默认参数）。
- **纯净 R6+AWR-C2 线上 UAF 权重全面消除 Mode A/B 倒挂**：引入 Shard v2 `root_q` 混合目标、`value_head(128)` 2 层 MLP 与靶向反事实探索，经纯净 R5/R6（12,000 局）及一档离线 AWR+KL 微调（C2）晋升上线。300 局 `512 sims` 下 Mode A FP16 **`36,349.2`（`+137.0±56.6, +2.42 SE`）** / INT8 **`36,383.7`（`+213.9±57.3, +3.73 SE`）**，Mode B FP16 **`8,241.0`（`+12.8±4.6, +2.78 SE`）** / INT8 **`8,246.7`（`+18.4±4.7, +3.91 SE`）**；100 局 `2048 sims` 下双模式达成 `0 → 512 → 2048` 单调正扩展（Mode A **`36,301.1`, `+200.9±103.4`** / Mode B **`8,257.3`, `+23.3±7.8`**）。
- **Mode A 特征 OOD 修复与 INT8 头层全 FP32 量化**：规范化 `GoalMode::Rating` 目标特征消除 Mode A OOD 偏移；ONNX 动态 INT8 量化前展开 `Gemm` 并排除全部头层与编码器（`value_head` 权重及节点 100% 保持 FP32），实态量化误差压低至 Mode A `std=7.49 pts` / Mode B `std=1.32 pts`。
- **前端主界面漏扫与黄色设施箭头劫持修复**：移除 `home → training` 等待循环中绕过页面门控的裸 `decide_chevron` 捷径；移除 `FastPageGate` 主界面门控中多余的高饱和天空否决项；将 UAF `decide_chevron_y` 精调至 `[1146, 1176]`，彻底消除未选中黄色 `stamina` 设施卡与金色 `连携` 徽章对选中 `wit` 箭头的劫持。
- **满上限属性训练增量截断修复**：`calculate_real_status_gain()` 与 `observed_train_deltas` 覆盖路径统一按 `stat_caps - stats` 余量截断（保留 1200+ 偶步与技能点豁免），消除满上限后仍显示虚假正增量并误导神经网络决策的问题。

## 随包分发组件与权重清单

- **本地推理引擎**：{engine_list}
- **开源触控代理**：`assets/bin/maatouch`（`MaaAssistantArknights/MaaTouch v1.1.0`，Apache-2.0，SHA256: `{EXPECTED_MAATOUCH_SHA256}`）
- **随包 ONNX 权重**：

| 权重文件 | 大小 | SHA-256（前 16 位） |
| --- | --- | --- |
{model_rows}

## 校验和（SHA-256）

```text
{zip_sha}  {zip_path.name}
```

完整开源协议与第三方归属声明请参见包内 `LICENSE`、`THIRD_PARTY_NOTICES.md` 与 `licenses/` 目录。
"""
    notes_path = out_dir / f"RELEASE_NOTES_v{version}.md"
    notes_path.write_text(notes, encoding="utf-8")
    return checksums_path, notes_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build Umalens Windows x64 portable release package.")
    p.add_argument("--version", default=read_default_version(), help="Release version (without leading 'v')")
    p.add_argument("--engine-dir", type=Path, default=None, help="Directory containing uma_engine.exe + ORT/DirectML DLLs")
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models", help="Directory containing exported ONNX models")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / ".gemini" / "release_dist", help="Output directory for staged folder, zip, and checksums")
    p.add_argument("--work-dir", type=Path, default=REPO_ROOT / ".gemini" / "release_build", help="Temporary PyInstaller build directory")
    p.add_argument("--include-fp32", action="store_true", help="Also copy *_standard.onnx FP32 policy weights")
    p.add_argument("--strict-models", action="store_true", help="Fail if any expected release ONNX model is missing")
    p.add_argument("--console", action="store_true", help="Build with console window enabled (debugging only)")
    p.add_argument("--skip-zip", action="store_true", help="Stage directory only without creating .zip archive")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    version = str(args.version).lstrip("v").strip()
    if not version:
        raise ValueError("Version must not be empty")

    engine_dir = find_engine_dir(args.engine_dir)
    out_dir = args.out_dir.resolve()
    work_dir = args.work_dir.resolve()
    pyi_work = work_dir / "work"
    pyi_dist = work_dir / "dist"

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    pyi_out = run_pyinstaller(pyi_work, pyi_dist, console=bool(args.console))

    release_name = f"Umalens-v{version}-win64"
    stage_dir = out_dir / release_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    shutil.copytree(pyi_out, stage_dir)

    engine_files = copy_engine_runtime(engine_dir, stage_dir)
    data_count = copy_data_dir(stage_dir)
    copy_assets(stage_dir)
    bundled_models, missing_models = copy_models(
        args.models_dir.resolve(),
        stage_dir,
        include_fp32=bool(args.include_fp32),
        strict_models=bool(args.strict_models),
    )
    copy_docs(stage_dir)
    bundled_licenses = copy_third_party_licenses(stage_dir)
    verify_stage_hygiene(stage_dir)

    stage_bytes = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file())
    print(f"[build_portable] Staged {stage_dir} ({format_mb(stage_bytes)})")
    print(f"[build_portable] Engine runtime: {[p.name for p in engine_files]}")
    print(f"[build_portable] Data JSON files: {data_count}")
    print(f"[build_portable] Third-party licenses ({len(bundled_licenses)}): {bundled_licenses}")
    print(f"[build_portable] Bundled ONNX models ({len(bundled_models)}):")
    for rel, sz, _ in bundled_models:
        print(f"  - models/{rel} ({format_mb(sz)})")
    if missing_models:
        print("[build_portable] WARNING: Expected release models not yet present:")
        for m in missing_models:
            print(f"  - models/{m}")

    if not args.skip_zip:
        zip_path = out_dir / f"{release_name}.zip"
        print(f"[build_portable] Creating archive {zip_path} ...")
        create_zip(stage_dir, zip_path)
        checksums_path, notes_path = write_checksums_and_notes(
            out_dir=out_dir,
            version=version,
            zip_path=zip_path,
            bundled_models=bundled_models,
            missing_models=missing_models,
            engine_files=engine_files,
        )
        print(f"[build_portable] Archive ready: {zip_path} ({format_mb(zip_path.stat().st_size)})")
        print(f"[build_portable] Checksums:     {checksums_path}")
        print(f"[build_portable] Release notes: {notes_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
