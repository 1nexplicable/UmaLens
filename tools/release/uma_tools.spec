# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Umalens CN Assistant (Windows x64 portable onedir build)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent.parent
CONSOLE_MODE = os.environ.get("UMATOOLS_PYINSTALLER_CONSOLE", "0") == "1"

# Collect layouts and RapidOCR offline models/configs
datas = [
    (str(REPO_ROOT / "client" / "layouts"), "client/layouts"),
]
datas += collect_data_files(
    "rapidocr",
    excludes=[
        "**/inference_engine/pytorch/**",
        "**/inference_engine/paddle/**",
        "**/inference_engine/openvino/**",
        "**/inference_engine/mnn/**",
        "**/inference_engine/tensorrt/**",
    ],
)
datas += collect_data_files("certifi")

binaries = []
binaries += collect_dynamic_libs("onnxruntime")

# Include conda-provided libexpat.dll when building from a conda virtualenv
_conda_libexpat = Path(sys.prefix) / "Library" / "bin" / "libexpat.dll"
if _conda_libexpat.is_file():
    binaries.append((str(_conda_libexpat), "."))

hiddenimports = [
    "client.main",
    "client.cli",
    "client.paths",
    "rapidocr.inference_engine.onnxruntime",
    "rapidocr.inference_engine.onnxruntime.main",
    "rapidocr.inference_engine.onnxruntime.provider_config",
    "rapidocr.ch_ppocr_cls",
    "rapidocr.ch_ppocr_cls.main",
    "rapidocr.ch_ppocr_det",
    "rapidocr.ch_ppocr_det.main",
    "rapidocr.ch_ppocr_rec",
    "rapidocr.ch_ppocr_rec.main",
    "rapidocr.cal_rec_boxes",
    "rapidocr.cal_rec_boxes.main",
]
hiddenimports += collect_submodules("client.vision.scenarios")

excludes = [
    # Heavy unused Qt6 / PySide6 modules (client only uses QtCore, QtGui, QtWidgets)
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuick3D",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtSpatialAudio",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtSql",
    "PySide6.QtNetwork",
    "PySide6.QtNetworkAuth",
    "PySide6.QtHttpServer",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSerialBus",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtTextToSpeech",
    "PySide6.QtVirtualKeyboard",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtUiTools",
    "PySide6.QtTest",
    "PySide6.QtPrintSupport",
    "PySide6.QtAxContainer",
    "PySide6.QtDBus",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    # Unused RapidOCR alternative inference engines & ML training frameworks
    "rapidocr.inference_engine.pytorch",
    "rapidocr.inference_engine.paddle",
    "rapidocr.inference_engine.openvino",
    "rapidocr.inference_engine.mnn",
    "rapidocr.inference_engine.tensorrt",
    "torch",
    "torchvision",
    "torchaudio",
    "paddle",
    "paddlepaddle",
    "openvino",
    "MNN",
    "tensorrt",
    # Dev / test / stdlib GUI bloat
    "pytest",
    "_pytest",
    "pluggy",
    "tkinter",
    "_tkinter",
    "unittest",
    "pydoc",
    "doctest",
    "matplotlib",
    "scipy",
    "IPython",
    "client.tests",
]

a = Analysis(
    [str(SPEC_DIR / "launcher.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Strip unused bulky Qt6 DLLs / translations / resources pulled transitively by PySide6 hooks
_UNUSED_QT_SUBSTRINGS = (
    "qt6webengine",
    "qtwebengine",
    "qt6pdf",
    "qt6quick",
    "qt6qml",
    "qt63d",
    "qt6multimedia",
    "qt6spatialaudio",
    "qt6charts",
    "qt6datavisualization",
    "qt6graphs",
    "qt6designer",
    "qt6help",
    "qt6sql",
    "qt6test",
    "qt6bluetooth",
    "qt6nfc",
    "qt6positioning",
    "qt6location",
    "qt6sensors",
    "qt6serial",
    "qt6remoteobjects",
    "qt6scxml",
    "qt6statemachine",
    "qt6texttospeech",
    "qt6virtualkeyboard",
    "qt6httpserver",
    "qt6websockets",
    "qt6shadertools",
    "qt6opengl",
    "qt6network",
    "qt6printsupport",
    "qt6dbus",
    "opengl32sw.dll",
    "qtwebengineprocess",
    "icudtl.dat",
    "v8_context_snapshot",
    # Unused heavy codecs/video wrappers (client only handles PNG/JPEG/in-memory RGB frames)
    "opencv_videoio_ffmpeg",
    "pil/_avif",
)


def _keep_toc_entry(entry: tuple[str, str, str]) -> bool:
    dest = entry[0].replace("\\", "/").lower()
    src = entry[1].replace("\\", "/").lower()
    if "720x1280_larc.json" in dest or "720x1280_larc.json" in src:
        return False
    for token in _UNUSED_QT_SUBSTRINGS:
        if token in dest or token in src:
            return False
    # Trim non-Chinese/non-English Qt translations to keep portable zip compact
    if "/translations/" in dest and dest.endswith(".qm"):
        name = dest.rsplit("/", 1)[-1]
        if not (name.endswith("_zh_cn.qm") or name.endswith("_en.qm")):
            return False
    return True


a.binaries = [e for e in a.binaries if _keep_toc_entry(e)]
a.datas = [e for e in a.datas if _keep_toc_entry(e)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Umalens",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=CONSOLE_MODE,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Umalens",
)
