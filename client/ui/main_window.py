"""Light-themed PySide6 side overlay window for CN Uma Musume assistant."""

from __future__ import annotations

import base64
import copy
import json
import os
import re
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QFont, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from client.core.diagnostic_logger import DiagnosticLogger
from client.core.engine_client import EngineProcessManager, resolve_engine_models
from client.core.fast_scanner import FrameStabilityWatcher
from client.core.presets import DeckSlotPreset, PresetStore, SessionConfig
from client.core.skill_exporter import to_skill_optimizer_dict
from client.core.state_tracker import RunState, StateTracker
from client.device.capture import FramePacket
from client.device.emulators import EmulatorDevice
from client.paths import get_user_data_dir
from client.vision.common_parser import load_layout_for_scenario
from client.vision.formation_parser import FormationParseResult
from client.vision.ocr import OcrEngine

from .drawers import SideDrawerTabs
from .hotkey import MOD_NOREPEAT, VK_F6, Win32GlobalHotkey
from . import theme
from .workers import (
    DeviceRefreshResult,
    DeviceSessionPool,
    EngineStatusResult,
    FunctionWorker,
    InferOutcome,
    auto_watch_infer_task,
    describe_active_backends,
    discover_devices_task,
    ensure_engine_health_task,
    get_shared_core_pipeline,
    reinfer_task,
    scan_and_infer_task,
    scan_formation_task,
)

TRAIN_CN_NAMES: dict[str, str] = {
    "speed": "速度训练",
    "stamina": "耐力训练",
    "power": "力量训练",
    "guts": "根性训练",
    "wit": "智力训练",
}

CONSULT_CN_NAMES: dict[str, str] = {
    "blue_to_red": "蓝→红 相谈",
    "blue_to_yellow": "蓝→黄 相谈",
    "red_to_blue": "红→蓝 相谈",
    "red_to_yellow": "红→黄 相谈",
    "yellow_to_blue": "黄→蓝 相谈",
    "yellow_to_red": "黄→红 相谈",
    "all_blue": "全蓝相谈",
    "all_red": "全红相谈",
    "all_yellow": "全黄相谈",
}

MOOD_CN: dict[int, str] = {
    1: "极差",
    2: "不调",
    3: "普通",
    4: "良好",
    5: "极佳",
}

OVERLAY_QSS = theme.build_overlay_qss()


def build_light_palette() -> QPalette:
    """Create an explicit light QPalette so Windows dark mode never produces dark-on-dark controls."""
    return theme.build_light_palette()


def _ensure_ui_fonts() -> None:
    """Register fallback Windows CJK UI fonts when running headless/offscreen."""
    theme.ensure_ui_fonts()


def format_device_label(dev: EmulatorDevice) -> str:
    """Format a compact :class:`EmulatorDevice` label with capture backend kept upfront."""
    star = "★ " if dev.is_uma else ""
    kind_cn = {"ldplayer": "雷电", "mumu": "MuMu", "adb": "ADB"}.get(dev.kind, dev.kind)
    backend_cn = {
        "ldopengl": "OpenGL快捕",
        "mumu_ipc": "IPC快捕",
        "wgc": "WGC快捕",
        "ldplayer": "GDI快捕",
        "adb_raw": "ADB高速",
        "adb_png": "ADB",
        "adb": "ADB",
        "auto": "自动快捕",
    }.get(dev.recommended_backend, dev.recommended_backend)
    raw_title = (dev.title or dev.device_id or "").strip()
    if raw_title.lower().startswith(kind_cn.lower()):
        name_part = raw_title
    elif raw_title:
        name_part = f"{kind_cn}·{raw_title}"
    else:
        name_part = kind_cn
    if len(name_part) > 10:
        name_part = name_part[:9] + "…"
    return f"{star}[{backend_cn}] {name_part}"


def format_device_tooltip(dev: EmulatorDevice) -> str:
    """Format detailed multi-line tooltip for an :class:`EmulatorDevice`."""
    kind_cn = {"ldplayer": "雷电模拟器", "mumu": "MuMu 模拟器", "adb": "ADB 设备"}.get(dev.kind, dev.kind)
    backend_cn = {
        "ldopengl": "雷电原生 OpenGL 快捕",
        "mumu_ipc": "MuMu IPC 快捕",
        "wgc": "Windows 硬件抓窗 (WGC)",
        "ldplayer": "Win32 窗口抓帧 (GDI)",
        "adb_raw": "ADB 高速截图",
        "adb_png": "ADB 截图 (PNG)",
        "adb": "ADB 截图",
        "auto": "自动泛用 4 级快捕",
    }.get(dev.recommended_backend, dev.recommended_backend)
    lines = [
        f"设备：{dev.title or dev.device_id} ({kind_cn})",
        f"推荐捕获：{backend_cn}",
    ]
    if dev.foreground_app:
        lines.append(f"当前前台：{dev.foreground_app}")
    if dev.size:
        lines.append(f"分辨率：{dev.size}")
    if dev.adb_serial:
        lines.append(f"ADB 序列号：{dev.adb_serial}")
    return "\n".join(lines)


def format_friendly_backends(raw: str) -> str:
    """Convert raw capture/touch backend readout into concise user-friendly copy."""
    if not raw or "--" in raw and "捕: --" in raw:
        return "未连接设备"
    cap_part = ""
    touch_part = ""
    for seg in raw.split("·"):
        s = seg.strip()
        if s.startswith("捕:"):
            cap_val = s[2:].strip()
            degraded_suffix = ""
            if cap_val.endswith("(保底)"):
                degraded_suffix = "(保底)"
                cap_val = cap_val[: -len("(保底)")].strip()
            mapped = {
                "ldopengl": "OpenGL快捕",
                "OpenGL": "OpenGL快捕",
                "mumu_ipc": "IPC快捕",
                "MuMu IPC": "IPC快捕",
                "wgc": "WGC快捕",
                "WGC": "WGC快捕",
                "ldplayer": "GDI快捕",
                "TheRender": "GDI快捕",
                "PrintWindow": "GDI快捕",
                "adb_raw": "ADB高速",
                "ADB高速": "ADB高速",
                "adb_png": "ADB截图",
                "adb": "ADB截图",
                "ADB": "ADB截图",
                "--": "",
            }.get(cap_val, cap_val)
            cap_part = f"{mapped}{degraded_suffix}" if mapped else ""
        elif s.startswith("触:"):
            t_val = s[2:].strip()
            touch_part = {
                "MaaTouch": "快速触控",
                "MuMu IPC": "IPC触控",
                "ADB": "ADB触控",
                "--": "",
            }.get(t_val, t_val)
    if not cap_part and not touch_part:
        return "未连接设备"
    if cap_part and touch_part:
        return f"截图: {cap_part} · 触控: {touch_part}"
    return cap_part or touch_part


def format_action_cn(action: str) -> str:
    """Translate engine action key to concise CN display label."""
    if not action:
        return "未知动作"
    if action.startswith("train_"):
        sub = action[len("train_") :]
        return TRAIN_CN_NAMES.get(sub, action)
    if action.startswith("uaf_consult_"):
        rest = action[len("uaf_consult_") :]
        m = re.match(r"^(.+?)_train_([a-z]+)$", rest)
        if m:
            consult_key, train_key = m.group(1), m.group(2)
            c_cn = CONSULT_CN_NAMES.get(consult_key, consult_key)
            t_cn = TRAIN_CN_NAMES.get(train_key, train_key)
            return f"{c_cn} · {t_cn}"
    if action.startswith("larc_"):
        rest = action[len("larc_") :]
        tags: list[str] = []
        while True:
            if rest.startswith("buy50p_"):
                tags.append("+50%")
                rest = rest[len("buy50p_") :]
            elif rest.startswith("buypt10_"):
                tags.append("Pt+10")
                rest = rest[len("buypt10_") :]
            elif rest.startswith("buyvital20_"):
                tags.append("体耗-20%")
                rest = rest[len("buyvital20_") :]
            else:
                break
        if rest.startswith("train_"):
            t_cn = TRAIN_CN_NAMES.get(rest[len("train_") :], rest)
            return f"买{'+'.join(tags)} · {t_cn}" if tags else t_cn
    if action == "ss_match":
        return "SS 对决"
    if action == "rest":
        return "休息"
    if action == "outing":
        return "外出"
    if action == "outing_normal":
        return "普通外出"
    if action == "infirmary":
        return "保健室"
    if action == "race":
        return "出赛"
    if action.startswith("race_"):
        return f"出赛 (#{action[5:]})"
    return action


def build_search_config(profile: str, risk_lambda: float, zero_search: bool) -> dict[str, Any]:
    """Construct engine ``search_config`` from UI quick controls."""
    prof = profile if profile in ("auto", "high", "balanced") else "auto"
    if zero_search:
        return {
            "performance_profile": prof,
            "time_budget_ms": 15,
            "max_simulations": 0,
            "risk_lambda": round(float(risk_lambda), 2),
        }
    return {
        "performance_profile": prof,
        "time_budget_ms": 380 if prof == "balanced" else 250,
        "max_simulations": 2048,
        "risk_lambda": round(float(risk_lambda), 2),
    }


def _format_event_option_effects(matched_opt: dict[str, Any] | None) -> str:
    if not isinstance(matched_opt, dict):
        return ""
    outcomes = matched_opt.get("outcomes") or []
    if not outcomes or not isinstance(outcomes, list):
        return ""
    out0 = outcomes[0]
    if not isinstance(out0, dict):
        return ""
    parts: list[str] = []
    if len(outcomes) > 1:
        parts.append("[多分支概率]")
    stats = out0.get("stats") or []
    names = ("速", "耐", "力", "根", "智")
    for i, val in enumerate(stats[:5]):
        if val:
            parts.append(f"{names[i]}{val:+d}")
    if out0.get("skill_pt"):
        parts.append(f"Pt{int(out0['skill_pt']):+d}")
    if out0.get("energy"):
        parts.append(f"体力{int(out0['energy']):+d}")
    if out0.get("mood"):
        parts.append(f"干劲{int(out0['mood']):+d}")
    if out0.get("bond"):
        parts.append(f"羁绊{int(out0['bond']):+d}")
    for sh in out0.get("skill_hints") or []:
        if isinstance(sh, dict) and sh.get("name"):
            parts.append(f"技能:{sh['name']}Lv{sh.get('level', 1)}")
    for st in out0.get("add_statuses") or []:
        parts.append(f"+{st}")
    return "  ".join(parts)


class _AutoHeightStackedWidget(QStackedWidget):
    """QStackedWidget sized to its active page rather than the tallest hidden page."""

    def sizeHint(self) -> QSize:  # noqa: N802
        cur = self.currentWidget()
        return cur.sizeHint() if cur is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        cur = self.currentWidget()
        return cur.minimumSizeHint() if cur is not None else super().minimumSizeHint()


class UmaOverlayWindow(QMainWindow):
    """Compact light-themed side overlay beside LDPlayer 9 / MuMu 12."""

    _watch_frame_ready = Signal(object)
    _watch_error_raised = Signal(str)

    def __init__(
        self,
        config_store: PresetStore | None = None,
        engine_manager: EngineProcessManager | None = None,
        external_engine_url: str | None = None,
        auto_start_engine: bool = True,
        auto_discover_devices: bool = True,
        ocr_engine: OcrEngine | None = None,
        diag_logger: DiagnosticLogger | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("国服优俊少女 AI 助手")
        self.setMinimumWidth(428)
        self._collapsed_height = 584
        self.resize(448, self._collapsed_height)
        app = QApplication.instance()
        global OVERLAY_QSS
        OVERLAY_QSS = theme.apply_theme(app=app, window=self)

        self.config_store = config_store or PresetStore()
        self.session_cfg: SessionConfig = self.config_store.load_session_config()
        self.engine_manager = engine_manager
        self._engine_port = engine_manager.requested_port if engine_manager is not None else 18765
        self.external_engine_url = external_engine_url
        self.auto_start_engine = bool(auto_start_engine)

        self._ocr_engine = ocr_engine
        self._ocr_lock = threading.Lock()
        if diag_logger is not None:
            self.diag_logger = diag_logger
        elif config_store is not None and getattr(config_store, "session_path", None) is not None:
            self.diag_logger = DiagnosticLogger(logs_dir=Path(config_store.session_path).parent / "logs")
        else:
            self.diag_logger = DiagnosticLogger()
        self._tracker_lock = threading.RLock()
        self._session_pool = DeviceSessionPool()
        self._watcher: FrameStabilityWatcher | None = None
        self._auto_watch_enabled = False
        self.tracker = StateTracker(
            scenario=self.session_cfg.scenario,
            uma_id=self.session_cfg.uma_id,
            uma_stars=self.session_cfg.uma_stars,
            deck_cards=[(c.card_id, c.lb) for c in self.session_cfg.deck],
            inheritance_blue=self.session_cfg.inheritance_blue,
        )

        self._devices: list[EmulatorDevice] = []
        self._engine_url: str | None = external_engine_url
        self._engine_status: EngineStatusResult = EngineStatusResult(status="offline", error="初始化中")
        self._last_outcome: InferOutcome | None = None
        self._closing = False
        self._gen_counter = 0
        self._latest_lane_gen: dict[str, int] = {}
        self._active_lane_cancels: dict[str, threading.Event] = {}
        self._active_workers: dict[int, FunctionWorker] = {}
        self._worker_cancels: dict[int, threading.Event] = {}
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)

        self._build_ui()
        self._load_session_into_ui()
        self._restore_window_geometry()
        migration_notices = list(getattr(self.config_store, "last_migration_notices", []) or [])
        if migration_notices:
            self.show_notice(" ".join(migration_notices), warn=True)

        if self.session_cfg.always_on_top:
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

        if auto_discover_devices:
            QTimer.singleShot(50, lambda: self.refresh_devices(connect=True))
        if self.auto_start_engine or self.external_engine_url:
            QTimer.singleShot(80, lambda: self.start_or_probe_engine(restart=False))

    # ── UI Construction ────────────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root_widget = QWidget()
        root_widget.setObjectName("centralRoot")
        self.setCentralWidget(root_widget)

        root = QVBoxLayout(root_widget)
        root.setContentsMargins(theme.SPACE_MD, theme.SPACE_MD, theme.SPACE_MD, theme.SPACE_MD)
        root.setSpacing(theme.SPACE_SM)

        # 1) Top Device Bar
        dev_bar = QHBoxLayout()
        dev_bar.setSpacing(6)
        self.device_combo = QComboBox()
        self.device_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.device_combo.setMinimumContentsLength(10)
        self.device_combo.addItem("(未检测到模拟器)", None)

        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.setToolTip("重新枚举雷电 9 / MuMu 12 / ADB 设备")
        self.scan_btn = QPushButton("一键读取 (F6)")
        self.scan_btn.setObjectName("primaryButton")
        self.scan_btn.setToolTip("读取模拟器画面并触发 AI 推理 (快捷键 F6)")

        dev_bar.addWidget(self.device_combo, 1)
        dev_bar.addWidget(self.refresh_btn)
        dev_bar.addWidget(self.scan_btn)
        root.addLayout(dev_bar)

        # 2) Status Strip
        status_row = QHBoxLayout()
        status_row.setSpacing(6)

        self.engine_badge = QLabel("引擎: 连接中")
        self.engine_badge.setStyleSheet(theme.badge_style(theme.BG_HOVER, theme.TEXT_SECONDARY))
        self.engine_badge.setToolTip("本地 AI 推理引擎运行状态")

        self.sync_dot = QLabel("●")
        self.sync_dot.setStyleSheet(theme.dot_style(theme.BORDER_HOVER))
        self.sync_dot.setToolTip("画面识别同步状态：绿色已完整同步、琥珀色部分同步、灰色未同步")
        self.sync_label = QLabel("未同步")
        self.sync_label.setObjectName("mutedLabel")
        self.sync_label.setToolTip("画面识别同步状态：绿色已完整同步、琥珀色部分同步、灰色未同步")

        self.scenario_combo = QComboBox()
        self.scenario_combo.addItem("UAF", "uaf")
        self.scenario_combo.addItem("URA", "ura")
        self.scenario_combo.setMinimumWidth(88)
        self.scenario_combo.setToolTip("选择当前正在游玩的育成剧本")

        self.topmost_btn = QPushButton("置顶")
        self.topmost_btn.setCheckable(True)
        self.topmost_btn.setMinimumWidth(52)
        self.topmost_btn.setToolTip("让助手悬浮窗始终保持在模拟器窗口最前方")

        status_row.addWidget(self.engine_badge)
        status_row.addSpacing(theme.SPACE_XS)
        status_row.addWidget(self.sync_dot)
        status_row.addWidget(self.sync_label)
        status_row.addStretch(1)
        status_row.addWidget(self.scenario_combo)
        status_row.addWidget(self.topmost_btn)
        root.addLayout(status_row)

        # Optional Alert/Notice Banner with close button & auto-dismiss for info messages
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self.hide_notice)

        self.notice_bar = QFrame()
        self.notice_bar.setObjectName("noticeBarWarn")
        nb_lay = QHBoxLayout(self.notice_bar)
        nb_lay.setContentsMargins(8, 5, 6, 5)
        nb_lay.setSpacing(6)
        self.notice_banner = QLabel("")
        self.notice_banner.setObjectName("bannerWarn")
        self.notice_banner.setWordWrap(True)
        self.notice_close_btn = QPushButton("×")
        self.notice_close_btn.setObjectName("bannerCloseBtn")
        self.notice_close_btn.setFixedSize(20, 20)
        self.notice_close_btn.setToolTip("关闭此提示")
        self.notice_close_btn.clicked.connect(self.hide_notice)
        nb_lay.addWidget(self.notice_banner, 1)
        nb_lay.addWidget(self.notice_close_btn, 0, Qt.AlignmentFlag.AlignTop)
        self.notice_banner.setVisible(False)
        self.notice_bar.setVisible(False)
        root.addWidget(self.notice_bar)

        # 3) Compact State Summary Panel
        state_card = QFrame()
        state_card.setObjectName("panelCard")
        st_lay = QVBoxLayout(state_card)
        st_lay.setContentsMargins(theme.SPACE_MD, theme.SPACE_SM, theme.SPACE_MD, theme.SPACE_SM)
        st_lay.setSpacing(theme.SPACE_XS)

        self.state_line1_lbl = QLabel("回合 T0 (初级 出道前) · 体力 100/100 · 干劲 普通")
        self.state_line1_lbl.setObjectName("stateSummaryTitle")
        self.state_line1_lbl.setWordWrap(True)

        self.state_line2_lbl = QLabel("速 100  耐 100  力 100  根 100  智 100  ·  Pt 120")
        self.state_line2_lbl.setObjectName("stateSummaryStats")
        self.state_line2_lbl.setWordWrap(True)

        st_lay.addWidget(self.state_line1_lbl)
        st_lay.addWidget(self.state_line2_lbl)
        root.addWidget(state_card)

        # 4) Draggable Vertical Splitter: Top (Recommendations + Quick Controls + Toggle) / Bottom (3-Tab Drawer)
        self.main_splitter = QSplitter(Qt.Orientation.Vertical)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(8)

        self._top_pane = QWidget()
        top_pane_lay = QVBoxLayout(self._top_pane)
        top_pane_lay.setContentsMargins(0, 0, 0, 0)
        top_pane_lay.setSpacing(theme.SPACE_SM)

        # Recommendation Stack inside frameless scroll area so compact/resized views never clip
        self.mode_stack = _AutoHeightStackedWidget()
        self.turn_page = self._build_turn_page()
        self.event_page = self._build_event_page()
        self.mode_stack.addWidget(self.turn_page)
        self.mode_stack.addWidget(self.event_page)
        self.mode_stack.currentChanged.connect(lambda _i: self.mode_stack.updateGeometry())

        self._mode_scroll = QScrollArea()
        self._mode_scroll.setObjectName("modeScroll")
        self._mode_scroll.setWidgetResizable(True)
        self._mode_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._mode_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._mode_scroll.setMinimumHeight(130)
        self._mode_scroll.viewport().setObjectName("modeViewport")
        self._mode_scroll.setWidget(self.mode_stack)
        top_pane_lay.addWidget(self._mode_scroll, 1)

        # 5) Quick Controls
        ctrl_card = QFrame()
        ctrl_card.setObjectName("panelCard")
        ctrl_lay = QVBoxLayout(ctrl_card)
        ctrl_lay.setContentsMargins(theme.SPACE_MD, theme.SPACE_SM, theme.SPACE_MD, theme.SPACE_SM)
        ctrl_lay.setSpacing(theme.SPACE_SM)

        risk_tip = "风险偏好 λ：向左（负值）偏向稳健保下限；居中（0）为均衡；向右（正值）偏向博高上限"
        lam_row = QHBoxLayout()
        lam_row.setSpacing(6)
        risk_lbl = QLabel("风险 λ")
        risk_lbl.setToolTip(risk_tip)
        self.risk_slider = QSlider(Qt.Orientation.Horizontal)
        self.risk_slider.setRange(-10, 10)
        self.risk_slider.setValue(0)
        self.risk_slider.setToolTip(risk_tip)
        self.risk_value_lbl = QLabel("0.0 · 均衡")
        self.risk_value_lbl.setMinimumWidth(88)
        self.risk_value_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.risk_value_lbl.setToolTip(risk_tip)
        self.reinfer_btn = QPushButton("重算")
        self.reinfer_btn.setToolTip("按当前风险偏好和参数重新计算推荐动作（不重新截图）")
        lam_row.addWidget(risk_lbl)
        lam_row.addWidget(self.risk_slider, 1)
        lam_row.addWidget(self.risk_value_lbl)
        lam_row.addWidget(self.reinfer_btn)
        ctrl_lay.addLayout(lam_row)

        profile_tip = "推理性能档位：auto 自动选择硬件；high 优先使用独显高精度模型；balanced 使用 CPU 轻量模型"
        opt_row = QHBoxLayout()
        opt_row.setSpacing(6)
        profile_lbl = QLabel("档位")
        profile_lbl.setToolTip(profile_tip)
        self.profile_combo = QComboBox()
        self.profile_combo.addItem("auto (自动)", "auto")
        self.profile_combo.addItem("high (独显)", "high")
        self.profile_combo.addItem("balanced (CPU)", "balanced")
        self.profile_combo.setToolTip(profile_tip)
        self.zero_search_cb = QCheckBox("极速模式")
        self.zero_search_cb.setToolTip("仅用神经网络直出结果（0 次搜索），响应最快但精度略低于完整搜索")
        self.export_btn = QPushButton("导出技能 JSON")
        self.export_btn.setToolTip("将预计终局属性与 Pt 导出为 uma-skill-optimizer 格式并复制到剪贴板")
        self.export_diag_btn = QPushButton("导出诊断包")
        self.export_diag_btn.setToolTip("打包当前局诊断日志、脱敏配置与最近一次扫描截图 (.zip)，便于问题排查")
        opt_row.addWidget(profile_lbl)
        opt_row.addWidget(self.profile_combo)
        opt_row.addWidget(self.zero_search_cb)
        opt_row.addStretch(1)
        ctrl_lay.addLayout(opt_row)

        watch_row = QHBoxLayout()
        watch_row.setSpacing(6)
        self.auto_watch_cb = QCheckBox("自动跟随")
        self.auto_watch_cb.setToolTip("3~5 FPS 静默监屏（仅监测静态 HUD 栏，忽略3D动画）：画面变化并稳定后自动刷新当前训练/事件页（零点击）")
        self.auto_watch_status_lbl = QLabel("监屏关闭")
        self.auto_watch_status_lbl.setObjectName("mutedLabel")
        self.backend_badge = QLabel("捕: -- · 触: --")
        self.backend_badge.setObjectName("backendBadge")
        self.backend_badge.setVisible(False)
        self.backend_friendly_badge = QLabel("未连接设备")
        self.backend_friendly_badge.setObjectName("backendBadge")
        self.backend_friendly_badge.setToolTip("底层连接信息：捕: -- · 触: --")
        watch_row.addWidget(self.auto_watch_cb)
        watch_row.addWidget(self.auto_watch_status_lbl)
        watch_row.addStretch(1)
        watch_row.addWidget(self.backend_friendly_badge)
        ctrl_lay.addLayout(watch_row)

        export_row = QHBoxLayout()
        export_row.setSpacing(6)
        export_row.addStretch(1)
        export_row.addWidget(self.export_btn)
        export_row.addWidget(self.export_diag_btn)
        ctrl_lay.addLayout(export_row)
        top_pane_lay.addWidget(ctrl_card)

        # 6) Collapsible Drawer Toggle + 3-Tab Drawer
        self.drawer_toggle_btn = QPushButton("展开纠偏 / 卡组预设 / 引擎设置 ▼")
        self.drawer_toggle_btn.setObjectName("drawerToggleBtn")
        self.drawer_toggle_btn.setCheckable(True)
        top_pane_lay.addWidget(self.drawer_toggle_btn)

        self.drawer = SideDrawerTabs(store=self.config_store)
        self.drawer.setVisible(False)
        self.drawer.setMinimumHeight(220)

        self.main_splitter.addWidget(self._top_pane)
        self.main_splitter.addWidget(self.drawer)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        root.addWidget(self.main_splitter, 1)

        # Signal wiring
        self.refresh_btn.clicked.connect(lambda: self.refresh_devices(connect=True))
        self.scan_btn.clicked.connect(self.trigger_scan_and_infer)
        self.device_combo.currentIndexChanged.connect(self._on_selected_device_changed)
        self.topmost_btn.toggled.connect(self._on_topmost_toggled)
        self.scenario_combo.currentIndexChanged.connect(self._on_scenario_changed)
        self.risk_slider.valueChanged.connect(self._on_risk_slider_changed)
        self.reinfer_btn.clicked.connect(lambda: self.trigger_reinfer())
        self.profile_combo.currentIndexChanged.connect(self._on_quick_search_changed)
        self.zero_search_cb.toggled.connect(self._on_quick_search_changed)
        self.auto_watch_cb.toggled.connect(self.set_auto_watch_enabled)
        self.export_btn.clicked.connect(lambda: self.export_skill_json(show_dialog=True))
        self.export_diag_btn.clicked.connect(lambda: self.export_diagnostic_bundle(open_folder=True))
        self.drawer_toggle_btn.toggled.connect(self._on_drawer_toggled)
        self._watch_frame_ready.connect(self._handle_auto_watch_frame)
        self._watch_error_raised.connect(self._handle_auto_watch_error)

        self.drawer.manual_tab.apply_requested.connect(self._on_manual_apply)
        self.drawer.manual_tab.friend_state_changed.connect(self._on_friend_state_changed)
        self.drawer.deck_tab.apply_requested.connect(self._on_deck_apply)
        self.drawer.deck_tab.read_formation_requested.connect(self.trigger_scan_formation)
        self.drawer.settings_tab.settings_changed.connect(self._on_settings_saved)
        self.drawer.settings_tab.restart_engine_requested.connect(self._on_restart_engine_requested)

        self._shortcut_f6 = QShortcut(QKeySequence("F6"), self)
        self._shortcut_f6.activated.connect(self.trigger_scan_and_infer)

        self._global_hotkey_f6 = Win32GlobalHotkey(vk=VK_F6, modifiers=MOD_NOREPEAT, parent=self)
        self._global_hotkey_f6.triggered.connect(self._on_global_f6_triggered)
        if self._global_hotkey_f6.register():
            self._shortcut_f6.setEnabled(False)
            self.scan_btn.setToolTip("读取模拟器画面并触发 AI 推理 (全局快捷键 F6，在模拟器窗口按 F6 也可直接触发)")
        elif self._global_hotkey_f6.last_error_code != 0:
            self.scan_btn.setToolTip(
                f"读取模拟器画面并触发 AI 推理 (窗口内快捷键 F6；全局 F6 注册失败：{self._global_hotkey_f6.last_error})"
            )

    def _build_turn_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(theme.SPACE_SM)

        # Top 1 Card
        self.top1_card = QFrame()
        self.top1_card.setObjectName("topCard")
        t1_lay = QVBoxLayout(self.top1_card)
        t1_lay.setContentsMargins(theme.SPACE_MD, 10, theme.SPACE_MD, 10)
        t1_lay.setSpacing(5)

        hdr_row = QHBoxLayout()
        tag = QLabel("TOP 1 推荐")
        tag.setObjectName("top1Tag")
        self.top1_meta_lbl = QLabel("等待读取或重算")
        self.top1_meta_lbl.setObjectName("mutedLabel")
        self.top1_meta_lbl.setToolTip("推理档位 · 蒙特卡洛模拟次数 · 本次推理耗时")
        hdr_row.addWidget(tag)
        hdr_row.addStretch(1)
        hdr_row.addWidget(self.top1_meta_lbl)
        t1_lay.addLayout(hdr_row)

        self.top1_action_lbl = QLabel("点击「一键读取」开始推荐")
        self.top1_action_lbl.setFont(theme.make_ui_font(15, bold=True))
        self.top1_action_lbl.setWordWrap(True)
        t1_lay.addWidget(self.top1_action_lbl)

        self.top1_score_lbl = QLabel("均值 -- ± --   访问 --%")
        self.top1_score_lbl.setObjectName("top1ScoreLabel")
        self.top1_score_lbl.setToolTip("均值 ± 标准差为模拟终局评分的期望与波动；访问占比为搜索树分配给该动作的模拟比例")
        self.top1_score_lbl.setWordWrap(True)
        t1_lay.addWidget(self.top1_score_lbl)

        self.top1_final_lbl = QLabel("预计终局: -- / -- / -- / -- / --  Pt --")
        self.top1_final_lbl.setObjectName("top1FinalLabel")
        self.top1_final_lbl.setToolTip("沿当前推荐策略继续育成至结束时的预计五维属性与技能 Pt")
        self.top1_final_lbl.setWordWrap(True)
        t1_lay.addWidget(self.top1_final_lbl)
        lay.addWidget(self.top1_card)

        # Top 2 & Top 3 Secondary Cards
        self.alt_cards: list[tuple[QFrame, QLabel, QLabel, QLabel]] = []
        for rank in (2, 3):
            card = QFrame()
            card.setObjectName("subCard")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(theme.SPACE_MD, theme.SPACE_SM, theme.SPACE_MD, theme.SPACE_SM)
            c_lay.setSpacing(3)

            top_r = QHBoxLayout()
            act_lbl = QLabel(f"#{rank} --")
            act_lbl.setObjectName("altActionLabel")
            act_lbl.setWordWrap(True)
            delta_lbl = QLabel("Δ --")
            delta_lbl.setObjectName("altDeltaLabel")
            delta_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            delta_lbl.setToolTip("相对 TOP 1 推荐动作的评分差值（负值表示低于推荐动作）")
            top_r.addWidget(act_lbl, 1)
            top_r.addWidget(delta_lbl)
            c_lay.addLayout(top_r)

            detail_lbl = QLabel("均值 -- ± -- · 预计Pt --")
            detail_lbl.setObjectName("mutedLabel")
            detail_lbl.setWordWrap(True)
            c_lay.addWidget(detail_lbl)

            lay.addWidget(card)
            self.alt_cards.append((card, act_lbl, delta_lbl, detail_lbl))

        lay.addStretch(1)
        return page

    def _build_event_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(theme.SPACE_SM)

        ev_hdr = QFrame()
        ev_hdr.setObjectName("panelCard")
        eh_lay = QVBoxLayout(ev_hdr)
        eh_lay.setContentsMargins(theme.SPACE_MD, theme.SPACE_SM, theme.SPACE_MD, theme.SPACE_SM)
        eh_lay.setSpacing(3)

        self.event_category_lbl = QLabel("事件分支推荐")
        self.event_category_lbl.setObjectName("eventCategoryLabel")
        self.event_title_lbl = QLabel("未检测到事件")
        self.event_title_lbl.setFont(theme.make_ui_font(13, bold=True))
        self.event_title_lbl.setWordWrap(True)
        self.event_meta_lbl = QLabel("")
        self.event_meta_lbl.setObjectName("mutedLabel")
        self.event_meta_lbl.setWordWrap(True)

        eh_lay.addWidget(self.event_category_lbl)
        eh_lay.addWidget(self.event_title_lbl)
        eh_lay.addWidget(self.event_meta_lbl)
        lay.addWidget(ev_hdr)

        self.event_option_widgets: list[tuple[QFrame, QLabel, QLabel, QLabel]] = []
        for idx in range(5):
            card = QFrame()
            card.setObjectName("eventOptCard")
            o_lay = QVBoxLayout(card)
            o_lay.setContentsMargins(theme.SPACE_MD, theme.SPACE_SM, theme.SPACE_MD, theme.SPACE_SM)
            o_lay.setSpacing(3)

            top_r = QHBoxLayout()
            title_lbl = QLabel(f"选项 {idx + 1}")
            title_lbl.setObjectName("eventOptTitleLabel")
            title_lbl.setWordWrap(True)
            badge_lbl = QLabel("")
            badge_lbl.setObjectName("eventOptBadgeLabel")
            badge_lbl.setProperty("best", False)
            top_r.addWidget(title_lbl, 1)
            top_r.addWidget(badge_lbl)
            o_lay.addLayout(top_r)

            eff_lbl = QLabel("")
            eff_lbl.setObjectName("eventOptEffectLabel")
            eff_lbl.setWordWrap(True)
            score_lbl = QLabel("")
            score_lbl.setObjectName("mutedLabel")
            score_lbl.setWordWrap(True)
            o_lay.addWidget(eff_lbl)
            o_lay.addWidget(score_lbl)

            card.setVisible(idx < 2)
            lay.addWidget(card)
            self.event_option_widgets.append((card, title_lbl, badge_lbl, eff_lbl))
            # Keep score_lbl attached via dynamic property for clean retrieval
            card.setProperty("score_label", score_lbl)

        lay.addStretch(1)
        return page

    # ── Session Config Sync ────────────────────────────────────────────────────────────────────

    def _load_session_into_ui(self) -> None:
        cfg = self.session_cfg
        s_idx = self.scenario_combo.findData(cfg.scenario)
        if s_idx >= 0:
            self.scenario_combo.blockSignals(True)
            self.scenario_combo.setCurrentIndex(s_idx)
            self.scenario_combo.blockSignals(False)

        self.topmost_btn.blockSignals(True)
        self.topmost_btn.setChecked(cfg.always_on_top)
        self.topmost_btn.blockSignals(False)

        slider_val = int(round(max(-1.0, min(1.0, cfg.risk_lambda)) * 10))
        self.risk_slider.blockSignals(True)
        self.risk_slider.setValue(slider_val)
        self.risk_slider.blockSignals(False)
        self._update_risk_label(slider_val / 10.0)

        p_idx = self.profile_combo.findData(cfg.performance_profile)
        if p_idx >= 0:
            self.profile_combo.blockSignals(True)
            self.profile_combo.setCurrentIndex(p_idx)
            self.profile_combo.blockSignals(False)

        self.zero_search_cb.blockSignals(True)
        self.zero_search_cb.setChecked(cfg.zero_search)
        self.zero_search_cb.blockSignals(False)

        self.drawer.manual_tab.set_scenario(cfg.scenario)
        self.drawer.manual_tab.load_from_state(self.tracker.state)
        self.drawer.deck_tab.load_from_config(cfg)
        self.drawer.settings_tab.load_from_config(cfg)
        self._render_state_summary(self.tracker.state)

    def _restore_window_geometry(self) -> None:
        raw_b64 = (self.session_cfg.window_geometry or "").strip()
        if not raw_b64:
            return
        try:
            raw = base64.b64decode(raw_b64.encode("ascii"))
        except Exception:
            return
        if not raw or not self.restoreGeometry(QByteArray(raw)):
            return
        screens = QApplication.screens()
        if screens:
            fg = self.frameGeometry()
            visible_ok = any(
                scr.availableGeometry().intersected(fg).width() >= 80
                and scr.availableGeometry().intersected(fg).height() >= 40
                for scr in screens
            )
            if not visible_ok:
                primary = QApplication.primaryScreen() or screens[0]
                avail = primary.availableGeometry()
                w = min(max(self.width(), self.minimumWidth()), avail.width())
                h = min(max(self.height(), 460), max(460, avail.height() - 48))
                self.resize(w, h)
                self.move(
                    avail.x() + max(0, (avail.width() - w) // 2),
                    avail.y() + max(0, (avail.height() - h) // 2),
                )
        self._collapsed_height = max(460, min(self.height(), 720))

    def _current_search_config(self) -> dict[str, Any]:
        profile = str(self.profile_combo.currentData() or "auto")
        lam = self.risk_slider.value() / 10.0
        zero = self.zero_search_cb.isChecked()
        return build_search_config(profile, lam, zero)

    def _persist_session_config(self) -> None:
        deck_info = self.drawer.deck_tab.collect_deck_and_uma()
        settings = self.drawer.settings_tab.collect_settings()
        self.session_cfg.scenario = str(self.scenario_combo.currentData() or "uaf")
        self.session_cfg.goal_key = deck_info["goal_key"]
        self.session_cfg.custom_goal = deck_info["custom_goal"]
        self.session_cfg.course = deck_info["course"]
        self.session_cfg.uma_id = deck_info["uma_id"]
        self.session_cfg.uma_stars = deck_info["uma_stars"]
        self.session_cfg.inheritance_blue = list(deck_info["inheritance_blue"])
        self.session_cfg.deck = [
            DeckSlotPreset(card_id=int(c["card_id"]), lb=int(c.get("lb", 4)))
            for c in deck_info["cards"]
        ]
        self.session_cfg.risk_lambda = round(self.risk_slider.value() / 10.0, 2)
        self.session_cfg.performance_profile = str(self.profile_combo.currentData() or "auto")
        self.session_cfg.zero_search = self.zero_search_cb.isChecked()
        self.session_cfg.always_on_top = self.topmost_btn.isChecked()
        try:
            self.session_cfg.window_geometry = base64.b64encode(bytes(self.saveGeometry())).decode("ascii")
        except Exception:
            pass
        self.session_cfg.capture_backend = settings["capture_backend"]
        self.session_cfg.scan_mode = settings["scan_mode"]
        self.session_cfg.use_core_vision = bool(settings.get("use_core_vision", True))
        self.session_cfg.engine_executable = settings["engine_executable"]
        self.session_cfg.model_high = settings["model_high"]
        self.session_cfg.model_balanced = settings["model_balanced"]
        self.config_store.save_session_config(self.session_cfg)

    # ── Worker Scheduling ──────────────────────────────────────────────────────────────────────

    def _submit_worker(
        self,
        fn: Any,
        *args: Any,
        lane: str = "general",
        on_success: Any = None,
        on_error: Any = None,
        pass_cancel_event: bool = False,
        **kwargs: Any,
    ) -> int:
        self._gen_counter += 1
        gen_id = self._gen_counter
        prev_cancel = self._active_lane_cancels.get(lane)
        if prev_cancel is not None:
            prev_cancel.set()
        self._latest_lane_gen[lane] = gen_id

        has_cancel_kw = "cancel_event" in kwargs
        caller_cancel = kwargs.pop("cancel_event", None)
        cancel_ev = caller_cancel if isinstance(caller_cancel, threading.Event) else threading.Event()
        self._active_lane_cancels[lane] = cancel_ev
        forward_cancel = bool(pass_cancel_event or has_cancel_kw)

        worker = FunctionWorker(
            gen_id,
            fn,
            *args,
            cancel_event=cancel_ev,
            forward_cancel_event=forward_cancel,
            **kwargs,
        )
        self._active_workers[gen_id] = worker
        self._worker_cancels[gen_id] = cancel_ev

        def _handle_ok(gid: int, payload: object) -> None:
            if not self._closing and gid == self._latest_lane_gen.get(lane) and on_success is not None:
                on_success(gid, payload)

        def _handle_err(gid: int, msg: str) -> None:
            if not self._closing and gid == self._latest_lane_gen.get(lane) and on_error is not None:
                on_error(gid, msg)

        def _handle_done(gid: int) -> None:
            self._active_workers.pop(gid, None)
            ev = self._worker_cancels.pop(gid, None)
            if ev is not None and self._active_lane_cancels.get(lane) is ev:
                self._active_lane_cancels.pop(lane, None)

        worker.signals.succeeded.connect(_handle_ok)
        worker.signals.failed.connect(_handle_err)
        worker.signals.finished.connect(_handle_done)
        self._pool.start(worker)
        return gen_id

    # ── Device & Engine Actions ────────────────────────────────────────────────────────────────

    def refresh_devices(self, connect: bool = True) -> None:
        self.refresh_btn.setEnabled(False)
        preferred = self.selected_device().device_id if self.selected_device() else None
        self._submit_worker(
            discover_devices_task,
            connect=connect,
            preferred_device_id=preferred,
            lane="devices",
            on_success=self._on_devices_loaded,
            on_error=self._on_devices_error,
        )

    def _on_devices_loaded(self, gid: int, res: DeviceRefreshResult) -> None:
        if "devices" in self._latest_lane_gen and gid != self._latest_lane_gen["devices"]:
            return
        self.refresh_btn.setEnabled(True)
        self.apply_device_list(res.devices, res.selected_device_id)

    def _on_devices_error(self, gid: int, msg: str) -> None:
        if "devices" in self._latest_lane_gen and gid != self._latest_lane_gen["devices"]:
            return
        self.refresh_btn.setEnabled(True)
        self.show_notice(f"设备刷新失败：{msg}", warn=True)

    def apply_device_list(
        self,
        devices: list[EmulatorDevice],
        selected_device_id: str | None = None,
    ) -> None:
        self._devices = list(devices)
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        if not self._devices:
            self.device_combo.addItem("(未检测到模拟器 — 请开启ADB)", None)
        else:
            target_idx = 0
            uma_indices = [i for i, d in enumerate(self._devices) if d.is_uma]
            if uma_indices:
                target_idx = uma_indices[0]
            for idx, dev in enumerate(self._devices):
                self.device_combo.addItem(format_device_label(dev), dev.device_id)
                self.device_combo.setItemData(idx, format_device_tooltip(dev), Qt.ItemDataRole.ToolTipRole)
                if selected_device_id and dev.device_id == selected_device_id:
                    target_idx = idx
            self.device_combo.setCurrentIndex(target_idx)
        self.device_combo.blockSignals(False)
        self._update_device_tooltip()
        cur_dev = self.selected_device()
        cur_id = cur_dev.device_id if cur_dev is not None else None
        self._refresh_backend_badge()
        if self._session_pool._device_id is not None and self._session_pool._device_id != cur_id:
            self._on_selected_device_changed()

    def _update_device_tooltip(self) -> None:
        dev = self.selected_device()
        if dev is not None:
            self.device_combo.setToolTip(format_device_tooltip(dev))
        else:
            self.device_combo.setToolTip("未检测到可用模拟器，请启动雷电 9 / MuMu 12 并开启 ADB 后点击「刷新」")

    def selected_device(self) -> EmulatorDevice | None:
        did = self.device_combo.currentData()
        if not did:
            return None
        for dev in self._devices:
            if dev.device_id == did:
                return dev
        return None

    def start_or_probe_engine(
        self,
        restart: bool = False,
        previous_manager: EngineProcessManager | None = None,
    ) -> None:
        self.engine_badge.setText("引擎: 启动中...")
        if self.external_engine_url:
            self._submit_worker(
                ensure_engine_health_task,
                None,
                external_url=self.external_engine_url,
                previous_manager=previous_manager,
                lane="engine",
                on_success=self._on_engine_status,
                on_error=lambda g, m: self._on_engine_status(
                    g, EngineStatusResult(status="offline", error=m)
                ),
            )
            return

        if self.engine_manager is None:
            settings = self.drawer.settings_tab.collect_settings()
            exe_path = settings["engine_executable"] or None
            scen = str(self.scenario_combo.currentData() or self.session_cfg.scenario or "uaf")
            resolved = resolve_engine_models(
                scenario=scen,
                model_high=settings["model_high"] or None,
                model_balanced=settings["model_balanced"] or None,
            )
            self.engine_manager = EngineProcessManager(
                executable=exe_path,
                port=self._engine_port,
                profile=str(self.profile_combo.currentData() or "auto"),
                scenario="uaf",
                model_high=resolved["model_high"],
                model_balanced=resolved["model_balanced"],
            )

        self._submit_worker(
            ensure_engine_health_task,
            self.engine_manager,
            restart=restart,
            previous_manager=previous_manager,
            lane="engine",
            on_success=self._on_engine_status,
            on_error=lambda g, m: self._on_engine_status(
                g, EngineStatusResult(status="offline", error=m)
            ),
        )

    def _on_engine_status(self, gid: int, res: EngineStatusResult) -> None:
        if "engine" in self._latest_lane_gen and gid != self._latest_lane_gen["engine"]:
            return
        self.apply_engine_status(res)

    def apply_engine_status(self, res: EngineStatusResult) -> None:
        self._engine_status = res
        self.drawer.settings_tab.set_engine_diagnostics(res)
        if res.status == "ok" and res.health:
            self._engine_url = res.base_url
            h = res.health
            prof = str(h.get("active_profile", "auto"))
            backend = str(h.get("onnx_backend", ""))
            if "DirectML" in backend:
                text = "High DirectML" if prof == "high" else f"{prof.title()} DirectML"
                bg, fg = theme.SUCCESS_BADGE_BG, theme.SUCCESS_BADGE_FG
            elif "CPU" in backend:
                text = "Balanced CPU"
                bg, fg = theme.PRIMARY_TINT, theme.PRIMARY_PRESSED
            elif prof == "high":
                text = "High 纯MCTS"
                bg, fg = theme.PRIMARY_TINT, theme.PRIMARY_TEXT
            else:
                text = "Balanced 纯MCTS"
                bg, fg = theme.BG_HOVER, theme.TEXT_SECONDARY
            self.engine_badge.setText(text)
            self.engine_badge.setStyleSheet(theme.badge_style(bg, fg))
            gpu_name = (h.get("hardware") or {}).get("gpu_name") or "CPU"
            self.engine_badge.setToolTip(f"推理引擎已就绪 · 档位: {prof} · 硬件: {gpu_name} · 后端: {backend or 'MCTS'}")
            self.hide_notice()
        elif res.status == "missing_exe":
            self._engine_url = None
            self.engine_badge.setText("未配置引擎")
            self.engine_badge.setStyleSheet(
                theme.badge_style(theme.WARNING_BADGE_BG, theme.WARNING_BADGE_FG)
            )
            self.engine_badge.setToolTip("未找到 uma_engine.exe，请在「设备与引擎」中指定路径")
            self.show_notice(
                "未找到 uma_engine.exe：仅可只读解析画面，请在下方「设备与引擎」设置中指定引擎路径。",
                warn=True,
            )
        else:
            self._engine_url = None
            self.engine_badge.setText("引擎离线")
            self.engine_badge.setStyleSheet(
                theme.badge_style(theme.ERROR_BADGE_BG, theme.ERROR_BADGE_FG)
            )
            self.engine_badge.setToolTip(f"引擎连接失败：{res.error}")
            self.show_notice(f"引擎连接失败：{res.error}", warn=True)

    # ── Scan & Inference Actions ───────────────────────────────────────────────────────────────

    def _get_ocr(self) -> OcrEngine:
        with self._ocr_lock:
            if self._ocr_engine is None:
                self._ocr_engine = OcrEngine()
                self._ocr_engine.warmup()
            return self._ocr_engine

    def _on_global_f6_triggered(self) -> None:
        if self._closing or not self.scan_btn.isEnabled():
            return
        self.trigger_scan_and_infer()

    def trigger_scan_and_infer(self) -> None:
        dev = self.selected_device()
        if dev is None:
            self.show_notice("未选中有效模拟器设备，请先启动雷电 9 / MuMu 12 并点击「刷新」。", warn=True)
            return

        self.scan_btn.setEnabled(False)
        self.reinfer_btn.setEnabled(False)
        self.scan_btn.setText("读取中...")
        if self._auto_watch_enabled:
            self._set_auto_watch_status("扫页中(监屏挂起)", theme.WARNING)
        settings = self.drawer.settings_tab.collect_settings()
        goal = self.drawer.deck_tab.collect_goal_config()
        scfg = self._current_search_config()
        engine_url = self._engine_url
        active_watcher = self._watcher

        def _do_scan(cancel_event: threading.Event | None = None) -> InferOutcome:
            ocr = self._get_ocr()
            return scan_and_infer_task(
                device=dev,
                capture_backend=settings["capture_backend"],
                scan_mode=settings["scan_mode"],
                ocr=ocr,
                tracker=self.tracker,
                tracker_lock=self._tracker_lock,
                goal=goal,
                search_config=scfg,
                engine_url=engine_url,
                cancel_event=cancel_event,
                session_pool=self._session_pool,
                use_core_vision=bool(settings.get("use_core_vision", True)),
                watcher=active_watcher,
                diag_logger=self.diag_logger,
            )

        self._submit_worker(
            _do_scan,
            lane="infer",
            pass_cancel_event=True,
            on_success=self._on_scan_finished,
            on_error=self._on_scan_failed,
        )

    def _reset_infer_buttons(self) -> None:
        self.scan_btn.setEnabled(True)
        self.scan_btn.setText("一键读取 (F6)")
        self.reinfer_btn.setEnabled(True)
        if self._auto_watch_enabled and self._watcher is not None and self._watcher.is_running:
            self._set_auto_watch_status(f"监屏中 ({self._watcher.fps:.0f} FPS)", theme.SUCCESS_TEXT)

    def trigger_scan_formation(self) -> None:
        dev = self.selected_device()
        if dev is None:
            self.show_notice("未选中有效模拟器设备，请先启动雷电 9 / MuMu 12 并点击「刷新」。", warn=True)
            return

        btn = self.drawer.deck_tab.read_formation_btn
        btn.setEnabled(False)
        btn.setText("读取编成中...")
        settings = self.drawer.settings_tab.collect_settings()
        scen = str(self.scenario_combo.currentData() or self.session_cfg.scenario or "uaf")

        def _do_scan_formation(cancel_event: threading.Event | None = None) -> FormationParseResult:
            ocr = self._get_ocr()
            return scan_formation_task(
                device=dev,
                capture_backend=settings["capture_backend"],
                scan_mode=settings["scan_mode"],
                ocr=ocr,
                scenario=scen,
                cancel_event=cancel_event,
                session_pool=self._session_pool,
                diag_logger=self.diag_logger,
            )

        self._submit_worker(
            _do_scan_formation,
            lane="formation",
            pass_cancel_event=True,
            on_success=self._on_formation_finished,
            on_error=self._on_formation_failed,
        )

    def _refresh_backend_badge(self) -> None:
        settings = self.drawer.settings_tab.collect_settings()
        live_session = self._session_pool.capture_session
        live_touch = self._session_pool.touch_client
        backends_txt = describe_active_backends(
            self.selected_device(),
            settings["capture_backend"],
            session=live_session,
            touch=live_touch,
        )
        self.backend_badge.setText(backends_txt)
        self.backend_friendly_badge.setText(format_friendly_backends(backends_txt))
        tip = f"底层连接信息：{backends_txt}"
        probe_summary = getattr(live_session, "probe_summary", "") if live_session is not None else ""
        if probe_summary:
            tip += f"\n探测路径：{probe_summary}"
        self.backend_friendly_badge.setToolTip(tip)
        use_v22 = bool(settings.get("use_core_vision", True))
        try:
            if use_v22:
                pipe = get_shared_core_pipeline()
                try:
                    v_status = pipe.status_summary(lazy_load=False)
                except TypeError:
                    v_status = pipe.status_summary()
            else:
                v_status = None
        except Exception:
            v_status = None
        self.drawer.settings_tab.set_vision_backend_status(
            v_status,
            backends_txt,
            use_core_vision=use_v22,
        )

    def _set_auto_watch_status(self, text: str, color: str = theme.TEXT_MUTED, tooltip: str = "") -> None:
        self.auto_watch_status_lbl.setText(text)
        self.auto_watch_status_lbl.setStyleSheet(theme.status_text_style(color))
        if tooltip:
            self.auto_watch_status_lbl.setToolTip(tooltip)

    def _stop_auto_watch(self, *, release_stream: bool = True) -> None:
        self._auto_watch_enabled = False
        watcher = self._watcher
        self._watcher = None
        if watcher is not None:
            watcher.stop()
        if release_stream:
            self._session_pool.stop_capture_stream()
        self._set_auto_watch_status("监屏关闭", theme.TEXT_MUTED)

    def set_auto_watch_enabled(self, enabled: bool) -> None:
        """Start or stop 3~5 FPS silent Auto-Watch monitoring for the selected device."""
        if not enabled:
            self._stop_auto_watch(release_stream=True)
            return

        dev = self.selected_device()
        if dev is None:
            self.auto_watch_cb.blockSignals(True)
            self.auto_watch_cb.setChecked(False)
            self.auto_watch_cb.blockSignals(False)
            self._stop_auto_watch(release_stream=False)
            self.show_notice("请先选择有效模拟器设备后再开启自动跟随。", warn=True)
            return

        self._stop_auto_watch(release_stream=False)
        settings = self.drawer.settings_tab.collect_settings()
        scen = str(self.scenario_combo.currentData() or self.session_cfg.scenario or "uaf")
        try:
            session = self._session_pool.ensure_capture(dev, capture_backend=settings["capture_backend"])
            watcher = FrameStabilityWatcher(
                session=session,
                scan_lock=self._session_pool.scan_lock,
                layout=load_layout_for_scenario(scen),
                fps=4.0,
                trigger_on_first_frame=True,
                on_stable_frame=lambda pkt: self._watch_frame_ready.emit(pkt),
                on_error=lambda msg: self._watch_error_raised.emit(msg),
            )
            watcher.start()
        except Exception as exc:
            self.auto_watch_cb.blockSignals(True)
            self.auto_watch_cb.setChecked(False)
            self.auto_watch_cb.blockSignals(False)
            self._set_auto_watch_status("监屏异常", theme.ERROR)
            self.show_notice(f"自动跟随启动失败：{exc}", warn=True)
            return

        self._watcher = watcher
        self._auto_watch_enabled = True
        self._refresh_backend_badge()
        self._set_auto_watch_status(f"监屏中 · 等待稳定 ({watcher.fps:.0f} FPS)", theme.SUCCESS_TEXT)

    def _handle_auto_watch_frame(self, packet_obj: object) -> None:
        if self._closing or not self._auto_watch_enabled or not isinstance(packet_obj, FramePacket):
            return
        if not self.scan_btn.isEnabled() or not self.reinfer_btn.isEnabled():
            return
        settings = self.drawer.settings_tab.collect_settings()
        goal = self.drawer.deck_tab.collect_goal_config()
        scfg = self._current_search_config()
        engine_url = self._engine_url

        def _do_watch(cancel_event: threading.Event | None = None) -> InferOutcome:
            ocr = self._get_ocr()
            return auto_watch_infer_task(
                packet=packet_obj,
                ocr=ocr,
                tracker=self.tracker,
                tracker_lock=self._tracker_lock,
                goal=goal,
                search_config=scfg,
                engine_url=engine_url,
                cancel_event=cancel_event,
                use_core_vision=bool(settings.get("use_core_vision", True)),
                diag_logger=self.diag_logger,
                capture_backend=settings["capture_backend"],
            )

        self._submit_worker(
            _do_watch,
            lane="infer",
            pass_cancel_event=True,
            on_success=self._on_auto_watch_finished,
            on_error=self._on_auto_watch_task_error,
        )

    def _on_auto_watch_finished(self, gid: int, outcome: InferOutcome) -> None:
        if "infer" in self._latest_lane_gen and gid != self._latest_lane_gen["infer"]:
            return
        self._refresh_backend_badge()
        st = outcome.state_snapshot
        ts = datetime.now().strftime("%H:%M:%S")
        mad_tip = ""
        if self._watcher is not None:
            mad_tip = f"HUD MAD={self._watcher.last_mad:.2f} (max={self._watcher.last_max_band_mad:.2f})"
        if outcome.mode == "none":
            if st.last_page in ("home", "detail", "uaf_detail"):
                self._render_state_summary(st)
                self.drawer.manual_tab.load_from_state(st)
            page_cn = {
                "home": "主界面",
                "detail": "详情页",
                "uaf_detail": "竞技等级页",
                "formation": "编成页",
            }.get(st.last_page, "等待画面")
            self._set_auto_watch_status(f"已跟随 {ts} · {page_cn}", theme.SUCCESS_TEXT, tooltip=mad_tip)
            return
        self.apply_infer_outcome(outcome)
        if outcome.mode == "event":
            label = f"已跟随 {ts} · 事件"
        else:
            tab_part = f"({st.selected_training})" if st.selected_training else ""
            label = f"已跟随 {ts} · T{st.turn} 训练{tab_part}"
        self._set_auto_watch_status(label, theme.SUCCESS_TEXT, tooltip=mad_tip)

    def _on_auto_watch_task_error(self, gid: int, msg: str) -> None:
        if "infer" in self._latest_lane_gen and gid != self._latest_lane_gen["infer"]:
            return
        self._set_auto_watch_status("解析异常", theme.ERROR)
        self.show_notice(f"自动跟随解析失败：{msg}", warn=True)

    def _handle_auto_watch_error(self, msg: str) -> None:
        if self._closing:
            return
        self._refresh_backend_badge()
        self._set_auto_watch_status("画面异常/待恢复", theme.ERROR)
        self.show_notice(msg, warn=True)

    def _on_selected_device_changed(self) -> None:
        self._update_device_tooltip()
        was_watching = self._auto_watch_enabled
        self._stop_auto_watch(release_stream=False)
        self._session_pool.close()
        self._refresh_backend_badge()
        if was_watching and self.selected_device() is not None:
            self.set_auto_watch_enabled(True)
        elif was_watching:
            self.auto_watch_cb.blockSignals(True)
            self.auto_watch_cb.setChecked(False)
            self.auto_watch_cb.blockSignals(False)

    def _reset_formation_button(self) -> None:
        btn = self.drawer.deck_tab.read_formation_btn
        btn.setEnabled(True)
        btn.setText("从编成信息读取")

    def _on_formation_finished(self, gid: int, result: FormationParseResult) -> None:
        if "formation" in self._latest_lane_gen and gid != self._latest_lane_gen["formation"]:
            return
        self._reset_formation_button()
        self.apply_formation_result(result)

    def _on_formation_failed(self, gid: int, msg: str) -> None:
        if "formation" in self._latest_lane_gen and gid != self._latest_lane_gen["formation"]:
            return
        self._reset_formation_button()
        self.show_notice(f"读取编成信息失败：{msg}", warn=True)

    def apply_formation_result(self, result: FormationParseResult) -> None:
        summary = self.drawer.deck_tab.apply_formation_result(result)
        if not result.is_formation_page:
            if not (self.drawer.isVisible() and self.drawer.currentIndex() == 1):
                self.show_notice(result.message or "当前不是「编成信息」界面。", warn=True)
            return

        # Expand drawer directly to "卡组与目标" so user can immediately review or fix any slot
        if not self.drawer_toggle_btn.isChecked():
            self.drawer_toggle_btn.setChecked(True)
        self.drawer.setCurrentIndex(1)

        applied_to_config = False
        # Only auto-sync & persist when Uma and all 6 support cards matched cleanly.
        if result.uma_id is not None and result.matched_card_count == 6:
            applied_to_config = True
            deck_data = self.drawer.deck_tab.collect_deck_and_uma()
            self.session_cfg.uma_id = deck_data["uma_id"]
            self.session_cfg.uma_stars = deck_data["uma_stars"]
            if "inheritance_blue" in deck_data:
                self.session_cfg.inheritance_blue = list(deck_data["inheritance_blue"])
            self.session_cfg.deck = deck_data["deck_slots"]
            with self._tracker_lock:
                self.tracker.set_uma(int(deck_data["uma_id"]), stars=int(deck_data["uma_stars"]))
                if "inheritance_blue" in deck_data:
                    self.tracker.set_inheritance_blue(deck_data["inheritance_blue"])
                self.tracker.set_deck_ids(
                    [(int(c["card_id"]), int(c.get("lb", 4))) for c in deck_data["cards"]],
                    preserve_prototypes=True,
                )
            self.config_store.save_session_config(self.session_cfg)

        try:
            self.diag_logger.log_formation_scan(
                scenario=str(self.scenario_combo.currentData() or self.session_cfg.scenario or "uaf"),
                result=result,
                applied_to_config=applied_to_config,
            )
        except Exception:
            pass

        # Deck tab's formation_status_lbl already displays the exact result; avoid duplicating it in the top banner.
        self.hide_notice()

    def _on_scan_finished(self, gid: int, outcome: InferOutcome) -> None:
        if "infer" in self._latest_lane_gen and gid != self._latest_lane_gen["infer"]:
            return
        self._refresh_backend_badge()
        self._reset_infer_buttons()
        self.apply_infer_outcome(outcome)

    def _on_scan_failed(self, gid: int, msg: str) -> None:
        if "infer" in self._latest_lane_gen and gid != self._latest_lane_gen["infer"]:
            return
        self._refresh_backend_badge()
        self._reset_infer_buttons()
        self.show_notice(f"读取失败：{msg}", warn=True)

    def trigger_reinfer(
        self,
        state_overrides: dict[str, Any] | None = None,
        deck_config: dict[str, Any] | None = None,
        prefer_event: bool | None = None,
        trigger: str = "manual_reinfer",
    ) -> None:
        goal = self.drawer.deck_tab.collect_goal_config()
        scfg = self._current_search_config()
        settings = self.drawer.settings_tab.collect_settings()
        self.scan_btn.setEnabled(False)
        self.reinfer_btn.setEnabled(False)
        self._submit_worker(
            reinfer_task,
            self.tracker,
            self._tracker_lock,
            goal,
            scfg,
            engine_url=self._engine_url,
            prefer_event=prefer_event,
            state_overrides=state_overrides,
            deck_config=deck_config,
            diag_logger=self.diag_logger,
            trigger=trigger,
            capture_backend=settings["capture_backend"],
            scan_mode=settings["scan_mode"],
            use_core_vision=bool(settings.get("use_core_vision", True)),
            lane="infer",
            on_success=self._on_reinfer_finished,
            on_error=self._on_reinfer_failed,
        )

    def _on_reinfer_finished(self, gid: int, outcome: InferOutcome) -> None:
        if "infer" in self._latest_lane_gen and gid != self._latest_lane_gen["infer"]:
            return
        self._reset_infer_buttons()
        self.apply_infer_outcome(outcome)

    def _on_reinfer_failed(self, gid: int, msg: str) -> None:
        if "infer" in self._latest_lane_gen and gid != self._latest_lane_gen["infer"]:
            return
        self._reset_infer_buttons()
        self.show_notice(f"重算失败：{msg}", warn=True)

    # ── Render Parsed State & Recommendations ──────────────────────────────────────────────────

    def apply_infer_outcome(self, outcome: InferOutcome) -> None:
        self._last_outcome = outcome
        st = outcome.state_snapshot
        self._render_state_summary(st)
        self.drawer.manual_tab.load_from_state(st)

        if outcome.engine_error:
            self.show_notice(outcome.engine_error, warn=True)
        else:
            self.hide_notice()

        if outcome.mode == "formation" and outcome.formation_result is not None:
            self.apply_formation_result(outcome.formation_result)
            return

        if outcome.mode == "event":
            self.mode_stack.setCurrentWidget(self.event_page)
            self.render_event_recommendation(st.last_event or {}, outcome.infer_response)
        elif outcome.mode == "turn":
            self.mode_stack.setCurrentWidget(self.turn_page)
            if outcome.infer_response:
                self.render_turn_recommendation(outcome.infer_response)

    def _render_state_summary(self, st: RunState) -> None:
        dot_map = {
            "synced": (theme.SUCCESS, "已同步"),
            "partial": (theme.WARNING, "部分同步"),
            "stale": (theme.BORDER_HOVER, "未同步"),
        }
        color, label = dot_map.get(st.sync_status, (theme.BORDER_HOVER, st.sync_status))
        self.sync_dot.setStyleSheet(theme.dot_style(color))
        self.sync_label.setText(label)

        mood_text = MOOD_CN.get(int(st.mood), str(st.mood))
        tabs_note = f" · 已扫{len(st.scanned_tabs)}项" if st.scanned_tabs else ""
        self.state_line1_lbl.setText(
            f"回合 T{st.turn} ({st.date_text}) · 体力 {st.energy}/{st.max_energy} · 干劲 {mood_text}{tabs_note}"
        )
        s = st.stats if len(st.stats) == 5 else [0, 0, 0, 0, 0]
        self.state_line2_lbl.setText(
            f"速 {s[0]}  耐 {s[1]}  力 {s[2]}  根 {s[3]}  智 {s[4]}  ·  Pt {st.skill_pt}"
        )

    def render_turn_recommendation(self, resp: dict[str, Any]) -> None:
        self.mode_stack.setCurrentWidget(self.turn_page)
        cands = resp.get("candidates") or []
        if not cands:
            self.top1_action_lbl.setText(format_action_cn(str(resp.get("best_action", ""))))
            self.top1_score_lbl.setText("暂无候选明细")
            self.top1_final_lbl.setText("预计终局: --")
            return

        top1 = cands[0]
        top1_score = float(top1.get("risk_adjusted_score", top1.get("score_mean", 0.0)))
        mean1 = float(top1.get("score_mean", 0.0))
        std1 = float(top1.get("score_std", 0.0))
        visit1 = float(top1.get("visit_ratio", 0.0)) * 100.0
        lat = resp.get("latency_ms", "--")
        sims = resp.get("simulations_run", "--")
        prof = resp.get("active_profile", "")

        self.top1_meta_lbl.setText(f"{prof} · {sims}次模拟 · {lat}ms")
        self.top1_meta_lbl.setToolTip(f"档位: {prof or 'auto'} · 蒙特卡洛模拟 {sims} 次 · 推理耗时 {lat}ms")
        self.top1_action_lbl.setText(format_action_cn(str(top1.get("action", resp.get("best_action", "")))))
        if abs(top1_score - mean1) < 0.05:
            self.top1_score_lbl.setText(f"均值 {mean1:.1f} ± {std1:.1f}   访问 {visit1:.0f}%")
        else:
            self.top1_score_lbl.setText(
                f"得分 {top1_score:.1f}   均值 {mean1:.1f} ± {std1:.1f}   访问 {visit1:.0f}%"
            )

        efs = top1.get("expected_final_stats")
        efp = top1.get("expected_final_pt")
        if isinstance(efs, list) and len(efs) == 5:
            pt_str = str(int(round(float(efp)))) if efp is not None else "--"
            self.top1_final_lbl.setText(
                f"预计终局: 速{int(efs[0])}  耐{int(efs[1])}  力{int(efs[2])}  根{int(efs[3])}  智{int(efs[4])}  Pt {pt_str}"
            )
        else:
            self.top1_final_lbl.setText("预计终局: --")

        for offset, (card, act_lbl, delta_lbl, detail_lbl) in enumerate(self.alt_cards, start=1):
            if offset < len(cands):
                c = cands[offset]
                sc = float(c.get("risk_adjusted_score", c.get("score_mean", 0.0)))
                delta = sc - top1_score
                c_mean = float(c.get("score_mean", 0.0))
                c_std = float(c.get("score_std", 0.0))
                c_efs = c.get("expected_final_stats")
                c_pt = c.get("expected_final_pt")
                stat_txt = ""
                if isinstance(c_efs, list) and len(c_efs) == 5:
                    stat_txt = f" · 终局 {int(c_efs[0])}/{int(c_efs[1])}/{int(c_efs[2])}"
                pt_txt = f" Pt {int(round(float(c_pt)))}" if c_pt is not None else ""
                act_lbl.setText(f"#{offset + 1}  {format_action_cn(str(c.get('action', '')))}")
                delta_lbl.setText(f"Δ {delta:+.1f}")
                if delta < -0.05:
                    diff_tip = f"综合评分比 TOP 1 推荐低 {abs(delta):.1f} 分"
                elif delta > 0.05:
                    diff_tip = f"综合评分比 TOP 1 推荐高 {abs(delta):.1f} 分"
                else:
                    diff_tip = "综合评分与 TOP 1 推荐基本持平"
                delta_lbl.setToolTip(diff_tip)
                card.setToolTip(diff_tip)
                detail_lbl.setText(f"均值 {c_mean:.1f} ± {c_std:.1f}{stat_txt}{pt_txt}".strip())
                card.setVisible(True)
            else:
                card.setVisible(False)

    def render_event_recommendation(
        self,
        event_info: dict[str, Any],
        resp: dict[str, Any] | None = None,
    ) -> None:
        self.mode_stack.setCurrentWidget(self.event_page)
        category = str(event_info.get("event_category") or "事件决策")
        title = str(event_info.get("event_title") or "未命名事件")
        matched = event_info.get("matched_event") or {}
        matched_id = matched.get("event_id")
        ocr_labels = event_info.get("options") or []
        matched_opts = matched.get("options") or []

        self.event_category_lbl.setText(f"{category} · 事件分支推荐")
        self.event_title_lbl.setText(title)
        lat_txt = f" · 耗时 {resp.get('latency_ms')}ms" if resp and resp.get("latency_ms") is not None else ""
        self.event_meta_lbl.setText(
            f"匹配库: {matched_id}{lat_txt}" if matched_id else f"未命中事件库（仅OCR选项）{lat_txt}"
        )

        resp_opts = (resp or {}).get("options") or []
        best_idx = (resp or {}).get("best_option_index")
        count = max(len(resp_opts), len(ocr_labels), len(matched_opts))
        count = min(count, len(self.event_option_widgets))

        for i, (card, title_lbl, badge_lbl, eff_lbl) in enumerate(self.event_option_widgets):
            score_lbl: QLabel = card.property("score_label")
            if i >= count:
                card.setVisible(False)
                continue

            card.setVisible(True)
            is_best = best_idx is not None and int(best_idx) == i
            card.setObjectName("eventBestCard" if is_best else "eventOptCard")
            card.style().unpolish(card)
            card.style().polish(card)

            opt_label = ""
            if i < len(resp_opts) and resp_opts[i].get("label"):
                opt_label = str(resp_opts[i]["label"])
            elif i < len(ocr_labels):
                opt_label = str(ocr_labels[i])
            elif i < len(matched_opts) and matched_opts[i].get("label"):
                opt_label = str(matched_opts[i]["label"])
            title_lbl.setText(f"选项 {i + 1}: {opt_label or '--'}")
            badge_lbl.setText("★ 推荐" if is_best else "")
            badge_lbl.setProperty("best", is_best)
            badge_lbl.style().unpolish(badge_lbl)
            badge_lbl.style().polish(badge_lbl)
            badge_lbl.setVisible(is_best)

            eff_txt = _format_event_option_effects(matched_opts[i] if i < len(matched_opts) else None)
            eff_lbl.setText(eff_txt or "效果未知")

            if i < len(resp_opts):
                ro = resp_opts[i]
                sc = float(ro.get("risk_adjusted_score", ro.get("score_mean", 0.0)))
                sb = float(ro.get("skill_bonus", 0.0))
                sb_txt = f" · 技能+{sb:.1f}" if sb else ""
                score_lbl.setText(
                    f"评估 {sc:.1f} (均值 {float(ro.get('score_mean', 0.0)):.1f} ± {float(ro.get('score_std', 0.0)):.1f}){sb_txt}"
                )
            else:
                score_lbl.setText("引擎未评分")

    # ── UI Callbacks ───────────────────────────────────────────────────────────────────────────

    def show_notice(self, msg: str, warn: bool = True, auto_hide_ms: int | None = None) -> None:
        self._notice_timer.stop()
        self.notice_bar.setObjectName("noticeBarWarn" if warn else "noticeBarInfo")
        self.notice_banner.setObjectName("bannerWarn" if warn else "bannerInfo")
        for w in (self.notice_bar, self.notice_banner):
            w.style().unpolish(w)
            w.style().polish(w)
        self.notice_banner.setText(msg)
        self.notice_banner.setVisible(True)
        self.notice_bar.setVisible(True)
        if not warn:
            delay = 4000 if auto_hide_ms is None else max(0, int(auto_hide_ms))
            if delay > 0:
                self._notice_timer.start(delay)

    def hide_notice(self) -> None:
        self._notice_timer.stop()
        self.notice_banner.setVisible(False)
        self.notice_bar.setVisible(False)

    def _on_topmost_toggled(self, checked: bool) -> None:
        was_vis = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, checked)
        if was_vis:
            self.show()

    def _on_drawer_toggled(self, checked: bool) -> None:
        self.drawer_toggle_btn.setText(
            "收起纠偏 / 卡组预设 / 引擎设置 ▲" if checked else "展开纠偏 / 卡组预设 / 引擎设置 ▼"
        )
        screen = self.screen() or QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        max_h = max(620, avail.height() - 48) if avail is not None else 860

        if checked:
            self._collapsed_height = max(520, min(self.height(), max_h))
            self.drawer.setVisible(True)
            target_h = min(max_h, max(self.height(), 860))
            self.resize(max(self.width(), 448), target_h)
            if avail is not None and self.y() + target_h > avail.y() + avail.height():
                new_y = max(avail.y(), avail.y() + avail.height() - target_h)
                self.move(self.x(), new_y)
            # Keep TOP 1 + Quick Controls visible on top while giving the drawer generous height
            splitter_avail = max(460, target_h - 155)
            drawer_h = max(360, int(splitter_avail * 0.56))
            top_h = max(250, splitter_avail - drawer_h)
            self.main_splitter.setSizes([top_h, drawer_h])
        else:
            self.drawer.setVisible(False)
            restore_h = min(max_h, max(520, self._collapsed_height))
            self.resize(self.width(), restore_h)

    def _update_risk_label(self, lam: float) -> None:
        if lam <= -0.25:
            tag = "稳健"
        elif lam >= 0.25:
            tag = "凹上限"
        else:
            tag = "均衡"
        self.risk_value_lbl.setText(f"{lam:+.1f} · {tag}")

    def _on_risk_slider_changed(self, raw_val: int) -> None:
        self._update_risk_label(raw_val / 10.0)

    def _on_scenario_changed(self) -> None:
        scen = str(self.scenario_combo.currentData() or "uaf")
        with self._tracker_lock:
            self.tracker.set_scenario(scen)
        self.drawer.manual_tab.set_scenario(scen)
        if self._watcher is not None:
            self._watcher.set_layout(load_layout_for_scenario(scen))
        self.session_cfg.scenario = scen
        try:
            self.diag_logger.log_manual_override(
                scenario=scen,
                source="scenario_changed",
                overrides={"scenario": scen},
                uma_id=self.tracker.state.uma_id,
                turn=self.tracker.state.turn,
            )
        except Exception:
            pass
        self.trigger_reinfer()

    def _on_quick_search_changed(self) -> None:
        self.session_cfg.performance_profile = str(self.profile_combo.currentData() or "auto")
        self.session_cfg.zero_search = self.zero_search_cb.isChecked()
        self.trigger_reinfer()

    def _on_manual_apply(self, overrides: dict[str, Any]) -> None:
        try:
            self.diag_logger.log_manual_override(
                scenario=self.tracker.state.scenario,
                source="manual_apply",
                overrides=overrides,
                uma_id=self.tracker.state.uma_id,
                turn=self.tracker.state.turn,
            )
        except Exception:
            pass
        self.trigger_reinfer(state_overrides=overrides, prefer_event=False)

    def _on_friend_state_changed(self, friend_stage: int, friend_outing_step: int) -> None:
        with self._tracker_lock:
            self.tracker.override_friend_state(
                friend_stage=int(friend_stage),
                friend_outing_step=int(friend_outing_step),
            )
        overrides = {
            "friend_stage": int(friend_stage),
            "friend_outing_step": int(friend_outing_step),
        }
        try:
            self.diag_logger.log_manual_override(
                scenario=self.tracker.state.scenario,
                source="friend_state_changed",
                overrides=overrides,
                uma_id=self.tracker.state.uma_id,
                turn=self.tracker.state.turn,
            )
        except Exception:
            pass
        self.trigger_reinfer(
            state_overrides=overrides,
            prefer_event=False,
        )

    def _on_deck_apply(self, deck_data: dict[str, Any]) -> None:
        old_ids = [int(s.card_id) for s in self.tracker.state.deck]
        new_ids = [int(c["card_id"]) for c in deck_data["cards"]]
        self.session_cfg.goal_key = deck_data["goal_key"]
        self.session_cfg.custom_goal = deck_data["custom_goal"]
        self.session_cfg.course = deck_data["course"]
        self.session_cfg.uma_id = deck_data["uma_id"]
        self.session_cfg.uma_stars = deck_data["uma_stars"]
        if "inheritance_blue" in deck_data:
            self.session_cfg.inheritance_blue = list(deck_data["inheritance_blue"])
        self.session_cfg.deck = deck_data["deck_slots"]
        if deck_data.get("active_preset_name"):
            self.session_cfg.active_preset_name = deck_data["active_preset_name"]
        self.config_store.save_session_config(self.session_cfg)
        scen = str(self.scenario_combo.currentData() or "uaf")
        try:
            self.diag_logger.log_deck_apply(
                scenario=scen,
                uma_id=int(deck_data["uma_id"]),
                uma_stars=int(deck_data["uma_stars"]),
                goal_key=str(deck_data["goal_key"]),
                course=str(deck_data["course"]),
                active_preset_name=str(deck_data.get("active_preset_name") or ""),
                old_card_ids=old_ids,
                new_cards=list(deck_data["cards"]),
                turn=self.tracker.state.turn,
            )
        except Exception:
            pass
        if old_ids and set(old_ids) != set(new_ids):
            self.show_notice("卡组已更新并保存；如已在训练回合，建议重按 F6 刷新当前站位。", warn=False)
        self.trigger_reinfer(
            deck_config={
                "scenario": scen,
                "uma_id": deck_data["uma_id"],
                "uma_stars": deck_data["uma_stars"],
                "inheritance_blue": deck_data.get("inheritance_blue", self.session_cfg.inheritance_blue),
                "cards": deck_data["cards"],
                "preserve_prototypes": True,
            },
            trigger="deck_apply",
        )

    def _on_settings_saved(self, settings: dict[str, Any]) -> None:
        backend_changed = settings["capture_backend"] != self.session_cfg.capture_backend
        self.session_cfg.capture_backend = settings["capture_backend"]
        self.session_cfg.scan_mode = settings["scan_mode"]
        self.session_cfg.use_core_vision = bool(settings.get("use_core_vision", True))
        self.session_cfg.engine_executable = settings["engine_executable"]
        self.session_cfg.model_high = settings["model_high"]
        self.session_cfg.model_balanced = settings["model_balanced"]
        self.config_store.save_session_config(self.session_cfg)
        self._refresh_backend_badge()
        if backend_changed:
            was_watching = self._auto_watch_enabled
            self._stop_auto_watch(release_stream=False)
            self._session_pool.close()
            if was_watching and self.selected_device() is not None:
                self.set_auto_watch_enabled(True)
        self.show_notice("设置已自动保存。", warn=False)

    def _on_restart_engine_requested(self, settings: dict[str, Any]) -> None:
        self._on_settings_saved(settings)
        exe_path = settings["engine_executable"] or None
        scen = str(self.scenario_combo.currentData() or self.session_cfg.scenario or "uaf")
        resolved = resolve_engine_models(
            scenario=scen,
            model_high=settings["model_high"] or None,
            model_balanced=settings["model_balanced"] or None,
        )
        old_manager = self.engine_manager
        self.external_engine_url = None
        self.engine_manager = EngineProcessManager(
            executable=exe_path,
            port=self._engine_port,
            profile=str(self.profile_combo.currentData() or "auto"),
            scenario="uaf",
            model_high=resolved["model_high"],
            model_balanced=resolved["model_balanced"],
        )
        self.start_or_probe_engine(restart=True, previous_manager=old_manager)

    def export_skill_json(
        self,
        out_path: str | Path | None = None,
        show_dialog: bool = True,
    ) -> Path | None:
        """Copy ``uma-skill-optimizer`` JSON to clipboard and optionally write the exact snapshot."""
        with self._tracker_lock:
            state_snapshot = copy.deepcopy(self.tracker.state)
            course = self.session_cfg.course
            payload = to_skill_optimizer_dict(
                state_snapshot,
                course=course,
                use_expected_final=True,
            )

        formatted = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(formatted)

        target: Path | None = Path(out_path) if out_path else None
        if target is None and show_dialog:
            default_file = get_user_data_dir() / "skill_optimizer_export.json"
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                "导出 uma-skill-optimizer JSON",
                str(default_file),
                "JSON Files (*.json)",
            )
            if chosen:
                target = Path(chosen)

        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(formatted, encoding="utf-8")
            self.show_notice(f"已复制剪贴板并导出至 {target}", warn=False)
            return target

        self.show_notice("已复制技能规划 JSON 到剪贴板。", warn=False)
        return None

    def export_diagnostic_bundle(
        self,
        out_path: str | Path | None = None,
        open_folder: bool = True,
    ) -> Path | None:
        """Export current run JSONL, sanitized session snapshot, and in-memory scan frames as a ``.zip``."""
        try:
            with self._tracker_lock:
                state_snapshot = copy.deepcopy(self.tracker.state)
            zip_path = self.diag_logger.export_diagnostic_bundle(
                self.session_cfg,
                state_snapshot=state_snapshot,
                out_path=out_path,
            )
            size_b = zip_path.stat().st_size
            size_txt = f"{size_b / (1024 * 1024):.2f} MB" if size_b >= 1024 * 1024 else f"{size_b / 1024:.1f} KB"
            if open_folder and os.name == "nt":
                try:
                    subprocess.Popen(["explorer", f"/select,{zip_path.resolve()}"])
                except Exception:
                    pass
            self.show_notice(f"已导出诊断包：{zip_path.name} ({size_txt})", warn=False)
            return zip_path
        except Exception as exc:
            self.show_notice(f"导出诊断包失败：{exc}", warn=True)
            return None

    # ── Clean Shutdown ─────────────────────────────────────────────────────────────────────────

    def closeEvent(self, event: QCloseEvent) -> None:
        self._closing = True
        try:
            self._global_hotkey_f6.unregister()
        except Exception:
            pass
        self._stop_auto_watch(release_stream=False)
        for ev in list(self._worker_cancels.values()):
            ev.set()
        self._pool.clear()
        drained = self._pool.waitForDone(5000)

        try:
            if drained:
                self._session_pool.close()
            else:
                # Worker still exiting blocked I/O: signal stream close safely (DLL is never freed).
                cs = self._session_pool.capture_session
                if cs is not None:
                    cs.stop(timeout_s=0.5)
        except Exception:
            pass

        try:
            if self.drawer_toggle_btn.isChecked():
                self.drawer.setVisible(False)
                self.resize(self.width(), max(460, self._collapsed_height))
            self._persist_session_config()
        except Exception:
            pass

        if self.engine_manager is not None:
            try:
                self.engine_manager.stop()
            except Exception:
                pass

        super().closeEvent(event)
