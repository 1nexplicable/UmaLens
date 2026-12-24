"""Centralized light design tokens, palette, and QSS for the PySide6 overlay UI."""

from __future__ import annotations

import tempfile
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QPainter,
    QPalette,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QApplication, QWidget

# ── Color Tokens (Light Theme) ────────────────────────────────────────────────────────────────
BG_WINDOW = "#FFFFFF"
BG_SURFACE = "#F8FAFC"
BG_MUTED = "#F1F5F9"
BG_HOVER = "#E2E8F0"
BG_PRESSED = "#CBD5E1"

BORDER = "#E5E7EB"
BORDER_STRONG = "#CBD5E1"
BORDER_HOVER = "#94A3B8"

TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#334155"
TEXT_MUTED = "#6B7280"
TEXT_SUBTLE = "#475569"
TEXT_DISABLED = "#9CA3AF"

# Single primary accent family (focus/accents use #3B82F6; solid white-text controls use #2563EB for AA contrast)
PRIMARY = "#3B82F6"
PRIMARY_SOLID = "#2563EB"
PRIMARY_HOVER = "#1D4ED8"
PRIMARY_PRESSED = "#1E40AF"
PRIMARY_SOFT = "#EFF6FF"
PRIMARY_TINT = "#DBEAFE"
PRIMARY_BORDER = "#BFDBFE"
PRIMARY_TEXT = "#1D4ED8"
PRIMARY_TEXT_DEEP = "#1E3A8A"

# Semantic colors
SUCCESS = "#16A34A"
SUCCESS_TEXT = "#15803D"
SUCCESS_BG = "#ECFDF5"
SUCCESS_BADGE_BG = "#DCFCE7"
SUCCESS_BADGE_FG = "#166534"

WARNING = "#D97706"
WARNING_TEXT = "#B45309"
WARNING_BG = "#FFFBEB"
WARNING_BADGE_BG = "#FEF3C7"
WARNING_BADGE_FG = "#92400E"

ERROR = "#DC2626"
ERROR_BADGE_BG = "#FEE2E2"
ERROR_BADGE_FG = "#991B1B"

# ── Spacing, Radius, Typography ───────────────────────────────────────────────────────────────
SPACE_XS = 4
SPACE_SM = 8
SPACE_MD = 12
SPACE_LG = 16

RADIUS_SM = 4
RADIUS_MD = 6
RADIUS_LG = 8

FONT_FAMILY = '"Microsoft YaHei UI", "Segoe UI", sans-serif'
FONT_PRIMARY_NAME = "Microsoft YaHei UI"
FONT_BASE_PT = 10

_ICON_CACHE: dict[str, str] = {}


def _ensure_indicator_icons() -> dict[str, str]:
    """Render crisp 2x indicator PNGs into a temp dir once so QSS needs no external assets."""
    if _ICON_CACHE and all(Path(p).is_file() for p in _ICON_CACHE.values()):
        return _ICON_CACHE

    icon_dir = Path(tempfile.gettempdir()) / "umatools_ui_icons_v1"
    try:
        icon_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return {}

    def _save_icon(name: str, size: int, draw_fn) -> str:
        path = icon_dir / name
        if not path.is_file():
            img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(Qt.GlobalColor.transparent)
            painter = QPainter(img)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            draw_fn(painter, float(size))
            painter.end()
            img.save(str(path), "PNG")
        return path.as_posix()

    def _draw_check(p: QPainter, s: float) -> None:
        pen = QPen(QColor("#FFFFFF"), s * 0.16, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        poly = QPolygonF([
            QPointF(s * 0.22, s * 0.52),
            QPointF(s * 0.42, s * 0.72),
            QPointF(s * 0.78, s * 0.30),
        ])
        p.drawPolyline(poly)

    def _draw_chevron(color_hex: str, up: bool = False):
        def _fn(p: QPainter, s: float) -> None:
            pen = QPen(QColor(color_hex), s * 0.13, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            if up:
                poly = QPolygonF([
                    QPointF(s * 0.22, s * 0.62),
                    QPointF(s * 0.50, s * 0.34),
                    QPointF(s * 0.78, s * 0.62),
                ])
            else:
                poly = QPolygonF([
                    QPointF(s * 0.22, s * 0.38),
                    QPointF(s * 0.50, s * 0.66),
                    QPointF(s * 0.78, s * 0.38),
                ])
            p.drawPolyline(poly)

        return _fn

    try:
        _ICON_CACHE["check"] = _save_icon("check_white.png", 28, _draw_check)
        _ICON_CACHE["chevron"] = _save_icon("chevron_slate.png", 24, _draw_chevron(TEXT_SUBTLE, up=False))
        _ICON_CACHE["chevron_disabled"] = _save_icon("chevron_muted.png", 24, _draw_chevron(TEXT_DISABLED, up=False))
        _ICON_CACHE["chevron_up"] = _save_icon("chevron_up_slate.png", 24, _draw_chevron(TEXT_SUBTLE, up=True))
        _ICON_CACHE["chevron_up_disabled"] = _save_icon("chevron_up_muted.png", 24, _draw_chevron(TEXT_DISABLED, up=True))
    except Exception:
        return {}
    return _ICON_CACHE


def build_light_palette() -> QPalette:
    """Create an explicit light QPalette so Windows dark mode never causes dark-on-dark controls."""
    pal = QPalette(QColor(BG_MUTED))
    pal.setColor(QPalette.ColorRole.Window, QColor(BG_WINDOW))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.Base, QColor(BG_WINDOW))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(BG_SURFACE))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(BG_WINDOW))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.Text, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(TEXT_DISABLED))
    pal.setColor(QPalette.ColorRole.Button, QColor(BG_MUTED))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.BrightText, QColor(BG_WINDOW))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(PRIMARY_SOLID))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(BG_WINDOW))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(TEXT_DISABLED))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(TEXT_DISABLED))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(TEXT_DISABLED))
    return pal


def ensure_ui_fonts() -> None:
    """Register fallback Windows CJK UI fonts when running headless/offscreen."""
    app = QApplication.instance()
    if not QFontDatabase.families():
        candidates = (
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
        )
        loaded = False
        for font_path in candidates:
            p = Path(font_path)
            if p.is_file() and QFontDatabase.addApplicationFont(str(p)) >= 0:
                loaded = True
        if not loaded:
            return
    if app is not None:
        app.setFont(QFont(FONT_PRIMARY_NAME, FONT_BASE_PT))


def make_ui_font(point_size: int = FONT_BASE_PT, bold: bool = False) -> QFont:
    """Create a consistent UI font using the primary Chinese/system font family."""
    font = QFont(FONT_PRIMARY_NAME, point_size)
    font.setBold(bold)
    return font


def badge_style(
    bg: str,
    fg: str,
    *,
    border: str | None = None,
    radius: int = 10,
    font_size: str = "11px",
    font_weight: int = 600,
    padding: str = "2px 8px",
) -> str:
    """Inline QSS for compact status pills/badges with semantic colors."""
    border_css = f"border: 1px solid {border};" if border else "border: none;"
    return (
        f"background-color: {bg}; color: {fg}; {border_css} "
        f"border-radius: {radius}px; padding: {padding}; "
        f"font-size: {font_size}; font-weight: {font_weight};"
    )


def dot_style(color: str, size_px: int = 12) -> str:
    """Inline QSS for circular sync status indicator dot."""
    return f"color: {color}; font-size: {size_px}px; background-color: transparent;"


def status_text_style(color: str, font_size: str = "11px", font_weight: int = 600) -> str:
    """Inline QSS for semantic status labels."""
    return f"color: {color}; font-size: {font_size}; font-weight: {font_weight}; background-color: transparent;"


def combo_warning_style() -> str:
    """Inline QSS highlighting an unmatched formation card slot in amber (#D97706)."""
    return (
        f"QComboBox {{ background-color: {WARNING_BG}; border: 1.5px solid {WARNING}; "
        f"border-radius: {RADIUS_MD}px; padding: 3px 20px 3px 8px; min-height: 24px; color: {TEXT_PRIMARY}; }}"
        f"QComboBox:hover {{ border-color: {WARNING_TEXT}; }}"
    )


def search_popup_qss() -> str:
    """QSS for SearchableComboBox completer popup list."""
    return (
        f"QListView {{"
        f"  background-color: {BG_WINDOW};"
        f"  color: {TEXT_PRIMARY};"
        f"  border: 1px solid {BORDER_STRONG};"
        f"  border-radius: {RADIUS_MD}px;"
        f"  padding: 2px;"
        f"  selection-background-color: {PRIMARY_TINT};"
        f"  selection-color: {PRIMARY_TEXT_DEEP};"
        f"  outline: none;"
        f"  font-family: {FONT_FAMILY};"
        f"  font-size: 12px;"
        f"}}"
        f"QListView::item {{ padding: 5px 8px; border-radius: {RADIUS_SM}px; color: {TEXT_PRIMARY}; }}"
        f"QListView::item:hover {{ background-color: {PRIMARY_SOFT}; color: {TEXT_PRIMARY}; }}"
        f"QListView::item:selected {{ background-color: {PRIMARY_TINT}; color: {PRIMARY_TEXT_DEEP}; }}"
    )


def build_overlay_qss() -> str:
    """Generate the centralized global QSS stylesheet for the light overlay client."""
    icons = _ensure_indicator_icons()
    check_rule = f"image: url({icons['check']});" if icons.get("check") else ""
    chevron_rule = (
        f"image: url({icons['chevron']}); width: 11px; height: 11px;"
        if icons.get("chevron")
        else ""
    )
    chevron_dis_rule = (
        f"image: url({icons['chevron_disabled']});"
        if icons.get("chevron_disabled")
        else ""
    )
    spin_up_rule = (
        f"image: url({icons['chevron_up']}); width: 9px; height: 9px;"
        if icons.get("chevron_up")
        else ""
    )
    spin_up_dis_rule = (
        f"image: url({icons['chevron_up_disabled']});"
        if icons.get("chevron_up_disabled")
        else ""
    )
    spin_down_rule = (
        f"image: url({icons['chevron']}); width: 9px; height: 9px;"
        if icons.get("chevron")
        else ""
    )
    spin_down_dis_rule = (
        f"image: url({icons['chevron_disabled']});"
        if icons.get("chevron_disabled")
        else ""
    )

    return f"""
QMainWindow, QWidget#centralRoot, QStackedWidget, QStackedWidget > QWidget {{
    background-color: {BG_WINDOW};
    color: {TEXT_PRIMARY};
    font-family: {FONT_FAMILY};
    font-size: {FONT_BASE_PT}pt;
}}
QLabel {{
    color: {TEXT_PRIMARY};
    background-color: transparent;
}}
QLabel#mutedLabel {{
    color: {TEXT_MUTED};
    font-size: 11px;
}}
QLabel#stateSummaryTitle {{
    color: {TEXT_PRIMARY};
    font-weight: 600;
    font-size: 12px;
}}
QLabel#stateSummaryStats {{
    color: {TEXT_SECONDARY};
    font-size: 12px;
}}
QLabel#sectionLabel {{
    color: {PRIMARY_TEXT};
    font-weight: 600;
    font-size: 12px;
    padding-top: 6px;
    padding-bottom: 2px;
    border-bottom: 1px solid {BORDER};
}}
QLabel#top1ScoreLabel {{
    color: {PRIMARY_TEXT};
    font-weight: 600;
    font-size: 12px;
}}
QLabel#top1FinalLabel {{
    color: {TEXT_SECONDARY};
    font-size: 11px;
    padding-top: 2px;
    border-top: 1px solid {PRIMARY_BORDER};
}}
QLabel#altActionLabel {{
    color: {TEXT_PRIMARY};
    font-weight: 600;
    font-size: 12px;
}}
QLabel#altDeltaLabel {{
    color: {WARNING_TEXT};
    font-weight: 700;
    font-size: 12px;
}}
QLabel#eventCategoryLabel {{
    color: {SUCCESS_TEXT};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#eventOptTitleLabel {{
    color: {TEXT_PRIMARY};
    font-weight: 600;
    font-size: 12px;
}}
QLabel#eventOptBadgeLabel {{
    color: {SUCCESS_BADGE_FG};
    font-weight: 700;
    font-size: 11px;
    padding: 1px 6px;
    border-radius: {RADIUS_SM}px;
}}
QLabel#eventOptBadgeLabel[best="true"] {{
    background-color: {SUCCESS_BADGE_BG};
    color: {SUCCESS_BADGE_FG};
}}
QLabel#eventOptEffectLabel {{
    color: {PRIMARY_TEXT};
    font-size: 11px;
}}
QLabel#backendBadge {{
    background-color: {BG_MUTED};
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_SM}px;
    padding: 2px 6px;
    font-size: 10px;
}}
QLabel#top1Tag {{
    background-color: {PRIMARY_SOLID};
    color: {BG_WINDOW};
    border-radius: {RADIUS_SM}px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 700;
}}
QFrame#panelCard {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_LG}px;
}}
QFrame#statusCard {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_MD}px;
}}
QFrame#topCard {{
    background-color: {PRIMARY_SOFT};
    border: 1.5px solid {PRIMARY};
    border-radius: {RADIUS_LG}px;
}}
QFrame#subCard {{
    background-color: {BG_WINDOW};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_MD}px;
}}
QFrame#eventBestCard {{
    background-color: {SUCCESS_BG};
    border: 1.5px solid {SUCCESS};
    border-radius: {RADIUS_MD}px;
}}
QFrame#eventOptCard {{
    background-color: {BG_WINDOW};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_MD}px;
}}
QLabel#bannerWarn {{
    background-color: {WARNING_BG};
    border: 1px solid {WARNING};
    color: {WARNING_BADGE_FG};
    border-radius: {RADIUS_MD}px;
    padding: 6px 8px;
    font-size: 11px;
}}
QLabel#bannerInfo {{
    background-color: {PRIMARY_SOFT};
    border: 1px solid {PRIMARY};
    color: {PRIMARY_PRESSED};
    border-radius: {RADIUS_MD}px;
    padding: 6px 8px;
    font-size: 11px;
}}
QFrame#noticeBarWarn {{
    background-color: {WARNING_BG};
    border: 1px solid {WARNING};
    border-radius: {RADIUS_MD}px;
}}
QFrame#noticeBarInfo {{
    background-color: {PRIMARY_SOFT};
    border: 1px solid {PRIMARY};
    border-radius: {RADIUS_MD}px;
}}
QFrame#noticeBarWarn QLabel#bannerWarn {{
    background-color: transparent;
    border: none;
    padding: 0px;
    color: {WARNING_BADGE_FG};
    font-size: 11px;
}}
QFrame#noticeBarInfo QLabel#bannerInfo {{
    background-color: transparent;
    border: none;
    padding: 0px;
    color: {PRIMARY_PRESSED};
    font-size: 11px;
}}
QPushButton#bannerCloseBtn {{
    background-color: transparent;
    border: none;
    border-radius: {RADIUS_SM}px;
    color: {TEXT_MUTED};
    font-size: 11px;
    font-weight: 700;
    padding: 0px;
    min-height: 0px;
}}
QPushButton#bannerCloseBtn:hover {{
    background-color: rgba(15, 23, 42, 0.08);
    color: {TEXT_PRIMARY};
}}
QLabel#summaryStatusLabel {{
    color: {TEXT_PRIMARY};
    font-size: 12px;
    font-weight: 500;
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: {RADIUS_MD}px;
    margin-top: 10px;
    padding: 8px 8px 6px 8px;
    background-color: {BG_SURFACE};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    color: {PRIMARY_TEXT};
    font-weight: 600;
    font-size: 12px;
}}
QPushButton {{
    background-color: {BG_MUTED};
    border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_MD}px;
    color: {TEXT_PRIMARY};
    padding: 5px 10px;
    font-weight: 500;
    font-size: 12px;
    min-height: 18px;
}}
QPushButton:hover {{
    background-color: {BG_HOVER};
    border-color: {BORDER_HOVER};
}}
QPushButton:pressed {{
    background-color: {BG_PRESSED};
}}
QPushButton:checked {{
    background-color: {PRIMARY_SOLID};
    border-color: {PRIMARY_HOVER};
    color: {BG_WINDOW};
}}
QPushButton:disabled {{
    background-color: {BG_MUTED};
    border-color: {BORDER};
    color: {TEXT_DISABLED};
}}
QPushButton#primaryButton {{
    background-color: {PRIMARY_SOLID};
    border: 1px solid {PRIMARY_HOVER};
    color: {BG_WINDOW};
    font-weight: 600;
}}
QPushButton#primaryButton:hover {{
    background-color: {PRIMARY_HOVER};
    border-color: {PRIMARY_PRESSED};
}}
QPushButton#primaryButton:pressed {{
    background-color: {PRIMARY_PRESSED};
}}
QPushButton#primaryButton:disabled {{
    background-color: {BG_HOVER};
    border-color: {BORDER_STRONG};
    color: {TEXT_DISABLED};
}}
QPushButton#accentButton {{
    background-color: {PRIMARY_SOFT};
    border: 1px solid {PRIMARY};
    color: {PRIMARY_TEXT};
    font-weight: 600;
}}
QPushButton#accentButton:hover {{
    background-color: {PRIMARY_TINT};
    border-color: {PRIMARY_HOVER};
}}
QPushButton#accentButton:pressed {{
    background-color: {PRIMARY_BORDER};
}}
QPushButton#accentButton:disabled {{
    background-color: {BG_MUTED};
    border-color: {BORDER};
    color: {TEXT_DISABLED};
}}
QPushButton#drawerToggleBtn {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_MD}px;
    color: {TEXT_SECONDARY};
    font-weight: 600;
    font-size: 12px;
    padding: 6px 10px;
}}
QPushButton#drawerToggleBtn:hover {{
    background-color: {BG_MUTED};
    border-color: {BORDER_HOVER};
    color: {TEXT_PRIMARY};
}}
QPushButton#drawerToggleBtn:checked {{
    background-color: {PRIMARY_SOFT};
    border: 1px solid {PRIMARY_BORDER};
    color: {PRIMARY_TEXT};
}}
QPushButton#drawerToggleBtn:checked:hover {{
    background-color: {PRIMARY_TINT};
    border-color: {PRIMARY};
}}
QPushButton#subtleDangerBtn {{
    background-color: {BG_WINDOW};
    border: 1px solid {BORDER_STRONG};
    color: {TEXT_SUBTLE};
}}
QPushButton#subtleDangerBtn:hover {{
    background-color: {ERROR_BADGE_BG};
    border-color: {ERROR};
    color: {ERROR_BADGE_FG};
}}
QPushButton#collapsibleToggleBtn {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER};
    border-radius: {RADIUS_MD}px;
    color: {TEXT_SECONDARY};
    font-size: 12px;
    font-weight: 600;
    text-align: left;
    padding: 5px 10px;
}}
QPushButton#collapsibleToggleBtn:hover {{
    background-color: {BG_MUTED};
    border-color: {BORDER_STRONG};
    color: {TEXT_PRIMARY};
}}
QPushButton#collapsibleToggleBtn:checked {{
    background-color: {PRIMARY_SOFT};
    border-color: {PRIMARY_BORDER};
    color: {PRIMARY_TEXT};
}}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {BG_WINDOW};
    border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_MD}px;
    padding: 3px 8px;
    color: {TEXT_PRIMARY};
    selection-background-color: {PRIMARY_SOLID};
    selection-color: {BG_WINDOW};
    min-height: 24px;
    font-size: 12px;
}}
QComboBox {{
    padding-right: 20px;
}}
QSpinBox[hasArrows="true"], QDoubleSpinBox[hasArrows="true"] {{
    padding-right: 18px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 17px;
    border-left: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    border-top-right-radius: {RADIUS_MD}px;
    background-color: {BG_SURFACE};
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 17px;
    border-left: 1px solid {BORDER};
    border-bottom-right-radius: {RADIUS_MD}px;
    background-color: {BG_SURFACE};
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {PRIMARY_SOFT};
}}
QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {{
    background-color: {PRIMARY_TINT};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    {spin_up_rule}
}}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{
    {spin_up_dis_rule}
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    {spin_down_rule}
}}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{
    {spin_down_dis_rule}
}}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {BORDER_HOVER};
}}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1.5px solid {PRIMARY};
}}
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    background-color: {BG_MUTED};
    border-color: {BORDER};
    color: {TEXT_DISABLED};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 18px;
    border: none;
    background: transparent;
}}
QComboBox::down-arrow {{
    {chevron_rule}
    margin-right: 3px;
}}
QComboBox::down-arrow:disabled {{
    {chevron_dis_rule}
}}
QComboBox QAbstractItemView, QListView {{
    background-color: {BG_WINDOW};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_MD}px;
    padding: 2px;
    selection-background-color: {PRIMARY_TINT};
    selection-color: {PRIMARY_TEXT_DEEP};
    outline: none;
    font-size: 12px;
}}
QComboBox QAbstractItemView::item, QListView::item {{
    padding: 5px 8px;
    border-radius: {RADIUS_SM}px;
    color: {TEXT_PRIMARY};
}}
QComboBox QAbstractItemView::item:hover, QListView::item:hover {{
    background-color: {PRIMARY_SOFT};
    color: {TEXT_PRIMARY};
}}
QComboBox QAbstractItemView::item:selected, QListView::item:selected {{
    background-color: {PRIMARY_TINT};
    color: {PRIMARY_TEXT_DEEP};
}}
QSlider::groove:horizontal {{
    height: 6px;
    background: {BORDER_STRONG};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {PRIMARY};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {PRIMARY_SOLID};
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: {PRIMARY_HOVER};
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: {RADIUS_MD}px;
    background-color: {BG_WINDOW};
    top: -1px;
}}
QTabBar::tab {{
    background-color: {BG_SURFACE};
    color: {TEXT_MUTED};
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: {RADIUS_MD}px;
    border-top-right-radius: {RADIUS_MD}px;
    padding: 6px 12px;
    margin-right: 3px;
    font-size: 12px;
    font-weight: 500;
}}
QTabBar::tab:hover {{
    background-color: {BG_MUTED};
    color: {TEXT_PRIMARY};
}}
QTabBar::tab:selected {{
    background-color: {BG_WINDOW};
    color: {PRIMARY_TEXT};
    border-color: {BORDER};
    border-top: 2px solid {PRIMARY};
    font-weight: 600;
}}
QScrollArea#drawerScroll, QWidget#drawerViewport, QWidget#drawerTabBody,
QScrollArea#modeScroll, QWidget#modeViewport {{
    background-color: {BG_WINDOW};
}}
QSplitter::handle:vertical {{
    height: 7px;
    margin: 1px 40px;
    background-color: {BORDER};
    border-radius: 3px;
}}
QSplitter::handle:vertical:hover {{
    background-color: {PRIMARY_BORDER};
}}
QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px 1px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_STRONG};
    border-radius: 3px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: {BORDER_HOVER};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0px;
    background: transparent;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 1px 2px;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER_STRONG};
    border-radius: 3px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {BORDER_HOVER};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    width: 0px;
    background: transparent;
}}
QCheckBox {{
    spacing: 6px;
    color: {TEXT_PRIMARY};
    background-color: transparent;
    font-size: 12px;
}}
QCheckBox:disabled {{
    color: {TEXT_DISABLED};
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1.5px solid {BORDER_HOVER};
    border-radius: {RADIUS_SM}px;
    background-color: {BG_WINDOW};
}}
QCheckBox::indicator:hover {{
    border-color: {PRIMARY};
    background-color: {PRIMARY_SOFT};
}}
QCheckBox::indicator:checked {{
    background-color: {PRIMARY_SOLID};
    border: 1.5px solid {PRIMARY_HOVER};
    {check_rule}
}}
QCheckBox::indicator:checked:hover {{
    background-color: {PRIMARY_HOVER};
}}
QCheckBox::indicator:disabled {{
    background-color: {BG_MUTED};
    border-color: {BORDER};
}}
QToolTip {{
    background-color: {BG_WINDOW};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_SM}px;
    padding: 4px 8px;
    font-size: 11px;
}}
"""


def apply_theme(app: QApplication | None = None, window: QWidget | None = None) -> str:
    """Apply Fusion style, light palette, fallback fonts, and centralized QSS."""
    ensure_ui_fonts()
    pal = build_light_palette()
    qss = build_overlay_qss()
    if app is not None:
        app.setStyle("Fusion")
        app.setPalette(pal)
    if window is not None:
        window.setPalette(pal)
        window.setStyleSheet(qss)
    return qss
