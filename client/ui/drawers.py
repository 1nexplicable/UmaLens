"""Collapsible drawer tabs: manual state correction, deck/goal presets, and device/engine settings."""

from __future__ import annotations

from typing import Any, Iterable
import unicodedata

from PySide6.QtCore import (
    QAbstractProxyModel,
    QEvent,
    QItemSelectionModel,
    QModelIndex,
    QObject,
    QRect,
    QSortFilterProxyModel,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QFocusEvent, QKeyEvent, QStandardItem, QStandardItemModel, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from client.core.presets import (
    BLUE_FACTOR_PRESETS,
    BUILTIN_GOAL_TEMPLATES,
    DEFAULT_INHERITANCE_BLUE,
    MAX_INHERITANCE_BLUE_TOTAL,
    CourseCatalog,
    DeckPreset,
    DeckSlotPreset,
    PresetStore,
    SessionConfig,
    SupportCardCatalog,
    UmaCatalog,
    normalize_inheritance_blue,
)
from client.core.state_tracker import RunState
from client.ui.workers import EngineStatusResult
from client.ui import theme
from client.vision.formation_parser import CARD_TYPE_ID_TO_CN, CardThumbMatcher, FormationParseResult

STAT_SHORT_LABELS: tuple[str, ...] = ("速", "耐", "力", "根", "智")
CARD_TYPE_TAGS: dict[int, str] = {
    0: "速",
    1: "耐",
    2: "力",
    3: "根",
    4: "智",
    5: "友",
    6: "团",
}
CARD_TYPE_SEARCH_ALIASES: dict[int, str] = {
    0: "速 速度 speed",
    1: "耐 耐力 stamina",
    2: "力 力量 power",
    3: "根 根性 guts",
    4: "智 智力 wit wisdom",
    5: "友 友人 friend",
    6: "团 团队 group",
}
SEARCH_TEXT_ROLE: int = int(Qt.ItemDataRole.UserRole) + 1


def _norm_search(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def _format_card_display(cid: int, card: dict[str, Any]) -> str:
    t_tag = CARD_TYPE_TAGS.get(int(card.get("card_type", 0)), "?")
    full_name = str(card.get("cn_full_name") or "").strip()
    short_name = str(card.get("cn_name") or "").strip()
    if full_name:
        body = full_name
    elif short_name:
        prefix = f"[{t_tag}]"
        body = short_name[len(prefix) :].strip() if short_name.startswith(prefix) else short_name
    else:
        body = str(cid)
    return f"[{t_tag}] {body} ({cid})"


class _MultiKeywordFilterProxyModel(QSortFilterProxyModel):
    """Matches rows whose searchable text contains every whitespace-separated keyword."""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._tokens: list[str] = []

    def set_query(self, query: str) -> None:
        raw = _norm_search(query).strip()
        tokens = [tok for tok in raw.split() if tok]
        if hasattr(self, "beginFilterChange") and hasattr(self, "endFilterChange"):
            self.beginFilterChange()
            self._tokens = tokens
            self.endFilterChange(QSortFilterProxyModel.Direction.Rows)
        else:
            self._tokens = tokens
            self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        if not self._tokens:
            return True
        model = self.sourceModel()
        if model is None:
            return True
        idx = model.index(source_row, 0, source_parent)
        haystack = model.data(idx, SEARCH_TEXT_ROLE)
        if not haystack:
            haystack = _norm_search(str(model.data(idx, Qt.ItemDataRole.DisplayRole) or ""))
        return all(tok in haystack for tok in self._tokens)


class _NoWheelFilter(QObject):
    """Block mouse-wheel value edits on spinboxes/combos while letting parent QScrollArea scroll."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Wheel:
            event.ignore()
            return True
        return False


def _disable_wheel(widget: QWidget) -> None:
    """Disable accidental wheel scrolling changes on a single input widget."""
    widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    flt = _NoWheelFilter(widget)
    widget.installEventFilter(flt)
    widget._no_wheel_filter = flt  # type: ignore[attr-defined]


class SearchableComboBox(QComboBox):
    """Editable QComboBox with instant multi-keyword substring filtering and full QComboBox API."""

    def __init__(self, placeholder: str = "输入关键字搜索...", parent: QWidget | None = None):
        super().__init__(parent)
        _disable_wheel(self)
        self._source_model = QStandardItemModel(self)
        self.setModel(self._source_model)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setCompleter(None)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(10)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._proxy_model = _MultiKeywordFilterProxyModel(self)
        self._proxy_model.setSourceModel(self._source_model)

        self._completer = QCompleter(self._proxy_model, self)
        self._completer.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setMaxVisibleItems(12)

        popup = self._completer.popup()
        popup.setObjectName("searchCompleterPopup")
        popup.setStyleSheet(theme.search_popup_qss())

        le = self.lineEdit()
        if le is not None:
            le.setPlaceholderText(placeholder)
            le.setClearButtonEnabled(True)
            self._completer.setWidget(le)
            le.textEdited.connect(self._on_text_edited)
            le.installEventFilter(self)

        self._completer.activated[QModelIndex].connect(self._on_completer_activated)
        self.activated.connect(self._on_combo_activated)
        self._pending_source_row: int | None = None

    def add_searchable_item(
        self,
        display_text: str,
        user_data: Any,
        search_terms: Iterable[str] = (),
    ) -> None:
        item = QStandardItem(display_text)
        item.setData(user_data, Qt.ItemDataRole.UserRole)
        terms = [display_text, *(str(t) for t in search_terms if t)]
        item.setData(_norm_search(" ".join(terms)), SEARCH_TEXT_ROLE)
        item.setToolTip(display_text)
        self._source_model.appendRow(item)

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802
        super().setCurrentIndex(index)
        le = self.lineEdit()
        if le is not None and 0 <= index < self._source_model.rowCount():
            le.setText(self.itemText(index))
            le.setCursorPosition(0)
            self.setToolTip(self.itemText(index))

    def set_search_query(self, query: str, show_popup: bool = False) -> int:
        """Filter candidate items by whitespace-separated keywords and return match count."""
        self._proxy_model.set_query(query)
        le = self.lineEdit()
        if le is not None and le.text() != query:
            le.setText(query)
        count = self._proxy_model.rowCount()
        if show_popup:
            self._update_popup(count)
        return count

    def filtered_count(self) -> int:
        return self._proxy_model.rowCount()

    def filtered_items(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for row in range(self._proxy_model.rowCount()):
            p_idx = self._proxy_model.index(row, 0)
            s_idx = self._proxy_model.mapToSource(p_idx)
            if s_idx.isValid():
                out.append((self.itemText(s_idx.row()), self.itemData(s_idx.row())))
        return out

    def _map_to_source_row(self, index: QModelIndex) -> int:
        """Unwrap arbitrary proxy chains (e.g. QCompletionModel -> filter proxy -> source)."""
        cur = index
        while cur.isValid():
            model = cur.model()
            if model is self._source_model:
                return cur.row()
            if isinstance(model, QAbstractProxyModel):
                cur = model.mapToSource(cur)
            else:
                break
        return -1

    def select_first_match(self) -> bool:
        """Select the top matching item from the current filtered list."""
        if self._proxy_model.rowCount() <= 0:
            return False
        src_row = self._map_to_source_row(self._proxy_model.index(0, 0))
        if src_row < 0:
            return False
        self._apply_source_row(src_row)
        return True

    def _update_popup(self, match_count: int) -> None:
        popup = self._completer.popup()
        if match_count <= 0:
            popup.hide()
            return
        le = self.lineEdit()
        if le is None:
            return
        rect = QRect(0, 0, max(self.width(), 320), le.height())
        self._completer.complete(rect)

    def _on_text_edited(self, text: str) -> None:
        self._proxy_model.set_query(text)
        self._update_popup(self._proxy_model.rowCount())

    def _on_completer_activated(self, proxy_index: QModelIndex) -> None:
        src_row = self._map_to_source_row(proxy_index)
        if src_row >= 0:
            self._pending_source_row = src_row
            QTimer.singleShot(0, self._flush_pending_activation)

    def _flush_pending_activation(self) -> None:
        row = self._pending_source_row
        self._pending_source_row = None
        if row is not None:
            self._apply_source_row(row)

    def _on_combo_activated(self, row: int) -> None:
        if 0 <= row < self._source_model.rowCount():
            self._proxy_model.set_query("")
            le = self.lineEdit()
            if le is not None:
                le.setCursorPosition(0)
            self.setToolTip(self.itemText(row))

    def showPopup(self) -> None:  # noqa: N802
        self._completer.popup().hide()
        self._proxy_model.set_query("")
        view = self.view()
        if view is not None:
            view.setMinimumWidth(max(self.width(), 320))
        super().showPopup()

    def _apply_source_row(self, row: int) -> None:
        if 0 <= row < self._source_model.rowCount():
            self._proxy_model.set_query("")
            self.setCurrentIndex(row)
            self._completer.popup().hide()

    def _select_all_if_focused(self) -> None:
        le = self.lineEdit()
        if le is not None and self.hasFocus() and not self._completer.popup().isVisible():
            le.selectAll()

    def _restore_text_if_unfocused(self) -> None:
        if self._pending_source_row is not None:
            return
        le = self.lineEdit()
        if le is None:
            return
        popup = self._completer.popup()
        if self.hasFocus() or le.hasFocus() or popup.hasFocus() or popup.isVisible():
            return
        idx = self.currentIndex()
        if 0 <= idx < self._source_model.rowCount():
            canonical = self.itemText(idx)
            if le.text() != canonical:
                self._proxy_model.set_query("")
                le.setText(canonical)
                le.setCursorPosition(0)

    def _handle_search_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        popup = self._completer.popup()
        if key in (Qt.Key.Key_Down, Qt.Key.Key_Up) and popup.isVisible():
            model = popup.model()
            row_count = model.rowCount() if model is not None else 0
            if row_count > 0 and model is not None:
                selected = popup.selectedIndexes()
                if not selected:
                    target_row = 0 if key == Qt.Key.Key_Down else row_count - 1
                else:
                    delta = 1 if key == Qt.Key.Key_Down else -1
                    target_row = (selected[0].row() + delta) % row_count
                target_idx = model.index(target_row, 0)
                popup.setCurrentIndex(target_idx)
                sel_model = popup.selectionModel()
                if sel_model is not None:
                    sel_model.setCurrentIndex(
                        target_idx,
                        QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
                    )
                popup.scrollTo(target_idx)
                return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            cur_popup_idx = popup.currentIndex() if popup.isVisible() else QModelIndex()
            if cur_popup_idx.isValid():
                src_row = self._map_to_source_row(cur_popup_idx)
                if src_row >= 0:
                    self._apply_source_row(src_row)
                    return True
            if self.select_first_match():
                return True
            self._restore_text_if_unfocused()
            return True
        if key == Qt.Key.Key_Escape:
            popup.hide()
            self._proxy_model.set_query("")
            le = self.lineEdit()
            if le is not None and 0 <= self.currentIndex() < self._source_model.rowCount():
                le.setText(self.itemText(self.currentIndex()))
                le.setCursorPosition(0)
            return True
        return False

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusInEvent(event)
        if not self._completer.popup().isVisible():
            QTimer.singleShot(0, self._select_all_if_focused)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(event)
        QTimer.singleShot(0, self._restore_text_if_unfocused)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if self._handle_search_key(event):
            return
        super().keyPressEvent(event)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        le = self.lineEdit()
        if obj is le and le is not None:
            etype = event.type()
            if etype == QEvent.Type.FocusIn:
                QTimer.singleShot(0, self._select_all_if_focused)
            elif etype == QEvent.Type.FocusOut:
                QTimer.singleShot(0, self._restore_text_if_unfocused)
            elif etype == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
                if self._handle_search_key(event):
                    return True
        return super().eventFilter(obj, event)
MOOD_OPTIONS: tuple[tuple[int, str], ...] = (
    (5, "5 · 极佳"),
    (4, "4 · 良好"),
    (3, "3 · 普通"),
    (2, "2 · 不调"),
    (1, "1 · 极差"),
)
COMMON_STATUS_FLAGS: tuple[tuple[str, str], ...] = (
    ("charming", "爱娇"),
    ("practice_perfect", "擅长练习"),
    ("fast_learner", "聪颖"),
    ("hot_topic", "备受瞩目"),
    ("positive_thinking", "正向思考"),
    ("night_owl", "熬夜"),
    ("slacker", "偷懒癖"),
    ("practice_poor", "不擅长练习"),
    ("migraine", "偏头痛"),
    ("slow_metabolism", "发胖倾向"),
    ("skin_outbreak", "皮肤粗糙"),
)


def _wrap_scroll(inner: QWidget) -> QScrollArea:
    inner.setObjectName("drawerTabBody")
    scroll = QScrollArea()
    scroll.setObjectName("drawerScroll")
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.viewport().setObjectName("drawerViewport")
    scroll.setWidget(inner)
    return scroll


class _FocusWheelSpinBox(QSpinBox):
    """QSpinBox that only accepts mouse wheel when focused, letting parent scroll areas scroll freely."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class _FocusWheelDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that only accepts mouse wheel when focused, letting parent scroll areas scroll freely."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


def _compact_spin(min_val: int, max_val: int, val: int = 0) -> QSpinBox:
    sb = _FocusWheelSpinBox()
    sb.setRange(min_val, max_val)
    sb.setValue(val)
    small_range = (max_val - min_val) <= 10
    if small_range:
        sb.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        sb.setProperty("hasArrows", True)
        sb.setMinimumWidth(56)
    else:
        sb.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        sb.setMinimumWidth(46)
    sb.setAlignment(Qt.AlignmentFlag.AlignCenter)
    sb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    sb.setToolTip("点击聚焦后可用键盘或滚轮微调")
    return sb


def _compact_dspin(min_val: float, max_val: float, step: float, decimals: int, val: float) -> QDoubleSpinBox:
    sb = _FocusWheelDoubleSpinBox()
    sb.setRange(min_val, max_val)
    sb.setSingleStep(step)
    sb.setDecimals(decimals)
    sb.setValue(val)
    sb.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    sb.setAlignment(Qt.AlignmentFlag.AlignCenter)
    sb.setMinimumWidth(46)
    sb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    sb.setToolTip("点击聚焦后可用键盘或滚轮微调")
    return sb


class ManualCorrectionTab(QWidget):
    """Edit turn, 5 stats, Pt, energy, mood, fans, statuses, and facility levels."""

    apply_requested = Signal(dict)
    friend_state_changed = Signal(int, int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._loading_state = False
        root = QVBoxLayout(self)
        root.setContentsMargins(theme.SPACE_SM + 2, theme.SPACE_SM + 2, theme.SPACE_MD, theme.SPACE_SM + 2)
        root.setSpacing(theme.SPACE_SM)

        # Prominent top controls for friend card state (prevents Ryoka stage=0 mis-recommendations)
        friend_hdr = QLabel("友人状态（防凉花误判）")
        friend_hdr.setObjectName("sectionLabel")
        root.addWidget(friend_hdr)

        friend_row = QGridLayout()
        friend_row.setHorizontalSpacing(8)
        friend_row.setVerticalSpacing(4)
        self.friend_stage_combo = QComboBox()
        self.friend_stage_combo.addItem("未邂逅", 0)
        self.friend_stage_combo.addItem("已邂逅", 1)
        self.friend_stage_combo.addItem("外出已解锁", 2)
        _disable_wheel(self.friend_stage_combo)
        self.friend_step_spin = _compact_spin(0, 5, 0)
        self.friend_step_spin.setSuffix(" 次")
        friend_row.addWidget(QLabel("友人状态"), 0, 0)
        friend_row.addWidget(self.friend_stage_combo, 0, 1)
        friend_row.addWidget(QLabel("友人外出已用"), 0, 2)
        friend_row.addWidget(self.friend_step_spin, 0, 3)
        friend_row.setColumnStretch(1, 2)
        friend_row.setColumnStretch(3, 1)
        root.addLayout(friend_row)
        self.friend_stage_combo.currentIndexChanged.connect(self._on_friend_controls_changed)
        self.friend_step_spin.valueChanged.connect(self._on_friend_controls_changed)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        self.turn_spin = _compact_spin(0, 78, 0)
        self.pt_spin = _compact_spin(0, 9999, 120)
        self.energy_spin = _compact_spin(0, 120, 100)
        self.max_energy_spin = _compact_spin(100, 120, 100)
        self.fans_spin = _compact_spin(0, 9999999, 1)

        self.mood_combo = QComboBox()
        for mval, mlabel in MOOD_OPTIONS:
            self.mood_combo.addItem(mlabel, mval)
        self.mood_combo.setCurrentIndex(2)
        _disable_wheel(self.mood_combo)

        grid.addWidget(QLabel("回合 (0~78)"), 0, 0)
        grid.addWidget(self.turn_spin, 0, 1)
        grid.addWidget(QLabel("技能 Pt"), 0, 2)
        grid.addWidget(self.pt_spin, 0, 3)

        grid.addWidget(QLabel("体力 / 上限"), 1, 0)
        en_row = QHBoxLayout()
        en_row.setSpacing(4)
        en_row.addWidget(self.energy_spin, 1)
        en_row.addWidget(QLabel("/"))
        en_row.addWidget(self.max_energy_spin, 1)
        grid.addLayout(en_row, 1, 1)
        grid.addWidget(QLabel("干劲"), 1, 2)
        grid.addWidget(self.mood_combo, 1, 3)

        grid.addWidget(QLabel("粉丝数"), 2, 0)
        grid.addWidget(self.fans_spin, 2, 1, 1, 3)
        root.addLayout(grid)

        stats_hdr = QLabel("五维属性 & 训练设施等级 (Lv1~5)")
        stats_hdr.setObjectName("sectionLabel")
        root.addWidget(stats_hdr)

        stat_grid = QGridLayout()
        stat_grid.setSpacing(4)
        self.stat_spins: list[QSpinBox] = []
        self.facility_spins: list[QSpinBox] = []
        for idx, short_lbl in enumerate(STAT_SHORT_LABELS):
            hdr = QLabel(short_lbl)
            hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
            stat_grid.addWidget(hdr, 0, idx)
            s_spin = _compact_spin(0, 2200, 100)
            f_spin = _compact_spin(1, 5, 1)
            f_spin.setPrefix("Lv")
            self.stat_spins.append(s_spin)
            self.facility_spins.append(f_spin)
            stat_grid.addWidget(s_spin, 1, idx)
            stat_grid.addWidget(f_spin, 2, idx)
        root.addLayout(stat_grid)

        st_hdr = QLabel("状态标签")
        st_hdr.setObjectName("sectionLabel")
        root.addWidget(st_hdr)

        st_grid = QGridLayout()
        st_grid.setSpacing(4)
        self.status_checks: dict[str, QCheckBox] = {}
        for i, (key, cn_label) in enumerate(COMMON_STATUS_FLAGS):
            cb = QCheckBox(cn_label)
            self.status_checks[key] = cb
            st_grid.addWidget(cb, i // 3, i % 3)
        root.addLayout(st_grid)

        custom_row = QHBoxLayout()
        custom_row.addWidget(QLabel("附加状态:"))
        self.custom_status_edit = QLineEdit()
        self.custom_status_edit.setPlaceholderText("逗号分隔, 如 lucky_constitution")
        custom_row.addWidget(self.custom_status_edit, 1)
        root.addLayout(custom_row)

        self.apply_btn = QPushButton("应用纠偏并重算")
        self.apply_btn.setObjectName("primaryButton")
        self.apply_btn.clicked.connect(self._emit_apply)
        root.addWidget(self.apply_btn)
        root.addStretch(1)

    def set_scenario(self, scenario: str) -> None:
        """Hook for scenario-specific manual override controls."""
        _ = scenario

    def _on_friend_controls_changed(self) -> None:
        if self._loading_state:
            return
        stage = int(self.friend_stage_combo.currentData() or 0)
        step = int(self.friend_step_spin.value())
        if step > 0 and stage < 2:
            stage = 2
            self._loading_state = True
            idx_2 = self.friend_stage_combo.findData(2)
            if idx_2 >= 0:
                self.friend_stage_combo.setCurrentIndex(idx_2)
            self._loading_state = False
        self.friend_state_changed.emit(stage, step)

    def _emit_apply(self) -> None:
        self.apply_requested.emit(self.collect_overrides())

    def load_from_state(self, state: RunState) -> None:
        self._loading_state = True
        try:
            f_step = max(0, min(5, int(getattr(state, "friend_outing_step", 0))))
            f_stage = max(0, min(2, int(getattr(state, "friend_stage", 2 if getattr(state, "friend_outing_unlocked", False) else 0))))
            if f_step > 0 and f_stage < 2:
                f_stage = 2
            fs_idx = self.friend_stage_combo.findData(f_stage)
            if fs_idx >= 0:
                self.friend_stage_combo.setCurrentIndex(fs_idx)
            self.friend_step_spin.setValue(f_step)

            self.turn_spin.setValue(int(state.turn))
            self.pt_spin.setValue(int(state.skill_pt))
            self.max_energy_spin.setValue(max(100, min(120, int(state.max_energy))))
            self.energy_spin.setValue(max(0, min(120, int(state.energy))))
            self.fans_spin.setValue(max(0, int(state.fans)))

            mood_idx = self.mood_combo.findData(int(state.mood))
            if mood_idx >= 0:
                self.mood_combo.setCurrentIndex(mood_idx)

            for i in range(5):
                if i < len(state.stats):
                    self.stat_spins[i].setValue(max(0, min(2200, int(state.stats[i]))))
                if i < len(state.facility_levels):
                    self.facility_spins[i].setValue(max(1, min(5, int(state.facility_levels[i]))))

            known_keys = set(self.status_checks.keys())
            active_set = {str(s) for s in state.statuses}
            for key, cb in self.status_checks.items():
                cb.setChecked(key in active_set)
            extras = [s for s in state.statuses if s not in known_keys]
            self.custom_status_edit.setText(", ".join(extras))
        finally:
            self._loading_state = False

    def collect_overrides(self) -> dict[str, Any]:
        statuses = [k for k, cb in self.status_checks.items() if cb.isChecked()]
        extra_raw = self.custom_status_edit.text().strip()
        if extra_raw:
            for part in extra_raw.replace("，", ",").split(","):
                tok = part.strip()
                if tok and tok not in statuses:
                    statuses.append(tok)

        f_stage = int(self.friend_stage_combo.currentData() or 0)
        f_step = int(self.friend_step_spin.value())
        if f_step > 0 and f_stage < 2:
            f_stage = 2
        return {
            "turn": int(self.turn_spin.value()),
            "stats": [int(s.value()) for s in self.stat_spins],
            "skill_pt": int(self.pt_spin.value()),
            "energy": int(self.energy_spin.value()),
            "max_energy": int(self.max_energy_spin.value()),
            "mood": int(self.mood_combo.currentData() or 3),
            "fans": int(self.fans_spin.value()),
            "friend_stage": f_stage,
            "friend_outing_step": f_step,
            "friend_outing_unlocked": f_stage >= 2,
            "facility_levels": [int(f.value()) for f in self.facility_spins],
            "statuses": statuses,
        }


class DeckAndGoalTab(QWidget):
    """Configure goal templates/weights, course, uma, 6 SSR cards, and saved presets."""

    apply_requested = Signal(dict)
    read_formation_requested = Signal()

    def __init__(
        self,
        store: PresetStore,
        card_catalog: SupportCardCatalog | None = None,
        uma_catalog: UmaCatalog | None = None,
        course_catalog: CourseCatalog | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.store = store
        self.card_catalog = card_catalog or SupportCardCatalog.load()
        self.uma_catalog = uma_catalog or UmaCatalog.load()
        self.course_catalog = course_catalog or CourseCatalog.load()
        self._syncing_template = False
        self._pending_formation_crops: dict[int, tuple[Any, int]] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(theme.SPACE_SM + 2, theme.SPACE_SM + 2, theme.SPACE_MD, theme.SPACE_SM + 2)
        root.setSpacing(theme.SPACE_SM)

        # Saved Presets bar
        preset_hdr = QLabel("卡组预设管理")
        preset_hdr.setObjectName("sectionLabel")
        preset_hdr.setToolTip("保存的卡组与目标预设存储在本地 user_data/presets.json")
        root.addWidget(preset_hdr)

        p_row1 = QHBoxLayout()
        p_row1.setSpacing(4)
        self.preset_combo = QComboBox()
        self.preset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset_combo.setMinimumContentsLength(10)
        self.load_preset_btn = QPushButton("加载")
        self.load_preset_btn.setToolTip("将选中的预设载入下方表单（需再点击「应用卡组与目标并重算」生效）")
        self.delete_preset_btn = QPushButton("删除")
        self.delete_preset_btn.setObjectName("subtleDangerBtn")
        self.delete_preset_btn.setToolTip("删除当前选中的已保存预设（会弹窗二次确认）")
        p_row1.addWidget(self.preset_combo, 1)
        p_row1.addWidget(self.load_preset_btn)
        p_row1.addWidget(self.delete_preset_btn)
        root.addLayout(p_row1)

        p_row2 = QHBoxLayout()
        p_row2.setSpacing(4)
        self.preset_name_edit = QLineEdit()
        self.preset_name_edit.setPlaceholderText("输入新预设名称，例如 UAF速智中距离")
        self.save_preset_btn = QPushButton("保存预设")
        p_row2.addWidget(self.preset_name_edit, 1)
        p_row2.addWidget(self.save_preset_btn)
        root.addLayout(p_row2)

        # Goal & Course
        goal_hdr = QLabel("优化目标与大赛赛道")
        goal_hdr.setObjectName("sectionLabel")
        root.addWidget(goal_hdr)

        goal_grid = QGridLayout()
        goal_grid.setHorizontalSpacing(theme.SPACE_SM)
        goal_grid.setVerticalSpacing(6)
        self.goal_combo = QComboBox()
        for key, tpl in BUILTIN_GOAL_TEMPLATES.items():
            self.goal_combo.addItem(tpl.label, key)
        self.goal_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.goal_combo.setMinimumContentsLength(12)

        self.course_combo = QComboBox()
        self.course_combo.setEditable(True)
        self.course_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.course_combo.setMinimumContentsLength(10)
        for c in self.course_catalog.courses:
            self.course_combo.addItem(c)

        self.pt_weight_spin = _compact_dspin(0.0, 2.0, 0.05, 2, 0.45)
        self.pt_weight_spin.setToolTip("每 1 点技能 Pt 折算的评分权重（点击聚焦后可用滚轮微调）")

        self.allow_race_chk = QCheckBox("允许")
        self.allow_race_chk.setChecked(True)
        self.allow_race_chk.setToolTip("取消勾选可完全禁止 AI 建议参加非目标自主赛事")

        self.race_bias_spin = _compact_dspin(-300.0, 200.0, 1.0, 0, 10.0)
        self.race_bias_spin.setToolTip(
            "自主出赛偏置权重（推荐 +10 甜点权重）：\n"
            "• 模式B：+10 为甜点（约 5.2 场且不掉分），+15 偏强刷 Pt（约 9 场），0 为无偏置；\n"
            "• 模式A：评分尺度较大，+20~+60 温和提频；\n"
            "• 负值（如 -80 / -200）降低自主出赛频率。"
        )
        self.allow_race_chk.toggled.connect(self.race_bias_spin.setEnabled)

        pt_w_lbl = QLabel("Pt权重")
        pt_w_lbl.setToolTip("每 1 点技能 Pt 在综合评分中的权重系数")
        race_w_lbl = QLabel("出赛权重")
        race_w_lbl.setToolTip(self.race_bias_spin.toolTip())
        race_hint_lbl = QLabel("提示：自主出赛推荐 +10 甜点权重（模式B 约5.2场且不掉分，+15 偏强刷Pt，0 无偏置）")
        race_hint_lbl.setObjectName("mutedLabel")
        race_hint_lbl.setWordWrap(True)

        goal_grid.addWidget(QLabel("目标模板"), 0, 0)
        goal_grid.addWidget(self.goal_combo, 0, 1, 1, 3)
        goal_grid.addWidget(QLabel("目标赛道"), 1, 0)
        goal_grid.addWidget(self.course_combo, 1, 1)
        goal_grid.addWidget(pt_w_lbl, 1, 2)
        goal_grid.addWidget(self.pt_weight_spin, 1, 3)
        goal_grid.addWidget(QLabel("自主出赛"), 2, 0)
        goal_grid.addWidget(self.allow_race_chk, 2, 1)
        goal_grid.addWidget(race_w_lbl, 2, 2)
        goal_grid.addWidget(self.race_bias_spin, 2, 3)
        goal_grid.addWidget(race_hint_lbl, 3, 0, 1, 4)
        root.addLayout(goal_grid)

        # Collapsible Custom Target & Weights Section
        self.weights_toggle_btn = QPushButton("自定义属性目标与权重 ▼")
        self.weights_toggle_btn.setObjectName("collapsibleToggleBtn")
        self.weights_toggle_btn.setCheckable(True)
        self.weights_toggle_btn.setChecked(False)
        self.weights_toggle_btn.setToolTip("展开微调各属性的终局目标值，以及达标前/超阈后的每点分值权重")
        root.addWidget(self.weights_toggle_btn)

        self.weights_summary_lbl = QLabel("")
        self.weights_summary_lbl.setObjectName("mutedLabel")
        self.weights_summary_lbl.setWordWrap(True)
        root.addWidget(self.weights_summary_lbl)

        self.weights_container = QWidget()
        wc_lay = QVBoxLayout(self.weights_container)
        wc_lay.setContentsMargins(0, 2, 0, 2)
        wc_lay.setSpacing(theme.SPACE_XS)

        weights_help = QLabel("达标前：属性未到目标时每点分值；超阈：超过目标后每点分值（数值越大越优先堆该属性）")
        weights_help.setObjectName("mutedLabel")
        weights_help.setWordWrap(True)
        wc_lay.addWidget(weights_help)

        w_grid = QGridLayout()
        w_grid.setSpacing(4)
        w_grid.addWidget(QLabel(""), 0, 0)
        for idx, s in enumerate(STAT_SHORT_LABELS):
            lbl = QLabel(s)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            w_grid.addWidget(lbl, 0, idx + 1)

        lbl_target = QLabel("目标")
        lbl_target.setToolTip("各属性的终局目标数值")
        lbl_below = QLabel("达标前")
        lbl_below.setToolTip("属性低于目标值时，每提升 1 点的评分价值")
        lbl_above = QLabel("超阈")
        lbl_above.setToolTip("属性超过目标值后，每额外提升 1 点的评分价值（通常设为较低值避免溢出浪费）")
        w_grid.addWidget(lbl_target, 1, 0)
        w_grid.addWidget(lbl_below, 2, 0)
        w_grid.addWidget(lbl_above, 3, 0)
        w_grid.setColumnStretch(0, 0)
        for col in range(1, 6):
            w_grid.setColumnStretch(col, 1)

        self.target_spins: list[QSpinBox] = []
        self.below_spins: list[QDoubleSpinBox] = []
        self.above_spins: list[QDoubleSpinBox] = []
        for idx in range(5):
            ts = _compact_spin(300, 2200, 1200)
            bs = _compact_dspin(0.0, 3.0, 0.05, 2, 1.0)
            ab = _compact_dspin(0.0, 2.0, 0.05, 2, 0.2)
            ts.valueChanged.connect(self._update_weights_summary)
            self.target_spins.append(ts)
            self.below_spins.append(bs)
            self.above_spins.append(ab)
            w_grid.addWidget(ts, 1, idx + 1)
            w_grid.addWidget(bs, 2, idx + 1)
            w_grid.addWidget(ab, 3, idx + 1)
        wc_lay.addLayout(w_grid)
        self.weights_container.setVisible(False)
        root.addWidget(self.weights_container)
        self.weights_toggle_btn.toggled.connect(self._on_weights_toggled)
        self._update_weights_summary()

        # Uma & 6 SSR Deck
        uma_hdr_row = QHBoxLayout()
        uma_hdr_row.setSpacing(6)
        uma_hdr = QLabel("育成马娘与 6 张 SSR 支援卡")
        uma_hdr.setObjectName("sectionLabel")
        self.read_formation_btn = QPushButton("从编成信息读取")
        self.read_formation_btn.setObjectName("accentButton")
        self.read_formation_btn.setToolTip(
            "请在模拟器中打开「编成信息」界面后点击：自动识别马娘、星级、6张支援卡与破数；首次遇新卡会自动点开详情识别并永久记住"
        )
        uma_hdr_row.addWidget(uma_hdr)
        uma_hdr_row.addStretch(1)
        uma_hdr_row.addWidget(self.read_formation_btn)
        root.addLayout(uma_hdr_row)

        search_tip = QLabel("支持直接输入关键字搜索（如：小栗帽、速 黄金船、佐岳、30160）")
        search_tip.setObjectName("mutedLabel")
        search_tip.setWordWrap(True)
        root.addWidget(search_tip)

        self.formation_status_lbl = QLabel("")
        self.formation_status_lbl.setWordWrap(True)
        self.formation_status_lbl.setVisible(False)
        root.addWidget(self.formation_status_lbl)

        deck_grid = QGridLayout()
        deck_grid.setHorizontalSpacing(6)
        deck_grid.setVerticalSpacing(5)

        self.uma_combo = SearchableComboBox(placeholder="输入关键字搜索马娘 (名称/固有/ID)...")
        for uid, u in sorted(self.uma_catalog.umas.items()):
            cn_name = str(u.get("cn_name") or uid)
            uniq_skill = str(u.get("unique_skill_cn_name") or "")
            chara_id = str(u.get("chara_id") or "")
            self.uma_combo.add_searchable_item(
                f"{cn_name} ({uid})",
                int(uid),
                search_terms=(cn_name, uniq_skill, str(uid), chara_id),
            )
        self.uma_stars_spin = _compact_spin(1, 5, 3)
        self.uma_stars_spin.setSuffix("★")
        self.uma_stars_spin.setFixedWidth(74)
        self.uma_stars_spin.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        deck_grid.addWidget(QLabel("马娘"), 0, 0)
        deck_grid.addWidget(self.uma_combo, 0, 1)
        deck_grid.addWidget(self.uma_stars_spin, 0, 2)

        sorted_cards = sorted(
            self.card_catalog.cards.items(),
            key=lambda kv: (int(kv[1].get("card_type", 9)), int(kv[0])),
        )
        self.card_combos: list[SearchableComboBox] = []
        self.lb_combos: list[QComboBox] = []
        for slot in range(6):
            cb = SearchableComboBox(placeholder="输入关键字搜索支援卡 (名称/属性/ID)...")
            for cid, card in sorted_cards:
                ctype = int(card.get("card_type", 0))
                display = _format_card_display(int(cid), card)
                cb.add_searchable_item(
                    display,
                    int(cid),
                    search_terms=(
                        CARD_TYPE_SEARCH_ALIASES.get(ctype, ""),
                        str(card.get("cn_name") or ""),
                        str(card.get("cn_full_name") or ""),
                        str(cid),
                    ),
                )
            lb = QComboBox()
            lb.setFixedWidth(74)
            for v in (4, 3, 2, 1, 0):
                lb.addItem("满破" if v == 4 else f"{v}破", v)
            self.card_combos.append(cb)
            self.lb_combos.append(lb)
            cb.currentIndexChanged.connect(lambda _idx, c=cb: self._clear_card_highlight(c))
            deck_grid.addWidget(QLabel(f"卡{slot + 1}"), slot + 1, 0)
            deck_grid.addWidget(cb, slot + 1, 1)
            deck_grid.addWidget(lb, slot + 1, 2)
        deck_grid.setColumnStretch(1, 1)
        root.addLayout(deck_grid)

        # Parent Blue Factors (default assumption: 18 Power, clearly distinguished from observed values)
        blue_hdr_row = QHBoxLayout()
        blue_hdr_row.setSpacing(6)
        blue_hdr = QLabel("种马蓝因子（默认假设 18力，非实机识别）")
        blue_hdr.setObjectName("sectionLabel")
        blue_hdr.setToolTip("新会话默认假设为 [0,0,18,0,0]（18力），并非从画面识别的真实数值，请按实际种马修改。单项 0~18★，总和 ≤18★。")
        self.blue_total_lbl = QLabel("")
        self.blue_total_lbl.setObjectName("mutedLabel")
        self.blue_total_lbl.setToolTip("种马蓝因子总星数上限为 18★；超过 18★ 时会自动限幅。")
        blue_hdr_row.addWidget(blue_hdr, 1)
        blue_hdr_row.addWidget(self.blue_total_lbl)
        root.addLayout(blue_hdr_row)

        blue_grid = QGridLayout()
        blue_grid.setSpacing(4)
        self.blue_spins: list[QSpinBox] = []
        for idx, short_lbl in enumerate(STAT_SHORT_LABELS):
            hdr = QLabel(short_lbl)
            hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
            blue_grid.addWidget(hdr, 0, idx)
            bs = _compact_spin(0, MAX_INHERITANCE_BLUE_TOTAL, int(DEFAULT_INHERITANCE_BLUE[idx]))
            bs.setSuffix("★")
            bs.setToolTip(f"{short_lbl}蓝因子星数（0~18★，五项总和 ≤18★）")
            bs.valueChanged.connect(lambda val, i=idx: self._on_blue_spin_changed(i, val))
            self.blue_spins.append(bs)
            blue_grid.addWidget(bs, 1, idx)
            blue_grid.setColumnStretch(idx, 1)
        root.addLayout(blue_grid)

        blue_preset_row = QHBoxLayout()
        blue_preset_row.setSpacing(4)
        self.blue_preset_btns: dict[str, QPushButton] = {}
        for label, preset_vals in BLUE_FACTOR_PRESETS:
            btn = QPushButton(label)
            btn.setToolTip(f"快捷设为 {list(preset_vals)} ({sum(preset_vals)}★)")
            btn.clicked.connect(lambda _chk=False, vals=preset_vals: self.set_inheritance_blue(list(vals)))
            self.blue_preset_btns[label] = btn
            blue_preset_row.addWidget(btn)
        root.addLayout(blue_preset_row)
        self._update_blue_total_label()

        self.apply_btn = QPushButton("应用卡组与目标并重算")
        self.apply_btn.setObjectName("primaryButton")
        self.apply_btn.clicked.connect(self._emit_apply)
        root.addWidget(self.apply_btn)
        root.addStretch(1)

        # Disable mouse-wheel accidental edits on all combo boxes & spin boxes in this scrollable tab
        for combo in (
            self.preset_combo,
            self.goal_combo,
            self.course_combo,
            *self.lb_combos,
        ):
            _disable_wheel(combo)

        self.goal_combo.currentIndexChanged.connect(self._on_goal_template_changed)
        self.read_formation_btn.clicked.connect(self.read_formation_requested.emit)
        self.load_preset_btn.clicked.connect(self._on_load_preset_clicked)
        self.save_preset_btn.clicked.connect(self._on_save_preset_clicked)
        self.delete_preset_btn.clicked.connect(self._on_delete_preset_clicked)
        self.refresh_preset_list()

    def _on_weights_toggled(self, checked: bool) -> None:
        self.weights_container.setVisible(checked)
        self.weights_toggle_btn.setText(
            "自定义属性目标与权重 ▲" if checked else "自定义属性目标与权重 ▼"
        )

    def _update_weights_summary(self) -> None:
        parts = [f"{lbl}{spin.value()}" for lbl, spin in zip(STAT_SHORT_LABELS, self.target_spins)]
        self.weights_summary_lbl.setText(f"当前目标：{' · '.join(parts)}")

    def _on_blue_spin_changed(self, changed_idx: int, value: int) -> None:
        other_sum = sum(int(s.value()) for j, s in enumerate(self.blue_spins) if j != changed_idx)
        max_allowed = max(0, MAX_INHERITANCE_BLUE_TOTAL - other_sum)
        if value > max_allowed:
            sb = self.blue_spins[changed_idx]
            sb.blockSignals(True)
            sb.setValue(max_allowed)
            sb.blockSignals(False)
        self._update_blue_total_label()

    def set_inheritance_blue(self, values: list[int] | tuple[int, ...]) -> None:
        norm = normalize_inheritance_blue(values)
        for spin, val in zip(self.blue_spins, norm):
            spin.blockSignals(True)
            spin.setValue(int(val))
            spin.blockSignals(False)
        self._update_blue_total_label()

    def _update_blue_total_label(self) -> None:
        vals = tuple(int(s.value()) for s in self.blue_spins)
        total = sum(vals)
        if vals == DEFAULT_INHERITANCE_BLUE:
            self.blue_total_lbl.setText(f"总计 {total}/{MAX_INHERITANCE_BLUE_TOTAL}★ · 默认假设")
        else:
            self.blue_total_lbl.setText(f"总计 {total}/{MAX_INHERITANCE_BLUE_TOTAL}★ (≤{MAX_INHERITANCE_BLUE_TOTAL}★)")

    def _set_status_banner(self, text: str, *, warn: bool = False) -> None:
        self.formation_status_lbl.setObjectName("bannerWarn" if warn else "bannerInfo")
        self.formation_status_lbl.style().unpolish(self.formation_status_lbl)
        self.formation_status_lbl.style().polish(self.formation_status_lbl)
        self.formation_status_lbl.setText(text)
        self.formation_status_lbl.setVisible(True)

    def _on_goal_template_changed(self) -> None:
        if self._syncing_template:
            return
        key = str(self.goal_combo.currentData() or "cm_medium")
        tpl = BUILTIN_GOAL_TEMPLATES.get(key)
        if tpl is None:
            return
        for i in range(5):
            self.target_spins[i].setValue(int(tpl.stat_targets[i]))
            self.below_spins[i].setValue(float(tpl.weights_below_target[i]))
            self.above_spins[i].setValue(float(tpl.weights_above_target[i]))
        self.pt_weight_spin.setValue(float(tpl.skill_pt_weight))
        c_idx = self.course_combo.findText(tpl.default_course)
        if c_idx >= 0:
            self.course_combo.setCurrentIndex(c_idx)
        else:
            self.course_combo.setEditText(tpl.default_course)
        self._update_weights_summary()

    def refresh_preset_list(self, selected_name: str = "") -> None:
        presets = self.store.load_presets()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for name in sorted(presets.keys()):
            self.preset_combo.addItem(name, name)
        if selected_name:
            idx = self.preset_combo.findText(selected_name)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
        self.preset_combo.blockSignals(False)

    def _select_combo_by_data(self, combo: QComboBox, value: int | str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def load_from_config(self, cfg: SessionConfig) -> None:
        self._syncing_template = True
        try:
            self._select_combo_by_data(self.goal_combo, cfg.goal_key)
            goal = cfg.resolved_goal()
            targets = goal.get("stat_targets", [1650, 1150, 1250, 1100, 1200])
            below = goal.get("weights_below_target", [1.0, 1.0, 1.0, 1.0, 1.0])
            above = goal.get("weights_above_target", [0.2, 0.2, 0.2, 0.2, 0.2])
            for i in range(5):
                self.target_spins[i].setValue(int(targets[i]))
                self.below_spins[i].setValue(float(below[i]))
                self.above_spins[i].setValue(float(above[i]))
            self.pt_weight_spin.setValue(float(goal.get("skill_pt_weight", 0.45)))
            allow_race = bool(goal.get("allow_optional_race", True))
            race_bias = float(goal.get("optional_race_bias", 10.0))
            self.allow_race_chk.setChecked(allow_race)
            self.race_bias_spin.setValue(race_bias)
            self.race_bias_spin.setEnabled(allow_race)

            c_idx = self.course_combo.findText(cfg.course)
            if c_idx >= 0:
                self.course_combo.setCurrentIndex(c_idx)
            else:
                self.course_combo.setEditText(cfg.course)

            self._select_combo_by_data(self.uma_combo, int(cfg.uma_id))
            self.uma_stars_spin.setValue(int(cfg.uma_stars))
            self.set_inheritance_blue(getattr(cfg, "inheritance_blue", list(DEFAULT_INHERITANCE_BLUE)))

            for slot_idx in range(6):
                if slot_idx < len(cfg.deck):
                    self._select_combo_by_data(self.card_combos[slot_idx], int(cfg.deck[slot_idx].card_id))
                    self._select_combo_by_data(self.lb_combos[slot_idx], int(cfg.deck[slot_idx].lb))

            if cfg.active_preset_name:
                self.refresh_preset_list(cfg.active_preset_name)
                self.preset_name_edit.setText(cfg.active_preset_name)
        finally:
            self._syncing_template = False

    def collect_goal_config(self) -> dict[str, Any]:
        key = str(self.goal_combo.currentData() or "cm_medium")
        tpl = BUILTIN_GOAL_TEMPLATES.get(key, BUILTIN_GOAL_TEMPLATES["cm_medium"])
        return {
            "mode": tpl.mode,
            "stat_targets": [int(s.value()) for s in self.target_spins],
            "weights_below_target": [round(float(s.value()), 3) for s in self.below_spins],
            "weights_above_target": [round(float(s.value()), 3) for s in self.above_spins],
            "skill_pt_weight": round(float(self.pt_weight_spin.value()), 3),
            "allow_optional_race": bool(self.allow_race_chk.isChecked()),
            "optional_race_bias": round(float(self.race_bias_spin.value()), 2),
        }

    def collect_deck_and_uma(self) -> dict[str, Any]:
        deck_slots = [
            DeckSlotPreset(
                card_id=int(self.card_combos[i].currentData() or 30161),
                lb=int(self.lb_combos[i].currentData() if self.lb_combos[i].currentData() is not None else 4),
            )
            for i in range(6)
        ]
        return {
            "goal_key": str(self.goal_combo.currentData() or "cm_medium"),
            "custom_goal": self.collect_goal_config(),
            "course": self.course_combo.currentText().strip() or "东京 草 2400m",
            "uma_id": int(self.uma_combo.currentData() or 100601),
            "uma_stars": int(self.uma_stars_spin.value()),
            "inheritance_blue": normalize_inheritance_blue([int(s.value()) for s in self.blue_spins]),
            "cards": [d.to_dict() for d in deck_slots],
            "deck_slots": deck_slots,
        }

    def save_named_preset(self, name: str, scenario: str = "uaf") -> DeckPreset:
        clean = name.strip() or "自定义预设"
        info = self.collect_deck_and_uma()
        preset = DeckPreset(
            name=clean,
            scenario=scenario,
            cards=info["deck_slots"],
            goal_key=info["goal_key"],
            course=info["course"],
            uma_id=info["uma_id"],
            uma_stars=info["uma_stars"],
            inheritance_blue=info["inheritance_blue"],
        )
        self.store.save_preset(preset)
        self.refresh_preset_list(clean)
        self.preset_name_edit.setText(clean)
        return preset

    def load_named_preset(self, name: str) -> DeckPreset | None:
        presets = self.store.load_presets()
        preset = presets.get(name)
        if preset is None:
            return None
        tmp_cfg = SessionConfig(
            scenario=preset.scenario,
            goal_key=preset.goal_key,
            custom_goal=None,
            course=preset.course,
            uma_id=preset.uma_id,
            uma_stars=preset.uma_stars,
            inheritance_blue=list(preset.inheritance_blue),
            deck=list(preset.cards),
            active_preset_name=preset.name,
        )
        self.load_from_config(tmp_cfg)
        return preset

    def delete_named_preset(self, name: str) -> bool:
        ok = self.store.delete_preset(name)
        self.refresh_preset_list()
        return ok

    def _on_save_preset_clicked(self) -> None:
        name = self.preset_name_edit.text().strip() or self.preset_combo.currentText().strip() or "我的预设"
        self.save_named_preset(name)
        self._set_status_banner(f"已保存预设「{name}」。", warn=False)

    def _on_load_preset_clicked(self) -> None:
        name = self.preset_combo.currentText().strip()
        if name and self.load_named_preset(name) is not None:
            self._set_status_banner(
                f"已载入预设「{name}」，确认后点击下方「应用卡组与目标并重算」生效。",
                warn=False,
            )

    def _on_delete_preset_clicked(self) -> None:
        name = self.preset_combo.currentText().strip()
        if not name:
            return
        reply = QMessageBox.question(
            self,
            "确认删除预设",
            f"确定要删除已保存的预设「{name}」吗？\n删除后无法撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes and self.delete_named_preset(name):
            self._set_status_banner(f"已删除预设「{name}」。", warn=False)

    def _set_card_highlight(self, combo: QComboBox, warn: bool) -> None:
        if warn:
            combo.setStyleSheet(theme.combo_warning_style())
        else:
            combo.setStyleSheet("")

    def _clear_card_highlight(self, combo: QComboBox) -> None:
        if combo.styleSheet():
            combo.setStyleSheet("")

    def apply_formation_result(self, result: FormationParseResult) -> dict[str, Any]:
        """Apply recognized Uma, stars, 6 support cards, and LBs from '编成信息' to UI selectors."""
        self._pending_formation_crops.clear()
        for cb in self.card_combos:
            self._set_card_highlight(cb, False)

        if not result.is_formation_page:
            self.formation_status_lbl.setObjectName("bannerWarn")
            self.formation_status_lbl.style().unpolish(self.formation_status_lbl)
            self.formation_status_lbl.style().polish(self.formation_status_lbl)
            self.formation_status_lbl.setText(result.message or "未检测到「编成信息」界面。")
            self.formation_status_lbl.setVisible(True)
            return {"applied": False}

        if result.uma_id is not None:
            self._select_combo_by_data(self.uma_combo, int(result.uma_id))
            if result.uma_stars is not None:
                self.uma_stars_spin.setValue(max(1, min(5, int(result.uma_stars))))

        unmatched_notes: list[str] = []
        for slot in result.cards[:6]:
            idx = int(slot.slot_index)
            if not (0 <= idx < 6):
                continue
            if slot.matched_card_id is not None or slot.level is not None:
                self._select_combo_by_data(self.lb_combos[idx], int(slot.lb))
            if slot.art_crop is not None:
                self._pending_formation_crops[idx] = (slot.art_crop.copy(), int(slot.card_type_id))

            if slot.matched_card_id is not None:
                self._select_combo_by_data(self.card_combos[idx], int(slot.matched_card_id))
                self._set_card_highlight(self.card_combos[idx], False)
            else:
                self._set_card_highlight(self.card_combos[idx], True)
                t_cn = CARD_TYPE_ID_TO_CN.get(int(slot.card_type_id), "?")
                lb_cn = "满破" if int(slot.lb) >= 4 else f"{int(slot.lb)}破"
                lv_part = f" Lv{slot.level}" if slot.level else ""
                self.card_combos[idx].setToolTip(
                    f"待确认：识别为 [{t_cn}] {lb_cn}{lv_part}，请直接输入关键字选择正确支援卡，点击应用后将自动记住"
                )
                unmatched_notes.append(f"卡{idx + 1}[{t_cn}·{lb_cn}]")

        uma_txt = result.uma_cn_name or result.uma_name_raw or "未识别马娘"
        stars_txt = f"{result.uma_stars}★" if result.uma_stars else ""
        matched_n = result.matched_card_count
        if not unmatched_notes:
            msg = f"已从编成信息读取：{uma_txt} ({stars_txt})，{matched_n}/6 张卡已自动匹配（如有差错可直接修改后点击应用）。"
            self.formation_status_lbl.setObjectName("bannerInfo")
        else:
            msg = (
                f"已读取：{uma_txt} ({stars_txt})，已匹配 {matched_n}/6 张卡；"
                f"橙色槽位待确认：{'、'.join(unmatched_notes)}（选定并点「应用」后自动记住，下次0点击秒认）。"
            )
            self.formation_status_lbl.setObjectName("bannerWarn")
        self.formation_status_lbl.style().unpolish(self.formation_status_lbl)
        self.formation_status_lbl.style().polish(self.formation_status_lbl)
        self.formation_status_lbl.setText(msg)
        self.formation_status_lbl.setVisible(True)
        return {
            "applied": True,
            "matched_cards": matched_n,
            "unmatched_notes": unmatched_notes,
            "message": msg,
        }

    def learn_pending_formation_thumbs(self, thumb_matcher: CardThumbMatcher | None = None) -> int:
        """Persist confirmed/corrected support card thumbnails into ``user_data/card_thumbs/``."""
        if not self._pending_formation_crops:
            return 0
        matcher = thumb_matcher if thumb_matcher is not None else CardThumbMatcher()
        learned = 0
        for idx, (crop_rgb, detected_type_id) in list(self._pending_formation_crops.items()):
            if not (0 <= idx < len(self.card_combos)):
                continue
            cid = self.card_combos[idx].currentData()
            if cid is None:
                continue
            card_meta = self.card_catalog.get(int(cid)) or {}
            ctype = int(card_meta.get("card_type", detected_type_id))
            cname = str(card_meta.get("cn_full_name") or card_meta.get("cn_name") or cid)
            if matcher.register(int(cid), crop_rgb, card_type_id=ctype, cn_name=cname) is not None:
                learned += 1
            self._set_card_highlight(self.card_combos[idx], False)
        self._pending_formation_crops.clear()
        return learned

    def _emit_apply(self) -> None:
        learned = self.learn_pending_formation_thumbs()
        if learned > 0 and self.formation_status_lbl.isVisible():
            self.formation_status_lbl.setObjectName("bannerInfo")
            self.formation_status_lbl.style().unpolish(self.formation_status_lbl)
            self.formation_status_lbl.style().polish(self.formation_status_lbl)
            self.formation_status_lbl.setText(f"已应用卡组并记住 {learned} 张支援卡图指纹，下次读取编成信息可 0 点击自动识别。")
        data = self.collect_deck_and_uma()
        data["active_preset_name"] = self.preset_name_edit.text().strip() or self.preset_combo.currentText().strip()
        self.apply_requested.emit(data)


class DeviceAndEngineTab(QWidget):
    """Configure capture backend override, scan mode, engine/model paths, and restart."""

    settings_changed = Signal(dict)
    restart_engine_requested = Signal(dict)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._last_emitted_settings: dict[str, Any] | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(theme.SPACE_SM + 2, theme.SPACE_SM + 2, theme.SPACE_MD, theme.SPACE_SM + 2)
        root.setSpacing(theme.SPACE_SM)

        cap_hdr = QLabel("截图与扫描策略")
        cap_hdr.setObjectName("sectionLabel")
        root.addWidget(cap_hdr)

        cap_grid = QGridLayout()
        cap_grid.setSpacing(6)
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("auto · 自动泛用快捕 (推荐)", "auto")
        self.backend_combo.addItem("wgc · Windows 硬件抓窗 (WGC 通用)", "wgc")
        self.backend_combo.addItem("ldopengl · 雷电原生 OpenGL 快捕", "ldopengl")
        self.backend_combo.addItem("mumu_ipc · MuMu 原生 IPC 快捕", "mumu_ipc")
        self.backend_combo.addItem("ldplayer · Win32 窗口抓帧 (GDI 兼容)", "ldplayer")
        self.backend_combo.addItem("adb · 高速 ADB 截图 (全兼容保底)", "adb")
        _disable_wheel(self.backend_combo)

        self.scan_mode_combo = QComboBox()
        self.scan_mode_combo.addItem("一键自动切 5 Tab 扫描", "auto_5tab")
        self.scan_mode_combo.addItem("手动单帧只读识别 (零点击)", "single_frame")
        _disable_wheel(self.scan_mode_combo)

        cap_grid.addWidget(QLabel("捕获后端"), 0, 0)
        cap_grid.addWidget(self.backend_combo, 0, 1)
        cap_grid.addWidget(QLabel("扫描模式"), 1, 0)
        cap_grid.addWidget(self.scan_mode_combo, 1, 1)
        cap_grid.setColumnStretch(1, 1)
        root.addLayout(cap_grid)

        self.use_core_vision_cb = QCheckBox("启用轻量视觉模型（推荐，缺失时自动回退）")
        self.use_core_vision_cb.setToolTip("使用本地轻量视觉网络加速识别头像与数字；模型缺失时自动回退至传统 OCR")
        self.use_core_vision_cb.setChecked(True)
        root.addWidget(self.use_core_vision_cb)

        vision_hdr = QLabel("运行状态摘要")
        vision_hdr.setObjectName("sectionLabel")
        root.addWidget(vision_hdr)

        self.vision_status_card = QFrame()
        self.vision_status_card.setObjectName("statusCard")
        vision_card_layout = QVBoxLayout(self.vision_status_card)
        vision_card_layout.setContentsMargins(theme.SPACE_SM + 2, theme.SPACE_SM, theme.SPACE_SM + 2, theme.SPACE_SM)
        vision_card_layout.setSpacing(4)
        self.vision_summary_label = QLabel("视觉识别：等待检测")
        self.vision_summary_label.setObjectName("summaryStatusLabel")
        self.vision_summary_label.setWordWrap(True)
        self.engine_summary_label = QLabel("推理引擎：等待连接...")
        self.engine_summary_label.setObjectName("mutedLabel")
        self.engine_summary_label.setWordWrap(True)
        vision_card_layout.addWidget(self.vision_summary_label)
        vision_card_layout.addWidget(self.engine_summary_label)
        root.addWidget(self.vision_status_card)

        eng_hdr = QLabel("本地推理引擎与模型路径")
        eng_hdr.setObjectName("sectionLabel")
        root.addWidget(eng_hdr)

        eng_grid = QGridLayout()
        eng_grid.setSpacing(6)
        self.exe_edit = QLineEdit()
        self.exe_edit.setPlaceholderText("留空自动探测 uma_engine.exe")
        self.exe_edit.setMinimumWidth(80)
        self.exe_browse_btn = QPushButton("浏览")
        self.exe_browse_btn.setFixedWidth(56)

        self.model_high_edit = QLineEdit()
        self.model_high_edit.setPlaceholderText("留空自动加载内置 FP16 模型（可手动覆盖）")
        self.model_high_edit.setMinimumWidth(80)
        self.model_high_browse_btn = QPushButton("浏览")
        self.model_high_browse_btn.setFixedWidth(56)

        self.model_bal_edit = QLineEdit()
        self.model_bal_edit.setPlaceholderText("留空自动加载内置 INT8 模型（可手动覆盖）")
        self.model_bal_edit.setMinimumWidth(80)
        self.model_bal_browse_btn = QPushButton("浏览")
        self.model_bal_browse_btn.setFixedWidth(56)

        eng_grid.addWidget(QLabel("引擎路径"), 0, 0)
        eng_grid.addWidget(self.exe_edit, 0, 1)
        eng_grid.addWidget(self.exe_browse_btn, 0, 2)

        eng_grid.addWidget(QLabel("FP16 模型"), 1, 0)
        eng_grid.addWidget(self.model_high_edit, 1, 1)
        eng_grid.addWidget(self.model_high_browse_btn, 1, 2)

        eng_grid.addWidget(QLabel("INT8 模型"), 2, 0)
        eng_grid.addWidget(self.model_bal_edit, 2, 1)
        eng_grid.addWidget(self.model_bal_browse_btn, 2, 2)
        eng_grid.setColumnStretch(1, 1)
        root.addLayout(eng_grid)

        autosave_tip = QLabel("以上设置修改后会自动保存；修改引擎或模型路径后请点击下方按钮重启生效。")
        autosave_tip.setObjectName("mutedLabel")
        autosave_tip.setWordWrap(True)
        root.addWidget(autosave_tip)

        self.restart_btn = QPushButton("应用并重启引擎")
        self.restart_btn.setObjectName("primaryButton")
        root.addWidget(self.restart_btn)

        # Collapsible Advanced / Diagnostics Panel (hides raw debug details by default)
        self.advanced_toggle_btn = QPushButton("高级与诊断 ▼")
        self.advanced_toggle_btn.setObjectName("collapsibleToggleBtn")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.setChecked(False)
        self.advanced_toggle_btn.setToolTip("查看底层视觉模型状态、引擎硬件诊断信息及缓存维护操作")
        root.addWidget(self.advanced_toggle_btn)

        self.advanced_panel = QFrame()
        self.advanced_panel.setObjectName("statusCard")
        adv_lay = QVBoxLayout(self.advanced_panel)
        adv_lay.setContentsMargins(theme.SPACE_SM + 2, theme.SPACE_SM, theme.SPACE_SM + 2, theme.SPACE_SM)
        adv_lay.setSpacing(6)

        self.vision_status_label = QLabel("SlotNet: -- · DigitNet: -- · Embedder: --\n捕获后端: -- · 触控后端: --")
        self.vision_status_label.setObjectName("mutedLabel")
        self.vision_status_label.setWordWrap(True)
        adv_lay.addWidget(self.vision_status_label)

        self.diag_label = QLabel("引擎诊断：等待连接...")
        self.diag_label.setObjectName("mutedLabel")
        self.diag_label.setWordWrap(True)
        adv_lay.addWidget(self.diag_label)

        adv_btn_row = QHBoxLayout()
        adv_btn_row.addStretch(1)
        self.cleanup_npc_btn = QPushButton("清理旧 NPC 缓存")
        self.cleanup_npc_btn.setToolTip("清除旧版遗留的非支援卡头像缓存，提升识别准确度")
        adv_btn_row.addWidget(self.cleanup_npc_btn)
        adv_lay.addLayout(adv_btn_row)

        self.advanced_panel.setVisible(False)
        root.addWidget(self.advanced_panel)
        root.addStretch(1)

        self.advanced_toggle_btn.toggled.connect(self._on_advanced_toggled)
        self.exe_browse_btn.clicked.connect(lambda: self._browse(self.exe_edit, "Executable (*.exe);;All Files (*)"))
        self.model_high_browse_btn.clicked.connect(lambda: self._browse(self.model_high_edit, "ONNX (*.onnx);;All Files (*)"))
        self.model_bal_browse_btn.clicked.connect(lambda: self._browse(self.model_bal_edit, "ONNX (*.onnx);;All Files (*)"))
        self.backend_combo.currentIndexChanged.connect(self._emit_settings_if_changed)
        self.scan_mode_combo.currentIndexChanged.connect(self._emit_settings_if_changed)
        self.use_core_vision_cb.toggled.connect(lambda _chk: self._emit_settings_if_changed())
        self.exe_edit.editingFinished.connect(self._emit_settings_if_changed)
        self.model_high_edit.editingFinished.connect(self._emit_settings_if_changed)
        self.model_bal_edit.editingFinished.connect(self._emit_settings_if_changed)
        self.restart_btn.clicked.connect(lambda: self.restart_engine_requested.emit(self.collect_settings()))
        self.cleanup_npc_btn.clicked.connect(self._on_cleanup_npc_clicked)
        self._last_emitted_settings = self.collect_settings()

    def _on_advanced_toggled(self, checked: bool) -> None:
        self.advanced_panel.setVisible(checked)
        self.advanced_toggle_btn.setText("高级与诊断 ▲" if checked else "高级与诊断 ▼")

    def _emit_settings_if_changed(self) -> None:
        current = self.collect_settings()
        if current == self._last_emitted_settings:
            return
        self._last_emitted_settings = dict(current)
        self.settings_changed.emit(current)

    def _on_cleanup_npc_clicked(self) -> None:
        from client.vision.core.portrait_embed import cleanup_legacy_npc_portraits

        stats = cleanup_legacy_npc_portraits()
        self.diag_label.setText(
            f"已清理旧 NPC 缓存：删除 {stats['removed_files']} 个文件 / {stats['removed_index_entries']} 条索引。"
        )

    def _browse(self, target: QLineEdit, file_filter: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择文件", target.text().strip() or "", file_filter)
        if path:
            target.setText(path)
            self._emit_settings_if_changed()

    def load_from_config(self, cfg: SessionConfig) -> None:
        for combo, val in ((self.backend_combo, cfg.capture_backend), (self.scan_mode_combo, cfg.scan_mode)):
            combo.blockSignals(True)
            idx = combo.findData(val)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.blockSignals(False)
        self.use_core_vision_cb.blockSignals(True)
        self.use_core_vision_cb.setChecked(bool(getattr(cfg, "use_core_vision", True)))
        self.use_core_vision_cb.blockSignals(False)
        self.exe_edit.setText(cfg.engine_executable)
        self.model_high_edit.setText(cfg.model_high)
        self.model_balanced_text(cfg.model_balanced)
        self._last_emitted_settings = self.collect_settings()

    def model_balanced_text(self, val: str) -> None:
        self.model_bal_edit.setText(val)

    def collect_settings(self) -> dict[str, Any]:
        return {
            "capture_backend": str(self.backend_combo.currentData() or "auto"),
            "scan_mode": str(self.scan_mode_combo.currentData() or "auto_5tab"),
            "use_core_vision": bool(self.use_core_vision_cb.isChecked()),
            "engine_executable": self.exe_edit.text().strip(),
            "model_high": self.model_high_edit.text().strip(),
            "model_balanced": self.model_bal_edit.text().strip(),
        }

    def set_vision_backend_status(
        self,
        vision_status: dict[str, Any] | None,
        backends_text: str = "捕: -- · 触: --",
        *,
        use_core_vision: bool = True,
    ) -> None:
        """Display concise user-facing vision summary and store detailed diagnostics in Advanced."""
        if not use_core_vision:
            line1 = "视觉模式: 已停用 v2.2（使用 Legacy RapidOCR）"
            summary = "视觉识别：传统模式（已停用轻量视觉模型）"
        elif vision_status:
            flags = [
                bool(vision_status.get("slot_net_ready")),
                bool(vision_status.get("digit_net_ready")),
                bool(vision_status.get("embedder_ready")),
            ]
            s_ok = "就绪" if flags[0] else "回退"
            d_ok = "就绪" if flags[1] else "回退"
            e_ok = "就绪" if flags[2] else "回退"
            mode = str(vision_status.get("mode_label") or "")
            line1 = f"SlotNet: {s_ok} · DigitNet: {d_ok} · Embedder: {e_ok}" + (f" ({mode})" if mode else "")
            fallback_n = sum(1 for ok in flags if not ok)
            if fallback_n == 0:
                summary = "视觉识别：正常（轻量模型全就绪）"
            elif fallback_n < 3:
                summary = f"视觉识别：部分降级（{fallback_n} 项回退至传统识别）"
            else:
                summary = "视觉识别：传统回退模式（轻量模型未就绪）"
        else:
            line1 = "SlotNet: -- · DigitNet: -- · Embedder: --"
            summary = "视觉识别：等待检测"
        detailed = f"{line1}\n{backends_text}"
        self.vision_status_label.setText(detailed)
        self.vision_summary_label.setText(summary)
        self.vision_summary_label.setToolTip(detailed)

    def set_engine_diagnostics(self, status_res: EngineStatusResult) -> None:
        if status_res.status != "ok" or not status_res.health:
            detail = f"引擎未就绪 ({status_res.status}): {status_res.error}"
            self.diag_label.setText(detail)
            status_cn = "未配置引擎路径" if status_res.status == "missing_exe" else "引擎离线"
            self.engine_summary_label.setText(f"推理引擎：{status_cn}")
            self.engine_summary_label.setToolTip(detail)
            return
        h = status_res.health
        hw = h.get("hardware", {})
        models = h.get("models", {})
        gpu = hw.get("gpu_name") or "CPU"
        vram = hw.get("dedicated_vram_mb", 0)
        def _fmt_pair(hi: bool, bal: bool) -> str:
            parts = []
            if hi:
                parts.append("FP16")
            if bal:
                parts.append("INT8")
            return "+".join(parts) if parts else "未加载"

        uaf_str = _fmt_pair(bool(models.get("uaf_high_ready")), bool(models.get("uaf_balanced_ready")))
        lines = [
            f"地址: {status_res.base_url} · 协议 v{h.get('protocol_version', '?')}",
            f"档位: {h.get('active_profile')} · 线程: {h.get('worker_threads')}/{h.get('hardware_threads')} · 硬件: {gpu} ({vram}MB)",
            f"后端: {h.get('onnx_backend', 'none')} | UAF={uaf_str}",
        ]
        detail = "\n".join(lines)
        self.diag_label.setText(detail)
        prof = str(h.get("active_profile") or "auto")
        backend = str(h.get("onnx_backend") or "")
        hw_short = gpu.replace("NVIDIA GeForce ", "") if "DirectML" in backend else "CPU"
        model_brief = f"UAF:{uaf_str}"
        self.engine_summary_label.setText(f"推理引擎：运行正常（{prof} · {hw_short} · {model_brief}）")
        self.engine_summary_label.setToolTip(detail)


class SideDrawerTabs(QTabWidget):
    """Scrollable 3-tab drawer hosting manual overrides, deck presets, and engine settings."""

    def __init__(
        self,
        store: PresetStore,
        card_catalog: SupportCardCatalog | None = None,
        uma_catalog: UmaCatalog | None = None,
        course_catalog: CourseCatalog | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.manual_tab = ManualCorrectionTab()
        self.deck_tab = DeckAndGoalTab(
            store=store,
            card_catalog=card_catalog,
            uma_catalog=uma_catalog,
            course_catalog=course_catalog,
        )
        self.settings_tab = DeviceAndEngineTab()

        self.addTab(_wrap_scroll(self.manual_tab), "手动纠偏")
        self.addTab(_wrap_scroll(self.deck_tab), "卡组与目标")
        self.addTab(_wrap_scroll(self.settings_tab), "设备与引擎")
