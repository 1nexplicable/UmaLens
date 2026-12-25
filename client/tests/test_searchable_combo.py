"""Headless PySide6 regression tests for SearchableComboBox completer proxy unwrapping."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QVBoxLayout, QWidget

from client.ui.drawers import SearchableComboBox


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_combo_host() -> tuple[QWidget, SearchableComboBox, QLineEdit]:
    _get_app()
    host = QWidget()
    layout = QVBoxLayout(host)
    combo = SearchableComboBox(placeholder="输入关键字")
    other = QLineEdit()
    layout.addWidget(combo)
    layout.addWidget(other)

    combo.add_searchable_item("默认马娘 (100101)", 100101, ("default", "100101"))
    combo.add_searchable_item('[Universe-Naut]新宇宙 (110501)', 110501, ("新宇宙", "110501"))
    combo.add_searchable_item('[Like "ZEER"]新宇宙 (110502)', 110502, ("新宇宙", "110502"))
    combo.setCurrentIndex(0)
    host.show()
    host.activateWindow()
    _get_app().processEvents()
    return (host, combo, other)


def _type_query(combo: SearchableComboBox, query: str) -> None:
    le = combo.lineEdit()
    assert le is not None
    le.setFocus()
    _get_app().processEvents()
    le.selectAll()
    QTest.keyClicks(le, query)
    _get_app().processEvents()


def test_searchable_combo_mouse_click_second_popup_item() -> None:
    host, combo, _other = _make_combo_host()
    changed: list[int] = []
    combo.currentIndexChanged.connect(changed.append)
    try:
        _type_query(combo, "11050")
        popup = combo._completer.popup()
        assert popup.isVisible()
        model = popup.model()
        assert model.rowCount() == 2

        idx_second = model.index(1, 0)
        rect = popup.visualRect(idx_second)
        QTest.mouseClick(popup.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        QTest.qWait(30)
        _get_app().processEvents()

        assert combo.currentIndex() == 2
        assert combo.currentData() == 110502
        assert combo.lineEdit().text() == '[Like "ZEER"]新宇宙 (110502)'
        assert combo.filtered_count() == 3
        assert not popup.isVisible()
        assert changed == [2]
    finally:
        host.close()


def test_searchable_combo_click_already_selected_item_restores_canonical_text() -> None:
    host, combo, _other = _make_combo_host()
    try:
        combo.setCurrentIndex(1)
        _get_app().processEvents()
        _type_query(combo, "11050")
        popup = combo._completer.popup()
        assert popup.isVisible()

        idx_first = popup.model().index(0, 0)
        rect = popup.visualRect(idx_first)
        QTest.mouseClick(popup.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
        QTest.qWait(30)
        _get_app().processEvents()

        assert combo.currentIndex() == 1
        assert combo.currentData() == 110501
        assert combo.lineEdit().text() == "[Universe-Naut]新宇宙 (110501)"
        assert not popup.isVisible()
    finally:
        host.close()


def test_searchable_combo_arrow_down_and_return_selects_second_item() -> None:
    for target_kind in ("combo", "popup"):
        host, combo, _other = _make_combo_host()
        changed: list[int] = []
        combo.currentIndexChanged.connect(changed.append)
        try:
            _type_query(combo, "11050")
            popup = combo._completer.popup()
            assert popup.isVisible()
            le = combo.lineEdit()
            assert le is not None
            key_target = combo if target_kind == "combo" else popup

            QTest.keyClick(key_target, Qt.Key.Key_Down)
            QTest.keyClick(key_target, Qt.Key.Key_Down)
            _get_app().processEvents()
            assert popup.currentIndex().row() == 1
            assert combo.currentIndex() == 0

            QTest.keyClick(key_target, Qt.Key.Key_Return)
            QTest.qWait(30)
            _get_app().processEvents()

            assert combo.currentIndex() == 2
            assert combo.currentData() == 110502
            assert le.text() == '[Like "ZEER"]新宇宙 (110502)'
            assert not popup.isVisible()
            assert changed == [2]
        finally:
            host.close()


def test_searchable_combo_focus_out_reverts_to_previous_canonical_item() -> None:
    host, combo, other = _make_combo_host()
    try:
        _type_query(combo, "11050")
        combo._completer.popup().hide()
        other.setFocus()
        QTest.qWait(30)
        _get_app().processEvents()

        assert combo.currentIndex() == 0
        assert combo.currentData() == 100101
        assert combo.lineEdit().text() == "默认马娘 (100101)"
        assert combo.filtered_count() == 3
    finally:
        host.close()
