# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Typing decimal numbers into the GUI's numeric fields under several locales."""

from __future__ import annotations

import math

import pytest
from PySide6.QtCore import QLocale, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QDialog, QLineEdit, QMessageBox, QPushButton, QToolTip, QVBoxLayout,
)

from app.ui.numeric_input import DecimalSpinBox, IntSpinBox, NumericLineEdit, parse_decimal

TYPED = [("0.5", 0.5), ("0,5", 0.5), ("5", 5.0), ("1e-3", 0.001), ("2,5E1", 25.0)]
UNUSABLE = ["", "abc", "1.2.3", "1,000.5", "0x1", "1_0", "nan", "inf", "1e", "-"]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(params=["en_FI", "en_US", "de_DE", "fi_FI"])
def locale(request, qapp):
    previous = QLocale()
    QLocale.setDefault(QLocale(request.param))
    yield request.param
    QLocale.setDefault(previous)


def _type(widget, text: str) -> None:
    widget.show()
    widget.setFocus()
    widget.selectAll()
    QTest.keyClick(widget, Qt.Key.Key_Delete)
    QTest.keyClicks(widget, text)
    QTest.keyClick(widget, Qt.Key.Key_Return)


@pytest.mark.parametrize("text, expected", TYPED)
def test_line_edit_reads_what_was_typed(locale, text, expected) -> None:
    field = NumericLineEdit(7.0, 0.0, 100.0, 4)
    _type(field, text)
    assert field.error() is None
    assert field.value() == expected
    assert parse_decimal(field.text()) == expected
    assert "," not in field.text()


@pytest.mark.parametrize("text", UNUSABLE + ["101", "-1"])
def test_line_edit_shows_unusable_text_and_has_no_value(locale, text) -> None:
    field = NumericLineEdit(7.0, 0.0, 100.0, 4)
    _type(field, text)
    assert field.text() == text
    assert field.error()
    assert math.isnan(field.value())
    assert field.styleSheet()
    field.setValue(7.0)
    assert field.error() is None and not field.styleSheet()


def test_line_edit_shows_values_without_rounding_them(qapp) -> None:
    field = NumericLineEdit(0.3, 0.0, 100.0, 4)
    assert field.text() == "0.3000"
    field.setValue(0.00001)
    assert field.value() == 0.00001
    # A stored value outside the range stays usable.
    field.setValue(500.0)
    assert field.error() is None and field.value() == 500.0


@pytest.mark.parametrize("text, expected", TYPED)
def test_spin_box_reads_what_was_typed(locale, text, expected) -> None:
    spin = DecimalSpinBox()
    spin.setRange(0.0, 100.0)
    spin.setDecimals(3)
    spin.setSuffix(" s")
    spin.setValue(7.0)
    spin.show()
    spin.setFocus()
    spin.selectAll()
    QTest.keyClicks(spin, text)
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert spin.value() == expected
    assert spin.text() == f"{expected:.3f} s"


@pytest.fixture()
def tips(monkeypatch) -> list[str]:
    shown: list[str] = []
    monkeypatch.setattr(QToolTip, "showText", lambda _pos, text, *_args: shown.append(text))
    return shown


def _decimal_box() -> DecimalSpinBox:
    spin = DecimalSpinBox()
    spin.setRange(0.0, 100.0)
    spin.setDecimals(3)
    spin.setSuffix(" s")
    spin.setValue(7.0)
    return spin


def _int_box() -> IntSpinBox:
    spin = IntSpinBox()
    spin.setRange(1, 999)
    spin.setValue(10)
    return spin


REFUSED = [
    *[(_decimal_box, t) for t in
      ["", "abc", "1.2.3", "1,000.5", "0.12345", "150", "-1", "12x", "1e", "1e-4"]],
    *[(_int_box, t) for t in ["", "abc", "2.5", "0,5", "1e2", "1,000", "12x", "0", "1000"]],
]


@pytest.mark.parametrize("make, text", REFUSED)
@pytest.mark.parametrize("commit", [Qt.Key.Key_Return, None])
def test_spin_box_refuses_instead_of_converting(locale, tips, make, text, commit) -> None:
    spin = make()
    before, shown = spin.value(), spin.text()
    changes = []
    spin.valueChanged.connect(changes.append)
    spin.show()
    spin.setFocus()
    spin.selectAll()
    QTest.keyClick(spin, Qt.Key.Key_Delete)
    QTest.keyClicks(spin, text)
    line = spin.findChild(QLineEdit)
    assert line.text().removesuffix(spin.suffix()) == text  # every keystroke is kept
    assert line.styleSheet()
    if commit is None:
        spin.interpretText()  # what leaving the field does
    else:
        QTest.keyClick(spin, commit)
    assert changes == []
    assert (spin.value(), spin.text()) == (before, shown)
    assert not line.styleSheet()
    assert tips and "was not accepted" in tips[-1]


@pytest.mark.parametrize("text, expected", [("5", 5), ("007", 7), ("999", 999)])
def test_int_spin_box_takes_whole_numbers(locale, tips, text, expected) -> None:
    spin = _int_box()
    _type(spin, text)
    assert spin.value() == expected and spin.text() == str(expected)
    assert tips == []


@pytest.mark.parametrize("text, clicks", [("2.5", 0), ("25", 1)])
def test_return_on_refused_text_does_not_press_the_default_button(
    qapp, tips, text, clicks
) -> None:
    dialog = QDialog()
    spin, button = _int_box(), QPushButton("Run")
    layout = QVBoxLayout(dialog)
    layout.addWidget(spin)
    layout.addWidget(button)
    button.setDefault(True)
    pressed = []
    button.clicked.connect(lambda: pressed.append(True))
    dialog.show()
    _type(spin, text)
    assert len(pressed) == clicks


def test_spin_box_steps_from_the_kept_value(qapp, tips) -> None:
    spin = _int_box()
    spin.show()
    spin.selectAll()
    QTest.keyClicks(spin, "2.5")
    spin.stepUp()
    # The first step only ends the refused edit.
    assert (spin.value(), spin.text()) == (10, "10") and tips
    spin.stepUp()
    assert spin.value() == 11


def test_spin_box_special_value_text(locale) -> None:
    spin = DecimalSpinBox()
    spin.setSpecialValueText("auto")
    spin.setRange(0.0, 960.0)
    spin.setValue(0.0)
    assert spin.text() == "auto"
    _type(spin, "119,88")
    assert spin.value() == 119.88
    _type(spin, "auto")
    assert spin.value() == 0.0 and spin.text() == "auto"


@pytest.mark.parametrize("text, expected", TYPED)
def test_tracker_field_and_stage_cell(locale, text, expected) -> None:
    from app.pose.run_tracker import TrackerConfigWidget

    w = TrackerConfigWidget()
    _type(w._proc_noise_std, text)
    assert w._collect_config_overrides()["process_noise_std"] == expected
    assert w.validation_error() is None

    cell = NumericLineEdit()
    assert cell.error() is None  # blank: inherit
    _type(cell, text)
    assert cell.value() == expected


def test_every_tracker_field_is_checked_before_use(locale) -> None:
    from app.pose.run_tracker import TrackerConfigWidget

    w = TrackerConfigWidget()
    fields = w.findChildren(NumericLineEdit)
    assert fields
    for field in fields:
        good = field.text()
        for bad in ("", "abc"):
            field.setText(bad)
            assert w.validation_error(), field
        field.setText(good)
        assert w.validation_error() is None


def test_save_and_set_default_refuse_unusable_text(qapp, tmp_path, monkeypatch) -> None:
    from app.pose.run_tracker import DefaultConfigDialog
    from posetrak.db.db import create_session
    from posetrak.db.manage_config import seed_baseline_tracker_config

    conn = create_session(tmp_path / "session.db")
    seed_baseline_tracker_config(conn)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, text: warnings.append(text))
    count = "SELECT COUNT(*) FROM tracker_configs"
    dialog = DefaultConfigDialog(conn, capture_id="c")
    before = conn.execute(count).fetchone()[0]

    dialog._config_widget._calib_noise.setText("12;5")
    dialog._set_as_default()
    dialog._config_widget._open_save_as_dialog()

    assert len(warnings) == 2 and all("Calib noise std" in text for text in warnings)
    assert conn.execute(count).fetchone()[0] == before
    conn.close()


def test_unusable_text_survives_a_change_of_default(qapp, tmp_path) -> None:
    from app.pose.run_tracker import TrackerConfigWidget
    from posetrak.db.db import create_session
    from posetrak.db.manage_config import BASELINE_CONFIG_ID, seed_baseline_tracker_config

    conn = create_session(tmp_path / "session.db")
    seed_baseline_tracker_config(conn)
    row = conn.execute(
        "SELECT * FROM tracker_configs WHERE id = ?", (BASELINE_CONFIG_ID,)).fetchone()
    w = TrackerConfigWidget()
    w.set_connection(conn)
    w.load_config_row(BASELINE_CONFIG_ID, None, row, is_default=True)
    w._cross_pair_max_px.setText("abc")

    w._follow_default(BASELINE_CONFIG_ID, None, row)

    assert w._cross_pair_max_px.text() == "abc"
    assert "Cross-pair radius" in w.validation_error()
    conn.close()


@pytest.mark.parametrize("text", ["0.5", "0,5"])
def test_world_position_apply(locale, text, tmp_path, monkeypatch) -> None:
    from tests.app.test_extrinsics_data_table import _make_state
    from app.setup.page_extrinsics import ExtrinsicsAutoCalibDialog
    from posetrak.db.db import create_session

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, msg: warnings.append(msg))
    conn = create_session(tmp_path / "session.db")
    dialog = ExtrinsicsAutoCalibDialog([_make_state("cam_A")], conn, "sess1")
    try:
        dialog._add_control_point()
        dialog._xyz_enabled.setChecked(True)
        _type(dialog._xyz_x, text)
        dialog._apply_xyz()
        assert list(dialog._control_points[-1].world_xyz) == [0.5, 0.0, 0.0]
        _type(dialog._xyz_y, "abc")
        dialog._apply_xyz()
        assert list(dialog._control_points[-1].world_xyz) == [0.5, 0.0, 0.0]
        assert len(warnings) == 1 and warnings[0].startswith("Y ")
    finally:
        dialog.done(0)
        conn.close()
