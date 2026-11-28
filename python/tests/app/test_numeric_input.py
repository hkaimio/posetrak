# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Typing decimal numbers into the GUI's numeric fields under several locales."""

from __future__ import annotations

import math

import pytest
from PySide6.QtCore import QLocale, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.ui.numeric_input import DecimalSpinBox, NumericLineEdit, parse_decimal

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


@pytest.mark.parametrize("text", ["", "abc"])
def test_spin_box_keeps_its_value_on_unusable_text(locale, text) -> None:
    spin = DecimalSpinBox()
    spin.setValue(7.0)
    _type(spin, text)
    assert spin.value() == 7.0
    assert spin.text() == "7.00"


def test_spin_box_special_value_text(locale) -> None:
    spin = DecimalSpinBox()
    spin.setSpecialValueText("auto")
    spin.setRange(0.0, 960.0)
    spin.setValue(0.0)
    assert spin.text() == "auto"
    _type(spin, "119,88")
    assert spin.value() == 119.88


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
