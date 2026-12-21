# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Review and selection of a capture's timing solutions."""

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from app.setup import solutions_dialog
from app.setup.solutions_dialog import SolutionsDialog
from app.ui.content_panels import CapturePanel
from posetrak.analysis.wand_demonstrator import scratch_marker
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.wand_analysis import (
    WandQualification,
    selected_wand_config_id,
    store_wand_candidate,
)
from posetrak.sync.policy_frames import camera_timing
from tests.app.conftest import wait_until
from tests.db.test_solution_listing import refinement_child
from tests.db.test_wand_analysis import stored_fixture  # noqa: F401 -- fixture

_LABELS = {"v0": "cam 0", "v1": "cam 1", "v2": "cam 2"}


@pytest.fixture
def solutions(qapp, stored_fixture, tmp_path):  # noqa: F811
    """A session with a wand configuration, its refinement and a legacy one."""
    conn, bundle, *_ = stored_fixture
    parent = store_wand_candidate(conn, "capture", bundle)
    child = refinement_child(conn, parent)
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('anchors','capture')")
    conn.commit()
    path = tmp_path / "session.db"
    assert not scratch_marker(path).exists()  # the open session itself is written
    dialog = SolutionsDialog(conn, path, "capture", _LABELS)
    yield dialog, conn, bundle, parent, child
    dialog.close()


def _rows(table):
    return [[table.item(r, c).text() for c in range(table.columnCount())]
            for r in range(table.rowCount())]


def _set_range(dialog, start, end):
    dialog.from_edit.setText(str(start))
    dialog.to_edit.setText(str(end))
    dialog.from_edit.editingFinished.emit()


def _acknowledge(dialog):
    dialog.accept_uncertainty.setChecked(True)


def _finish(qapp, dialog):
    wait_until(qapp, lambda: dialog._job is None)


def test_lists_every_config_of_the_capture(solutions):
    dialog, _, _, parent, child = solutions

    assert _rows(dialog.config_table) == [
        [parent[:8], "policy map", "", "Ready", ""],
        [child[:8], "refined child", parent[:8], "unknown (none stored)", ""],
        ["anchors", "legacy anchors", "", "unknown (none stored)", ""],
    ]


def test_support_shares_cover_all_frames_or_the_range(solutions):
    dialog, conn, _, parent, _ = solutions
    clock = SyncConfigRepository(conn).load_policy(parent).clock()
    timing = camera_timing(clock, "v2")
    counts, untimed = timing.counts()
    total = sum(counts) + untimed

    row = _rows(dialog.camera_table)[2]
    assert row[0] == "cam 2"
    assert row[1] == "fine (within 1 ms)"
    assert row[2:7] == [f"{100 * n / total:.2f} % ({n})" for n in (*counts, untimed)]
    assert "ppm" in row[7]
    times = timing.times_s[np.isfinite(timing.times_s)]
    assert "Shared time range: " in dialog.detail_label.text()
    assert "unknown" not in dialog.detail_label.text()
    # Continuously timed frames leave no empty column, at any bar width.
    for width in (60, 99, 600):
        assert dialog.timeline.column_counts(width).sum(axis=1).all()

    start, end = times[2], times[10]
    _set_range(dialog, start, end)
    counts, _ = timing.counts((start, end))
    row = _rows(dialog.camera_table)[2]
    assert row[2] == f"{100 * counts[0] / sum(counts):.2f} % ({counts[0]})"
    assert row[6] == "unknown"
    columns = dialog.timeline.column_counts(600)
    assert tuple(columns[2].sum(axis=1)) == counts
    dialog.timeline.grab()  # paints without error

    _set_range(dialog, 1000, 1001)
    assert _rows(dialog.camera_table)[2][2:7] == ["unknown"] * 5

    _set_range(dialog, 5, 4)
    assert "From must be earlier than To" in dialog.detail_label.text()
    assert dialog.camera_table.rowCount() == 0
    _set_range(dialog, 5, "")
    assert "both From and To" in dialog.detail_label.text()


def test_unsupported_format_shows_the_refusal(solutions):
    dialog, *_ = solutions

    dialog.config_table.selectRow(2)

    assert "Shared time range: unknown" in dialog.detail_label.text()
    assert "Unsupported sync configuration format 'legacy-anchors'" in dialog.detail_label.text()
    assert dialog.camera_table.rowCount() == 0
    dialog.timeline.grab()


def test_a_ready_config_needs_no_acknowledgement_and_is_marked_when_selected(qapp, solutions):
    dialog, conn, bundle, parent, _ = solutions
    dialog.bundle_edit.setText(str(bundle))
    assert dialog.accept_uncertainty.isHidden() and dialog.accept_excluded.isHidden()
    assert dialog.select_button.isEnabled()

    dialog.select_button.click()
    assert not dialog.select_button.isEnabled() and not dialog.config_table.isEnabled()
    _finish(qapp, dialog)

    assert selected_wand_config_id(conn, "capture") == parent
    assert _rows(dialog.config_table)[0][4] == "selected"
    assert dialog.status.text() == f"Selected {parent[:8]} for the capture."
    assert not dialog.accept_uncertainty.isChecked()


def test_partial_qualification_needs_both_acknowledgements(qapp, stored_fixture, tmp_path,  # noqa: F811
                                                           monkeypatch):
    conn, bundle, *_ = stored_fixture
    store_wand_candidate(conn, "capture", bundle)
    monkeypatch.setattr(solutions_dialog, "wand_qualification",
                        lambda *_: WandQualification("partial", ("gap",), 3, None))
    dialog = SolutionsDialog(conn, tmp_path / "session.db", "capture", _LABELS)

    assert "excluded intervals: 3" in dialog.qualification_label.text()
    _acknowledge(dialog)
    assert not dialog.select_button.isEnabled()
    dialog.accept_excluded.setChecked(True)
    assert dialog.select_button.isEnabled()
    dialog.close()


def test_selection_refusals_are_shown(qapp, solutions):
    dialog, conn, bundle, _, _ = solutions
    _acknowledge(dialog)
    dialog.select_button.click()
    _finish(qapp, dialog)
    assert dialog.status.text() == "Choose the analysis bundle of this configuration"

    _acknowledge(dialog)
    dialog.config_table.selectRow(1)
    assert not dialog.accept_uncertainty.isChecked()  # not carried to another config
    dialog.bundle_edit.setText(str(bundle))
    _acknowledge(dialog)
    dialog.select_button.click()
    _finish(qapp, dialog)

    assert dialog.status.text() == "Unknown stored wand analysis"
    assert selected_wand_config_id(conn, "capture") is None


def test_return_in_a_text_field_starts_nothing(qapp, solutions):
    dialog, *_ = solutions
    dialog.show()
    _acknowledge(dialog)

    for edit in (dialog.from_edit, dialog.bundle_edit):
        edit.setFocus()
        QTest.keyClick(edit, Qt.Key.Key_Return)

    assert dialog._job is None and dialog.isVisible()


def test_capture_panel_refreshes_after_the_dialog(qapp, stored_fixture, tmp_path,  # noqa: F811
                                                  monkeypatch):
    conn, *_ = stored_fixture
    shown, refreshed = [], []
    monkeypatch.setattr(SolutionsDialog, "exec", lambda self: shown.append(self._labels))
    monkeypatch.setattr(CapturePanel, "_refresh_sync", lambda self: refreshed.append("sync"))
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    refreshed.clear()

    panel._open_solutions()

    assert shown == [{"v0": "camera0", "v1": "camera1", "v2": "camera2"}]
    assert refreshed == ["sync"]
    panel.shutdown()


def test_close_button_closes_the_dialog(solutions):
    from PySide6.QtWidgets import QDialogButtonBox

    dialog, *_ = solutions
    dialog.show()

    buttons = dialog.findChild(QDialogButtonBox)
    buttons.button(QDialogButtonBox.StandardButton.Close).click()

    assert not dialog.isVisible()
