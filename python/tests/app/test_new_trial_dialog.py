# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Trial definition on captures timed by a policy time map, and on legacy ones."""

import numpy as np
import re

import pytest
from PySide6.QtCore import QLocale, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QComboBox, QLabel, QPushButton, QTableWidget

from app.setup.solutions_dialog import SolutionsDialog, SupportView
from app.ui.content_panels import TrialPanel, _NewTrialDialog
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.trial_sync import (
    check_trial_range,
    timing_name,
    create_pinned_trial,
    trial_config_history,
    trial_effective_config,
)
from posetrak.db.wand_analysis import requalify_wand_candidate, select_wand_candidate, store_wand_candidate
from posetrak.sync.policy_frames import camera_timing, shared_range
from tests.app.conftest import wait_until
from tests.db.test_solution_listing import refinement_child
from tests.db.test_wand_analysis import stored_fixture  # noqa: F401 -- fixture


@pytest.fixture
def wand(stored_fixture):  # noqa: F811
    """A capture with a selected wand config, its refinement and an unrelated one."""
    conn, bundle, *_ = stored_fixture
    parent = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(conn, "capture", parent, bundle, accept_unknown_uncertainty=True)
    child = refinement_child(conn, parent)
    other = requalify_wand_candidate(conn, parent, bundle)
    conn.commit()
    return conn, parent, child, other


def _timing(conn, config_id):
    clock = SyncConfigRepository(conn).load_policy(config_id).clock()
    return {video: camera_timing(clock, video) for video in clock.videos}


def _inner_range(timing):
    """A range a few frames inside the shared time range, to millisecond precision."""
    low, high = shared_range(timing)
    margin = (high - low) / 10
    return round(low + margin, 3), round(high - margin, 3)


def _trials(conn):
    return [tuple(r) for r in conn.execute(
        "SELECT name, time_start_s, time_end_s FROM trials ORDER BY rowid")]


def _create(dialog):
    next(b for b in dialog.findChildren(QPushButton) if b.text() == "Create Trial").click()


def test_offers_the_selected_config_and_its_descendants(qapp, wand):
    conn, parent, child, _ = wand

    dialog = _NewTrialDialog(conn, "capture", 1.0, 2.0)

    combo = dialog._config
    assert [combo.itemData(i) for i in range(combo.count())] == [parent, child]
    assert combo.currentData() == parent
    assert combo.itemText(1) == f"{timing_name(conn, child)} · refined"
    assert combo.itemData(1, Qt.ItemDataRole.ToolTipRole) == child
    assert (dialog._start.value(), dialog._end.value()) == (1.0, 2.0)  # the marks


def test_create_stores_the_trial_and_pins_the_config(qapp, wand):
    conn, _, child, _ = wand
    start, end = _inner_range(_timing(conn, child))
    dialog = _NewTrialDialog(conn, "capture")
    dialog._config.setCurrentIndex(1)
    dialog._start.setValue(start)
    dialog._end.setValue(end)
    created = []
    dialog.trial_created.connect(created.append)

    dialog._reason.setText(" refined over the take ")
    _create(dialog)

    assert _trials(conn) == [("Trial 1", start, end)]
    assert trial_effective_config(conn, created[0]) == child
    assert trial_config_history(conn, created[0])[0][4] == "refined over the take"
    assert not conn.in_transaction


def test_the_reason_is_optional(qapp, wand):
    conn, parent, *_ = wand
    dialog = _NewTrialDialog(conn, "capture", *_inner_range(_timing(conn, parent)))
    dialog._reason.setText("   ")
    created = []
    dialog.trial_created.connect(created.append)

    _create(dialog)

    assert trial_effective_config(conn, created[0]) == parent
    assert trial_config_history(conn, created[0])[0][4] is None


@pytest.mark.parametrize("locale", ["fi_FI", "en_US"])
@pytest.mark.parametrize("text", ["12.25", "12,25"])
def test_both_decimal_separators_work_in_both_dialogs(qapp, wand, tmp_path, locale, text):
    conn, *_ = wand
    dialog = _NewTrialDialog(conn, "capture")
    dialog.show()
    for spin in (dialog._start, dialog._end):
        spin.setLocale(QLocale(locale))
        spin.setFocus()
        spin.selectAll()
        QTest.keyClicks(spin, text)
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert spin.value() == 12.25
    dialog.close()

    solutions = SolutionsDialog(conn, tmp_path / "session.db", "capture", {})
    solutions.from_edit.setText(text)
    solutions.to_edit.setText("13,5")
    assert solutions._range() == (12.25, 13.5)
    solutions.close()


def test_details_show_the_shares_of_exactly_the_range(qapp, wand):
    conn, parent, *_ = wand
    timing = _timing(conn, parent)
    span = shared_range(timing)
    start, end = round(span[0] + 0.001, 3), round(span[1] - 0.001, 3)

    dialog = _NewTrialDialog(conn, "capture", start, end)

    counts, _ = timing["v2"].counts((start, end))
    table = dialog._support.camera_table
    assert table.item(2, 5).text() == f"{100 * counts[3] / sum(counts):.2f} % ({counts[3]})"
    assert counts[3]
    columns = dialog._support.timeline.column_counts(600)
    assert tuple(columns[2].sum(axis=1)) == (*counts, 0)


def _visible_text(dialog):
    """All text a person sees in a shown dialog, combo boxes and table headers included."""
    parts = [w.text() for kind in (QLabel, QPushButton) for w in dialog.findChildren(kind) if w.isVisible()]
    parts += [c.currentText() for c in dialog.findChildren(QComboBox) if c.isVisible()]
    for table in dialog.findChildren(QTableWidget):
        if table.isVisible():
            parts += [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
    return "\n".join(parts)


def test_says_only_whether_the_range_can_be_used_until_details_is_opened(qapp, wand):
    conn, parent, *_ = wand
    dialog = _NewTrialDialog(conn, "capture", *_inner_range(_timing(conn, parent)))
    dialog.show()

    assert "This range can be used: 3 of 3 cameras have timing in it." in _visible_text(dialog)
    assert not dialog._support.camera_table.isVisible() and not dialog._support.timeline.isVisible()
    dialog._support.details_button.click()
    assert dialog._support.camera_table.isVisible() and dialog._support.timeline.isVisible()
    words = _visible_text(dialog)
    assert "Wand seen" in words and "Estimated, long gap" in words
    assert not re.search("observed|predicted|coarse|unqualified|sync config", words, re.IGNORECASE)
    dialog.close()


def test_a_single_timing_is_not_asked_about(qapp, stored_fixture):  # noqa: F811
    conn, bundle, *_ = stored_fixture
    parent = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(conn, "capture", parent, bundle, accept_unknown_uncertainty=True)
    dialog = _NewTrialDialog(conn, "capture", *_inner_range(_timing(conn, parent)))
    dialog.show()

    assert not dialog._config.isVisible() and not dialog._reason.isVisible()
    _create(dialog)

    assert trial_effective_config(conn, conn.execute("SELECT id FROM trials").fetchone()[0]) == parent


def test_names_the_cameras_without_timing_in_the_range(qapp, wand):
    conn, parent, *_ = wand
    view = SupportView(conn, {"v0": "camera0", "absent": "camera9"}, brief=True)
    inner = _inner_range(_timing(conn, parent))

    view.show_config(parent, lambda timing: inner)
    assert view.summary_label.text() == (
        "This range can be used: 1 of 2 cameras has timing in it.\nNo timing in it: camera9.")
    view.show_config(parent, lambda timing: (1000.0, 1001.0))
    assert view.summary_label.text() == "This range cannot be used: no camera has timing in it."


def test_a_range_between_two_frames_is_refused(wand):
    conn, parent, *_ = wand
    timing = _timing(conn, parent)
    first = shared_range(timing)[0]

    with pytest.raises(ValueError, match="No camera has timing in this range"):
        check_trial_range(timing, first + 1e-6, first + 2e-6)


@pytest.mark.parametrize("start, end, refusal", [
    (-10.0, 1.0, "is outside the timed part of the videos"),
    (1.0, 1000.0, "is outside the timed part of the videos"),
    (2.0, 2.0, "Trial start must be earlier than its end"),
])
def test_refuses_a_range_the_config_cannot_serve(qapp, wand, start, end, refusal):
    conn, *_ = wand
    dialog = _NewTrialDialog(conn, "capture", start, end)

    assert dialog._support.summary_label.text().startswith("This range cannot be used. ")
    assert refusal in dialog._support.summary_label.text()
    assert dialog._support.camera_table.rowCount() == 0  # no clipped shares
    _create(dialog)

    assert refusal in dialog._status.text()
    assert (dialog._start.value(), dialog._end.value()) == (start, end)
    assert _trials(conn) == []


def test_refused_config_leaves_no_trial(wand):
    conn, _, _, other = wand
    timing = _timing(conn, other)

    with pytest.raises(ValueError, match="descend from the capture selection"):
        create_pinned_trial(conn, "capture", "t", *_inner_range(timing), other, "r", timing)

    assert _trials(conn) == []


def test_return_does_not_create(qapp, wand):
    conn, parent, *_ = wand
    dialog = _NewTrialDialog(conn, "capture", *_inner_range(_timing(conn, parent)))
    dialog.show()
    dialog._reason.setText("reason")

    for widget in (dialog._reason, dialog._start, dialog._name):
        widget.setFocus()
        QTest.keyClick(widget, Qt.Key.Key_Return)

    assert dialog.isVisible() and _trials(conn) == []
    dialog.close()


def test_policy_capture_without_a_selection_cannot_create(qapp, stored_fixture):  # noqa: F811
    conn, bundle, *_ = stored_fixture
    store_wand_candidate(conn, "capture", bundle)

    dialog = _NewTrialDialog(conn, "capture")

    assert "No timing is selected" in dialog._status.text()
    assert not next(b for b in dialog.findChildren(QPushButton)
                    if b.text() == "Create Trial").isEnabled()


def test_legacy_capture_is_unchanged(qapp, stored_fixture):  # noqa: F811
    conn, *_ = stored_fixture
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('anchors','capture')")

    dialog = _NewTrialDialog(conn, "capture", 3.0, None)
    assert not hasattr(dialog, "_config")
    _create(dialog)

    assert _trials(conn) == [("Trial 1", 3.0, None)]
    trial_id = conn.execute("SELECT id FROM trials").fetchone()[0]
    assert trial_effective_config(conn, trial_id) is None
    panel = TrialPanel(conn, trial_id)
    texts = [label.text() for label in panel.findChildren(QLabel)]
    assert "the capture's" in texts
    assert panel.findChildren(SupportView) == []


def test_trial_panel_shows_the_pinned_config_and_shares(qapp, wand):
    conn, _, child, _ = wand
    timing = _timing(conn, child)
    start, end = _inner_range(timing)
    trial_id = create_pinned_trial(conn, "capture", "t", start, end, child, "r", timing)

    panel = TrialPanel(conn, trial_id)

    assert timing_name(conn, child) in [label.text() for label in panel.findChildren(QLabel)]
    view = panel.findChild(SupportView)
    wait_until(qapp, lambda: view.camera_table.rowCount() == len(timing))
    counts, _ = timing["v0"].counts((start, end))
    assert view.camera_table.item(0, 2).text() == (
        f"{100 * counts[0] / sum(counts):.2f} % ({counts[0]})")
    assert np.isfinite(view.timeline.column_counts(600)).all()


def test_limits_named_by_a_range_refusal_are_accepted(qapp, wand):
    conn, *_ = wand
    dialog = _NewTrialDialog(conn, "capture", -10.0, 1000.0)
    _create(dialog)
    low, high = re.search(r"between (\S+) and (\S+) s\.", dialog._status.text()).groups()

    dialog._start.setValue(float(low))
    dialog._end.setValue(float(high))
    _create(dialog)

    assert conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 1


def test_the_chosen_role_is_stored(qapp, wand):
    conn, _, _, _ = wand
    dialog = _NewTrialDialog(conn, "capture", *_inner_range(_timing(conn, wand[1])))
    dialog._role.setCurrentIndex(1)

    _create(dialog)

    assert [row[0] for row in conn.execute("SELECT role FROM trials")] == ["calibration"]
