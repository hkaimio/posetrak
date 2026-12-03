# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The delete actions of the main window, pressed with the mouse."""
import time

import pytest
from PySide6.QtCore import QPoint, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QWidget

from app.ui import main_window, session_tree
from app.ui.main_window import MainWindow
from posetrak.db.db import create_registry
from tests.db.deletion_session import make_session

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    """A main window on the two-capture session, whose panels are plain widgets."""
    settings = str(tmp_path / "settings.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *_: QSettings(settings, QSettings.Format.IniFormat))
    for show in ("_show_capture", "_show_trial", "_show_detection_run", "_show_person_track",
                 "_show_tracking_run"):
        monkeypatch.setattr(MainWindow, show, lambda self, _id: self._swap_content(QWidget()))
    make_session(tmp_path / "session.db").close()
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    window.open_session_file(tmp_path / "session.db")
    window.resize(1000, 900)
    window.show()
    qapp.processEvents()
    yield window
    window.close()


def _when(find, act, deadline=None):
    """Call *act* with what *find* returns, as soon as there is something. Works inside modal loops."""
    deadline = deadline or time.monotonic() + 5
    found = find()
    if found is not None:
        act(found)
    elif time.monotonic() < deadline:
        QTimer.singleShot(20, lambda: _when(find, act, deadline))
    else:  # do not leave a modal window blocking the test
        for widget in (QApplication.activePopupWidget(), QApplication.activeModalWidget()):
            if widget is not None:
                widget.close()


def _item(window, item_id):
    return next(i for i in session_tree._iter_items(window._tree)
                if i.data(0, session_tree._ID) == item_id)


def _click_item(window, item_id, button):
    tree = window._tree
    tree.expandAll()  # a rebuilt tree starts with some items closed
    item = _item(window, item_id)
    tree.scrollToItem(item)
    QApplication.processEvents()
    pos = tree.viewport().mapTo(window, tree.visualItemRect(item).center())
    QTest.mouseMove(window.windowHandle(), QPoint(1, 1))
    QTest.mouseMove(window.windowHandle(), pos)
    QTest.mouseClick(window.windowHandle(), button, Qt.KeyboardModifier.NoModifier, pos)
    QApplication.processEvents()


def _box():
    box = QApplication.activeModalWidget()
    return box if isinstance(box, QMessageBox) else None


def _menu_delete(window, item_id, action_text, answer):
    """Right-click the item, press *action_text* in the menu, then *answer*; the texts of the boxes shown."""
    seen = []
    # An unexpected failure box must not block the test. The timer is stopped on return: left
    # running, it would close the failure box of a later test.
    unexpected = QTimer(interval=1000, singleShot=True)

    def press_action(menu):
        action = next((a for a in menu.actions() if a.text() == action_text), None)
        if action is None:
            menu.close()
            return
        _when(_box, press_answer)
        QTest.mouseClick(menu, LEFT, Qt.KeyboardModifier.NoModifier,
                         menu.actionGeometry(action).center())

    def press_answer(box):
        seen.append(box.text())
        unexpected.start()
        QTest.mouseClick(box.button(answer), LEFT)

    def dismiss_failure():
        box = _box()
        if box is not None and box.windowTitle() == "Not deleted":
            seen.append(box.text())
            box.accept()

    def popup():
        menu = QApplication.activePopupWidget()
        return menu if isinstance(menu, QMenu) else None

    unexpected.timeout.connect(dismiss_failure)
    _when(popup, press_action)
    _click_item(window, item_id, RIGHT)  # returns when the menu and every box after it are closed
    unexpected.stop()
    return seen


def _count(window, table, item_id):
    return window.session_conn.execute(f"SELECT COUNT(*) FROM {table} WHERE id = ?", (item_id,)).fetchone()[0]


CASES = [
    ("A-capture", "Delete capture", "captures", "Also deleted:"),
    ("A-trial", "Delete trial", "trials", "Kept, but no longer linked"),
    ("A-seg", "Delete segmentation", "seg_quality_runs", "Any detection runs already created from it"),
    ("A-detection", "Delete run", "detection_runs", "keypoint edits (frames corrected in one camera): 1"),
    ("A-sequence", "Delete person", "pose_observation_sequences", "tracking runs: 1"),
    ("A-run", "Delete run", "tracking_runs", "Delete the tracking run"),
]


@pytest.mark.parametrize("item_id, action, table, words", CASES)
def test_no_deletes_nothing_and_yes_deletes_the_item(window, item_id, action, table, words):
    changes = window.session_conn.total_changes

    asked = _menu_delete(window, item_id, action, QMessageBox.StandardButton.No)

    assert len(asked) == 1 and words in asked[0]
    assert window.session_conn.total_changes == changes and _count(window, table, item_id) == 1

    asked = _menu_delete(window, item_id, action, QMessageBox.StandardButton.Yes)

    assert len(asked) == 1
    assert _count(window, table, item_id) == 0
    assert item_id not in {i.data(0, session_tree._ID) for i in session_tree._iter_items(window._tree)}
    assert window.session_conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert _count(window, "captures", "B-capture") == 1


def test_deleting_a_capture_names_the_calibrations_it_keeps(window):
    asked = _menu_delete(window, "A-capture", "Delete capture", QMessageBox.StandardButton.Yes)

    text = asked[0]
    kept = text.split("Camera calibrations kept, for any capture to use:")[1]
    assert kept.count("• ") == 2  # its wand result and the calibration it uses
    assert "the floor of the calibrations calculated from it can then no longer" in kept
    assert "wand calibration results" not in text
    assert _count(window, "extrinsic_calibrations", "A-wand") == 1


def test_a_failure_is_told_in_the_window(window):
    window.session_conn.execute(
        "CREATE TRIGGER refuse BEFORE DELETE ON tracking_runs BEGIN SELECT RAISE(ABORT, 'not today'); END")
    window.session_conn.commit()
    told = []

    def after_yes(box):
        told.append(box.text())
        QTest.mouseClick(box.button(QMessageBox.StandardButton.Ok), LEFT)

    def failure():
        box = _box()
        return box if box is not None and box.windowTitle() == "Not deleted" else None

    _when(failure, after_yes)
    _menu_delete(window, "A-run", "Delete run", QMessageBox.StandardButton.Yes)

    assert told and told[0].startswith("Nothing was deleted.") and "not today" in told[0]
    assert _count(window, "tracking_runs", "A-run") == 1


def test_the_delete_helper_leaves_nothing_that_closes_a_later_box(window):
    _menu_delete(window, "A-run", "Delete run", QMessageBox.StandardButton.No)
    later = QMessageBox(window)
    later.setWindowTitle("Not deleted")
    later.setModal(True)
    later.show()

    QTest.qWait(1200)  # past the helper's wait for an unexpected failure box

    assert later.isVisible()
    later.close()


def test_deleting_the_shown_item_closes_its_panel(window):
    _click_item(window, "A-run", LEFT)
    assert window._content.currentIndex() == 1

    _menu_delete(window, "A-sequence2", "Delete person", QMessageBox.StandardButton.Yes)
    assert window._content.currentIndex() == 1  # another item: the panel stays

    _menu_delete(window, "A-detection", "Delete run", QMessageBox.StandardButton.Yes)

    assert window._content.currentIndex() == 0 and window._content.count() == 1


def test_the_delete_button_of_the_run_list(window, monkeypatch):
    from app.ui.content_panels import PersonPanel

    panel = PersonPanel(window.session_conn, "A-sequence", window.session_path)
    changed = []
    panel.data_changed.connect(lambda: changed.append(True))
    panel.resize(1200, 800)
    panel.show()
    QApplication.processEvents()
    panel._run_list.setCurrentRow(0)
    assert panel._delete_run_btn.isEnabled()
    try:
        for answer, left in ((QMessageBox.StandardButton.No, 1), (QMessageBox.StandardButton.Yes, 0)):
            _when(_box, lambda box, a=answer: QTest.mouseClick(box.button(a), LEFT))
            assert panel._delete_run_btn.isVisible()
            QTest.mouseClick(panel._delete_run_btn, LEFT)
            assert _count(window, "tracking_runs", "A-run") == left
        assert changed == [True] and not panel._delete_run_btn.isEnabled()
    finally:
        if hasattr(panel, "shutdown"):
            panel.shutdown()
        panel.close()
