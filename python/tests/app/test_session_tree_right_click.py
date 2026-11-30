# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""A right click on the session tree opens a menu for the clicked item and changes nothing else."""
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QInputDialog, QLineEdit, QMenu, QVBoxLayout, QWidget

from app.ui import session_tree
from app.ui.session_tree import ItemKind, SessionTreeWidget
from posetrak.db.db import create_session

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton


@pytest.fixture
def menus(monkeypatch):
    """Menus that were opened; ``menus.choose`` names the action to pick in the next ones."""
    class Opened(list):
        choose = None

    opened = Opened()

    class Menu(QMenu):
        def exec(self, *_):
            actions = {a.text(): a for a in self.actions() if not a.isSeparator()}
            opened.append(list(actions))
            if opened.choose:
                actions[opened.choose].trigger()

    monkeypatch.setattr(session_tree, "QMenu", Menu)
    return opened


@pytest.fixture
def shown(qapp):
    """(window, tree, ids announced as selected). A second widget in the window can take the focus."""
    window = QWidget()
    layout = QVBoxLayout(window)
    tree = SessionTreeWidget()
    layout.addWidget(QLineEdit())
    layout.addWidget(tree)
    announced = []
    tree.selection_changed.connect(lambda _kind, item_id: announced.append(item_id))
    window.resize(400, 500)
    window.show()
    qapp.processEvents()
    yield window, tree, announced
    window.close()


def _click(qapp, window, tree, item, button):
    pos = tree.viewport().mapTo(window, tree.visualItemRect(item).center())
    # The offscreen platform ignores a first event at the position where an earlier window had the pointer.
    QTest.mouseMove(window.windowHandle(), QPoint(1, 1))
    QTest.mouseMove(window.windowHandle(), pos)
    QTest.mouseClick(window.windowHandle(), button, Qt.KeyboardModifier.NoModifier, pos)
    qapp.processEvents()


@pytest.mark.parametrize("kind", list(ItemKind))
def test_right_click_leaves_selection_and_view(qapp, shown, menus, kind):
    window, tree, announced = shown
    selected = session_tree._make_item(ItemKind.CAPTURE, "selected", "selected")
    other = session_tree._make_item(kind, "other", "other")
    tree.addTopLevelItems([selected, other])
    tree.setCurrentItem(selected)
    announced.clear()

    _click(qapp, window, tree, other, RIGHT)

    assert len(menus) == (0 if kind == ItemKind.SEGMENTATION_GROUP else 1)
    assert tree.currentItem() is selected and tree.selectedItems() == [selected]
    assert announced == []


def test_right_drag_does_not_select_and_left_click_and_keys_do(qapp, shown, menus):
    window, tree, announced = shown
    items = [session_tree._make_item(ItemKind.TRIAL, name, name) for name in ("a", "b", "c")]
    tree.addTopLevelItems(items)
    tree.setCurrentItem(items[0])
    announced.clear()
    handle = window.windowHandle()
    start, end = (tree.viewport().mapTo(window, tree.visualItemRect(i).center()) for i in items[1:])

    QTest.mousePress(handle, RIGHT, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(handle, end)
    QTest.mouseRelease(handle, RIGHT, Qt.KeyboardModifier.NoModifier, end)
    qapp.processEvents()
    assert announced == [] and tree.selectedItems() == [items[0]]

    _click(qapp, window, tree, items[1], LEFT)
    tree.setFocus()
    QTest.keyClick(tree, Qt.Key.Key_Down)
    assert announced == ["b", "c"] and tree.currentItem() is items[2]


def test_menu_action_changes_the_clicked_item_and_keeps_the_selection(
        qapp, shown, menus, monkeypatch, tmp_path):
    window, tree, announced = shown
    conn = create_session(tmp_path / "session.db")
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('s','2026-01-01')")
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('c','s',1)")
    for trial, start in (("one", 0), ("two", 5)):
        conn.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) VALUES (?,'c',?,?,?)",
                     (trial, trial, start, start + 1))
    tree.load(conn)
    items = {i.data(0, session_tree._ID): i for i in session_tree._iter_items(tree)}
    tree.setCurrentItem(items["one"])
    announced.clear()
    monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("renamed", True))
    menus.choose = "Rename…"

    _click(qapp, window, tree, items["two"], RIGHT)
    window.findChild(QLineEdit).setFocus()
    tree.setFocus(Qt.FocusReason.OtherFocusReason)
    qapp.processEvents()

    assert dict(conn.execute("SELECT id, name FROM trials").fetchall()) == {"one": "one", "two": "renamed"}
    assert tree.currentItem().data(0, session_tree._ID) == "one"
    assert announced == []
    conn.close()


def test_a_click_after_a_reload_shows_the_selected_item_again(qapp, shown, menus, tmp_path):
    window, tree, announced = shown
    conn = create_session(tmp_path / "session.db")
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('s','2026-01-01')")
    for number, capture in enumerate(("one", "two"), 1):
        conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES (?,'s',?)",
                     (capture, number))
    tree.load(conn)

    def click(capture, button=LEFT):
        items = {i.data(0, session_tree._ID): i for i in session_tree._iter_items(tree)}
        _click(qapp, window, tree, items[capture], button)

    click("one")
    click("one")
    assert announced == ["one"]

    tree.reload()
    assert announced == ["one"]
    click("one", RIGHT)
    assert announced == ["one"]
    click("one")
    click("one")
    assert announced == ["one", "one"]

    tree.reload()
    click("two")
    assert announced == ["one", "one", "two"]
    conn.close()


@pytest.mark.parametrize("reason", [Qt.FocusReason.PopupFocusReason, Qt.FocusReason.ActiveWindowFocusReason])
def test_focus_returning_to_the_tree_shows_nothing(qapp, shown, menus, reason):
    window, tree, announced = shown
    items = [session_tree._make_item(ItemKind.TRIAL, name, name) for name in ("a", "b")]
    tree.addTopLevelItems(items)
    window.findChild(QLineEdit).setFocus()
    assert tree.currentItem() is None

    tree.setFocus(reason)
    qapp.processEvents()
    assert announced == []

    _click(qapp, window, tree, items[0], LEFT)
    assert announced == ["a"]
