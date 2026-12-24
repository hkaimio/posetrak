# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Which registry the application uses, and choosing one in it."""
import gc
import os
import sqlite3
import sys

import pytest
from PySide6.QtCore import QObject, QSettings
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMessageBox

from app.ui import main as ui_main
from app.ui import main_window
from app.ui.main_window import MainWindow, startup_registry
from posetrak.db import db
from posetrak.db.db import create_mocap_session, create_registry, create_session

ENV = "POSETRAK_REGISTRY"


@pytest.fixture
def user(qapp, tmp_path, monkeypatch):
    """A user with their own settings and default registry path, and no variable set."""
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *_: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(main_window, "DEFAULT_REGISTRY_PATH", tmp_path / "home" / "registry.db")
    monkeypatch.setenv(ENV, "")  # restored afterwards, also when the application sets it
    return tmp_path


def _remembered():
    return main_window.QSettings().value("registry_path")


def _registry(path):
    create_registry(path).close()
    return path


def _used(conn):
    return os.path.normcase(main_window._registry_file(conn))


def _same(path):
    return os.path.normcase(str(path.resolve()))


def _answer(monkeypatch, *buttons, file=None):
    """Press *buttons* in the registry question, one per time it is shown."""
    asked, errors = [], []
    queue = list(buttons)

    def run(box):
        asked.append(box.text())
        wanted = queue.pop(0)
        [button] = [b for b in box.buttons() if b.text().replace("&", "") == wanted]
        button.click()

    monkeypatch.setattr(QMessageBox, "exec", run)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[2]))
    for dialog in ("getOpenFileName", "getSaveFileName"):
        monkeypatch.setattr(main_window.QFileDialog, dialog,
                            lambda *a, **k: (str(file) if file else "", ""))
    return asked, errors


def test_argument_then_variable_then_choice(user, monkeypatch):
    argument, variable, chosen = (_registry(user / n) for n in ("a.db", "v.db", "c.db"))
    main_window.QSettings().setValue("registry_path", str(chosen))
    asked, _ = _answer(monkeypatch)

    monkeypatch.setenv(ENV, str(variable))
    for given, expected, source in ((str(argument), argument, "--registry"),
                                    (None, variable, ENV)):
        conn, found = startup_registry(given)
        assert (_used(conn), found) == (_same(expected), source)
        conn.close()
    monkeypatch.setenv(ENV, "")
    conn, found = startup_registry()
    assert (_used(conn), found) == (_same(chosen), "")
    conn.close()
    assert asked == [] and _remembered() == str(chosen)


def test_an_existing_default_registry_is_used_without_asking(user, monkeypatch):
    default = main_window.DEFAULT_REGISTRY_PATH
    assert user in default.parents  # never the user's own
    _registry(default)
    asked, _ = _answer(monkeypatch)

    conn, source = startup_registry()

    assert (_used(conn), source) == (_same(default), "")
    assert asked == [] and _remembered() is None
    conn.close()


def test_an_unusable_default_registry_is_asked_about(user, monkeypatch):
    default = main_window.DEFAULT_REGISTRY_PATH
    default.parent.mkdir()
    create_session(default).close()
    content = default.read_bytes()
    asked, _ = _answer(monkeypatch, "Cancel")

    assert startup_registry() is None

    assert "default registry" in asked[0] and str(default) in asked[0]
    assert default.read_bytes() == content and _remembered() is None


def test_cancelling_the_first_question_writes_nothing(user, monkeypatch):
    asked, _ = _answer(monkeypatch, "Cancel")
    before = sorted(user.rglob("*.db"))

    assert startup_registry() is None

    assert len(asked) == 1 and _remembered() is None
    assert sorted(user.rglob("*.db")) == before


@pytest.mark.parametrize("button, name", [("Use default", "home/registry.db"),
                                          ("Create new\u2026", "mine.db"),
                                          ("Open existing\u2026", "old.db")])
def test_the_choice_is_used_and_remembered(user, monkeypatch, button, name):
    path = user / name
    if name == "old.db":
        _registry(path)
    asked, _ = _answer(monkeypatch, button, file=path)

    conn, source = startup_registry()
    conn.close()
    again, _ = startup_registry()

    assert (source, _used(again)) == ("", _same(path))
    assert len(asked) == 1
    again.close()


@pytest.mark.parametrize("default_exists", [False, True])
def test_a_missing_chosen_registry_is_asked_about_not_recreated(
        user, monkeypatch, default_exists):
    if default_exists:
        _registry(main_window.DEFAULT_REGISTRY_PATH)
    gone = user / "gone.db"
    main_window.QSettings().setValue("registry_path", str(gone))
    asked, _ = _answer(monkeypatch, "Cancel")

    assert startup_registry() is None

    assert str(gone) in asked[0]
    assert not gone.exists() and (user / "home").exists() == default_exists


@pytest.mark.parametrize("button", ["Open existing\u2026", "Create new\u2026"])
def test_a_session_database_is_left_as_it_is(user, monkeypatch, button):
    session = user / "session.db"
    create_session(session).close()
    content = session.read_bytes()
    asked, errors = _answer(monkeypatch, button, "Cancel", file=session)

    assert startup_registry() is None

    assert len(errors) == 1 and len(asked) == 2
    assert session.read_bytes() == content and _remembered() is None


def test_the_application_starts_with_the_named_registry_and_says_so(user, monkeypatch, qapp):
    named = _registry(user / "named.db")
    monkeypatch.setattr("PySide6.QtWidgets.QApplication", lambda argv: _Application())
    monkeypatch.setattr(sys, "argv", ["posetrak-ui", "--registry", str(named)])
    shown = []
    monkeypatch.setattr(MainWindow, "show", lambda self: shown.append(self))
    gc.enable()

    assert ui_main.main() == 0

    assert not gc.isenabled()  # else a worker thread could destroy a closed window
    [window] = shown
    text = window._registry_label.text()
    assert "named.db" in text and "set by --registry" in text
    assert os.path.normcase(os.environ[ENV]) == _same(named)
    window.close()


def test_an_unusable_named_registry_ends_the_start_with_a_message(user, monkeypatch):
    session = user / "session.db"
    create_session(session).close()
    monkeypatch.setenv(ENV, str(session))
    monkeypatch.setattr("PySide6.QtWidgets.QApplication", lambda argv: _Application())
    monkeypatch.setattr(sys, "argv", ["posetrak-ui"])
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[2]))

    assert ui_main.main() == 1

    assert ENV in errors[0]


def _menu(window):
    [action] = [a for a in window.findChildren(QAction) if a.text() == "Re&gistry\u2026"]
    action.trigger()


def test_another_registry_is_chosen_in_the_window(user, monkeypatch):
    other = user / "other.db"
    window = MainWindow(create_registry(user / "first.db"))
    assert "first.db" in window._registry_label.text()
    assert "set by" not in window._registry_label.text()
    asked, _ = _answer(monkeypatch, "Create new\u2026", file=other)

    _menu(window)

    assert "first.db" in asked[0]
    assert "other.db" in window._registry_label.text()
    assert _used(window.registry_conn) == _same(other)
    assert os.path.normcase(os.environ[ENV]) == _same(other)
    assert os.path.normcase(_remembered()) == _same(other)
    window.close()


def test_a_shown_capture_page_takes_the_new_registry(user, monkeypatch):
    conn = create_session(user / "session.db")
    session_id = create_mocap_session(conn)
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('c',?,1)", (session_id,))
    conn.commit()
    conn.close()
    window = MainWindow(create_registry(user / "first.db"))
    window.open_session_file(user / "session.db")
    window._tree.setCurrentItem(window._tree.topLevelItem(0))
    before = window._content.widget(1)
    _answer(monkeypatch, "Create new\u2026", file=user / "other.db")

    _menu(window)

    after = window._content.widget(1)
    assert after is not before and after._capture_id == "c"
    assert after._registry_conn is window.registry_conn
    window.close()


def test_a_named_registry_is_not_replaced_in_the_window(user, monkeypatch):
    window = MainWindow(create_registry(user / "first.db"), "--registry")
    told = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: told.append(a[2]))

    _menu(window)

    assert "It is set by --registry" in told[0]
    assert "first.db" in window._registry_label.text() and _remembered() is None
    window.close()


def _older_registry(path):
    conn = create_registry(path)
    conn.execute(f"PRAGMA user_version = {db.REGISTRY_SCHEMA_VERSION - 1}")
    conn.commit()
    conn.close()
    return path


def _copy_of(path):
    return str(path.with_name(f"{path.stem}.v{db.REGISTRY_SCHEMA_VERSION - 1}-backup.db"))


def _notices(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
    return shown


def _older_for(how, user):
    """An older registry, where *how* the application comes to open it expects it."""
    if how != "default":
        return _older_registry(user / "old.db")
    main_window.DEFAULT_REGISTRY_PATH.parent.mkdir()
    return _older_registry(main_window.DEFAULT_REGISTRY_PATH)


@pytest.mark.parametrize("how", ["argument", "remembered", "default", "asked"])
def test_start_says_where_the_copy_of_an_upgraded_registry_is(user, monkeypatch, how):
    old = _older_for(how, user)
    argv = ["posetrak-ui"]
    if how == "argument":
        argv += ["--registry", str(old)]
    elif how == "remembered":
        main_window.QSettings().setValue("registry_path", str(old))
    asked, _ = _answer(monkeypatch, "Open existing\u2026", file=old)
    monkeypatch.setattr("PySide6.QtWidgets.QApplication", lambda argv: _Application())
    monkeypatch.setattr(sys, "argv", argv)
    windows = []
    monkeypatch.setattr(MainWindow, "show", lambda self: windows.append(self))
    notices = _notices(monkeypatch)

    assert ui_main.main() == 0

    assert len(notices) == 1 and _copy_of(old) in notices[0]
    assert len(asked) == (how == "asked")
    windows[0].close()


def test_the_menu_says_where_the_copy_of_an_upgraded_registry_is(user, monkeypatch):
    old = _older_registry(user / "old.db")
    window = MainWindow(create_registry(user / "first.db"))
    _answer(monkeypatch, "Open existing\u2026", file=old)
    notices = _notices(monkeypatch)

    _menu(window)

    assert len(notices) == 1 and _copy_of(old) in notices[0]
    window.close()


@pytest.mark.parametrize("how", ["argument", "remembered", "default", "asked"])
def test_a_failed_upgrade_names_the_copy_with_the_error(user, monkeypatch, how):
    old = _older_for(how, user)
    argument = str(old) if how == "argument" else None
    if how == "remembered":
        main_window.QSettings().setValue("registry_path", str(old))
    buttons = {"argument": [], "remembered": ["Cancel"], "default": ["Cancel"],
               "asked": ["Open existing\u2026", "Cancel"]}
    asked, errors = _answer(monkeypatch, *buttons[how], file=old)

    def broken(conn):
        raise sqlite3.OperationalError("disk I/O error")

    last = db.REGISTRY_SCHEMA_VERSION
    monkeypatch.setattr(db, f"_migrate_registry_v{last - 1}_to_v{last}", broken)
    announced = []

    if how == "argument":
        with pytest.raises(ValueError) as stop:
            startup_registry(argument, on_backup=announced.append)
        told = str(stop.value)
        # the caller appends the copies to the message itself
        assert [str(p) for p in announced] == [_copy_of(old)]
    else:
        assert startup_registry(on_backup=announced.append) is None
        told = errors[0] if how == "asked" else asked[0]
        assert announced == [] and _copy_of(old) in told
    assert "disk I/O error" in told


class _Application(QObject):
    def setApplicationName(self, name):
        pass

    def setOrganizationName(self, name):
        pass

    def exec(self):
        return 0
