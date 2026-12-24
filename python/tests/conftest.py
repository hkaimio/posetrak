# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the whole test suite.

Tests never read or write the user's application settings: QSettings uses ini files
in a temporary directory, one per test.

The note of verified files lives beside the user's registry by default. Tests,
and the processes they start, use a store in a temporary directory instead: one
per test, so that no test skips a hash because of another.
"""

import itertools
import os
from pathlib import Path
import tempfile

import pytest
from PySide6 import QtCore

_STORES = Path(tempfile.mkdtemp(prefix="posetrak-verified-files-"))
_numbers = itertools.count()

# Also covers what runs while modules are imported and in wider-scoped fixtures.
os.environ["POSETRAK_VERIFIED_FILES"] = str(_STORES / "shared.db")
os.environ.pop("POSETRAK_FULL_HASH", None)


_RealSettings = QtCore.QSettings


class _IniSettings(_RealSettings):
    """QSettings that never opens the native store.

    On Windows that store is the registry, which ``setPath`` cannot move, and the
    constructors taking an organisation name use it whatever the default format is.
    """

    def __init__(self, *args):
        ini, user = _RealSettings.Format.IniFormat, _RealSettings.Scope.UserScope
        first = args[0] if args else None
        if isinstance(first, _RealSettings.Format):
            args = (ini, *args[1:])
        elif isinstance(first, _RealSettings.Scope):
            args = (ini, *args)
        elif isinstance(first, str) and not isinstance(args[1:2] and args[1], _RealSettings.Format):
            args = (ini, user, *args)  # organisation[, application]; not (file name, format)
        super().__init__(*args)


def _use_settings_dir(path: Path) -> None:
    for form in (_RealSettings.Format.NativeFormat, _RealSettings.Format.IniFormat):
        _RealSettings.setPath(form, _RealSettings.Scope.UserScope, str(path))


# Replaced while this file is imported, so that every later
# ``from PySide6.QtCore import QSettings`` gets the replacement.
QtCore.QSettings = _IniSettings
_RealSettings.setDefaultFormat(_RealSettings.Format.IniFormat)
QtCore.QCoreApplication.setOrganizationName("posetrak-test")
QtCore.QCoreApplication.setApplicationName("posetrak-test")
_use_settings_dir(_STORES / "settings")


@pytest.fixture(autouse=True)
def own_settings():
    """The directory holding this test's QSettings."""
    path = _STORES / f"settings-{next(_numbers)}"
    _use_settings_dir(path)
    QtCore.QCoreApplication.setOrganizationName("posetrak-test")
    QtCore.QCoreApplication.setApplicationName("posetrak-test")
    return path


@pytest.fixture(autouse=True)
def _own_computer_locks(monkeypatch):
    """Locks that hold for the whole computer hold for one test only."""
    path = _STORES / f"locks-{next(_numbers)}"
    path.mkdir()
    monkeypatch.setattr("posetrak.db.file_lock.COMPUTER", path)


@pytest.fixture(autouse=True)
def _own_verified_files(monkeypatch):
    monkeypatch.setenv("POSETRAK_VERIFIED_FILES", str(_STORES / f"{next(_numbers)}.db"))


@pytest.fixture(autouse=True)
def _collect_windows_on_the_main_thread():
    """As in the application: no worker thread of a later test destroys the windows that a test left behind."""
    yield
    if QtCore.QCoreApplication.instance() is not None:
        from app.qt_garbage import collect_if_due

        collect_if_due()
