# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Settings written by a test must not reach the user's own store.

Only the location of each QSettings is inspected, so a failure writes nothing.
"""

from pathlib import Path

import pytest
from PySide6.QtCore import QSettings

from app.ui import main_window

_NATIVE, _USER = QSettings.Format.NativeFormat, QSettings.Scope.UserScope
_APP = (main_window._SETTINGS_ORG, main_window._SETTINGS_APP)


@pytest.mark.parametrize("args", [(), _APP, (_USER, *_APP), (_NATIVE, _USER, *_APP)])
def test_settings_stay_in_the_test_directory(qapp, own_settings, args):
    for settings_class in (QSettings, main_window.QSettings):
        assert Path(settings_class(*args).fileName()).is_relative_to(own_settings)


def test_a_named_settings_file_is_kept(tmp_path):
    path = tmp_path / "ui.ini"
    assert Path(QSettings(str(path), QSettings.Format.IniFormat).fileName()) == path


def test_main_window_settings_stay_in_the_test_directory(qapp, own_settings, tmp_path):
    from posetrak.db.db import create_registry

    window = main_window.MainWindow(create_registry(tmp_path / "registry.db"))
    try:
        assert Path(window._settings.fileName()).is_relative_to(own_settings)
    finally:
        window.close()
