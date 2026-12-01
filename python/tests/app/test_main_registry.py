# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The application opens the registry named by POSETRAK_REGISTRY."""
import pytest

import app.ui.main
import app.ui.main_window
from posetrak.db.db import DEFAULT_REGISTRY_PATH


@pytest.mark.parametrize("variable", ["scratch", "", None])
def test_registry_path(monkeypatch, tmp_path, variable):
    scratch = tmp_path / "registry.db"
    if variable is None:
        monkeypatch.delenv("POSETRAK_REGISTRY", raising=False)
    else:
        monkeypatch.setenv("POSETRAK_REGISTRY", str(scratch) if variable else "")
    opened = []

    class _Stop(Exception):
        pass

    def open_registry(path, on_backup=None):
        opened.append(path)
        raise _Stop

    monkeypatch.setattr("PySide6.QtWidgets.QApplication", lambda argv: _Application())
    monkeypatch.setattr(app.ui.main_window, "open_or_create_registry", open_registry)
    with pytest.raises(_Stop):
        app.ui.main.main()
    assert opened == [scratch if variable else DEFAULT_REGISTRY_PATH]


class _Application:
    def setApplicationName(self, name):
        pass

    def setOrganizationName(self, name):
        pass
