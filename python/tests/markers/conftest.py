# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Dot view tests keep their layout choice in a settings file of their own, not the user's."""

import pytest


@pytest.fixture(autouse=True)
def _isolated_dot_view_settings(tmp_path, monkeypatch):
    try:
        from PySide6.QtCore import QSettings

        from app.ui import dot_view
    except ImportError:
        return
    monkeypatch.setattr(dot_view, "_settings", lambda: QSettings(str(tmp_path / "ui.ini"), QSettings.IniFormat))
