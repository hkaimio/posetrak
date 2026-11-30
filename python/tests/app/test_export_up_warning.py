# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from app.ui import content_panels


@pytest.mark.parametrize("fmt", ["bvh", "usd", "gltf"])
@pytest.mark.parametrize("panel", [content_panels.PersonPanel, content_panels.TrackingRunPanel])
def test_export_shows_the_unknown_up_warning_before_asking_for_a_file(
        qapp, monkeypatch, panel, fmt):
    shown = []
    monkeypatch.setattr(content_panels, "unknown_up_warning", lambda conn, run_id: f"{run_id} up?")
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[2]))
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *args: shown.append("file dialog") or ("", ""))
    item = SimpleNamespace(data=lambda role: "run1")
    stub = SimpleNamespace(_conn=None, _run_id="run1", _session_path="session.db",
                           _run_list=SimpleNamespace(currentItem=lambda: item))

    getattr(panel, f"_export_{fmt}")(stub)

    assert shown == ["run1 up?", "file dialog"]
