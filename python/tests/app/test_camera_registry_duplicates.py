# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The camera dialogs point out a row that is probably registered already, and save it when asked again."""

from __future__ import annotations

from app.setup.camera_registry import InlineCreateCameraDialog, ModelDialog
from posetrak.db.db import create_camera_instance, create_camera_model, create_registry, create_session


def test_a_probable_duplicate_model_is_saved_only_on_the_second_try(qapp, tmp_path) -> None:
    conn = create_registry(tmp_path / "registry.db")
    create_camera_model(conn, manufacturer="Maker", model_name="Action 13")
    dialog = ModelDialog(conn)
    dialog._manufacturer.setText("maker")
    dialog._model_name.setText("ACTION-13")
    count = "SELECT COUNT(*) FROM camera_models"
    dialog._accept()
    assert "Probably registered already" in dialog._error.text() and conn.execute(count).fetchone()[0] == 1
    dialog._accept()
    assert conn.execute(count).fetchone()[0] == 2
    conn.close()


def test_a_camera_created_during_setup_is_compared_with_the_registry(qapp, tmp_path) -> None:
    registry, session = create_registry(tmp_path / "registry.db"), create_session(tmp_path / "session.db")
    model = create_camera_model(registry, model_name="Action 13")
    create_camera_instance(registry, model, label="cam1", serial_number="S1")
    dialog = InlineCreateCameraDialog(session, registry)
    dialog._model_combo.current_model_id = lambda: model
    dialog._label.setText("cam9")
    dialog._serial.setText("S1")
    dialog._accept()
    assert "cam1" in dialog._error.text()
    assert session.execute("SELECT COUNT(*) FROM camera_instances").fetchone()[0] == 0
    registry.close()
    session.close()
