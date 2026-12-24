# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Opening capture folders of another computer in the application."""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from app.ui.main_window import MainWindow
from app.ui.open_capture_folder import OpenCaptureFolderDialog, capture_folders
from posetrak.db.db import create_registry
from tests.app.conftest import wait_until
from tests.db.test_capture_db import Host, _own_hash_store, folder, laptop, pc  # noqa: F401


def _finished(qapp, dialog, *, copy=False):
    wait_until(qapp, lambda: dialog._task is None, 120)
    if not dialog.open_button.isHidden():
        dialog.copy_box.setChecked(copy)
        dialog.open_button.click()
    wait_until(qapp, lambda: dialog._process is None, 120)
    return dialog


def _open(qapp, host, folder):  # noqa: F811
    session_id = host.sql("SELECT id FROM mocap_sessions")[0][0]
    return _finished(qapp, OpenCaptureFolderDialog(folder, host.path, session_id, None))


def test_which_folders_are_meant(tmp_path):
    for name in ("capture-002", "capture-001"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "capture.json").write_text("{}")
    (tmp_path / "notes").mkdir()
    assert [p.name for p in capture_folders(tmp_path)] == ["capture-001", "capture-002"]
    assert capture_folders(tmp_path / "capture-002") == [tmp_path / "capture-002"]


def test_a_folder_is_opened_and_its_differences_can_be_taken(qapp, laptop, folder, pc):  # noqa: F811
    dialog = _open(qapp, pc, folder.parent)
    assert dialog.capture_ids == ["capture"], dialog.output.toPlainText()
    assert dialog.status.text() == "1 capture opened." and dialog.differences.count() == 0
    trial = pc.sql("SELECT id FROM trials")[0][0]
    laptop.sql("UPDATE trials SET name = 'laptop'")
    laptop.write(folder)
    pc.sql("UPDATE trials SET name = 'pc'")

    dialog = _open(qapp, pc, folder)
    assert dialog.differences.count() >= 1 and not dialog.take_button.isHidden(), dialog.output.toPlainText()
    item = next(dialog.differences.item(i) for i in range(dialog.differences.count())
                if "name" in dialog.differences.item(i).text())
    item.setCheckState(Qt.CheckState.Checked)
    dialog.take_button.click()
    _finished(qapp, dialog)
    assert pc.sql(f"SELECT name FROM trials WHERE id = '{trial}'")[0][0] == "laptop"
    assert dialog.capture_ids == ["capture"]


def test_a_taken_number_asks_for_another(qapp, folder, pc, monkeypatch):  # noqa: F811
    session_id = pc.sql("SELECT id FROM mocap_sessions")[0][0]
    pc.sql(f"INSERT INTO captures (id, session_id, capture_number) VALUES ('own', '{session_id}', 1)")
    asked = []
    monkeypatch.setattr(QInputDialog, "getInt", lambda *a: (asked.append(a[2]), (17, True))[1])
    dialog = _open(qapp, pc, folder)
    assert len(asked) == 1 and dialog.capture_ids == ["capture"], dialog.output.toPlainText()
    assert pc.sql("SELECT capture_number FROM captures WHERE id = 'capture'")[0][0] == 17


def test_stopping_leaves_the_session_as_it_was(qapp, folder, pc, monkeypatch):  # noqa: F811
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    session_id = pc.sql("SELECT id FROM mocap_sessions")[0][0]
    dialog = OpenCaptureFolderDialog(folder, pc.path, session_id, None)
    dialog.show()
    wait_until(qapp, lambda: dialog._task is None)
    dialog.open_button.click()
    wait_until(qapp, lambda: dialog._process is not None)
    dialog.close()
    assert dialog._process is None and pc.sql("SELECT COUNT(*) FROM captures")[0][0] == 0


def test_paths_relative_to_the_start_folder(qapp, folder, pc, tmp_path, monkeypatch):  # noqa: F811
    create_registry(tmp_path / "registry.db").close()
    monkeypatch.chdir(tmp_path)
    session_id = pc.sql("SELECT id FROM mocap_sessions")[0][0]
    dialog = _finished(qapp, OpenCaptureFolderDialog(
        folder.relative_to(tmp_path), pc.path.relative_to(tmp_path), session_id, Path("registry.db")))
    assert dialog.capture_ids == ["capture"], dialog.output.toPlainText()


def test_a_folder_without_a_capture_is_said(qapp, pc, tmp_path):  # noqa: F811
    (tmp_path / "empty").mkdir()
    dialog = _open(qapp, pc, tmp_path / "empty")
    assert dialog.status.text().startswith("No capture was found there") and dialog.close_button.text() == "Close"


def test_the_main_window_shows_the_opened_capture(qapp, folder, pc, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(folder))
    monkeypatch.setattr(OpenCaptureFolderDialog, "exec", lambda dialog: _finished(qapp, dialog))
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    try:
        assert not window._open_folder_act.isEnabled()
        assert window.open_session_file(pc.path)
        window._open_folder_act.trigger()
        assert window._content.widget(1)._capture_id == "capture"
    finally:
        window.close()


def test_the_videos_are_copied_when_asked(qapp, folder, pc):  # noqa: F811
    session_id = pc.sql("SELECT id FROM mocap_sessions")[0][0]
    dialog = OpenCaptureFolderDialog(folder, pc.path, session_id, None)
    wait_until(qapp, lambda: dialog._task is None)
    assert not dialog.copy_box.isChecked() and "free)" in dialog.copy_box.text()
    _finished(qapp, dialog, copy=True)
    assert dialog.capture_ids == ["capture"], dialog.output.toPlainText()
    assert dialog.bar.maximum() in (0, 100)
    path = pc.sql("SELECT file_path FROM capture_videos")[0][0]
    assert Path(path).is_relative_to(pc.path.parent / "videos")
