# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Background file hashing of capture videos and what the UI shows of it."""

import hashlib
import threading
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt

from app.setup import video_hash
from app.setup.video_hash import HashStatus, video_hasher
from app.setup.wand_sync_dialog import CreateWandSyncDialog
from app.ui.content_panels import CapturePanel
from posetrak.db import video_hashes
from posetrak.db.db import add_capture_video, create_session
from posetrak.db.video_hashes import hash_file, store_video_hash, unhashed_videos
from tests.app.conftest import wait_until
from tests.db.test_wand_analysis import stored_fixture  # noqa: F401 -- fixture

_ACTIVE = (HashStatus.QUEUED, HashStatus.CHECKING)


@pytest.fixture
def session(qapp, tmp_path):
    conn = create_session(tmp_path / "session.db")
    conn.execute("INSERT INTO mocap_sessions (id, recorded_at) VALUES ('s', 'x')")
    conn.execute("INSERT INTO captures (id, session_id, capture_number) VALUES ('c', 's', 1)")
    conn.commit()
    yield conn
    video_hasher().shutdown()
    conn.close()


def _video(conn, path, content=b"video"):
    if content is not None:
        path.write_bytes(content)
    return add_capture_video(conn, "c", "camera", path.as_posix(), 0, 9, 30.0)


def _stored(conn, video_id):
    return conn.execute("SELECT sha256 FROM capture_videos WHERE id=?", (video_id,)).fetchone()[0]


def _settle(qapp, conn, *ids):
    wait_until(qapp, lambda: all(
        video_hasher().state(conn, i).status not in _ACTIVE for i in ids))


def test_hash_file_reports_progress_cancels_and_refuses_a_changing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(video_hashes, "_CHUNK", 4)
    path = tmp_path / "f"
    path.write_bytes(b"0123456789")
    seen = []

    identity = hash_file(path, progress=lambda *p: seen.append(p))

    assert identity.sha256 == hashlib.sha256(b"0123456789").hexdigest()
    assert identity.size == 10 and identity.mtime_ns == path.stat().st_mtime_ns
    assert seen == [(4, 10), (8, 10), (10, 10)]
    with pytest.raises(InterruptedError):
        hash_file(path, cancelled=lambda: True)
    with pytest.raises(ValueError, match="changed"):
        hash_file(path, progress=lambda *p: path.write_bytes(b"other content"))


def test_a_recorded_hash_or_a_moved_file_is_not_overwritten(session, tmp_path):
    video = _video(session, tmp_path / "a.mp4")
    database = tmp_path / "session.db"
    path = (tmp_path / "a.mp4").as_posix()

    assert not store_video_hash(database, video, path + ".old", "1" * 64)
    assert store_video_hash(database, video, path, "2" * 64)
    assert not store_video_hash(database, video, path, "3" * 64)
    assert _stored(session, video) == "2" * 64 and unhashed_videos(session, "c") == []


def test_missing_hashes_are_stored_and_failures_are_retried_on_request(qapp, session, tmp_path):
    good = _video(session, tmp_path / "a.mp4")
    missing = _video(session, tmp_path / "b.mp4", content=None)

    video_hasher().check(session, "c")
    _settle(qapp, session, good, missing)

    assert _stored(session, good) == hashlib.sha256(b"video").hexdigest()
    state = video_hasher().state(session, missing)
    assert state.status is HashStatus.FAILED and state.reason == "file not found"
    (tmp_path / "b.mp4").write_bytes(b"back")
    video_hasher().check(session, "c")
    assert video_hasher().state(session, missing).status is HashStatus.FAILED
    video_hasher().check(session, "c", retry=True)
    _settle(qapp, session, missing)
    assert _stored(session, missing) == hashlib.sha256(b"back").hexdigest()


def test_the_check_waits_for_another_writer(qapp, session, tmp_path, monkeypatch):
    monkeypatch.setattr(video_hashes, "_WRITE_WAIT_MS", 20)
    video = _video(session, tmp_path / "a.mp4")
    session.execute("UPDATE captures SET label='held'")  # an open write transaction

    video_hasher().check(session, "c")
    threading.Event().wait(0.5)
    qapp.processEvents()
    assert video_hasher().state(session, video).status is HashStatus.CHECKING
    session.commit()
    _settle(qapp, session, video)

    assert _stored(session, video)


def test_cancel_stops_the_running_and_the_waiting_check(qapp, session, tmp_path, monkeypatch):
    first = _video(session, tmp_path / "a.mp4")
    second = _video(session, tmp_path / "b.mp4")
    started = threading.Event()

    def slow(path, cancelled, progress):
        started.set()
        while not cancelled():
            threading.Event().wait(0.01)
        raise InterruptedError("File check cancelled")

    monkeypatch.setattr(video_hash, "hash_file", slow)
    video_hasher().check(session, "c")
    assert started.wait(20)
    video_hasher().cancel(session, "c")
    _settle(qapp, session, first, second)

    for video in (first, second):
        assert video_hasher().state(session, video).status is HashStatus.CANCELLED
        assert _stored(session, video) is None
    video_hasher().check(session, "c")  # reopening does not restart a cancelled check
    assert video_hasher().state(session, first).status is HashStatus.CANCELLED


def test_a_signal_left_over_from_a_stopped_check_does_not_end_the_next_one(
        qapp, session, tmp_path, monkeypatch):
    video = _video(session, tmp_path / "a.mp4")
    video_hasher().check(session, "c")
    video_hasher()._job.wait()  # ended, its signals not delivered yet
    video_hasher().shutdown()
    session.execute("UPDATE capture_videos SET sha256=NULL")
    session.commit()
    release = threading.Event()

    def gated(path, cancelled, progress):
        while not (release.wait(0.01) or cancelled()):
            pass
        return hash_file(path)

    monkeypatch.setattr(video_hash, "hash_file", gated)
    video_hasher().check(session, "c")
    threading.Timer(2, release.set).start()  # a wrong wait() ends instead of hanging
    qapp.processEvents()
    state = video_hasher().state(session, video)
    release.set()

    assert state.status is HashStatus.CHECKING
    _settle(qapp, session, video)
    assert _stored(session, video)


def test_opening_the_capture_checks_the_files_and_hides_the_row(qapp, session, tmp_path):
    video = _video(session, tmp_path / "a.mp4")

    panel = CapturePanel(session, "c", tmp_path / "session.db")
    row = panel.findChild(video_hash.VideoHashRow)
    assert not row.isHidden() and "check" in row.label.text()
    _settle(qapp, session, video)

    assert _stored(session, video) and row.isHidden()
    panel.shutdown()
    panel.close()


def test_new_capture_wizard_checks_what_it_wrote(qapp, session, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMainWindow, QWizard
    from app.ui.main_window import MainWindow

    video = _video(session, tmp_path / "a.mp4")

    def written_then_cancelled(wizard):
        wizard.new_shot_ids = ["c"]
        wizard.db_context.begin_page()  # the next page, cancelled while open
        unhashed_videos(session, "c")
        return QWizard.DialogCode.Rejected

    monkeypatch.setattr(QWizard, "exec", written_then_cancelled)
    window = QMainWindow()
    window._session_conn, window._session_id, window._registry_conn = session, "s", None

    MainWindow._launch_capture_wizard(window)
    _settle(qapp, session, video)

    assert _stored(session, video) and not session.in_transaction


def test_video_added_on_the_sync_page_is_checked_after_the_commit(qapp, session, tmp_path,
                                                                  monkeypatch):
    from app.setup import page_sync
    from app.setup.db_context import DBContext

    path = tmp_path / "late.mp4"
    path.write_bytes(b"late")
    monkeypatch.setattr(page_sync.QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr(page_sync, "_probe_video", lambda p: (30.0, 10))
    checked = []

    def stop_after_check(conn, capture_id, **_):
        checked.append((capture_id, len(unhashed_videos(conn, capture_id)), conn.in_transaction))
        raise StopIteration  # the rest of the handler only redraws the page

    monkeypatch.setattr(video_hasher(), "check", stop_after_check)
    page = SimpleNamespace(_ctx=DBContext(session, "s"), _shot_id="c")
    owner = next(c for c in vars(page_sync).values()
                 if isinstance(c, type) and "_on_add_video" in vars(c))

    with pytest.raises(StopIteration):
        owner._on_add_video(page)

    assert checked == [("c", 1, False)]


def test_wand_sync_dialog_says_why_a_camera_is_off_and_enables_it_when_checked(
        qapp, stored_fixture, tmp_path, monkeypatch):  # noqa: F811
    conn, *_ = stored_fixture
    original = conn.execute("SELECT sha256 FROM capture_videos WHERE id='v1'").fetchone()[0]
    conn.execute("UPDATE capture_videos SET sha256=NULL WHERE id='v1'")
    conn.commit()
    release = threading.Event()

    def gated(path, cancelled, progress):
        progress(1, 2)
        while not release.wait(0.01):
            if cancelled():
                raise InterruptedError("File check cancelled")
        return hash_file(path)

    monkeypatch.setattr(video_hash, "hash_file", gated)
    dialog = CreateWandSyncDialog(conn, tmp_path / "session.db", "capture", {"v1": "cam 1"})
    row = dialog.findChild(video_hash.VideoHashRow)
    table = dialog.video_table
    table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    assert "press Check files now" in table.item(1, 7).text()

    row.check_button.click()
    wait_until(qapp, lambda: "(50 %)" in table.item(1, 7).text())
    assert "wait until it finishes" in row.label.text() and row.cancel_button.isEnabled()
    assert "1 file(s) are still being checked" in dialog.notice_label.text()
    release.set()
    wait_until(qapp, lambda: table.item(1, 7).text() == "")

    assert [v.video_id for v in dialog.chosen_videos()] == ["v1", "v2"]  # the untick stays
    assert row.isHidden()
    assert conn.execute("SELECT sha256 FROM capture_videos WHERE id='v1'").fetchone()[0] == original
    dialog.close()
