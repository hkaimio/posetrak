# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Assigning persons and finalising a pose detection run on a policy time map.

The detection run is made by the real job over real videos and a real time map,
with stand-in boxes and keypoints (see test_policy_detection). Camera a has
extrinsics, camera b has none, and camera b has an unqualified stretch.
"""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QMessageBox

from app.pose.stitcher_panel import StitcherPanel
from app.ui.content_panels import StandaloneRunPanel
from app.ui.main_window import MainWindow
from posetrak.db.db import create_registry
from posetrak.detection import assign_run as assign_module
from tests.app.test_policy_detection import _GAP, _RATE, policy_run  # noqa: F401  (fixture)

_FIRST, _COUNT = 41, 39  # native ordinals of the run's range in both cameras


@pytest.fixture
def messages(monkeypatch):
    """Texts of the message boxes the panel opens; questions are answered Yes."""
    shown = []
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, lambda parent, title, text, *a: shown.append(text))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: shown.append(self.text()))
    return shown


@pytest.fixture
def editor(qapp, policy_run):  # noqa: F811
    conn, _, run_id, _ = policy_run
    panel = StandaloneRunPanel(conn, run_id)
    yield conn, run_id, panel._stitcher_panel
    panel.shutdown()


def _assign_all(stitcher, name="Alice"):
    for video_id, track_id, first in sorted(stitcher._stitcher.get_spans()):
        stitcher._do_assign(video_id, track_id, first, name)


def test_editor_places_tracks_on_the_shared_timeline(editor):
    conn, _, stitcher = editor
    widget = stitcher._stitcher
    spans = widget.get_spans()
    assert set(spans.values()) == {(_FIRST, _FIRST + _COUNT - 1)}
    for t0, t1 in widget.get_time_spans().values():
        assert (t0, t1) == pytest.approx((_FIRST / _RATE, (_FIRST + _COUNT - 1) / _RATE))
    stitcher._on_time_hovered(55 / _RATE)
    assert "gopro_a: 55 (wand seen)" in stitcher._status_label.text()
    assert "gopro_b: 55 (estimated, long gap)" in stitcher._status_label.text()


def test_crop_under_the_cursor_is_the_exact_frame(editor):
    conn, _, stitcher = editor
    crop = stitcher._crop_panel
    ordinal = _GAP.start + 2
    stitcher._on_bar_hovered("video-b", 1, _FIRST, ordinal)
    assert not crop._image_label.pixmap().isNull()
    assert crop._info_label.text() == f"gopro_b t1 f{ordinal}\n{ordinal / _RATE:.3f} s · estimated, long gap"
    # A neighbouring crop never stands in for a missing one.
    conn.execute("DELETE FROM frame_cache_entries WHERE shot_video_id='video-b' AND frame_idx=?", (ordinal,))
    stitcher._on_bar_hovered("video-b", 1, _FIRST, ordinal)
    assert crop._image_label.text() == f"No crop for frame {ordinal}"


def test_finalise_shows_frames_per_camera_with_long_gaps(editor, messages):
    conn, run_id, stitcher = editor
    assert stitcher._sequence_label.isHidden()
    _assign_all(stitcher)
    assert stitcher.apply()
    summary = stitcher._sequence_label.text()
    assert f"gopro_a: {_COUNT} frames (0 with their time estimated over a long gap)" in summary
    assert (f"gopro_b: {_COUNT} frames ({len(_GAP)} with their time estimated over a long gap) · no extrinsics: "
            "the tracker refuses a sequence with this camera") in summary
    assert summary.count("no extrinsics") == 1
    assert summary in messages[-1]
    sequence = conn.execute("SELECT id, sync_config_id FROM pose_observation_sequences").fetchone()
    assert conn.execute("SELECT COUNT(*) FROM sync_observation_spaces WHERE sequence_id=?",
                        (sequence[0],)).fetchone()[0] == 2
    # Reopening restores the assignments and the summary.
    reopened = StandaloneRunPanel(conn, run_id)
    assert reopened._stitcher_panel._sequence_label.text() == summary
    assert set(reopened._stitcher_panel._assignments.values()) == {"Alice"}
    assert not reopened.has_unsaved_changes()


def test_camera_without_observations_is_named_and_a_second_finalise_is_refused(editor, messages):
    conn, _, stitcher = editor
    stitcher._do_assign("video-a", 1, _FIRST, "Alice")
    assert stitcher.apply()
    assert "gopro_b: no observations" in stitcher._sequence_label.text()
    stored = ("SELECT s.id, COUNT(*) FROM pose_observation_sequences s "
              "JOIN pose_observations o ON o.sequence_id=s.id")
    before = tuple(conn.execute(stored).fetchone())
    stitcher._do_assign("video-b", 1, _FIRST, "Alice")
    assert not stitcher.apply()
    assert "Cannot re-finalise" in messages[-1] and "Create a new detection run" in messages[-1]
    assert tuple(conn.execute(stored).fetchone()) == before
    assert stitcher.is_dirty


def _result(rows):
    report = {"checks": [{"kind": "split", "t0": 50 / _RATE, "t1": 51 / _RATE, "persons": ["Alice"], "frames": []}]}
    persons = [{"name": "Alice", "instants": 1, "first_s": 0.0, "last_s": 1.0, "seeded": False}]
    return assign_module.AssignResult(rows, [], [], persons, {}, [], report)


def test_auto_assign_shows_unsaved_rows_for_correction(editor, messages, monkeypatch):
    conn, run_id, stitcher = editor
    calls = []

    def fake(session, run, **options):
        calls.append(options)
        return _result([assign_module.Row("video-a", 1, "Alice", _FIRST + 5, _FIRST + 14)])

    monkeypatch.setattr(assign_module, "assign_run", fake)
    stitcher._do_assign("video-b", 1, _FIRST, "Hand made")
    stitcher._auto_btn.click()
    assert calls == [{"persons": 1}]
    assert stitcher._assignments == {("video-a", 1, _FIRST + 5): "Alice"}
    assert stitcher._stitcher.get_spans()[("video-a", 1, _FIRST + 5)] == (_FIRST + 5, _FIRST + 14)
    assert stitcher.is_dirty
    assert stitcher._check_combo.count() == 2
    assert "gopro_a: 1 segments" in messages[-1] and "gopro_b: 0 segments" in messages[-1]
    assert conn.execute("SELECT COUNT(*) FROM detection_track_assignments").fetchone()[0] == 0
    assert assign_module.load_report(stitcher._database_path(), run_id) is not None


def test_auto_assign_shows_the_service_refusal(editor, messages):
    conn, _, stitcher = editor
    _assign_all(stitcher)
    assert stitcher.apply()
    before = dict(stitcher._assignments)
    stitcher._auto_btn.click()  # the stored rows make the real service refuse
    assert messages[-1].startswith("Auto-assign refused: this detection run already has stored")
    assert "Assign manually" in messages[-1] and "--" not in messages[-1]
    assert "detect assign" not in stitcher._auto_btn.toolTip()
    assert stitcher._assignments == before and not stitcher.is_dirty


def test_run_without_native_producers_is_refused_with_the_reason(qapp, policy_run):  # noqa: F811
    conn, _, run_id, _ = policy_run
    conn.execute("DELETE FROM detection_video_spaces")
    panel = StandaloneRunPanel(conn, run_id)
    assert panel._stitcher_panel is None and panel.findChild(StitcherPanel) is None
    assert any("Cannot assign persons on this run." in label.text() and "Missing native producer" in label.text()
               for label in panel.findChildren(QLabel))


def test_crop_skeleton_follows_the_pose_model(editor):
    conn, _, stitcher = editor
    edges = stitcher._crop_panel._draw_options["edges"]
    assert edges and np.max(edges) < 17


@pytest.mark.parametrize("way", ["button", "ctrl+s", "file menu", "apply and leave"])
def test_every_way_of_saving_confirms_that_it_is_final(
        qapp, policy_run, messages, monkeypatch, tmp_path, way):  # noqa: F811
    conn, _, run_id, _ = policy_run
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    run_panel = StandaloneRunPanel(conn, run_id)
    window._swap_content(run_panel)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    stitcher = run_panel._stitcher_panel
    assert stitcher._apply_btn.text() == "Confirm persons"
    _assign_all(stitcher)
    asked = []
    answer = [QMessageBox.StandardButton.Cancel]

    def question(parent, title, text, *args):
        asked.append(text)
        return answer[0]

    monkeypatch.setattr(QMessageBox, "question", question)
    # The "Unsaved changes" prompt of leaving the panel: press "Apply & Leave".
    monkeypatch.setattr(QMessageBox, "exec", lambda self: None)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: next(
        b for b in self.buttons() if b.text() == "Apply & Leave"))

    def save():
        if way == "button":
            stitcher._apply_btn.click()
        elif way == "ctrl+s":
            stitcher._person_combo.setFocus()
            QTest.keyClick(stitcher._person_combo, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        elif way == "file menu":
            (action,) = [a for a in window.findChildren(QAction) if a.text() == "&Save"]
            action.trigger()
        else:
            window._swap_content(QLabel("next"))

    def sequences():
        return conn.execute("SELECT COUNT(*) FROM pose_observation_sequences").fetchone()[0]

    save()
    assert len(asked) == 1 and "This is final" in asked[0] and "run detection again" in asked[0]
    assert sequences() == 0 and stitcher.is_dirty
    assert window._content.widget(1) is run_panel

    answer[0] = QMessageBox.StandardButton.Yes
    save()
    assert len(asked) == 2 and sequences() == 1
    assert (window._content.widget(1) is run_panel) is (way != "apply and leave")
    window.close()


def test_a_finalised_run_is_refused_without_asking_again(editor, messages, monkeypatch):
    _, _, stitcher = editor
    _assign_all(stitcher)
    assert stitcher.apply()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: pytest.fail("asked"))

    assert not stitcher.apply()
    assert "Cannot re-finalise" in messages[-1]
