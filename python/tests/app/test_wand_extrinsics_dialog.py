# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0

"""Offscreen state tests for the thin wand extrinsics setup UI."""

from __future__ import annotations

import sqlite3
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox, QPushButton

from app.setup import wand_extrinsics_dialog
from app.setup.wand_extrinsics_dialog import (
    WandApplyConfirmationDialog,
    WandExtrinsicsDialog,
    WandExtrinsicsWorker,
    _floor_stop_confirmation_text,
)
from app.setup.page_extrinsics import ExtrinsicsStatusDialog
from posetrak.db.db import create_mocap_session, create_session
from posetrak.sync.policy_frames import CameraTiming
from tests.app.conftest import close_window, wait_until


_FLOOR_OFFSET_BODY = """
ground_reference:
  schema: posetrak.wand-ground-reference.v1
  join_definition: synthetic T junction
  join_body_xyz_m: [0, 0, 0]
  leg_axis_body: [1, 0, 0]
  hat_axis_body: [0, 1, 0]
  join_to_floor_m: 0.1
  uncertainty_m: 0.002
  method: synthetic
"""


@pytest.fixture()
def dialog_inputs(tmp_path):
    session = create_session(tmp_path / "wand-ui-session.db")
    session_id = create_mocap_session(session, location="UI test")
    session.execute(
        "INSERT INTO captures(id,session_id,capture_number) VALUES('cap1',?,1)",
        (session_id,),
    )
    session.execute(
        "INSERT INTO camera_models(id,manufacturer,model_name) VALUES('model1','test','test')"
    )
    session.execute(
        "INSERT INTO camera_instances(id,camera_model_id,label) VALUES('cam1','model1','camera-1')"
    )
    session.execute(
        "INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps) "
        "VALUES('video1','cap1','cam1','unused.mp4',0,100,30)"
    )
    session.execute(
        "INSERT INTO sync_configs(id,shot_id,created_by,format) "
        "VALUES('sync1','cap1','test','policy-time-map-v2')"
    )
    session.execute(
        "INSERT INTO sync_wand_analyses(sync_config_id,manifest_json,manifest_sha256,qualification_json,qualification_sha256) "
        "VALUES('sync1','{}','m','{}','q')"
    )
    session.execute(
        "INSERT INTO capture_sync_selections(capture_id,sync_config_id) VALUES('cap1','sync1')"
    )
    session.execute(
        "INSERT INTO marker_body_definitions(id,name,yaml_content,created_at) "
        "VALUES('body1','T wand',?,'2026-01-01')", (_FLOOR_OFFSET_BODY,)
    )
    session.commit()
    registry = create_session(tmp_path / "wand-ui-registry.db")
    yield session, registry, session_id
    registry.close()
    session.close()


def _dialog(qapp, inputs, *, registry=True):
    session, registry_conn, session_id = inputs
    return WandExtrinsicsDialog(
        session, registry_conn if registry else None, session_id, ["cap1"]
    )


def _analysis():
    selected = SimpleNamespace(
        provisional=True,
        diagnostics={
            "splits": [{
                "held_out": {
                    "reprojection_px": {"camera-1": {"p95": 0.8, "n": 8}},
                    "rigid_shape_rms_m": {"p95": 0.002},
                    "per_pose": [],
                },
                "fit_observation_diagnostics": [],
                "baselines_m": {"camera-1/camera-2": 1.25},
                "stops": [],
            }],
        },
        calibration=None,
    )
    return SimpleNamespace(
        capture_id="cap1", sync_config_id="sync1", marker_body_id="body1",
        camera_instance_ids=["cam1"], selected=selected, candidate_calibration=None,
        start_s=2.0, end_s=3.5,
        diagnostics={
            "ground_stop_proposal": {"proposals": [{
                "index": 4, "start_s": 2.0, "end_s": 3.0,
                "cameras": ["camera-1", "camera-2"], "support_mix": {"observed": 12},
                "pair_spread_ms": 0.2, "per_camera": {},
            }]},
            "stop_records": [{
                "stop_index": 4, "representative_s": 2.5,
                "cameras": ["camera-1", "camera-2"], "support_mix": {"observed": 12},
                "used": True,
            }],
            "exclusion_counts": {"unsupported_timing": 1},
            "camera_run_exclusions": [{
                "camera": "camera-3", "frame_range": [30, 60],
                "reason": "unsupported_timing",
            }],
            "guard_source": "provisional 15 ms guard",
            "coordinate_frame": "camera-origin",
            "ground_frame": {"status": "awaiting_confirmation", "reason": "confirm a floor stop"},
            "tape_comparison": {},
        },
    )


def test_missing_registry_keeps_run_disabled(qapp, dialog_inputs):
    dialog = _dialog(qapp, dialog_inputs, registry=False)
    assert dialog._capture.currentData() == "cap1"
    assert dialog._sync.currentData() == "sync1"
    assert dialog._body.currentData() == "body1"
    assert not dialog._run_button.isEnabled()
    dialog.close()


def test_missing_capture_keeps_run_disabled(qapp, dialog_inputs):
    session, registry, session_id = dialog_inputs
    dialog = WandExtrinsicsDialog(session, registry, session_id, [])
    assert not dialog._capture.currentData()
    assert not dialog._run_button.isEnabled()
    dialog.close()


def test_sync_selection_uses_readable_name_and_short_id(qapp, dialog_inputs):
    dialog = _dialog(qapp, dialog_inputs)
    assert dialog._sync.currentText() == "Optical sync (sync1)"
    assert "policy-time-map-v2" not in dialog._sync.currentText()
    dialog.close()


def test_extrinsics_status_exposes_wand_action(qapp, dialog_inputs):
    session, registry, session_id = dialog_inputs
    without_registry = ExtrinsicsStatusDialog(session, session_id, ["cap1"])
    wand_buttons = [button for button in without_registry.findChildren(QPushButton)
                    if "wand video" in button.text().lower()]
    assert len(wand_buttons) == 1 and not wand_buttons[0].isEnabled()
    without_registry.close()

    with_registry = ExtrinsicsStatusDialog(
        session, session_id, ["cap1"], registry_conn=registry
    )
    wand_buttons = [button for button in with_registry.findChildren(QPushButton)
                    if "wand video" in button.text().lower()]
    assert len(wand_buttons) == 1 and wand_buttons[0].isEnabled()
    with_registry.close()


def test_running_state_shows_progress_and_only_cancel(qapp, dialog_inputs):
    dialog = _dialog(qapp, dialog_inputs)
    dialog._worker = SimpleNamespace(isRunning=lambda: True)
    dialog._busy.setVisible(True)
    dialog._busy.setRange(0, 0)
    dialog._cancel_button.setEnabled(True)
    dialog._update_run_enabled()
    assert not dialog._busy.isHidden()
    assert dialog._cancel_button.isEnabled()
    assert not dialog._run_button.isEnabled()
    dialog._worker = None
    dialog.close()


def test_refusal_text_is_shown_verbatim(qapp, dialog_inputs):
    dialog = _dialog(qapp, dialog_inputs)
    message = "No eligible stop remains after the 15 ms timing guard."
    dialog._on_refused(message, [], {"unsupported timing": 3})
    assert dialog._status.text() == f"Refused: {message}"
    assert "unsupported timing" in dialog._summary.toPlainText()
    dialog.close()


def test_candidate_review_requires_floor_stop_confirmation(qapp, dialog_inputs, monkeypatch):
    dialog = _dialog(qapp, dialog_inputs)
    analysis = _analysis()
    dialog._on_analysis(analysis)
    assert dialog._store_button.isEnabled()
    assert dialog._apply_button.isEnabled()  # saves the result first
    assert dialog._confirm_ground_button.isEnabled()
    assert "Camera-origin coordinates" in dialog._status.text()
    assert "camera-1" in dialog._summary.toPlainText()
    assert dialog._stops.rowCount() == 2
    assert "no timing" in dialog._stops.item(1, 5).text().lower()
    assert "frames: 12 wand seen" in dialog._proposal_note.text()
    summary = dialog._summary.toPlainText()
    assert "0.80 px" in summary
    assert "2.00 mm" in summary
    assert "1.250 m" in summary
    assert "1 camera run - No timing" in summary
    assert "{'observed': 12}" not in summary
    assert "intrinsics=True" not in summary
    assert "policy-time-map-v2" not in summary
    assert dialog._confirm_ground_button.toolTip()
    assert "level floor" in dialog._confirm_ground_button.toolTip()
    assert "join-to-floor" in dialog._confirm_ground_button.toolTip()

    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: (
        asked.append(args[2]) or QMessageBox.StandardButton.Cancel
    ))
    dialog._confirm_ground_stop()
    assert asked and "2.00-3.00 s" in asked[0]
    assert "level floor" in asked[0]
    assert "attest" in asked[0]
    assert "–" not in asked[0]
    assert dialog._ground_stop is None
    dialog.close()


def test_confirming_floor_proposal_reruns_with_selected_stop(qapp, dialog_inputs, monkeypatch):
    dialog = _dialog(qapp, dialog_inputs)
    dialog._on_analysis(_analysis())
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes
    )
    reruns = []
    dialog._run_analysis = lambda **kwargs: reruns.append(kwargs)
    dialog._confirm_ground_stop()
    assert reruns == [{"ground_stop": "4"}]
    dialog.close()


def test_excluding_stop_requires_reason_and_reruns_without_ground_confirmation(qapp, dialog_inputs):
    dialog = _dialog(qapp, dialog_inputs)
    dialog._on_analysis(_analysis())
    dialog._stops.selectRow(0)
    reruns = []
    dialog._run_analysis = lambda **kwargs: reruns.append(kwargs)
    dialog._exclusion_reason.setText("marker was occluded")
    dialog._ground_stop = "4"
    dialog._exclude_selected_stop()
    assert dialog._excluded_stops == {4: "marker was occluded"}
    assert dialog._ground_stop is None
    assert reruns == [{"ground_stop": None}]
    dialog.close()


def test_apply_confirmation_names_provisional_inputs(qapp):
    dialog = WandApplyConfirmationDialog(provisional_intrinsics=True, provisional_timing=True)
    apply = dialog._buttons.button(dialog._buttons.StandardButton.Apply)
    assert not apply.isEnabled()
    assert "provisional" in dialog._status.text().lower()
    assert "15 ms" in dialog._status.text()
    assert dialog._status.toolTip()
    assert dialog._accept_provisional.toolTip()
    dialog._accept_provisional.setChecked(True)
    assert apply.isEnabled()
    apply.click()
    assert dialog.result() == dialog.DialogCode.Accepted
    assert dialog.allow_provisional
    dialog.close()


def test_floor_stop_confirmation_uses_ascii_range_and_explains_attestation():
    text = _floor_stop_confirmation_text({"start_s": 2.0, "end_s": 3.0})
    assert "2.00-3.00 s" in text
    assert "level floor" in text
    assert "attest" in text
    assert "–" not in text



def test_candidate_review_labels_solve_range(qapp, dialog_inputs):
    dialog = _dialog(qapp, dialog_inputs)
    analysis = _analysis()
    assert "Solve range: [2, 3.5) s" in dialog._format_summary(analysis)
    analysis.start_s = analysis.end_s = None
    assert "Solve range: whole take" in dialog._format_summary(analysis)


_REFUSAL = "wand solve range requires finite shared times with start before end"
_UNUSABLE = [("12", "10"), ("10", ""), ("ten", "12")]


def _add_camera(session, number):
    session.execute(
        "INSERT INTO camera_instances(id,camera_model_id,label) VALUES(?,'model1',?)",
        (f"cam{number}", f"camera-{number}"),
    )
    session.execute(
        "INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,"
        "last_video_frame,actual_fps) VALUES(?,'cap1',?,'unused.mp4',0,100,30)",
        (f"video{number}", f"cam{number}"),
    )
    session.commit()


def _enter(edit, text):
    edit.setText(text)
    edit.editingFinished.emit()


@pytest.fixture()
def timed(qapp, dialog_inputs, monkeypatch):
    """A dialog whose sync config has a clock for camera-1 and camera-2 of three.

    Yields the dialog and the workers it would have started.
    """
    _add_camera(dialog_inputs[0], 2)
    _add_camera(dialog_inputs[0], 3)
    timing = CameraTiming(
        (), np.array([10.0, 11.0, 12.0, 13.0]), np.array([0, 1, 3, 3], dtype=np.int8))  # 3: unqualified
    monkeypatch.setattr(
        wand_extrinsics_dialog.SupportView, "timing",
        lambda self, config_id: {"video1": timing, "video2": timing})
    dialog = _dialog(qapp, dialog_inputs)
    started = []
    monkeypatch.setattr(WandExtrinsicsWorker, "start", lambda self: started.append(self))
    yield dialog, started
    dialog.close()


def test_cameras_with_a_sync_clock_start_ticked_and_none_disables_run(timed):
    dialog, started = timed
    checks = dialog._camera_checks
    assert [(c.text(), c.isChecked()) for c in checks] == [
        ("camera-1", True), ("camera-2", True), ("camera-3", False)]
    checks[2].setChecked(True)
    dialog._run_button.click()
    assert started[0]._scope == {
        "camera_labels": ("camera-1", "camera-2", "camera-3"), "start_s": None, "end_s": None,
        "scan_cache": dialog._scans}
    for check in checks:
        check.setChecked(False)
    assert not dialog._run_button.isEnabled()


def test_typed_range_reaches_the_service_with_either_decimal_separator(timed, monkeypatch):
    dialog, started = timed
    _enter(dialog._start_edit, "10,5")
    _enter(dialog._end_edit, "12.5")
    dialog._run_button.click()
    seen = {}
    monkeypatch.setattr(
        wand_extrinsics_dialog, "analyze_wand_capture",
        lambda *conns, **kwargs: seen.update(kwargs, rows=[c.row_factory for c in conns]))
    started[0].run()
    assert seen["rows"] == [sqlite3.Row, sqlite3.Row]  # as the command line opens them
    assert (seen["start_s"], seen["end_s"]) == (10.5, 12.5)
    assert seen["camera_labels"] == ("camera-1", "camera-2")


def test_support_shares_follow_the_range_and_show_the_core_refusal(timed):
    dialog, _ = timed
    table = dialog._support.camera_table
    assert table.item(0, 5).text() == "50.00 % (2)"  # unqualified, all frames
    _enter(dialog._start_edit, "10")
    _enter(dialog._end_edit, "12")
    assert [table.item(0, c).text() for c in (2, 3, 5)] == [
        "50.00 % (1)", "50.00 % (1)", "0.00 % (0)"]
    for start, end in _UNUSABLE:
        _enter(dialog._start_edit, start)
        _enter(dialog._end_edit, end)
        assert _REFUSAL in dialog._support.detail_label.text()
        assert table.rowCount() == 0


@pytest.mark.parametrize("start,end", _UNUSABLE)
def test_service_refuses_an_unusable_range_verbatim(timed, start, end):
    dialog, started = timed
    dialog._start_edit.setText(start)
    dialog._end_edit.setText(end)
    dialog._run_button.click()
    refused = []
    started[0].refused.connect(lambda message, *_: refused.append(message))
    started[0].run()  # the real service checks the range before it reads anything
    assert refused == [_REFUSAL]


def test_changed_inputs_drop_stop_exclusions_and_block_resolving(timed, monkeypatch):
    dialog, started = timed
    dialog._run_button.click()
    dialog._on_analysis(_analysis())
    dialog._stops.selectRow(0)
    dialog._exclusion_reason.setText("marker was occluded")
    _enter(dialog._start_edit, "10")
    _enter(dialog._end_edit, "12")
    dialog._exclude_selected_stop()
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    dialog._confirm_ground_stop()
    assert len(started) == 1 and not dialog._excluded_stops
    assert "run the analysis again" in dialog._status.text()

    dialog._excluded_stops[4] = "marker was occluded"
    dialog._worker_finished()  # the stubbed worker never ends by itself
    dialog._run_button.click()
    assert len(started) == 2 and not dialog._excluded_stops


def test_return_in_a_field_presses_no_button(timed):
    dialog, _ = timed
    assert not any(b.autoDefault() for b in dialog.findChildren(QPushButton))


@pytest.mark.parametrize("way", ["button", "esc", "window"])
def test_closing_during_a_run_asks_then_stops_the_worker(
        qapp, dialog_inputs, monkeypatch, stop_question, way):
    started = threading.Event()

    def analyze(*_, cancel_event, **__):
        started.set()
        assert cancel_event.wait(20)
        raise wand_extrinsics_dialog.WandAnalysisCancelled("cancelled")

    monkeypatch.setattr(wand_extrinsics_dialog, "analyze_wand_capture", analyze)
    session = dialog_inputs[0]
    written = session.total_changes
    dialog = _dialog(qapp, dialog_inputs)
    dialog.show()
    dialog._run_button.click()
    assert started.wait(20)
    worker = dialog._worker

    stop_question.answer = QMessageBox.StandardButton.No
    close_window(dialog, way)
    assert dialog.isVisible() and worker.isRunning() and not worker._cancel_event.is_set()

    stop_question.answer = QMessageBox.StandardButton.Yes
    close_window(dialog, way)
    wait_until(qapp, lambda: not dialog.isVisible())

    assert not worker.isRunning()
    assert stop_question.asked == ["Stop the analysis and close?"] * 2
    assert session.total_changes == written


@pytest.mark.parametrize("way", ["button", "esc", "window"])
def test_closing_without_a_run_does_not_ask(qapp, dialog_inputs, stop_question, way):
    dialog = _dialog(qapp, dialog_inputs)
    dialog.show()

    close_window(dialog, way)

    assert not dialog.isVisible() and not stop_question.asked


def test_candidate_review_shows_the_floor_warning(qapp, dialog_inputs):
    dialog = _dialog(qapp, dialog_inputs)
    analysis = _analysis()
    analysis.diagnostics["coordinate_frame"] = "wand-ground"
    analysis.diagnostics["ground_frame"] = {
        "status": "ready", "cameras": [],
        "floor_check": {
            "warning": "The chosen stop is probably not on the floor.", "poses_checked": 4,
            "not_checked": [
                {"kind": "proposal", "index": 1, "start_s": 3.0, "end_s": 9.5, "reason": "no pose"},
                {"kind": "solve stop", "index": 2, "reason": "no pose"},
                {"kind": "solve stop", "index": 7, "reason": "no pose"},
            ]},
    }
    dialog._on_analysis(analysis)

    for text in (dialog._status.text(), dialog._summary.toPlainText()):
        assert "probably not on the floor" in text
        assert ("Floor check judged 4 stop(s). Not judged: proposal 1 (3.00-9.50 s) and "
                "solve stops 2, 7: no pose.") in text
    dialog.close()


def test_confirm_is_disabled_with_a_reason_without_a_floor_offset(qapp, dialog_inputs):
    dialog_inputs[0].execute(
        "INSERT INTO marker_body_definitions(id,name,yaml_content,created_at) "
        "VALUES('bare','Unmeasured wand','{}','2026-01-02')")
    dialog_inputs[0].commit()
    dialog = _dialog(qapp, dialog_inputs)
    dialog._body.setCurrentIndex(dialog._body.findData("bare"))
    analysis = _analysis()
    analysis.diagnostics["ground_frame"] = {"status": "not-produced",
                                            "reason": "no-ground-stop-confirmed"}
    dialog._on_analysis(analysis)

    assert not dialog._confirm_ground_button.isEnabled()
    assert not dialog._confirm_reason.isHidden()
    for text in (dialog._confirm_reason.text(), dialog._status.text(),
                 dialog._summary.toPlainText()):
        assert "no measured height above the floor" in text.lower()
        assert "press" not in text and "set-floor-offset" not in text

    dialog._body.setCurrentIndex(dialog._body.findData("body1"))

    assert dialog._confirm_ground_button.isEnabled()
    assert dialog._confirm_reason.isHidden()
    dialog.close()


@pytest.mark.parametrize("reason, proposals, words", [
    ("no-ground-stop-confirmed", True, "Confirm this floor stop and re-solve"),
    ("no-ground-stop-confirmed", False, "lies flat and still"),
    ("missing_or_invalid_measured_floor_offset", True, "choose a wand body revision"),
    ("reference_pose_quality", True, "Choose another proposed floor stop"),
])
def test_missing_floor_says_what_to_do(qapp, dialog_inputs, reason, proposals, words):
    dialog = _dialog(qapp, dialog_inputs)
    analysis = _analysis()
    # The messages quoted on screen are those without command-line wording.
    message = ("reference stop does not fit the rigid wand model" if reason == "reference_pose_quality"
               else "Pass --ground-stop with an index.")
    analysis.diagnostics["ground_frame"] = {
        "status": "not-produced", "reason": reason, "message": message}
    if not proposals:
        analysis.diagnostics["ground_stop_proposal"] = {"proposals": []}

    dialog._on_analysis(analysis)

    for text in (dialog._status.text(), dialog._summary.toPlainText()):
        assert words in text and "--" not in text
    dialog.close()


@pytest.mark.parametrize("code, words", [
    ("provisional_intrinsics", "I accept applying with provisional intrinsics"),
    ("other_calibration", "current positions stay in use"),
])
def test_apply_refusal_is_worded_for_the_screen(qapp, dialog_inputs, monkeypatch, code, words):
    from posetrak.db.wand_candidates import ApplyRefused

    def refuse(*_args, **_kwargs):
        raise ApplyRefused(code, "pass --allow-provisional to apply")

    monkeypatch.setattr(wand_extrinsics_dialog, "apply_wand_candidate", refuse)
    monkeypatch.setattr(WandApplyConfirmationDialog, "exec",
                        lambda self: self.DialogCode.Accepted)
    dialog = _dialog(qapp, dialog_inputs)
    dialog._analysis, dialog._candidate_id = _analysis(), "candidate"

    dialog._apply_candidate()

    assert words in dialog._status.text() and "--" not in dialog._status.text()
    dialog.close()


def test_missing_timing_names_the_buttons_that_make_one(qapp, dialog_inputs):
    dialog_inputs[0].execute("DELETE FROM capture_sync_selections")

    dialog = _dialog(qapp, dialog_inputs)

    assert "Details…" in dialog._status.text() and "from the wand" in dialog._status.text()
    assert "sync page" not in dialog._status.text()
    dialog.close()


def test_apply_button_in_the_confirmation_applies_the_candidate(qapp, dialog_inputs, monkeypatch):
    applied = []
    monkeypatch.setattr(wand_extrinsics_dialog, "apply_wand_candidate",
                        lambda _conn, candidate, **kwargs: applied.append((candidate, kwargs)) or "capture")

    def press_apply(self):  # stands in for the user in the modal confirmation
        self._accept_provisional.setChecked(True)
        self._buttons.button(self._buttons.StandardButton.Apply).click()
        return self.result()

    monkeypatch.setattr(WandApplyConfirmationDialog, "exec", press_apply)
    dialog = _dialog(qapp, dialog_inputs)
    dialog._analysis, dialog._candidate_id = _analysis(), "candidate"
    dialog._apply_button.setEnabled(True)

    dialog._apply_button.click()

    assert [candidate for candidate, _ in applied] == ["candidate"]
    assert "uses these camera positions now" in dialog._status.text()
    dialog.close()


def _wand_body(name, offset=0.0, floor=True):
    return f"""name: {name}
markers:
- name: aruco_51
  type: aruco
  dictionary: DICT_4X4_1000
  id: '51'
  size: 0.1
  corners: [[{offset}, 0.1, 0], [{offset + 0.1}, 0.1, 0], [{offset + 0.1}, 0, 0], [{offset}, 0, 0]]
""" + (_FLOOR_OFFSET_BODY if floor else "")


def _timed_with(monkeypatch, offset, **extra):
    corners = [[offset, 0.1, 0], [offset + 0.1, 0.1, 0], [offset + 0.1, 0, 0], [offset, 0, 0]]
    monkeypatch.setattr(wand_extrinsics_dialog, "timing_target", lambda *_: {
        "id": "my-wand", "markers": [{"id": 51, "corners": corners}], **extra})


def _add_body(conn, key, text, created):
    conn.execute("INSERT INTO marker_body_definitions(id,name,yaml_content,created_at) "
                 "VALUES(?,?,?,?)", (key, key, text, created))
    conn.commit()


def test_the_wand_of_the_timing_is_chosen_and_wands_show_their_date(qapp, dialog_inputs, monkeypatch):
    registry = dialog_inputs[1]
    _add_body(registry, "other", _wand_body("other", 0.5), "2026-03-02T12:00:00+00:00")
    _add_body(registry, "mine", _wand_body("mine"), "2026-02-01T12:00:00+00:00")
    _add_body(registry, "mine-bare", _wand_body("bare", floor=False), "2026-04-01T12:00:00+00:00")
    _timed_with(monkeypatch, 0.0)
    dialog = _dialog(qapp, dialog_inputs)
    assert dialog._body.currentData() == "mine"  # not the newer revision without a floor height
    assert dialog._body.currentText() == "mine · 2026-02-01 · floor height known · used for the timing"
    assert any("built in" in dialog._body.itemText(i) for i in range(dialog._body.count()))
    assert not dialog._body_note.text()
    dialog.close()


def test_a_wand_missing_from_the_list_is_named_and_can_be_opened_from_its_file(
        qapp, dialog_inputs, monkeypatch, tmp_path):
    _timed_with(monkeypatch, 0.2)
    dialog = _dialog(qapp, dialog_inputs)
    assert "my-wand" in dialog._body_note.text()
    path = tmp_path / "wand.yaml"
    monkeypatch.setattr(wand_extrinsics_dialog.QFileDialog, "getOpenFileName",
                        lambda *a, **k: (str(path), ""))
    path.write_text("name: nothing", encoding="utf-8")
    before = dialog._body.count()
    dialog._body_file_button.click()
    assert "was not added" in dialog._status.text() and dialog._body.count() == before
    path.write_text(_wand_body("mine", 0.2), encoding="utf-8")
    dialog._body_file_button.click()
    assert "used for the timing" in dialog._body.currentText()
    assert not dialog._body_note.text()
    assert dialog_inputs[1].execute("SELECT COUNT(*) FROM marker_body_definitions").fetchone()[0] == 1
    dialog.close()


def test_a_beacon_timing_does_not_ask_for_its_wand(qapp, dialog_inputs, monkeypatch):
    _timed_with(monkeypatch, 0.2, static=True)
    dialog = _dialog(qapp, dialog_inputs)
    assert not dialog._body_note.text()
    assert dialog._body.currentData() == "body1"
    dialog.close()


def test_a_camera_timed_by_the_wand_code_only_is_left_out(qapp, dialog_inputs, monkeypatch):
    _add_camera(dialog_inputs[0], 2)
    monkeypatch.setattr(wand_extrinsics_dialog.SupportView, "timing", lambda self, _config: {
        "video1": SimpleNamespace(level="fine"), "video2": SimpleNamespace(level="coarse")})
    monkeypatch.setattr(WandExtrinsicsDialog, "_show_support", lambda self: None)
    dialog = _dialog(qapp, dialog_inputs)
    assert dialog._chosen_cameras() == ("camera-1",)
    assert not dialog._camera_checks[1].isEnabled()
    assert "wand code only" in dialog._camera_checks[1].text()
    dialog.close()


def test_the_verdict_is_shown_with_the_missing_floor(qapp, dialog_inputs):
    dialog = _dialog(qapp, dialog_inputs)
    dialog._on_analysis(_analysis())
    assert dialog._quality.text() == (
        "Good: largest error 0.8 px (camera-1), wand shape 2.0 mm. "
        "The floor is not set yet: confirm below when the wand lay flat on it.")
    dialog.close()


def test_using_a_result_saves_it_first(qapp, dialog_inputs, monkeypatch):
    saved = []
    monkeypatch.setattr(wand_extrinsics_dialog, "store_wand_candidate",
                        lambda *a, **k: saved.append(k["capture_id"]) or "candidate")
    monkeypatch.setattr(wand_extrinsics_dialog, "replaces_another", lambda *a: False)
    monkeypatch.setattr(WandApplyConfirmationDialog, "exec",
                        lambda self: WandApplyConfirmationDialog.DialogCode.Rejected)
    dialog = _dialog(qapp, dialog_inputs)
    analysis = _analysis()
    analysis.selected.diagnostics["stops"] = [4]
    dialog._on_analysis(analysis)
    dialog._apply_button.click()
    dialog._apply_button.click()
    assert saved == ["cap1"]
    assert "does not use it yet" in dialog._status.text()
    dialog.close()


@pytest.mark.parametrize("fit, check, good, words", [
    ({"a": 1.0, "b": 2.0}, ((1, 0.5, 0.005),), True, "Good: largest mean error 2.0 px (b)."),
    ({"a": 1.0, "b": 2.0}, (), True, "could not be checked"),
    ({"a": 1.0, "b": 9.0}, (), False, "untick b"),
    ({"a": 1.0, "b": 2.0}, ((1, 0.5, 0.05),), False, "disagree about the floor"),
])
def test_the_verdict_of_a_solve_from_a_few_positions(fit, check, good, words):
    found, text = wand_extrinsics_dialog._positions_quality(
        SimpleNamespace(fit_px=fit, floor_check=check))
    assert found is good and words in text
