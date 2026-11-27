# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0

"""Offscreen state tests for the thin wand extrinsics setup UI."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QMessageBox, QPushButton

from app.setup.wand_extrinsics_dialog import (
    WandApplyConfirmationDialog,
    WandExtrinsicsDialog,
    _floor_stop_confirmation_text,
)
from app.setup.page_extrinsics import ExtrinsicsStatusDialog
from posetrak.db.db import create_mocap_session, create_session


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
        "VALUES('body1','T wand','{}','2026-01-01')"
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
    assert not dialog._apply_button.isEnabled()
    assert dialog._confirm_ground_button.isEnabled()
    assert "Camera-origin coordinates" in dialog._status.text()
    assert "camera-1" in dialog._summary.toPlainText()
    assert dialog._stops.rowCount() == 2
    assert "timing is unsupported" in dialog._stops.item(1, 5).text().lower()
    assert "12 observed frames" in dialog._proposal_note.text()
    summary = dialog._summary.toPlainText()
    assert "0.80 px" in summary
    assert "2.00 mm" in summary
    assert "1.250 m" in summary
    assert "1 camera run - Timing is unsupported" in summary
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
    dialog._accept()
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
