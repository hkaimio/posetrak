# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Refinement jobs and extrinsics candidates in the solutions dialog."""

import threading

import pytest
from PySide6.QtWidgets import QDialog

from app.setup.wand_extrinsics_dialog import WandApplyConfirmationDialog
from posetrak.analysis import wand_refinement
from posetrak.db.wand_analysis import select_wand_candidate
from tests.app.conftest import wait_until
from tests.app.test_solutions_dialog import (  # noqa: F401 -- fixtures
    _finish,
    _rows,
    _set_range,
    solutions,
    stored_fixture,
)
from tests.db.test_solution_listing import refinement_child
from tests.db.test_wand_candidates import store_listable_candidate


def _select_parent(conn, parent, bundle):
    select_wand_candidate(conn, "capture", parent, bundle, accept_unknown_uncertainty=True)
    conn.commit()


def _ready_to_refine(dialog, bundle, tmp_path):
    _set_range(dialog, 1, 2)
    dialog.request_edit.setText(str(bundle / "request.json"))
    dialog.sources_edit.setText(str(bundle / "sources.json"))
    dialog.output_edit.setText(str(tmp_path / "refined"))


def test_refinement_refusal_is_shown(qapp, solutions, tmp_path):  # noqa: F811
    dialog, _, bundle, _, _ = solutions
    _ready_to_refine(dialog, bundle, tmp_path)

    dialog.refine_button.click()
    _finish(qapp, dialog)

    assert dialog.status.text() == (
        "Refinement parent must be the selected capture synchronization")

    _set_range(dialog, "", "")
    dialog.refine_button.click()
    _finish(qapp, dialog)
    assert dialog.status.text() == "Refinement requires finite start and end times"


def test_refinement_runs_in_the_background_and_lists_the_child(
        qapp, solutions, tmp_path, monkeypatch):  # noqa: F811
    dialog, conn, bundle, parent, _ = solutions
    _select_parent(conn, parent, bundle)
    seen = {}
    release = threading.Event()

    def refine(job_conn, capture_id, parent_id, start, end, **options):
        seen.update(range=(capture_id, parent_id, start, end), request=options["request"],
                    thread=threading.get_ident())
        options["progress"]({"stage": "decode"})
        assert release.wait(20)
        return {"sync_config_id": refinement_child(job_conn, parent_id)}

    monkeypatch.setattr(wand_refinement, "refine", refine)
    _ready_to_refine(dialog, bundle, tmp_path)

    dialog.refine_button.click()
    wait_until(qapp, lambda: dialog.status.text() == "stage=decode")
    assert dialog.cancel_button.isEnabled() and not dialog.refine_button.isEnabled()
    release.set()
    _finish(qapp, dialog)

    assert seen["range"] == ("capture", parent, 1.0, 2.0)
    assert seen["thread"] != threading.get_ident()
    assert all(video["path"] for video in seen["request"]["videos"])
    child = dialog.current_config()
    assert child.refinement and child.parent_config_id == parent
    assert dialog.config_table.rowCount() == 4
    assert dialog.status.text() == f"Stored refinement {child.config_id[:8]} of {parent[:8]}."
    assert not dialog.cancel_button.isEnabled()


@pytest.mark.parametrize("how", ["button", "close"])
def test_refinement_can_be_cancelled(qapp, solutions, tmp_path, monkeypatch, how):  # noqa: F811
    dialog, conn, bundle, parent, _ = solutions
    started = threading.Event()
    stopped = threading.Event()

    def refine(*args, cancelled, **options):
        started.set()
        while not cancelled():
            threading.Event().wait(0.005)
        stopped.set()
        raise InterruptedError("Wand capture cancelled")

    monkeypatch.setattr(wand_refinement, "refine", refine)
    _ready_to_refine(dialog, bundle, tmp_path)
    dialog.refine_button.click()
    assert started.wait(20)

    if how == "button":
        dialog.cancel_button.click()
        _finish(qapp, dialog)
        assert dialog.status.text() == "Wand capture cancelled"
        assert dialog.refine_button.isEnabled()
    else:
        job = dialog._job
        dialog.reject()
        assert stopped.is_set() and job.isFinished()
        qapp.processEvents()  # the queued failure reaches the closed dialog


def test_candidates_are_listed_and_applied(solutions, monkeypatch):  # noqa: F811
    dialog, conn, _, parent, _ = solutions
    candidate = store_listable_candidate(conn, "session", "capture", parent)
    dialog._reload_candidates()

    row = _rows(dialog.candidate_table)[0]
    assert row == [
        candidate[:8], "camera0, camera1", "camera-origin; gauge camera camera0",
        "[1.000, 2.500) s", "camera0 1.25, camera1 unknown", "5.00",
        "intrinsics, timing guard", "not applied", parent[:8],
    ]
    assert not dialog.apply_button.isEnabled()
    dialog.candidate_table.selectRow(0)
    assert dialog.apply_button.isEnabled()

    monkeypatch.setattr(WandApplyConfirmationDialog, "exec",
                        lambda self: QDialog.DialogCode.Accepted)
    dialog.apply_button.click()  # provisional consent was not given
    assert "provisional intrinsics" in dialog.extrinsics_status.text()

    def consent(self):
        self.allow_provisional = True
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(WandApplyConfirmationDialog, "exec", consent)
    dialog.apply_button.click()

    assert _rows(dialog.candidate_table)[0][7].endswith("(in use)")
    assert conn.execute(
        "SELECT extrinsic_calibration_id FROM captures WHERE id='capture'"
    ).fetchone()[0] == candidate


def test_refinement_keeps_saying_what_is_reused(qapp, solutions, tmp_path, monkeypatch):  # noqa: F811
    dialog, conn, bundle, parent, _ = solutions
    _select_parent(conn, parent, bundle)
    release = threading.Event()
    seen = {}

    def refine(job_conn, capture_id, parent_id, start, end, **options):
        seen["first_pass_dir"] = options["first_pass_dir"]
        options["progress"]({"stage": "first_pass", "video_id": "v0",
                             "message": "using stored first-pass result"})
        options["progress"]({"stage": "tracking", "frames": 600})
        assert release.wait(20)
        raise ValueError("stop here")

    monkeypatch.setattr(wand_refinement, "refine", refine)
    _ready_to_refine(dialog, bundle, tmp_path)
    dialog.refine_button.click()
    wait_until(qapp, lambda: dialog.status.text() == (
        "cam 0: using stored first-pass result\nstage=tracking, frames=600"))
    release.set()
    _finish(qapp, dialog)
    assert seen["first_pass_dir"].name == "first-pass"
