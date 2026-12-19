# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Ask before deleting an item of a session, saying what goes with it, and tell when it cannot be done."""

from __future__ import annotations

import sqlite3

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from posetrak.db.deletion import Deletion, DeletionRefused, Kind, delete

_NOUNS = {Kind.CAPTURE: "capture", Kind.TRIAL: "trial", Kind.SEGMENTATION: "segmentation",
          Kind.DETECTION_RUN: "detection run", Kind.SEQUENCE: "person or object",
          Kind.TRACKING_RUN: "tracking run"}
# Tables a person recognises. Rows of other tables are data of these and go without being listed.
_ALSO_DELETED = {
    "trials": "trials",
    "capture_videos": "videos of the capture (the video files stay on disk)",
    "detection_runs": "detection runs",
    "pose_observation_sequences": "persons and objects of detection runs",
    "tracking_runs": "tracking runs",
    "sync_configs": "timing solutions",
    "capture_persons": "persons of the capture",
    "capture_objects": "objects of the capture",
}
_MANUAL_WORK = {
    "pose_observation_edits": "keypoint edits (frames corrected in one camera)",
    "detection_track_assignments": "assignments of tracks to persons",
    "dot_assignment_edits": "reviewed dot assignments",
    "dot_review_ranges": "dot review ranges",
    "dot_flag_dismissals": "cleared dot review flags",
    "subject_calibrations": "subject calibration results",
    "subject_keypoint_models": "calibrated keypoint offsets",
    "marker_placement_sets": "marker placement sets",
    "dot_truth_sets": "frozen dot truth sets",
    "dot_scores": "dot scores",
    "seg_quality_runs": "segmentations with their masks",
    "capture_segmentation_hints": "marked segmentation split points",
    "sync_anchors": "marked sync events",
}
_KEPT = {
    "detection_runs": "detection runs",
    "tracking_runs": "tracking runs",
    "seg_quality_runs": "segmentations",
    "pose_observations": "keypoint rows that other persons took from it",
}


def confirmation_text(kind: Kind, name: str, plan: Deletion) -> str:
    counts = dict(plan.deleted)
    counts[kind.value] = counts.get(kind.value, 1) - 1  # the item itself is named in the question
    parts = [f"Delete the {_NOUNS[kind]} “{name}” and its data?"]
    for heading, nouns, found in (("Also deleted:", _ALSO_DELETED, counts),
                                  ("Manual work that will be lost:", _MANUAL_WORK, counts),
                                  ("Kept, but no longer linked to what is deleted:", _KEPT, plan.unlinked)):
        lines = [f"• {noun}: {found[table]}" for table, noun in nouns.items() if found.get(table)]
        if lines:
            parts.append("\n".join([heading, *lines]))
    if plan.kept_calibrations:
        lines = [f"• {name}" for name in plan.kept_calibrations]
        parts.append("\n".join(["Camera calibrations kept, for any capture to use:", *lines]))
        if plan.deleted.get("wand_extrinsic_candidates"):
            parts.append("The records of this capture's wand solves are deleted: the floor of "
                         "the calibrations calculated from it can then no longer be chosen again, "
                         "and the details of their solves are lost.")
    parts.append("This cannot be undone.")
    return "\n\n".join(parts)


def confirm_and_delete(parent, conn: sqlite3.Connection, kind: Kind, item_id: str, name: str) -> bool:
    """Delete the item after the user's yes. True if it was deleted."""
    try:
        text = confirmation_text(kind, name, delete(conn, kind, item_id, dry_run=True))
        box = QMessageBox(QMessageBox.Icon.Question, "Confirm delete", text,
                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, parent)
        box.setTextFormat(Qt.TextFormat.PlainText)  # names are the user's own text
        box.setDefaultButton(QMessageBox.StandardButton.No)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return False
        delete(conn, kind, item_id)
    except (DeletionRefused, sqlite3.Error) as error:
        report_failure(parent, error)
        return False
    return True


def report_failure(parent, error: Exception) -> None:
    text = str(error) if isinstance(error, DeletionRefused) else f"The database refused the change: {error}"
    QMessageBox.warning(parent, "Not deleted", f"Nothing was deleted. {text}")
