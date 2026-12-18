# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The Markers group of Run tracker: what the subjects with dot slots follow for their dots.

The choices are those of ``posetrak track run`` and ``track run-persons``, one for the whole run as there:
the detection run whose dots the decisions name (``--dot-detection-run``), the review decisions of the
trial (``--dot-edits-trial``), the proposals (``--dot-proposals``, ``--proposal-set``), the mask
(``--seg-run``, ``--seg-revision``) with each subject's label in it (``--seg-label``) and the strict mask
(``--strict-mask`` and its settings). Run tracker turns them into the run through
:mod:`posetrak.tracker.subjects`, as the commands do.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QSpinBox, QWidget

from app.ui.numeric_input import NumericLineEdit
from posetrak.db.run_names import dot_run_label
from posetrak.db.manage_subject import label_for_subject_in_run, subject_id_for_sequence
from posetrak.tracker.subjects import (
    DotChoice,
    StrictMask,
    decision_count,
    proposal_sets_of,
    sequence_dot_runs,
    trial_segmentations,
)

_REVIEW = "review"      # follow the proposals as the review shows them


def proposal_set_label(conn: sqlite3.Connection, proposal_set: str) -> str:
    """Text naming a proposal set, which has no name: the range its passes covered, its size and when it was made.

    Args:
        conn: The session.
        proposal_set: ``dot_assignment_proposals.proposal_set``.

    Returns:
        For example "Proposals 1862\u20131932 s \u00b7 412 \u00b7 2026-12-15 06:30"; a set saved from a review,
        which has no pass, says so in place of the range.
    """
    count, created = conn.execute("SELECT COUNT(*), MAX(created_at) FROM dot_assignment_proposals"
                                  " WHERE proposal_set = ?", (proposal_set,)).fetchone()
    start, end = conn.execute("SELECT MIN(time_start_s), MAX(time_end_s) FROM dot_proposal_passes"
                              " WHERE proposal_set = ?", (proposal_set,)).fetchone()
    what = f"Proposals {start:.0f}\u2013{end:.0f} s" if start is not None else "Proposals saved from the review"
    return " \u00b7 ".join([what, f"{count}", (created or "")[:16].replace("T", " ")])


@dataclass(frozen=True)
class DotSubject:
    """A subject of the run whose skeleton has dot slots."""

    name: str
    sequence_id: str


class MarkersBox(QGroupBox):
    """Dot inputs of a run; shown while an included subject has dot slots."""

    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__("Markers", parent)
        self._conn: sqlite3.Connection | None = None
        self._trial_id: str | None = None
        self._key: tuple = ()
        self._labels: dict[str, QSpinBox] = {}
        self._label_subjects: tuple[DotSubject, ...] = ()

        self._dot_run = QComboBox()
        self._dot_run.setToolTip("The dot detection run whose tracklets the decisions and proposals name:\n"
                                 "the one the subjects' sequences hold their dots from.")
        self._decisions = QCheckBox("Follow my review decisions")
        self._decisions.setToolTip("Follow the decisions made in the dot view on this trial: assigned,\n"
                                   "refused and foreign tracklets, each subject its own.")
        self._proposals = QComboBox()
        self._proposals.setToolTip("Also follow the automatic proposals: a sure one like a decision, any other\n"
                                   "as a cheaper slot. A decision overrides a proposal.")
        self._mask = QComboBox()
        self._mask.setToolTip("Segmentation whose masks hold each subject's dots (needs a label below).")
        self._revision = QComboBox()
        self._revision.setToolTip("Saved revision of the masks to read; the newest by default.")
        self._labels_row = QWidget()
        self._labels_layout = QHBoxLayout(self._labels_row)
        self._labels_layout.setContentsMargins(0, 0, 0, 0)
        self._strict = QCheckBox("Use a dot only if its tracklet lies on the subject's mask")
        self._min_fraction = NumericLineEdit(None, 0.0, 1.0)
        self._window = NumericLineEdit(None, 1, 100000, decimals=0)
        self._share = NumericLineEdit(None, 0.0, 1.0)
        self._min_fraction.setToolTip("Smallest share of the recent steps the tracklet must lie on the mask.")
        self._window.setToolTip("Number of recent steps the share is taken over.")
        self._share.setToolTip("Judge each tracklet once over the whole run: on the mask when at least this\n"
                               "share of its masked frames lie on it (for a thin prop, about 0.33). 0: step by step.")
        strict_row = QWidget()
        strict_layout = QHBoxLayout(strict_row)
        strict_layout.setContentsMargins(0, 0, 0, 0)
        for text, field in (("share", self._min_fraction), ("of steps", self._window),
                            ("tracklet share", self._share)):
            strict_layout.addWidget(QLabel(text))
            strict_layout.addWidget(field)
        self._warning = QLabel()
        self._warning.setWordWrap(True)
        self._warning.setStyleSheet("color: #b00020;")
        self._warning.hide()

        mask_row = QWidget()
        mask_layout = QHBoxLayout(mask_row)
        mask_layout.setContentsMargins(0, 0, 0, 0)
        mask_layout.addWidget(self._mask, 1)
        mask_layout.addWidget(QLabel("revision"))
        mask_layout.addWidget(self._revision)

        form = QFormLayout(self)
        form.addRow("Dot detection run:", self._dot_run)
        form.addRow("", self._decisions)
        form.addRow("Proposals:", self._proposals)
        form.addRow("Mask:", mask_row)
        form.addRow("Mask labels:", self._labels_row)
        form.addRow("", self._strict)
        form.addRow("", strict_row)
        form.addRow(self._warning)

        self._dot_run.currentIndexChanged.connect(self._dot_run_changed)
        self._mask.currentIndexChanged.connect(self._mask_changed)
        for signal in (self._decisions.toggled, self._proposals.currentIndexChanged,
                       self._revision.currentIndexChanged, self._strict.toggled):
            signal.connect(self._emit)
        self._strict.toggled.connect(self._strict_changed)
        self._strict_changed()

    # --- filling -------------------------------------------------------------------------

    def follow(self, conn: sqlite3.Connection, trial_id: str | None, subjects: list[DotSubject],
               config: sqlite3.Row | None = None) -> None:
        """Offer the choices for *subjects* of a run on *trial_id* that starts from the tracker configuration
        *config*; keeps the choices while these stay the same."""
        self.setVisible(bool(subjects))
        key = (trial_id, tuple(s.sequence_id for s in subjects), config["id"] if config is not None else None)
        if key == self._key or not subjects:
            self._key = key if subjects else ()
            return
        self._conn, self._trial_id, self._key = conn, trial_id, key
        self._subjects = tuple(subjects)
        self._dot_run.blockSignals(True)
        self._mask.blockSignals(True)
        self._dot_run.clear()
        runs = list(dict.fromkeys(r for s in subjects for r in sequence_dot_runs(conn, s.sequence_id)))
        for run in runs:
            name, start, end, created = conn.execute(
                "SELECT name, time_start_s, time_end_s, created_at FROM detection_runs WHERE id = ?", (run,)).fetchone()
            proposals = conn.execute("SELECT COUNT(*) FROM dot_assignment_proposals WHERE detection_run_id = ?",
                                     (run,)).fetchone()[0]
            self._dot_run.addItem(dot_run_label(name, run, start, end, proposals), run)
            self._dot_run.setItemData(self._dot_run.count() - 1, f"{run}\ncreated {created[:16]}",
                                      Qt.ItemDataRole.ToolTipRole)
        self._mask.clear()
        self._mask.addItem("None", None)
        segmentations = trial_segmentations(conn, trial_id) if trial_id is not None else []
        for r in segmentations:
            self._mask.addItem(f"{r['name'] or r['id'][:8]}  [{r['time_start_s']:.1f}–{r['time_end_s']:.1f} s]"
                               + ("" if r["covers"] else "  (part of the trial)"), r["id"])
        if segmentations and segmentations[0]["covers"]:
            self._mask.setCurrentIndex(1)       # the newest covering the trial
        self._dot_run.blockSignals(False)
        self._mask.blockSignals(False)
        if config is not None:
            self._strict.setChecked(bool(config["dot_seg_mask_enabled"]))
            for field, column in ((self._min_fraction, "dot_seg_mask_min_tracklet_fraction"),
                                  (self._window, "dot_seg_mask_tracklet_window"),
                                  (self._share, "dot_seg_mask_tracklet_share")):
                field.clear()
                field.setPlaceholderText("" if config[column] is None else f"{config[column]:g}")
        self._dot_run_changed()
        self._mask_changed()

    def _dot_run_changed(self) -> None:
        run = self._dot_run.currentData()
        n = decision_count(self._conn, self._trial_id, run) if run and self._trial_id else 0
        self._decisions.blockSignals(True)
        self._decisions.setText(f"Follow my review decisions ({n} on this trial)")
        self._decisions.setChecked(n > 0)
        self._decisions.setEnabled(n > 0)
        self._decisions.blockSignals(False)
        self._proposals.blockSignals(True)
        self._proposals.clear()
        self._proposals.addItem("No", None)
        if run:
            self._proposals.addItem("As the review shows them", _REVIEW)
            for found in proposal_sets_of(self._conn, run):
                self._proposals.addItem(proposal_set_label(self._conn, found), found)
                self._proposals.setItemData(self._proposals.count() - 1, found, Qt.ItemDataRole.ToolTipRole)
        self._proposals.blockSignals(False)
        self._emit()

    def _mask_changed(self) -> None:
        seg = self._mask.currentData()
        self._revision.blockSignals(True)
        self._revision.clear()
        if seg is not None:
            for (revision,) in self._conn.execute(
                    "SELECT revision FROM seg_mask_revisions WHERE seg_quality_run_id = ? AND closed_at IS NOT NULL"
                    " ORDER BY revision DESC", (seg,)):
                self._revision.addItem(str(revision), revision)
        self._revision.setEnabled(seg is not None)
        self._revision.blockSignals(False)
        for spin in self._labels.values():
            spin.deleteLater()
        self._labels = {}
        while self._labels_layout.count():
            item = self._labels_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        for s in self._subjects if seg is not None else ():
            subject = subject_id_for_sequence(self._conn, s.sequence_id)
            spin = QSpinBox()
            spin.setRange(0, 99)
            spin.setSpecialValueText("none")
            spin.setValue((label_for_subject_in_run(self._conn, seg, subject) or 0) if subject else 0)
            spin.setToolTip(f"{s.name}'s label in the masks; none: held against no mask.")
            spin.valueChanged.connect(self._emit)
            self._labels_layout.addWidget(QLabel(s.name))
            self._labels_layout.addWidget(spin)
            self._labels[s.name] = spin
        self._labels_layout.addStretch()
        self._labels_row.setEnabled(seg is not None)
        self._strict.setEnabled(seg is not None)
        self._strict_changed()
        self._emit()

    def _strict_changed(self) -> None:
        on = self._strict.isChecked() and self._strict.isEnabled()
        for field in (self._min_fraction, self._window, self._share):
            field.setEnabled(on)

    def _emit(self) -> None:
        self.changed.emit()

    # --- the choices ---------------------------------------------------------------------

    def choice(self) -> DotChoice:
        proposals = self._proposals.currentData()
        return DotChoice(
            self._dot_run.currentData(),
            self._trial_id if self._decisions.isChecked() and self._decisions.isEnabled() else None,
            proposals == _REVIEW,
            (proposals,) if proposals not in (None, _REVIEW) else ())

    def seg_run_id(self) -> str | None:
        return self._mask.currentData()

    def seg_revision(self) -> int | None:
        return self._revision.currentData()

    def label_of(self, name: str) -> int | None:
        """The subject's mask label; 0 for none; None when the run has no mask or it is not a dot subject."""
        spin = self._labels.get(name)
        return None if spin is None else spin.value()

    def strict(self, was_on: bool) -> tuple[StrictMask | None, bool]:
        """What to change in a configuration whose strict mask is on (*was_on*) or off, as
        ``--strict-mask`` and its settings or ``--no-strict-mask`` would: (settings to turn it on with,
        whether to turn it off). Nothing when the box says what the configuration already does."""
        if not (self._strict.isChecked() and self._strict.isEnabled()):
            return None, was_on
        values = [f.value() for f in (self._min_fraction, self._window, self._share)]
        fraction, window, share = (None if math.isnan(v) else v for v in values)
        if was_on and fraction is window is share is None:
            return None, False
        return StrictMask(fraction, None if window is None else int(window), share), False

    def error(self) -> str | None:
        for name, field in (("share", self._min_fraction), ("steps", self._window), ("tracklet share", self._share)):
            if field.isEnabled() and (problem := field.error()):
                return f"Markers, strict mask {name}: {problem}"
        return None

    def show_warnings(self, lines: list[str]) -> None:
        self._warning.setText("\n".join(lines))
        self._warning.setVisible(bool(lines))
