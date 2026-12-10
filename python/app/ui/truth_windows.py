# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""truth_windows.py — freeze a review range, refit placements from frozen truth, and the score table.

The three windows call the library functions of ``posetrak markers freeze``, ``refit`` and ``score`` on a
worker thread with a connection of its own, so they store what the commands store. Names are shown, never ids.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
    QSizePolicy, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from app.ui.marker_windows import NONE_TEXT, JobThread, day, session_path_of, subjects_of
from app.ui.placements_window import fill_table, new_table, open_placements
from app.ui.tool_shell import ElidedLabel, ProgressLine
from posetrak.db.run_names import tracking_run_names
from posetrak.markers import coverage, placements, scores, truth


def _combo() -> QComboBox:
    box = QComboBox()
    box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    box.setMinimumContentsLength(20)
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    return box


def truth_sets(conn: sqlite3.Connection, capture_id: str) -> list[sqlite3.Row]:
    """The capture's truth sets with the role of the range they were frozen from (NULL for imported truth)."""
    return conn.execute(
        "SELECT t.id, t.name, t.time_start_s, t.time_end_s, t.detection_run_id, r.role FROM dot_truth_sets t"
        " JOIN detection_runs d ON d.id=t.detection_run_id LEFT JOIN dot_review_ranges r ON r.id=t.range_id"
        " WHERE d.shot_id=? ORDER BY t.created_at, t.rowid", (capture_id,)).fetchall()


def truth_text(row) -> str:
    return " · ".join(filter(None, [row["name"], f"{row['time_start_s']:g}–{row['time_end_s']:g} s",
                                    f"{row['role']} range" if row["role"] else ""]))


def subjects_in(conn: sqlite3.Connection, truth_id: str) -> set[str]:
    return {r[0] for r in conn.execute("SELECT DISTINCT subject_id FROM dot_truth_segments"
                                       " WHERE truth_id=? AND subject_id IS NOT NULL", (truth_id,))}


class _FormWindow(QWidget):
    """Settings on top, whatever the tool adds below them, and the shell's one status line and run bar."""

    def __init__(self, title: str, run_text: str, conn: sqlite3.Connection, session_path: Path,
                 capture_id: str, parent: QWidget | None) -> None:
        super().__init__(parent, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle(title)
        self._conn, self._session_path, self._capture_id = conn, session_path, capture_id
        self.thread_: JobThread | None = None
        self.form = QFormLayout()
        self.body = QVBoxLayout()
        self.status = ElidedLabel()
        self.status.setMinimumHeight(24)
        self.progress = ProgressLine()
        self.run_button, self.close_button = QPushButton(run_text), QPushButton("Close")
        self._run_text = run_text
        self.run_button.clicked.connect(self._run_or_stop)
        self.close_button.clicked.connect(self.close)
        bar = QHBoxLayout()
        for w, stretch in ((self.status, 1), (self.progress, 0), (self.run_button, 0), (self.close_button, 0)):
            bar.addWidget(w, stretch)
        root = QVBoxLayout(self)
        root.addLayout(self.form)
        root.addLayout(self.body, 1)
        root.addLayout(bar)

    def set_status(self, text: str, error: bool = False) -> None:
        self.status.error = error
        self.status.setText(text)
        self.status.update()

    def block(self, text: str) -> None:
        self.set_status(text, error=True)
        self.run_button.setEnabled(False)

    def allow(self, text: str = "Ready") -> None:
        self.set_status(text)
        self.run_button.setEnabled(True)

    def running(self) -> bool:
        return self.thread_ is not None and self.thread_.isRunning()

    def start(self, job, done) -> None:
        """Run ``job(conn, progress, cancelled)`` on a thread; *done* gets its result here."""
        self.set_status("")
        self.progress.start()
        t = self.thread_ = JobThread(self._session_path, job, self)
        t.progress.connect(lambda n, total: self.progress.set_done(n / max(total, 1)))
        t.done.connect(lambda result: (self._after(), done(result)))
        t.failed.connect(lambda text: (self._after(), self.set_status(f"Failed: {text}", error=True)))
        t.cancelled_.connect(lambda: (self._after(), self.set_status("Stopped; nothing was stored")))
        t.start()

    def _after(self) -> None:
        self.progress.stop()
        self.run_button.setText(self._run_text)
        self.run_button.setEnabled(True)

    def _run_or_stop(self) -> None:
        if self.running():
            self.thread_.cancel()
            self.run_button.setEnabled(False)
            self.set_status("Stopping…")
        else:
            self.run()

    def run(self) -> None:
        raise NotImplementedError

    def wait(self) -> None:
        if self.thread_ is not None:
            self.thread_.wait()

    def closeEvent(self, event) -> None:
        if self.running():
            self.thread_.cancel()
            self.thread_.wait()
        super().closeEvent(event)


# --- freeze -----------------------------------------------------------------------------------

class FreezeWindow(_FormWindow):
    """Freeze the decisions of a review range: first how far each camera and subject is decided."""

    show_tracklet = Signal(str, str, int, int, int)   # detection run, camera, tracklet, first, last frame
    frozen = Signal(str)                              # the truth set's id

    def __init__(self, conn, session_path, capture_id, trial_id, *, detection_run=None, parent=None) -> None:
        super().__init__("Freeze range", "Freeze", conn, session_path, capture_id, parent)
        self.range_box, self.subject_box, self.name_edit = _combo(), _combo(), QLineEdit()
        for r in conn.execute(
                "SELECT r.id, r.name, r.time_start_s, r.time_end_s, r.role, r.detection_run_id, d.name AS run,"
                " d.created_at FROM dot_review_ranges r JOIN detection_runs d ON d.id=r.detection_run_id"
                " WHERE r.trial_id=? ORDER BY d.created_at DESC, r.time_start_s", (trial_id,)):
            if detection_run is None or r["detection_run_id"] == detection_run:
                text = (f"{r['name']} · {r['time_start_s']:g}–{r['time_end_s']:g} s · {r['role']} · "
                        f"{r['run'] or 'dots of ' + day(r['created_at'] or '')}")
                self.range_box.addItem(text, (r["id"], r["name"], r["detection_run_id"]))
        self.subject_box.addItem("from the slot names", None)
        for sid, name, _kind in subjects_of(conn, capture_id):
            self.subject_box.addItem(name, sid)
        self.subject_box.setToolTip("Whose slot a decision is where it names no subject")
        self.form.addRow("Range", self.range_box)
        self.form.addRow("Name", self.name_edit)
        self.form.addRow("Unnamed slots", self.subject_box)
        self.table = new_table()
        self.undecided_button = QPushButton("List undecided")
        self.undecided_button.setCheckable(True)
        self.undecided = QListWidget()
        self.undecided.hide()
        self.undecided_button.toggled.connect(self.undecided.setVisible)
        self.undecided.itemDoubleClicked.connect(lambda item: self.show_tracklet.emit(*item.data(Qt.UserRole)))
        for w in (self.table, self.undecided_button, self.undecided):
            self.body.addWidget(w)
        self._inputs = (self.range_box, self.subject_box, self.name_edit)
        self.name_edit.textEdited.connect(lambda _t: self.run_button.setEnabled(
            not self.running() and self.found is not None and bool(self.found.segments)))
        self.found: truth.RangeDecisions | None = None
        self.range_box.currentIndexChanged.connect(lambda _i: self.preview())
        self.subject_box.currentIndexChanged.connect(lambda _i: self.preview())
        self.resize(620, 480)
        self.show()
        self.preview()

    def preview(self) -> None:
        picked = self.range_box.currentData()
        if picked is None:
            return self.block("This trial has no review range. Drag one in the dots view first.")
        range_id, name, _run = picked
        self.name_edit.setPlaceholderText(name)
        self.table.setRowCount(0)
        self.undecided.clear()
        self.found = None
        if self.running():
            self.thread_.wait()
        subject = self.subject_box.currentData()
        self.run_button.setEnabled(False)
        self.start(lambda conn, _p, _c: truth.range_decisions(conn, range_id, subject_id=subject), self._previewed)
        self.set_status("Counting…")
        self.run_button.setEnabled(False)

    def _previewed(self, found: truth.RangeDecisions) -> None:
        picked = self.range_box.currentData()
        if not isinstance(found, truth.RangeDecisions) or picked is None:
            return
        self.found = found
        names = {s[0]: s[1] for s in subjects_of(self._conn, self._capture_id)}
        fill_table(self.table, ["Camera", "Subject", "Decided", "In bulk", "Undecided"],
                   [[r["camera"], names.get(r["subject_id"], "-"), r["decided"], r["bulk"], r["undecided"]]
                    for r in found.counts])
        for u in found.undecided:
            item = QListWidgetItem(
                f"{u['camera']} · {u['time_s']:.2f} s · proposed {u['slot'] or 'none'} · "
                f"{u['last_frame'] - u['first_frame'] + 1} frames ({u['duration_s']:.2f} s) · "
                f"frames {u['first_frame']}–{u['last_frame']}")
            item.setData(Qt.UserRole, (found.detection_run_id, u["camera_id"], u["tracklet_id"], u["first_frame"],
                                       u["last_frame"]))
            self.undecided.addItem(item)
        self.undecided_button.setText(f"List undecided ({len(found.undecided)})")
        if not found.segments:
            return self.block("There is no decision in this range.")
        n = len(found.undecided)
        self.allow(f"{n} undecided will not be scored" if n else "Everything is decided")

    def run(self) -> None:
        range_id, name, _run = self.range_box.currentData()
        name = self.name_edit.text().strip() or name
        subject = self.subject_box.currentData()
        self.start(lambda conn, _p, _c: truth.freeze_range(conn, range_id, name, subject_id=subject),
                   self._frozen)
        # a freeze cannot be stopped and must not be started twice
        for w in (self.run_button, *self._inputs):
            w.setEnabled(False)

    def _after(self) -> None:
        super()._after()
        for w in self._inputs:
            w.setEnabled(True)

    def _frozen(self, result) -> None:
        truth_id, _counts = result
        self.run_button.setEnabled(False)        # until the name or the range changes
        self.set_status(f"Frozen as {self.name_edit.text().strip() or self.range_box.currentData()[1]}")
        self.frozen.emit(truth_id)


# --- refit ------------------------------------------------------------------------------------

COVERED = 0.9  # share of the truth's time below which a pose run is passed over or warned about

class RefitWindow(_FormWindow):
    """Fit a new placement set from frozen truth (``markers refit``); the result opens on the placements screen."""

    def __init__(self, conn, session_path, capture_id, *, subject_id=None, parent=None) -> None:
        super().__init__("Refit from truth", "Run", conn, session_path, capture_id, parent)
        self.subject_box, self.set_box, self.pose_box = _combo(), _combo(), _combo()
        self.truth_list = QListWidget()
        self.truth_list.setMaximumHeight(130)
        self.add_box, self.locked_box = QCheckBox("Add slots found in the truth"), QCheckBox("Refit locked slots too")
        self.add_box.setChecked(True)
        self.name_edit = QLineEdit()
        for sid, name, _kind in subjects_of(conn, capture_id):
            self.subject_box.addItem(name, sid)
        self.subject_box.setCurrentIndex(max(0, self.subject_box.findData(subject_id)))
        for label, w in (("Subject", self.subject_box), ("Based on", self.set_box), ("Truth", self.truth_list),
                         ("Pose", self.pose_box), ("Name", self.name_edit), ("", self.add_box), ("", self.locked_box)):
            self.form.addRow(label, w)
        self.set_id: str | None = None
        self.placements_window = None
        self.subject_box.currentIndexChanged.connect(lambda _i: self._load_subject())
        self.set_box.currentIndexChanged.connect(lambda _i: self._load_set())
        self.truth_list.itemChanged.connect(lambda _item: self._ticked())
        self.pose_box.currentIndexChanged.connect(lambda _i: self.refresh())
        self.resize(560, 420)
        self.show()
        self._load_subject()

    def _load_subject(self) -> None:
        sid = self.subject_box.currentData()
        self.set_box.blockSignals(True)
        self.set_box.clear()
        for set_id, name in coverage.set_names(self._conn, sid) if sid else []:
            self.set_box.addItem(name, set_id)
        self.set_box.blockSignals(False)
        self.pose_box.blockSignals(True)
        self.pose_box.clear()
        self._spans: dict[str, list] = {}
        for c in coverage.pose_candidates(self._conn, self._capture_id, sid) if sid else []:
            self._spans[c.id] = c.spans
            self.pose_box.addItem(f"{c.name} · {day(c.created)}", c.id)
        self.pose_box.blockSignals(False)
        self.truth_list.blockSignals(True)
        self.truth_list.clear()
        for r in truth_sets(self._conn, self._capture_id):
            if sid in subjects_in(self._conn, r["id"]):
                item = QListWidgetItem(truth_text(r))
                item.setData(Qt.UserRole, (r["id"], r["name"], r["role"]))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked)
                self.truth_list.addItem(item)
        self.truth_list.blockSignals(False)
        self._load_set()

    def _load_set(self) -> None:
        """The pose run the parent set was fitted with, where there is one."""
        set_id = self.set_box.currentData()
        if set_id:
            head, _ = placements.load_set(self._conn, set_id)
            at = self.pose_box.findData(head.pose_run_id)
            if at >= 0:
                self.pose_box.setCurrentIndex(at)
        self.name_edit.setPlaceholderText("refit from " + ", ".join(t[1] for t in self.chosen()) if self.chosen() else "")
        self.refresh()

    def chosen(self) -> list[tuple[str, str, str | None]]:
        """(id, name, role) of the ticked truth sets."""
        items = (self.truth_list.item(i) for i in range(self.truth_list.count()))
        return [i.data(Qt.UserRole) for i in items if i.checkState() == Qt.Checked]

    def _truth_times(self) -> list[tuple[float, float]]:
        heads = (truth.load_truth(self._conn, t[0])[0] for t in self.chosen())
        return [(h.time_start_s, h.time_end_s) for h in heads]

    def _pose_share(self, index: int, times: list[tuple[float, float]]) -> float:
        """The part of the truth's time a pose run has data for, 0-1."""
        spans = self._spans.get(self.pose_box.itemData(index), [])
        total = sum(b - a for a, b in times)
        return sum(coverage.share(spans, a, b) * (b - a) for a, b in times) / total if total else 0.0

    def _ticked(self) -> None:
        """A pose run elsewhere in the capture fits nothing: take one that covers the ticked truth."""
        times = self._truth_times()
        if times and self._pose_share(self.pose_box.currentIndex(), times) < COVERED:
            best = max(range(self.pose_box.count()), key=lambda i: self._pose_share(i, times), default=-1)
            if best >= 0 and self._pose_share(best, times) > self._pose_share(self.pose_box.currentIndex(), times):
                self.pose_box.setCurrentIndex(best)
        self.refresh()

    def refresh(self) -> None:
        if self.running():
            return
        chosen = self.chosen()
        self.name_edit.setPlaceholderText("refit from " + ", ".join(t[1] for t in chosen) if chosen else "")
        if self.set_box.currentData() is None:
            return self.block("This subject has no placements yet. Calibrate or import first.")
        if self.pose_box.currentData() is None:
            return self.block("This subject has no pose data. Track it first.")
        if not self.truth_list.count():
            return self.block("No frozen truth for this subject. Freeze a range first.")
        if not chosen:
            return self.block("Tick the truth to fit from.")
        times = self._truth_times()
        share = self._pose_share(self.pose_box.currentIndex(), times)
        if share == 0:
            at = ", ".join(f"{a:g}–{b:g} s" for a, b in times)
            return self.block(f"This pose run has no data at {at}. Pick another.")
        if share < COVERED:
            self.allow()
            return self.set_status(f"This pose run covers only {100 * share:.0f} % of the truth.", error=True)
        if any(role == "score" for _i, _n, role in chosen):
            self.allow()
            return self.set_status("A score range is ticked: scores on it will not be independent.", error=True)
        self.allow()

    def run(self) -> None:
        set_id, pose = self.set_box.currentData(), self.pose_box.currentData()
        ids = [t[0] for t in self.chosen()]
        add, locked = self.add_box.isChecked(), self.locked_box.isChecked()
        name = self.name_edit.text().strip() or None
        self.run_button.setText("Stop")
        self.start(lambda conn, progress, cancelled: truth.refit_from_truth(
            conn, set_id, ids, pose, add_slots=add, include_locked=locked, name=name, progress=progress,
            cancelled=cancelled), self._done)

    def _done(self, result) -> None:
        self.set_id, report = result
        name = placements.load_set(self._conn, self.set_id)[0].name
        self.set_status(f"Saved as {name} · not yet used for tracking")
        self.placements_window = open_placements(
            self._conn, self._capture_id, self.parentWidget(), set_id=self.set_id,
            notes={r["slot"]: r["note"] for r in report if r["note"]})


# --- scores -----------------------------------------------------------------------------------

SCORE_COLUMNS = ("Truth", "Subject", "Scored", "Precision", "Recall", "High precision", "Unassigned", "Independence",
                 "Shown in review")


def _percent(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.1f} %"


def proposal_sets(conn: sqlite3.Connection, detection_run_id: str) -> list[tuple[str, str]]:
    """(proposal set, name) of a detection run, newest first."""
    rows = conn.execute("SELECT proposal_set, MIN(created_at) AS made FROM dot_assignment_proposals"
                        " WHERE detection_run_id=? GROUP BY proposal_set ORDER BY made DESC", (detection_run_id,))
    return [(r["proposal_set"], f"Proposals of {day(r['made'] or '')} {(r['made'] or '')[11:16]}") for r in rows]


class ScoresWindow(_FormWindow):
    """Score a tracking run or a proposal set against frozen truth (``markers score``), and every stored score:
    one row each, expandable to the slots and confusions."""

    def __init__(self, conn, session_path, capture_id, *, parent=None) -> None:
        super().__init__("Scores", "Score", conn, session_path, capture_id, parent)
        self.truth_box, self.subject_box, self.what_box = _combo(), _combo(), _combo()
        for r in truth_sets(conn, capture_id):
            self.truth_box.addItem(truth_text(r), (r["id"], r["detection_run_id"]))
        self.truth_box.setCurrentIndex(self.truth_box.count() - 1)
        for label, w in (("Truth", self.truth_box), ("Subject", self.subject_box), ("Scored", self.what_box)):
            self.form.addRow(label, w)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(list(SCORE_COLUMNS))
        self.tree.setAlternatingRowColors(True)
        self.body.addWidget(self.tree)
        self.score_id: str | None = None
        self.truth_box.currentIndexChanged.connect(lambda _i: self._load_truth())
        self.subject_box.currentIndexChanged.connect(lambda _i: self._load_subject())
        self.resize(1150, 520)
        self.show()
        self._load_truth()
        self.fill()

    def _load_truth(self) -> None:
        picked = self.truth_box.currentData()
        found = subjects_in(self._conn, picked[0]) if picked else set()
        keep = self.subject_box.currentData()
        self.subject_box.blockSignals(True)
        self.subject_box.clear()
        for sid, name, _kind in subjects_of(self._conn, self._capture_id):
            if sid in found:
                self.subject_box.addItem(name, sid)
        self.subject_box.setCurrentIndex(max(0, self.subject_box.findData(keep)))
        self.subject_box.blockSignals(False)
        self._load_subject()

    def _load_subject(self) -> None:
        picked, sid = self.truth_box.currentData(), self.subject_box.currentData()
        self.what_box.clear()
        if picked and sid:
            for c in coverage.pose_candidates(self._conn, self._capture_id, sid):
                self.what_box.addItem(f"{c.name} · {day(c.created)}", ("tracking", c.id))
            for set_id, name in proposal_sets(self._conn, picked[1]):
                self.what_box.addItem(name, ("proposals", set_id))
        if not self.truth_box.count():
            return self.block("No frozen truth yet. Freeze a range first.")
        if not self.what_box.count():
            return self.block("Nothing to score for this subject: no tracking run or proposals.")
        self.allow()

    def run(self) -> None:
        truth_id, _run = self.truth_box.currentData()
        sid = self.subject_box.currentData()
        kind, what = self.what_box.currentData()
        score = scores.score_tracking if kind == "tracking" else scores.score_proposals
        self.start(lambda conn, _p, _c: score(conn, truth_id, sid, what), self._done)

    def _done(self, result) -> None:
        self.score_id, left_out = result
        self.fill()
        self.set_status(f"Scored · {left_out} tracklets left out, used by a fit" if left_out else "Scored")

    def fill(self) -> None:
        conn = self._conn
        runs = tracking_run_names(conn)
        names = {s[0]: s[1] for s in subjects_of(conn, self._capture_id)}
        sets: dict[str, str] = {}
        self.tree.clear()
        rows = conn.execute(
            "SELECT s.id, s.subject_id, s.kind, s.run_id, s.proposal_set, s.independence, s.independence_reason,"
            " s.shown_in_review, t.name, t.detection_run_id FROM dot_scores s JOIN dot_truth_sets t ON t.id=s.truth_id"
            " JOIN detection_runs d ON d.id=t.detection_run_id WHERE d.shot_id=? ORDER BY s.created_at DESC,"
            " s.rowid DESC", (self._capture_id,)).fetchall()
        for r in rows:
            f = scores.figures(conn, r["id"])
            if r["kind"] == "tracking":
                what = runs.get(r["run_id"], "deleted run")
            else:
                sets.update(proposal_sets(conn, r["detection_run_id"]))
                what = sets.get(r["proposal_set"], "deleted proposals")
            top = QTreeWidgetItem([
                r["name"], names.get(r["subject_id"], "-"), what, _percent(f["precision"]), _percent(f["recall"]),
                _percent(f["high_precision"]), _percent(f["unassigned_placed"]),
                r["independence"].replace("_", " "), "yes" if r["shown_in_review"] else "no"])
            top.setData(0, Qt.UserRole, r["id"])
            self.tree.addTopLevelItem(top)
            lines = [r["independence_reason"]] if r["independence_reason"] else []
            for slot, c in sorted(f["per_slot"].items()):
                lines.append(f"{slot}: found {c.get('found', 0)} of {c.get('truth', 0)}, right "
                             f"{c.get('right', 0)} of {c.get('proposed', 0)} given"
                             + (" · unverified: fewer than two cameras" if slot in f["unverified"] else ""))
            lines += [f"given {got} where the truth says {want}: {n}"
                      for (got, want), n in sorted(f["confusions"].items(), key=lambda kv: -kv[1])]
            lines += [f"given {got} for another subject's {want}: {n}"
                      for (got, want), n in sorted(f["across"].items(), key=lambda kv: -kv[1])]
            if f["bulk_frames"]:
                lines.append(f"left out: {f['bulk_frames']} frames decided in bulk")
            for text in lines:
                child = QTreeWidgetItem([text])
                top.addChild(child)
                child.setFirstColumnSpanned(True)
        for i in range(len(SCORE_COLUMNS)):
            self.tree.resizeColumnToContents(i)
        self.tree.setColumnWidth(0, max(self.tree.columnWidth(0), 160))


# --- entry points -----------------------------------------------------------------------------

def open_freeze(conn, capture_id, trial_id, parent=None, **preset) -> FreezeWindow | None:
    path = session_path_of(conn)
    return None if path is None else FreezeWindow(conn, path, capture_id, trial_id, parent=parent, **preset)


def open_refit(conn, capture_id, parent=None, **preset) -> RefitWindow | None:
    path = session_path_of(conn)
    return None if path is None else RefitWindow(conn, path, capture_id, parent=parent, **preset)


def open_scores(conn, capture_id, parent=None) -> ScoresWindow | None:
    path = session_path_of(conn)
    return None if path is None else ScoresWindow(conn, path, capture_id, parent=parent)


def marker_screen(which: str, conn, capture_id, trial_id, parent=None, *, subject_id=None, detection_run=None):
    """Open ``placements``, ``freeze``, ``refit`` or ``scores`` from a trial or the dot view."""
    if which == "placements":
        return open_placements(conn, capture_id, parent, subject_id=subject_id)
    if which == "freeze":
        return open_freeze(conn, capture_id, trial_id, parent, detection_run=detection_run)
    if which == "refit":
        return open_refit(conn, capture_id, parent, subject_id=subject_id)
    return open_scores(conn, capture_id, parent)


SCREENS = (("placements", "Placements…"), ("freeze", "Freeze range…"), ("refit", "Refit from truth…"),
           ("scores", "Scores…"))
