# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""A capture's timing and extrinsics solutions: review, select, refine, apply.

Everything shown comes from the session database; no video frame is decoded for
display. Writes go through the same services as the command line. Selection and
refinement authenticate source videos, so they run as background jobs on their
own database connection.
"""

import sqlite3
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QProgressBar, QPushButton, QScrollArea, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from app.setup.job_runner import BackgroundJob
from app.ui.calibration_panel import use_with_question
from app.ui.numeric_input import parse_decimal
from posetrak.analysis import wand_demonstrator, wand_refinement
from posetrak.analysis.wand_first_pass import first_pass_dir
from posetrak.db.sync_repository import LEGACY, POLICY, SyncConfigRepository
from posetrak.db.wand_analysis import wand_qualification
from posetrak.sync.qualification_text import LEVEL_WORDS, SUPPORT_WORDS, explain, level_lines, timing_words
from posetrak.db.calibrations import replaces_another
from posetrak.db.wand_candidates import apply_wand_candidate, list_wand_candidates
from posetrak.sync.policy_frames import SUPPORT_ORDER, camera_timing, shared_range

# What a frame is shown as: by SUPPORT_ORDER observed, predicted, coarse, unqualified; then quick.
_SHOWN = (*SUPPORT_ORDER, "quick")
_SUPPORT_COLORS = (QColor(60, 160, 80), QColor(230, 170, 40), QColor(70, 120, 210), QColor(210, 50, 50),
                   QColor(196, 196, 196))  # quick: as in the band under the time bar
_LABEL_WIDTH = 120
_ROW_HEIGHT = 22
_REFINE_WORKERS = 4
_ERRORS = (ValueError, OSError, RuntimeError, sqlite3.Error, KeyError, TypeError)


def _kind(config):
    if config.format == LEGACY:
        return "set manually"
    if config.format == POLICY:
        return "refined" if config.refinement else "from wand"
    return config.format


def config_title(config):
    """One-line name of a timing for a choice list; its id belongs in the tooltip."""
    return " · ".join([config.name, _kind(config), *(["selected"] if config.selected else [])])


def camera_names(conn) -> dict:
    return dict(conn.execute("SELECT id,label FROM camera_instances"))


def _number(value, scale=1.0, digits=2):
    return "unknown" if value is None else f"{value * scale:.{digits}f}"


def _table(headers):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def _fill(table, rows):
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            table.setItem(r, c, item)


def _button(text, slot):
    button = QPushButton(text)
    # Return in a text field must not start a selection, refinement or apply.
    button.setAutoDefault(False)
    button.clicked.connect(slot)
    return button


def _label():
    label = QLabel()
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class SupportTimeline(QWidget):
    """One bar per camera over shared time, split by the support of its frames.

    Each column shows the shares of the frames timed within it, those over a
    long gap at the top; a kind that occurs at all gets at least one pixel. Blank means no
    frame has a time there.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = []
        self._range = None

    def set_data(self, rows, range_s):
        """*rows* are (label, CameraTiming); *range_s* is None when unknown."""
        self._rows, self._range = (rows, range_s) if range_s else ([], None)
        self.setMinimumHeight((len(self._rows) + 1) * _ROW_HEIGHT)
        self.update()

    def column_counts(self, width):
        """Frames per row, support kind and column for a bar *width* pixels wide."""
        low, high = self._range
        in_range = [int(((t.times_s >= low) & (t.times_s < high)).sum()) for _, t in self._rows]
        # At least two frame periods per column: narrower columns stay empty by
        # rounding and would read as stretches without timed frames.
        bins = max(1, min(width, max(in_range, default=0) // 2))
        return np.array([
            [np.histogram(t.times_s[(t.kinds == kind) & (t.times_s < high)], bins, (low, high))[0]
             for kind in range(len(_SUPPORT_COLORS))]
            for _, t in self._rows])

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        width = self.width() - _LABEL_WIDTH
        if self._range is None or width <= 0:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Timing over time: unknown")
            return
        counts = self.column_counts(width)
        for row, ((label, _), kinds) in enumerate(zip(self._rows, counts)):
            top, height = row * _ROW_HEIGHT + 2, _ROW_HEIGHT - 4
            painter.setPen(self.palette().windowText().color())
            painter.drawText(QRectF(0, top, _LABEL_WIDTH - 4, height),
                             Qt.AlignmentFlag.AlignVCenter, label)
            step = width / kinds.shape[1]
            for column in range(kinds.shape[1]):
                x, total = _LABEL_WIDTH + column * step, kinds[:, column].sum()
                if not total:
                    continue
                y = top
                for kind in reversed(range(len(_SUPPORT_COLORS))):
                    share = kinds[kind, column] / total
                    if share:
                        part = min(max(1.0, share * height), top + height - y)
                        painter.fillRect(QRectF(x, y, step, part), _SUPPORT_COLORS[kind])
                        y += part
        painter.setPen(self.palette().windowText().color())
        axis = QRectF(_LABEL_WIDTH, len(self._rows) * _ROW_HEIGHT, width, _ROW_HEIGHT)
        painter.drawText(axis, Qt.AlignmentFlag.AlignLeft, f"{self._range[0]:.2f} s")
        painter.drawText(axis, Qt.AlignmentFlag.AlignRight, f"{self._range[1]:.2f} s")
        painter.drawText(axis, Qt.AlignmentFlag.AlignHCenter,
                         " · ".join(f"{colour} {SUPPORT_WORDS[kind]}" for colour, kind in zip(
                             ("green", "amber", "blue", "red", "grey"), _SHOWN)) + " · blank no time")


def _count(n, what):
    return f"{n} {what}" + ("" if n == 1 else "s")


def range_words(timing, labels, selected):
    """Whether a time range can be used, and which cameras have no timing in it.

    Args:
        timing: Video id -> ``CameraTiming``.
        labels: Video id -> camera label, of all cameras of the capture.
        selected: The range as (start, end), or None for the whole capture.

    Returns:
        One or two lines of text.
    """
    absent = [label for video, label in labels.items()
              if video not in timing or not sum(timing[video].counts(selected)[0])]
    timed = len(labels) - len(absent)
    if not timed:
        return "This range cannot be used: no camera has timing in it."
    text = f"This range can be used: {timed} of {_count(len(labels), 'camera')} {'has' if timed == 1 else 'have'} timing in it."
    return f"{text}\nNo timing in it: {', '.join(absent)}." if absent else text


class SupportView(QWidget):
    """How the frames of each camera are timed in a range: a table and a timeline.

    With *brief* these stay behind a "Details" button, under a line saying whether
    the range can be used and which cameras have no timing in it.
    """

    def __init__(self, conn, labels, parent=None, *, brief=False):
        """*labels* maps capture_videos.id to the camera's display label."""
        super().__init__(parent)
        self._conn = conn
        self._labels = labels
        self._timings = {}  # config id -> {video id: CameraTiming}, or the refusal text
        self._shown = {}  # config id -> the same with kinds by _SHOWN
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.summary_label = _label()
        self.details_button = QPushButton("Details")
        self.details_button.setCheckable(True)
        self.details_button.setAutoDefault(False)
        top = QHBoxLayout()
        top.addWidget(self.summary_label, 1)
        top.addWidget(self.details_button, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(top)
        details = QWidget()
        layout = QVBoxLayout(details)
        layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(details)
        self.summary_label.setVisible(brief)
        self.details_button.setVisible(brief)
        details.setVisible(not brief)
        self.details_button.toggled.connect(details.setVisible)
        self.detail_label = _label()
        layout.addWidget(self.detail_label)
        self.camera_table = _table(
            ["Camera", "Timing", *(SUPPORT_WORDS[k].capitalize() for k in _SHOWN), "No time", "Clock"])
        self.camera_table.setMinimumHeight(150)
        layout.addWidget(self.camera_table)
        self.timeline = SupportTimeline()
        layout.addWidget(self.timeline)

    def timing(self, config_id):
        """Per-camera timing of a configuration, or the text of the refusal."""
        if config_id not in self._timings:
            # ponytail: evaluates every frame on the UI thread (seconds on long
            # captures); move to a job with its own connection if that hurts.
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                clock = SyncConfigRepository(self._conn).load_policy(config_id).clock()
                value = {video: camera_timing(clock, video) for video in clock.videos}
            except _ERRORS as error:
                value = str(error)
            finally:
                QApplication.restoreOverrideCursor()
            self._timings[config_id] = value
        return self._timings[config_id]

    def _as_shown(self, config_id, timing):
        """*timing* with the finely timed frames as wand seen, and the rest of a quickly read camera as quick."""
        if config_id not in self._shown:
            from posetrak.analysis.fine_timing import fine_stretches

            try:
                record = wand_qualification(self._conn, config_id)
            except _ERRORS:  # shown elsewhere; the times can be used all the same
                record = None
            fine = fine_stretches(self._conn, None, config_id)
            shown = {}
            for video, camera in timing.items():
                key, label = self._conn.execute(
                    "SELECT i.id, i.label FROM capture_videos v JOIN camera_instances i ON i.id = v.camera_instance_id "
                    "WHERE v.id = ?", (video,)).fetchone() or (None, None)
                kinds = camera.kinds.copy()
                if record and key in record.quick:
                    kinds[kinds == _SHOWN.index("unqualified")] = _SHOWN.index("quick")
                for start, end in fine.get(label, ()):
                    kinds[(camera.times_s >= start) & (camera.times_s <= end)] = _SHOWN.index("observed")
                shown[video] = replace(camera, kinds=kinds)
            self._shown[config_id] = shown
        return self._shown[config_id]

    def _range_words(self, config_id, span):
        """Video id -> how it is timed in a range; empty for a timing that cannot be made fine in ranges."""
        from posetrak.analysis.fine_timing import range_timing

        try:
            found = range_timing(self._conn, None, *span, config_id=config_id) if span else None
        except (ValueError, OSError, ImportError):  # not such a timing, or its files or the decoder are not here
            found = None
        if found is None:
            return {}
        return {c.video_id: found.words_of(c) for c in found.cameras}

    def show_config(self, config_id, selection):
        """Show *config_id*, or nothing when it is None.

        ``selection(timing)`` returns the shared-time range to count frames in,
        None for all frames, or raises ValueError with the text to show instead.
        """
        timing = self.timing(config_id) if config_id else "No timing."
        rows, bars, shared = [], [], None
        if isinstance(timing, str):
            self.summary_label.setText(f"This timing cannot be used. {timing}")
            self.detail_label.setText(f"Shared time range: unknown. {timing}")
        else:
            shared = shared_range(timing)
            text = ("Shared time range: unknown" if shared is None
                    else f"Shared time range: {shared[0]:.3f} – {shared[1]:.3f} s")
            try:
                selected = selection(timing)
                text += ("; shares of all frames" if selected is None
                         else "; shares of the frames timed in the range")
                words = self._range_words(config_id, selected or shared)
                for video, camera in sorted(
                        self._as_shown(config_id, timing).items(), key=lambda item: self._labels.get(item[0], item[0])):
                    label = self._labels.get(video, video)
                    counts, untimed = camera.counts(selected, len(_SHOWN))
                    total = sum(counts) + (untimed or 0)
                    cells = [f"{100 * n / total:.2f} % ({n})" if total else "unknown"
                             for n in (*counts, untimed or 0)]
                    if untimed is None:
                        cells[-1] = "unknown"
                    models = "; ".join(
                        f"segment {m.pts_segment}: rate {(m.rate - 1) * 1e6:+.2f} ppm, "
                        f"offset {m.offset_s:.6f} s, {m.source_kind}"
                        for m in camera.models) or "unknown"
                    level = words.get(video) if camera.level == "fine" else None
                    rows.append((label, level or LEVEL_WORDS[camera.level], *cells, models))
                    bars.append((label, camera))
                self.summary_label.setText(range_words(timing, self._labels, selected))
                if selected is not None:
                    shared = selected
            except ValueError as error:
                self.summary_label.setText(f"This range cannot be used. {error}")
                text += f". {error}"
                shared = None
            self.detail_label.setText(text)
        _fill(self.camera_table, rows)
        if shared is not None and shared[0] >= shared[1]:
            shared = None
        self.timeline.set_data(bars, shared)


def _event_text(event):
    return ", ".join(f"{key}={value}" for key, value in event.items())


class _ServiceJob(BackgroundJob):
    """Run ``work(conn, cancelled, progress)`` on a connection owned by the thread."""

    def __init__(self, session_path, work, parent=None):
        super().__init__(parent)
        self._session_path = session_path
        self._work = work

    def run(self):
        # The user opened this session and asked for the write.
        with wand_demonstrator.connect(self._session_path) as conn:
            result = self._work(
                conn, self.isInterruptionRequested,
                lambda event: self.progress.emit(
                    0, event if isinstance(event, str) else _event_text(event)))
        self.finished.emit(result)


class SolutionsDialog(QDialog):
    def __init__(self, conn, session_path, capture_id, camera_labels, parent=None):
        """*camera_labels* maps capture_videos.id to the camera's display label."""
        super().__init__(parent)
        self.setWindowTitle("Sync and extrinsics solutions")
        self.resize(1100, 850)
        self._conn = conn
        self._session_path = Path(session_path)
        self._capture_id = capture_id
        self._labels = camera_labels
        self._configs = []
        self._candidates = []
        self._qualifications = {}  # config id -> (WandQualification | None, refusal | None)
        self._job = None

        tabs = QTabWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._build_timing_tab())
        tabs.addTab(scroll, "Timing")
        tabs.addTab(self._build_extrinsics_tab(), "Extrinsics")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        # Return in a text field must not close the dialog.
        buttons.button(QDialogButtonBox.StandardButton.Close).setAutoDefault(False)
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(buttons)
        self._reload_configs()
        self._reload_candidates()

    # -- construction ----------------------------------------------------

    def _build_timing_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.config_table = _table(
            ["Timing", "Made", "Refined from", "State", "Selected"])
        self.config_table.setMinimumHeight(140)
        self.config_table.itemSelectionChanged.connect(self._on_config_changed)
        layout.addWidget(self.config_table)

        range_row = QHBoxLayout()
        self.from_edit, self.to_edit = QLineEdit(), QLineEdit()
        for text, edit in (("From (shared s)", self.from_edit), ("To", self.to_edit)):
            edit.setPlaceholderText("whole capture")
            edit.editingFinished.connect(self._show_support)
            range_row.addWidget(QLabel(text))
            range_row.addWidget(edit)
        layout.addLayout(range_row)

        self.support = SupportView(self._conn, self._labels)
        self.detail_label = self.support.detail_label
        self.camera_table = self.support.camera_table
        self.timeline = self.support.timeline
        layout.addWidget(self.support)
        self.qualification_label = _label()
        layout.addWidget(self.qualification_label)

        select_box = QGroupBox("Select for the capture")
        box = QVBoxLayout(select_box)
        self.bundle_edit = self._path_row(box, "Analysis bundle", directory=True)
        self.accept_uncertainty = QCheckBox("I accept that the timing uncertainty is unknown")
        self.accept_excluded = QCheckBox(
            "I accept that the excluded intervals stay unsupported")
        self.select_button = _button("Select", self._select)
        for check in (self.accept_uncertainty, self.accept_excluded):
            check.toggled.connect(self._update_buttons)
            box.addWidget(check)
        box.addWidget(self.select_button)
        layout.addWidget(select_box)

        refine_box = QGroupBox("Refine the From–To range of this timing")
        box = QVBoxLayout(refine_box)
        self.request_edit = self._path_row(box, "Decode request")
        self.sources_edit = self._path_row(box, "Sources")
        self.output_edit = self._path_row(box, "New output directory", browse=False)
        buttons = QHBoxLayout()
        self.refine_button = _button("Refine", self._refine)
        self.cancel_button = _button("Cancel", self._cancel)
        buttons.addWidget(self.refine_button)
        buttons.addWidget(self.cancel_button)
        box.addLayout(buttons)
        layout.addWidget(refine_box)

        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.hide()
        self.status = _label()
        layout.addWidget(self.busy)
        layout.addWidget(self.status)
        return page

    def _build_extrinsics_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.candidate_table = _table([
            "Candidate", "Cameras", "Gauge", "Time range", "Held-out reprojection p95 (px)",
            "Rigid p95 (mm)", "Provisional", "Applied", "Timing"])
        self.candidate_table.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.candidate_table)
        self.apply_button = _button("Apply to capture…", self._apply)
        layout.addWidget(self.apply_button)
        self.extrinsics_status = _label()
        layout.addWidget(self.extrinsics_status)
        return page

    def _path_row(self, layout, title, *, directory=False, browse=True):
        row = QHBoxLayout()
        edit = QLineEdit()
        row.addWidget(QLabel(title))
        row.addWidget(edit, 1)
        if browse:
            def choose():
                if directory:
                    path = QFileDialog.getExistingDirectory(self, title, edit.text())
                else:
                    path = QFileDialog.getOpenFileName(self, title, edit.text(), "JSON (*.json)")[0]
                if path:
                    edit.setText(path)
            row.addWidget(_button("Browse…", choose))
        layout.addLayout(row)
        return edit

    # -- timing ----------------------------------------------------------

    def current_config(self):
        row = self.config_table.currentRow()
        return self._configs[row] if 0 <= row < len(self._configs) else None

    def _qualification(self, config_id):
        if config_id not in self._qualifications:
            try:
                value = (wand_qualification(self._conn, config_id), None)
            except _ERRORS as error:
                value = (None, str(error))
            self._qualifications[config_id] = value
        return self._qualifications[config_id]

    def _words(self, record):
        cameras, = self._conn.execute("SELECT COUNT(DISTINCT camera_instance_id) FROM capture_videos WHERE shot_id=?",
                                      (self._capture_id,)).fetchone()
        return timing_words(record.status, record.camera_levels, bool(record.quick), cameras, len(record.manual),
                            record.unwanted.values())

    def _reload_configs(self, highlight=None):
        current = self.current_config()
        self._configs = SyncConfigRepository(self._conn).list_capture_configs(self._capture_id)
        rows, names = [], {c.config_id: c.name for c in self._configs}
        for config in self._configs:
            record, refusal = self._qualification(config.config_id)
            state = refusal or (self._words(record) if record else "unknown (not checked)")
            rows.append((config.name, _kind(config),
                         names.get(config.parent_config_id, (config.parent_config_id or "")[:8]), state,
                         "selected" if config.selected else ""))
        ids = [c.config_id for c in self._configs]
        wanted = highlight or (current.config_id if current else None) or next(
            (c.config_id for c in self._configs if c.selected), None)
        self.config_table.blockSignals(True)
        _fill(self.config_table, rows)
        self.config_table.clearSelection()
        if ids:
            self.config_table.selectRow(ids.index(wanted) if wanted in ids else 0)
        self.config_table.blockSignals(False)
        self._on_config_changed()

    def _on_config_changed(self):
        # An acknowledgement applies to the configuration it was ticked for.
        self.accept_uncertainty.setChecked(False)
        self.accept_excluded.setChecked(False)
        config = self.current_config()
        record, refusal = self._qualification(config.config_id) if config else (None, None)
        self.accept_uncertainty.setVisible(not (record and record.status == "ready"))
        self.accept_excluded.setVisible(bool(record and record.status == "partial"))
        if refusal:
            text = f"State: {refusal}"
        elif record is None:
            text = "State: unknown (this timing was not checked)"
        else:
            excluded = ("unknown" if record.excluded_intervals is None
                        else record.excluded_intervals)
            text = "\n".join([
                f"State: {self._words(record)}; excluded intervals: {excluded}",
                *level_lines(record.camera_levels, camera_names(self._conn)),
                *explain(record.reasons, camera_names(self._conn))])
        self.qualification_label.setText(text)
        self.qualification_label.setToolTip(", ".join(record.reasons) if record else "")
        bundle = record.bundle if record and record.bundle else ""
        self.bundle_edit.setText(bundle)
        self.request_edit.setText(str(Path(bundle) / "request.json") if bundle else "")
        self.sources_edit.setText(str(Path(bundle) / "sources.json") if bundle else "")
        self.output_edit.setText(str(
            self._session_path.parent / f"{self._session_path.stem}.refinements"
            / f"{config.config_id[:8]}-{datetime.now():%Y%m%d-%H%M%S}") if config else "")
        self._show_support()
        self._update_buttons()

    def _range(self):
        """The entered (start, end), None for neither; raises ValueError otherwise."""
        texts = self.from_edit.text().strip(), self.to_edit.text().strip()
        if not any(texts):
            return None
        try:
            start, end = (parse_decimal(text) for text in texts)
        except ValueError:
            raise ValueError("Give both From and To in seconds, or neither") from None
        if not start < end:
            raise ValueError("From must be earlier than To")
        return start, end

    def _show_support(self):
        config = self.current_config()
        self.support.show_config(config.config_id if config else None,
                                 lambda _timing: self._range())

    # -- jobs ------------------------------------------------------------

    def _select(self):
        config = self.current_config()
        capture_id, config_id = self._capture_id, config.config_id
        bundle = self.bundle_edit.text().strip()
        acks = dict(accept_unknown_uncertainty=self.accept_uncertainty.isChecked(),
                    accept_excluded_intervals=self.accept_excluded.isChecked())

        def work(conn, cancelled, progress):
            if not bundle:
                raise ValueError("Choose the analysis bundle of this timing")
            wand_demonstrator.select(conn, capture_id, config_id, bundle, **acks)
            return config_id, f"Selected {config_id[:8]} for the capture."

        self._start(work, "Checking the bundle and source videos…", cancellable=False)

    def _refine(self):
        config = self.current_config()
        capture_id, parent_id = self._capture_id, config.config_id
        try:
            start, end = self._range() or (None, None)
        except ValueError as error:
            self.status.setText(str(error))
            return
        request, sources, output = (e.text().strip() for e in (
            self.request_edit, self.sources_edit, self.output_edit))

        def work(conn, cancelled, progress):
            if not (request and sources and output):
                raise ValueError("Refinement needs a decode request, sources and an output")
            notes = {}  # camera -> what happens to its first pass; stays on screen

            def report(event):
                latest = _event_text(event)
                if event.get("stage") == "first_pass":
                    camera = self._labels.get(event["video_id"], event["video_id"])
                    notes[camera] = event["message"]
                    latest = ""
                lines = [f"{camera}: {note}" for camera, note in sorted(notes.items())]
                progress("\n".join([*lines, latest]).strip())

            result = wand_refinement.refine(
                conn, capture_id, parent_id, start, end,
                request=wand_demonstrator.read_request(request),
                sources=wand_demonstrator.read_json(sources), output=Path(output),
                workers=_REFINE_WORKERS, resource_cap=None,
                progress=report, cancelled=cancelled,
                first_pass_dir=first_pass_dir(self._session_path))
            child = result["sync_config_id"]
            return child, f"Stored refinement {child[:8]} of {parent_id[:8]}."

        self._start(work, "Refining…", cancellable=True)

    def _start(self, work, message, *, cancellable):
        self._job = _ServiceJob(self._session_path, work, self)
        self._cancellable = cancellable
        self._job.progress.connect(self._on_progress)
        self._job.finished.connect(self._on_job_done)
        self._job.error.connect(self._on_job_failed)
        self.status.setText(message)
        self.busy.show()
        self._update_buttons()
        self._job.start()

    def _on_progress(self, _percent, message):
        if self._job is not None and not self._job.isInterruptionRequested():
            self.status.setText(message)

    def _end_job(self):
        self._job.wait()
        self._job = None
        self.busy.hide()
        self._update_buttons()

    def _on_job_done(self, result):
        config_id, message = result
        self._end_job()
        self._reload_configs(highlight=config_id)
        self.status.setText(message)

    def _on_job_failed(self, message):
        self._end_job()
        self.status.setText(message)

    def _cancel(self):
        if self._job is not None:
            self._job.requestInterruption()
            self.status.setText("Cancelling…")

    def _update_buttons(self):
        idle = self._job is None
        config = self.current_config()
        acknowledged = all(check.isHidden() or check.isChecked()
                           for check in (self.accept_uncertainty, self.accept_excluded))
        record = self._qualification(config.config_id)[0] if config else None
        usable = not (record and record.status == "needs-attention")
        self.select_button.setEnabled(bool(idle and config and acknowledged and usable))
        self.refine_button.setEnabled(bool(idle and config))
        self.cancel_button.setEnabled(not idle and self._cancellable)
        self.config_table.setEnabled(idle)
        self.apply_button.setEnabled(idle and self.candidate_table.currentRow() >= 0)

    def done(self, result):
        """Closing cancels a refinement and waits for the running job to end."""
        if self._job is not None:
            self._job.requestInterruption()
            self._job.wait()
        super().done(result)

    # -- extrinsics ------------------------------------------------------

    def _reload_candidates(self):
        try:
            self._candidates = list_wand_candidates(self._conn, self._capture_id)
        except _ERRORS as error:
            self._candidates = []
            self.extrinsics_status.setText(str(error))
        rows = []
        for c in self._candidates:
            gauge = (f"{c.coordinate_frame or 'unknown frame'}; "
                     f"gauge camera {c.gauge_camera or 'unknown'}")
            span = ("whole capture" if c.start_s is None
                    else f"[{c.start_s:.3f}, {c.end_s:.3f}) s")
            reprojection = ", ".join(
                f"{label} {_number(p95)}" for label, p95 in c.reprojection_p95_px) or "unknown"
            timing = {True: "timing guard", False: None, None: "timing guard unknown"}
            provisional = [x for x in (
                "intrinsics" if c.provisional else None, timing[c.provisional_timing]) if x]
            applied = f"applied {c.applied_at}" if c.applied_at else "not applied"
            rows.append((
                c.candidate_id[:8], ", ".join(c.cameras), gauge, span, reprojection,
                _number(c.rigid_p95_m, 1000.0), ", ".join(provisional) or "no",
                applied + (" (in use)" if c.in_use else ""), c.sync_config_id[:8]))
        _fill(self.candidate_table, rows)
        self._update_buttons()

    def _apply(self):
        from app.setup.wand_extrinsics_dialog import (
            TIMING_NOTE, WandApplyConfirmationDialog, apply_refusal_text)

        candidate = self._candidates[self.candidate_table.currentRow()]
        key = candidate.candidate_id
        if replaces_another(self._conn, self._capture_id, key):
            if use_with_question(self, self._conn, self._capture_id, key,
                                 note=TIMING_NOTE if candidate.provisional_timing else ""):
                self.extrinsics_status.setText(f"Applied candidate {key[:8]} to the capture.")
                self._reload_candidates()
            return
        confirm = WandApplyConfirmationDialog(
            provisional_intrinsics=candidate.provisional,
            provisional_timing=bool(candidate.provisional_timing), parent=self)
        if confirm.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            apply_wand_candidate(self._conn, candidate.candidate_id,
                                 allow_provisional=confirm.allow_provisional)
        except _ERRORS as error:
            self.extrinsics_status.setText(apply_refusal_text(error))
            return
        self.extrinsics_status.setText(
            f"Applied candidate {candidate.candidate_id[:8]} to the capture.")
        self._reload_candidates()
