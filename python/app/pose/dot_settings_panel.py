# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""dot_settings_panel.py — the settings of a reflective-dot detection run, one row per camera.

The panel yields the option values ``detect run --type dots`` takes (``posetrak.detection.dot_run``),
so the dialog and the command start the same run from the same settings. A camera's own value of a
setting is typed in its row; an empty cell uses the value for all cameras.
"""
from __future__ import annotations

import sqlite3

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QProgressBar, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from app.ui.numeric_input import DecimalSpinBox, IntSpinBox
from posetrak.db.seg_revisions import FrameIdentity, capture_segmentations
from posetrak.db.trial_sync import capture_camera_labels
from posetrak.detection.dot_run import DOT_DEFAULTS, estimated_seconds

BACKGROUNDS = (
    ("none", "none: raw brightness against the threshold"),
    ("blacklist", "blacklist: raw brightness, a dot on a bright background is vetoed"),
    ("subtract", "subtract: the difference from the background against the threshold"),
)
# (column title, option, the unit of the value) of the settings a camera may have of its own
PER_CAMERA = (
    ("Threshold", "dot_threshold", int),
    ("Min. blob size", "dot_min_area", float),
    ("Veto fraction", "dot_blacklist_frac", float),
    ("Highest saturation", "dot_max_saturation", float),
)
_FIRST_SETTING = 2
_PROGRESS, _STATE = _FIRST_SETTING + len(PER_CAMERA), _FIRST_SETTING + len(PER_CAMERA) + 1


class DotSettingsPanel(QGroupBox):
    """Settings for all cameras above, and a table of the cameras with their own values, progress and state."""

    changed = Signal()      # a camera was ticked or the background chosen: what the estimate depends on

    def __init__(self, conn: sqlite3.Connection, capture_id: str, identity: FrameIdentity,
                 parent: QWidget | None = None) -> None:
        super().__init__("Reflective dots", parent)
        self._rows: dict[str, int] = {}
        form = QFormLayout()
        self.threshold = IntSpinBox()
        self.threshold.setRange(1, 255)
        self.threshold.setValue(DOT_DEFAULTS["dot_threshold"])
        self.threshold.setToolTip("A pixel at least this bright can belong to a dot. With the subtract background "
                                  "it is the difference from the background, and a much lower value is right.")
        self.min_area = DecimalSpinBox()
        self.min_area.setRange(0.0, 10_000.0)
        self.min_area.setDecimals(1)
        self.min_area.setValue(DOT_DEFAULTS["dot_min_area"])
        self.min_area.setSuffix(" px²")
        self.min_area.setToolTip("Smallest accepted blob, as contour area. A blob of one or two pixels has no area "
                                 "and is never accepted.")
        self.background = QComboBox()
        for key, text in BACKGROUNDS:
            self.background.addItem(text, key)
        self.background.setCurrentIndex(1)
        self.background.setToolTip("A background is the median of frames sampled over the range, one per camera; "
                                   "without one nothing is vetoed.")
        self.veto = DecimalSpinBox()
        self.veto.setRange(0.0, 1.0)
        self.veto.setDecimals(2)
        self.veto.setSingleStep(0.05)
        self.veto.setValue(DOT_DEFAULTS["dot_blacklist_frac"])
        self.veto.setToolTip("Blacklist background: how loosely a bright background vetoes a dot. Higher vetoes fewer "
                             "real dots.")
        self.veto_radius = IntSpinBox()
        self.veto_radius.setRange(1, 100)
        self.veto_radius.setValue(DOT_DEFAULTS["dot_blacklist_radius_px"])
        self.veto_radius.setSuffix(" px")
        self.saturation = DecimalSpinBox()
        self.saturation.setRange(0.0, 255.0)
        self.saturation.setDecimals(0)
        self.saturation.setValue(DOT_DEFAULTS["dot_max_saturation"])
        self.saturation.setToolTip("A blob whose mean colour saturation is higher is not a dot (skin is coloured, "
                                   "dots are nearly neutral). 255 switches the test off.")
        self.samples = IntSpinBox()
        self.samples.setRange(2, 500)
        self.samples.setValue(DOT_DEFAULTS["dot_bg_sample_count"])
        self.samples.setToolTip("Frames sampled for each camera's background.")
        self.mask = QComboBox()
        self.mask.addItem("none", None)
        for run in capture_segmentations(conn, capture_id):
            if run.identity == identity:
                self.mask.addItem(f"{run.name or 'Segmentation'} — {run.created_at[:19].replace('T', ' ')}", run.run_id)
        self.mask.setToolTip("Samples of the background are taken only where no segmented subject covers the pixel, "
                             "so that a subject who stands still keeps their dots.")
        self.margin = DecimalSpinBox()
        self.margin.setRange(0.0, 500.0)
        self.margin.setDecimals(0)
        self.margin.setValue(DOT_DEFAULTS["dot_mask_margin_px"])
        self.margin.setSuffix(" px")
        self.margin.setToolTip("The masks are grown by this much.")
        self.mask.currentIndexChanged.connect(lambda _i: self.margin.setEnabled(self.mask.currentData() is not None))
        self.margin.setEnabled(False)
        self.background.currentIndexChanged.connect(self._background_changed)
        for text, widgets in (("Threshold:", (self.threshold,)), ("Minimum blob size:", (self.min_area,)),
                              ("Background:", (self.background,)),
                              ("Veto fraction, radius:", (self.veto, self.veto_radius)),
                              ("Highest saturation:", (self.saturation,)),
                              ("Background samples:", (self.samples,)),
                              ("Keep subjects out of it, mask:", (self.mask, self.margin))):
            row = QHBoxLayout()
            for w in widgets:
                row.addWidget(w, 1)
            holder = QWidget()
            holder.setLayout(row)
            row.setContentsMargins(0, 0, 0, 0)
            form.addRow(text, holder)

        labels = list(capture_camera_labels(conn, capture_id).values())
        self.table = QTableWidget(len(labels), _STATE + 1)
        self.table.setHorizontalHeaderLabels(["Use", "Camera", *(t for t, _, _ in PER_CAMERA), "Progress", ""])
        for column, (_, option, _) in enumerate(PER_CAMERA, _FIRST_SETTING):
            self.table.horizontalHeaderItem(column).setToolTip(
                f"The camera's own value; empty uses the value for all cameras ({option.removeprefix('dot_')}).")
        for row, label in enumerate(labels):
            self._rows[label] = row
            use = QCheckBox()
            use.setChecked(True)
            use.toggled.connect(lambda _on: self.changed.emit())
            self.table.setCellWidget(row, 0, use)
            name = QTableWidgetItem(label)
            name.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(row, 1, name)
            for column in range(_FIRST_SETTING, _PROGRESS):
                self.table.setItem(row, column, QTableWidgetItem(""))
            bar = QProgressBar()
            bar.setRange(0, 100)
            self.table.setCellWidget(row, _PROGRESS, bar)
            state = QTableWidgetItem("")
            state.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(row, _STATE, state)
        header = self.table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(_PROGRESS, QHeaderView.Stretch)
        header.setSectionResizeMode(_STATE, QHeaderView.Fixed)
        self.table.setColumnWidth(_STATE, 150)
        self.table.verticalHeader().hide()
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height() + 30 * len(labels) + 6)
        self.estimate = QLabel("")
        self.estimate.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(QLabel("Cameras (an empty setting uses the value above):"))
        layout.addWidget(self.table)
        layout.addWidget(self.estimate)
        self._background_changed()

    def _background_changed(self) -> None:
        self.changed.emit()
        mode = self.background.currentData()
        self.veto.setEnabled(mode == "blacklist")
        self.veto_radius.setEnabled(mode == "blacklist")
        self.samples.setEnabled(mode != "none")
        self.mask.setEnabled(mode != "none")
        self.margin.setEnabled(mode != "none" and self.mask.currentData() is not None)

    def uses_background(self) -> bool:
        return self.background.currentData() != "none"

    def labels(self) -> list[str]:
        """The cameras ticked, in label order."""
        return [label for label, row in self._rows.items() if self.table.cellWidget(row, 0).isChecked()]

    def options(self) -> dict[str, object]:
        """The dot options of the run. Raises ValueError, naming the camera, for a cell that is not a number."""
        mode = self.background.currentData()
        out: dict[str, object] = {
            "dot_threshold": self.threshold.value(), "dot_min_area": self.min_area.value(),
            "dot_background_mode": "blacklist" if mode == "blacklist" else "subtract",
            "dot_bg_subtract": mode == "subtract",
            "dot_blacklist_frac": self.veto.value(), "dot_blacklist_radius_px": self.veto_radius.value(),
            "dot_max_saturation": self.saturation.value(), "dot_bg_sample_count": self.samples.value(),
            "dot_mask_segmentation": self.mask.currentData() if mode != "none" else None,
            "dot_mask_margin_px": self.margin.value(),
        }
        for column, (title, option, cast) in enumerate(PER_CAMERA, _FIRST_SETTING):
            own = []
            for label in self.labels():
                text = self.table.item(self._rows[label], column).text().strip()
                if not text:
                    continue
                try:
                    value = cast(text)
                except ValueError:
                    raise ValueError(f"{label}: {title.lower()} {text!r} is not a number.") from None
                if value != out[option]:
                    own.append(f"{label}={text}")
            out[option + "_by_camera"] = tuple(own)
        return out

    # --- progress ---------------------------------------------------------------------------

    def reset_progress(self) -> None:
        for label, row in self._rows.items():
            self.table.cellWidget(row, _PROGRESS).setValue(0)
            self.table.item(row, _STATE).setText("starting: frame lists, background" if label in self.labels() else "")

    def set_frames(self, label: str, done: int, total: int) -> None:
        if label in self._rows:
            row = self._rows[label]
            self.table.cellWidget(row, _PROGRESS).setValue(int(done / max(total, 1) * 100))
            self.table.item(row, _STATE).setText("done" if done >= total else f"{done}/{total} frames")

    def set_state(self, label: str, text: str) -> None:
        if label in self._rows:
            self.table.item(self._rows[label], _STATE).setText(text)

    def lock(self, locked: bool) -> None:
        for widget in (self.threshold, self.min_area, self.background, self.saturation, self.table):
            widget.setEnabled(not locked)
        if locked:
            for widget in (self.veto, self.veto_radius, self.samples, self.mask, self.margin):
                widget.setEnabled(False)
        else:
            self._background_changed()

    def show_estimate(self, conn: sqlite3.Connection, capture_id: str, start: float, end: float) -> None:
        labels = self.labels()
        if not labels or end <= start:
            self.estimate.setText("")
            return
        seconds = estimated_seconds(conn, capture_id, labels, start, end, self.uses_background())
        self.estimate.setText(
            f"Estimated run time about {_duration(seconds)} for {len(labels)} camera(s), from 12.5 ms per frame summed over "
            "the cameras (16 ms with a background), measured on 4K footage with the cameras detected at once. "
            "A slower disk or processor takes longer.")


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min"
