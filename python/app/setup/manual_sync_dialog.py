# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Manual sync of one camera of a capture with one that the beacon or wand timed.

A person finds the same moment in both pictures, near the start and near the end. Then both cameras play together
by the clock that follows, so that it is seen whether they fit.
"""

import functools
import sqlite3

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QHBoxLayout, QLabel, QListWidget, QPushButton, QStackedWidget, QVBoxLayout,
)

from app.setup.multi_video_scrubber import CellInfo
from app.setup.pair_scrubber import PairScrubber
from app.setup.policy_scrub import PolicyScrubber
from app.ui.capture_steps import set_primary
from posetrak.db import manual_sync
from posetrak.db.bookmark_time import start_times
from posetrak.db.capture_status import capture_sync_config
from posetrak.db.sync_repository import finest_timing

_EDGE = 0.05  # "near the start" and "near the end": this share of the common recording from its ends


class ManualSyncDialog(QDialog):
    """Finds the moments of a manual sync, stores it and plays the two cameras by it."""

    def __init__(self, conn, capture_id, camera_id, parent=None):
        """
        Args:
            conn: The session.
            capture_id: ``captures.id``.
            camera_id: ``camera_instances.id`` of the camera without timing.
            parent: The window this one belongs to.
        """
        super().__init__(parent)
        self._conn, self._capture_id, self._camera_id = conn, capture_id, camera_id
        self._starts, timed = start_times(conn, capture_id), manual_sync.timed_videos(conn, capture_id)
        cells = {row[0]: CellInfo(row[1], row[2] or "", max(row[4] - row[3] + 1, 1), float(row[5] or 30), row[6])
                 for row in conn.execute(
                     "SELECT v.camera_instance_id,v.id,v.file_path,v.first_video_frame,v.last_video_frame,"
                     "v.actual_fps,i.label FROM capture_videos v JOIN camera_instances i ON i.id=v.camera_instance_id "
                     "WHERE v.shot_id=? ORDER BY i.label", (capture_id,))}
        self._cell = cells[camera_id]
        self._others = {key: cell for key, cell in cells.items() if cell.shot_video_id in timed}
        self._moments = []  # (frame of the camera, frame of the timed one), in order
        self._player = None
        self.setWindowTitle(f"Manual sync of {self._cell.label}")
        self.resize(1100, 700)

        self.other_box = QComboBox()
        for key, cell in self._others.items():
            self.other_box.addItem(cell.label, key)
        self.pair = PairScrubber()
        self.pair._mark_btn.setText("These show the same moment")
        self.pair.anchor_requested.connect(self._add)
        # Shortcuts, because a list or a box with the focus takes letter keys for itself.
        for key, pane, step in (("A", self.pair._ref_pane, -1), ("D", self.pair._ref_pane, 1),
                                ("J", self.pair._tgt_pane, -1), ("L", self.pair._tgt_pane, 1)):
            QShortcut(QKeySequence(key), self.pair, functools.partial(pane.step, step))
            QShortcut(QKeySequence(f"Shift+{key}"), self.pair, functools.partial(pane.step, 10 * step))
        self.moment_list = QListWidget()
        self.moment_list.setMaximumHeight(90)
        self.moment_list.currentRowChanged.connect(self._go_to_moment)
        self.start_button = self._button("Near the start", lambda: self._go_near(_EDGE))
        self.end_button = self._button("Near the end", lambda: self._go_near(1 - _EDGE))
        self.remove_button = self._button("Remove moment", self._remove)
        self.use_button = self._button("Use as manual sync", self._use)
        self.change_button = self._button("Change the moments", self._show_pair)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self._pages = QStackedWidget()
        self._pages.addWidget(self.pair)

        top, bottom, root = QHBoxLayout(), QHBoxLayout(), QVBoxLayout(self)
        top.addWidget(QLabel(f"Left: {self._cell.label}, without timing. Right:"))
        top.addWidget(self.other_box)
        top.addStretch()
        for button in (self.start_button, self.end_button):
            top.addWidget(button)
        bottom.addWidget(self.remove_button)
        bottom.addStretch()
        for button in (self.change_button, self.use_button, self._button("Close", self.accept)):
            bottom.addWidget(button)
        for part in (top, self._pages, self.text, self.moment_list, bottom):
            root.addWidget(part, 1) if part is self._pages else (
                root.addLayout(part) if isinstance(part, QHBoxLayout) else root.addWidget(part))

        known = next((c for c in manual_sync.listed(conn, capture_id) if c.camera_id == camera_id and c.moments), None)
        if known and (at := self.other_box.findText(known.reference)) >= 0:
            self.other_box.setCurrentIndex(at)
            self._moments = list(known.moments)
        self.other_box.currentIndexChanged.connect(self._load)
        self._load()
        self._show_pair()

    def _button(self, text, action):
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.clicked.connect(action)
        return button

    @property
    def _other(self):
        return self._others[self.other_box.currentData()]

    def _ahead_s(self):
        """How far the timed camera's file is ahead of the camera's at the same moment: by the last moment found,
        else by when the two were started."""
        if self._moments:
            own, other = self._moments[-1]
            return other / self._other.fps - own / self._cell.fps
        ids = (self._camera_id, self.other_box.currentData())
        return self._starts[ids[0]] - self._starts[ids[1]] if all(i in self._starts for i in ids) else 0.0

    def _frames_near(self, share):
        """The frames of both at a share of the time that both recorded."""
        ahead, length = self._ahead_s(), self._cell.total_frames / self._cell.fps
        first, last = max(0.0, -ahead), min(length, self._other.total_frames / self._other.fps - ahead)
        at = first + share * max(last - first, 0.0)
        return tuple(min(max(round(t * c.fps), 0), c.total_frames - 1)
                     for t, c in ((at, self._cell), (at + ahead, self._other)))

    def _load(self):
        own, other = self._frames_near(_EDGE)
        self.pair.set_reference(self._cell.file_path, self._cell.total_frames, self._cell.label, own)
        self.pair.set_target(self._other.file_path, self._other.total_frames, self._other.label, other)

    def _go_to(self, own, other):
        self.pair.seek_reference(own)
        self.pair.seek_target(other)

    def _go_near(self, share):
        self._go_to(*self._frames_near(share))

    def _go_to_moment(self, row):
        if row >= 0:
            self._go_to(*self._moments[row])

    def _add(self, own, other):
        self._moments = sorted({*self._moments, (own, other)})
        self._show_moments()

    def _remove(self):
        if (row := self.moment_list.currentRow()) >= 0:
            del self._moments[row]
            self._show_moments()

    def _show_moments(self, problem=""):
        self.moment_list.blockSignals(True)
        self.moment_list.clear()
        self.moment_list.addItems([
            f"{own / self._cell.fps:.2f} s · {self._cell.label} frame {own} = {self._other.label} frame {other}"
            for own, other in self._moments])
        self.moment_list.blockSignals(False)
        self.other_box.setEnabled(not self._moments)
        self.other_box.setToolTip("Remove the moments to choose another camera." if self._moments else "")
        self.use_button.setEnabled(len(self._moments) > 1)
        set_primary(self.use_button, len(self._moments) > 1)
        self.remove_button.setEnabled(bool(self._moments))
        self.text.setText(problem or (
            "Find a moment that both pictures show clearly, once near the start and once near the end. A and D step the "
            "left picture by a frame, J and L the right one; with Shift by ten."))

    def _show_pair(self):
        self._stop_player()
        self._pages.setCurrentWidget(self.pair)
        self._show_buttons(playing=False)
        self._show_moments()

    def _show_buttons(self, playing):
        for widget in (self.start_button, self.end_button, self.remove_button, self.use_button, self.moment_list):
            widget.setVisible(not playing)
        self.change_button.setVisible(playing)
        if playing:
            self.other_box.setEnabled(False)

    def _use(self):
        """Store the manual sync, and show both cameras by it."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            with self._conn:
                manual_sync.link(self._conn, self._capture_id, self._camera_id, self.other_box.currentData(),
                                 self._moments)
        except (ValueError, OSError, sqlite3.Error) as error:
            self._show_moments(str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        said = next(c for c in manual_sync.listed(self._conn, self._capture_id) if c.camera_id == self._camera_id)
        config_id, _ = capture_sync_config(self._conn, self._capture_id)
        self._player = PolicyScrubber([self._cell, self._other], self._conn, finest_timing(self._conn, config_id))
        self._pages.addWidget(self._player)
        self._pages.setCurrentWidget(self._player)
        self._show_buttons(playing=True)
        self.text.setText(f"Stored: {said.words}. Play, and look whether both pictures show the same all the time. "
                          "If not, change the moments.")
        self._player.setFocus()

    def _stop_player(self):
        if self._player is not None:
            self._player.shutdown()
            self._pages.removeWidget(self._player)
            self._player.deleteLater()
            self._player = None

    def done(self, result):
        self._stop_player()
        self.pair.shutdown()
        super().done(result)
