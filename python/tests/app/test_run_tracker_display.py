# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What Run tracker shows: the phase of a run beside its bar, and long names in the subjects table."""

from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QHelpEvent
from PySide6.QtWidgets import QLabel, QProgressBar

from app.pose.run_tracker import _ElidedComboBox, _RunPhase


def test_the_phase_follows_the_tracker_output_and_turns_busy_without_steps(qapp):
    bar, label = QProgressBar(), QLabel()
    phase = _RunPhase(bar, label)
    phase.start(1862.0, 1872.0)
    assert label.text().startswith("Starting…") and bar.maximum() == 0
    assert phase.line("  Progress: 100/600 (16.7%) | 50.0 steps/s | ETA: 10s")
    assert label.text().startswith("Tracking 1862.0–1872.0 s: step 100/600…") and bar.value() == 16
    assert phase.line("  Progress: 590/600 (98.3%) | 50.0 steps/s | ETA: 0s")
    assert label.text().startswith("Finishing (smoothing and writing results)…") and bar.maximum() == 0
    for line, shown in (("Running RTS backward smoother...", "Smoothing…"),
                        ("  Smoothed 600 frames", "Writing results…"),
                        ("tracking_run_id: abc", "Writing statistics…")):
        assert not phase.line(line)
        assert label.text().startswith(shown) and label.text().endswith(" s")
    phase.stop("Tracking complete.", 100)
    assert label.text() == "Tracking complete." and (bar.maximum(), bar.value()) == (100, 100)


def test_a_long_name_keeps_its_end_and_shows_whole_on_hover(qapp):
    name = "first capture body (refitted offsets) + dot slots (marker set A)"
    combo = _ElidedComboBox()
    combo.addItem("short", "a")
    combo.addItem(name, "b")
    combo.setItemData(1, "skeleton b", Qt.ItemDataRole.ToolTipRole)
    combo.setCurrentIndex(1)
    combo.resize(160, combo.sizeHint().height())
    assert combo.sizeHint().width() < combo.fontMetrics().horizontalAdvance(name)
    combo.event(QHelpEvent(QEvent.Type.ToolTip, QPoint(1, 1), combo.mapToGlobal(QPoint(1, 1))))
    assert combo.toolTip() == f"{name}\nskeleton b"
    combo.showPopup()
    assert combo.view().minimumWidth() > combo.fontMetrics().horizontalAdvance(name)
    combo.hidePopup()
