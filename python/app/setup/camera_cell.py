# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""CameraCell — single-camera video display widget for the setup wizard.

Displays one decoded video frame as a scaled image, then calls each
registered ``Overlay.paint()`` on top.  Mouse events are forwarded to
overlays in reverse order (top-most overlay gets first chance) after mapping
display coordinates to video-frame coordinates.
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from app.setup.overlay import Overlay

# Border constants
_BORDER_PX = 3
_SELECTED_COLOR = QColor(220, 60, 0)   # red-orange — scrubber-selected camera
_FOCUS_COLOR = QColor(0, 150, 255)     # blue — Qt keyboard focus (fallback)
_PLACEHOLDER_COLOR = QColor(30, 30, 30)
_TAG_COLOURS = (QColor(0, 0, 0, 170), QColor(255, 255, 255))  # background, text
_BADGE_COLOURS = (QColor(255, 211, 122), QColor(61, 38, 0))
_FOOTAGE_FILL = QColor(83, 194, 214)
_FOOTAGE_BAR_PX = 7
_FOOTAGE_INSET_PX = 6
_FOOTAGE_CLICK_PX = 16  # height of the strip along the lower edge where a click goes to a time


class CameraCell(QWidget):
    """Widget that displays a single camera's video frame with overlays.

    Frames are stretched to fill the widget area (no letterboxing).  This
    keeps the coordinate mapping between display and frame space linear, with
    no offset:

        frame_x = display_x * frame_w / cell_w
        frame_y = display_y * frame_h / cell_h

    Parameters
    ----------
    label:
        Optional camera label shown in the top-left corner when no frame is
        loaded.
    parent:
        Parent widget.
    """

    #: Emitted when the cell is clicked (before focus changes).
    clicked = Signal()
    #: Emitted by a click on the footage bar: the position along it, 0 to 1.
    footage_clicked = Signal(float)

    def __init__(self, label: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = label
        self._frame: np.ndarray | None = None
        self._overlays: list[Overlay] = []
        self._selected = False
        self.tag = self.badge = self.notice = ""
        self.footage: tuple[float, float, float] | None = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(160, 90)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_frame(self, frame: np.ndarray) -> None:
        """Display *frame* (H×W×3 BGR uint8 array) and repaint."""
        self._frame = frame
        self.update()

    def clear_frame(self) -> None:
        """Remove the current frame and show the placeholder."""
        self._frame = None
        self.update()

    def set_selected(self, selected: bool) -> None:
        """Mark this cell as the scrubber-focused camera (red border)."""
        if self._selected != selected:
            self._selected = selected
            self.update()

    def set_overlays(self, overlays: list[Overlay]) -> None:
        """Replace the overlay list.  Triggers a repaint."""
        self._overlays = list(overlays)
        self.update()

    def set_texts(self, tag: str, badge: str = "", notice: str = "") -> None:
        """Texts drawn on the picture: *tag* names it, *badge* marks an exception,
        *notice* stands in the middle while there is no frame."""
        self.tag, self.badge, self.notice = tag, badge, notice
        self.update()

    def set_footage(self, footage: tuple[float, float, float] | None) -> None:
        """Show the bar of a time range along the lower edge, or none.

        *footage* is (start, end, mark) as fractions of the range: the part the
        camera recorded and the shown time.
        """
        self.footage = footage
        self.update()

    def footage_rect(self) -> QRect:
        """Where the footage bar is drawn."""
        return QRect(_FOOTAGE_INSET_PX, self.height() - _FOOTAGE_BAR_PX - 5,
                     self.width() - 2 * _FOOTAGE_INSET_PX, _FOOTAGE_BAR_PX)

    def display_to_frame(self, dx: int, dy: int) -> tuple[int, int]:
        """Map display-pixel coordinates to video-frame pixel coordinates."""
        if self._frame is None:
            return dx, dy
        fh, fw = self._frame.shape[:2]
        x_off, y_off, img_w, img_h = self._letterbox_rect(fw, fh)
        if img_w <= 0 or img_h <= 0:
            return 0, 0
        fx = int((dx - x_off) * fw / img_w)
        fy = int((dy - y_off) * fh / img_h)
        return fx, fy

    def _letterbox_rect(self, fw: int, fh: int) -> tuple[int, int, int, int]:
        """Return (x_off, y_off, img_w, img_h) for the frame scaled to fit the cell."""
        cw, ch = self.width(), self.height()
        scale = min(cw / max(fw, 1), ch / max(fh, 1))
        img_w = int(fw * scale)
        img_h = int(fh * scale)
        x_off = (cw - img_w) // 2
        y_off = (ch - img_h) // 2
        return x_off, y_off, img_w, img_h

    # ------------------------------------------------------------------
    # Qt overrides
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: ARG002
        painter = QPainter(self)
        cw, ch = self.width(), self.height()

        if self._frame is not None:
            fh, fw = self._frame.shape[:2]
            # Convert BGR → RGB for QImage
            rgb = cv2.cvtColor(self._frame, cv2.COLOR_BGR2RGB)
            # Ensure contiguous layout for QImage
            if not rgb.flags["C_CONTIGUOUS"]:
                rgb = np.ascontiguousarray(rgb)
            img = QImage(
                rgb.data,
                fw, fh,
                int(rgb.strides[0]),
                QImage.Format.Format_RGB888,
            )
            # Letterbox: scale to fit preserving aspect ratio, centre in cell
            x_off, y_off, img_w, img_h = self._letterbox_rect(fw, fh)
            pixmap = QPixmap.fromImage(img).scaled(
                img_w, img_h,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            painter.fillRect(0, 0, cw, ch, _PLACEHOLDER_COLOR)
            painter.drawPixmap(x_off, y_off, pixmap)

            # Paint overlays translated to the image origin
            painter.save()
            painter.translate(x_off, y_off)
            for overlay in self._overlays:
                overlay.paint(painter, fw, fh, img_w, img_h)
            painter.restore()
        else:
            # Placeholder
            painter.fillRect(0, 0, cw, ch, _PLACEHOLDER_COLOR)
            if self._label and not (self.tag or self.notice):
                painter.setPen(QColor(120, 120, 120))
                painter.drawText(4, 16, self._label)

        self._paint_texts(painter)
        self._paint_footage(painter)

        # Border: selected (red) takes priority over Qt keyboard focus (blue)
        if self._selected:
            color = _SELECTED_COLOR
        elif self.hasFocus():
            color = _FOCUS_COLOR
        else:
            color = None
        if color is not None:
            pen = QPen(color, _BORDER_PX)
            painter.setPen(pen)
            b = _BORDER_PX // 2
            painter.drawRect(b, b, cw - _BORDER_PX, ch - _BORDER_PX)

    def _paint_texts(self, painter: QPainter) -> None:
        if self.notice and self._frame is None:
            painter.setPen(QColor(220, 220, 220))
            painter.drawText(self.rect().adjusted(8, 22, -8, -14),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.notice)
        metrics = painter.fontMetrics()
        height = metrics.height() + 2

        def box(x, y, text, width, colours) -> None:
            painter.fillRect(x, y, width, height, colours[0])
            painter.setPen(colours[1])
            painter.drawText(QRect(x, y, width, height), Qt.AlignmentFlag.AlignCenter,
                             metrics.elidedText(text, Qt.TextElideMode.ElideRight, width - 8))

        def width_of(text) -> int:
            return min(metrics.horizontalAdvance(text) + 12, self.width() - 12)

        if self.tag:
            box(6, 4, self.tag, width_of(self.tag), _TAG_COLOURS)
        if self.badge:
            width = width_of(self.badge)
            x, y = self.width() - 6 - width, 4
            if self.tag and x < 10 + width_of(self.tag):  # both do not fit on one line
                x, y = 6, 6 + height
            box(x, y, self.badge, width, _BADGE_COLOURS)

    def _paint_footage(self, painter: QPainter) -> None:
        if self.footage is None:
            return
        start, end, mark = self.footage
        bar = self.footage_rect()
        painter.fillRect(bar, QColor(255, 255, 255, 50))
        left = bar.x() + round(start * bar.width())
        painter.fillRect(left, bar.y(), max(2, bar.x() + round(end * bar.width()) - left),
                         bar.height(), _FOOTAGE_FILL)
        painter.setPen(QPen(QColor(255, 255, 255, 150), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(bar.adjusted(0, 0, -1, -1))
        x = bar.x() + round(mark * (bar.width() - 1))
        painter.fillRect(x - 2, bar.y() - 4, 4, bar.height() + 8, QColor(0, 0, 0, 180))
        painter.fillRect(x - 1, bar.y() - 3, 2, bar.height() + 6, QColor(255, 255, 255))

    def mousePressEvent(self, event) -> None:
        self.clicked.emit()
        if self.footage is not None and event.position().y() >= self.height() - _FOOTAGE_CLICK_PX:
            bar = self.footage_rect()
            fraction = (event.position().x() - bar.x()) / max(bar.width() - 1, 1)
            self.footage_clicked.emit(min(max(fraction, 0.0), 1.0))
            return
        fx, fy = self.display_to_frame(int(event.position().x()), int(event.position().y()))
        for overlay in reversed(self._overlays):
            overlay.mouse_press(fx, fy)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        fx, fy = self.display_to_frame(int(event.position().x()), int(event.position().y()))
        for overlay in reversed(self._overlays):
            overlay.mouse_move(fx, fy)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        fx, fy = self.display_to_frame(int(event.position().x()), int(event.position().y()))
        for overlay in reversed(self._overlays):
            overlay.mouse_release(fx, fy)
        super().mouseReleaseEvent(event)
