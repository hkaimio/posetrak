# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Number input shared by the GUI applications.

Both "." and "," are the decimal separator in every locale, and numbers are
shown with ".". These fields hold no thousands separators, so neither character
is ambiguous. Qt's own validators refuse the keystroke of the separator the
locale does not use (and of "e", and of anything else it cannot read), which
leaves another number in the field: "0.5" becomes 5 where the locale writes
"0,5".
"""

from __future__ import annotations

import math
import re

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QLineEdit, QSpinBox, QToolTip

_NUMBER = re.compile(r"[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?")
_INTEGER = re.compile(r"[+-]?\d+")
_INVALID_STYLE = "QLineEdit { border: 1px solid #d32f2f; background: #ffcdd2; color: black; }"


def parse_decimal(text: str) -> float:
    """The finite number *text* spells, or ValueError."""
    text = text.strip()
    if _NUMBER.fullmatch(text):
        value = float(text.replace(",", "."))
        if math.isfinite(value):
            return value
    raise ValueError(f"{text!r} is not a number")


class NumericLineEdit(QLineEdit):
    """Plain-text numeric field with the value()/setValue()/valueChanged surface
    of QDoubleSpinBox.

    Any text can be typed. A field whose text is not a number, or is a typed
    number outside the range, is marked red, reports why in error() and has the
    value NaN; whoever uses the values has to check error() first. A number set
    with setValue() is not range-checked, so that a stored value outside the
    range stays usable. With *default* None the field may be left blank.
    *decimals* is the least number of decimals shown; more are shown where the
    value has them.
    """

    valueChanged = Signal(float)

    def __init__(
        self, default: float | None = None, minimum: float = -math.inf,
        maximum: float = math.inf, decimals: int | None = None, parent=None,
    ) -> None:
        super().__init__(parent)
        self._range = (minimum, maximum)
        self._decimals = decimals
        self._blank_ok = default is None
        self._set_text: str | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.textChanged.connect(self._on_text_changed)
        self.editingFinished.connect(self._reformat)
        if default is not None:
            self.setValue(default)

    def error(self) -> str | None:
        """Why the text cannot be used, or None."""
        text = self.text().strip()
        if not text:
            return None if self._blank_ok else "is empty"
        try:
            value = parse_decimal(text)
        except ValueError as exc:
            return str(exc)
        low, high = self._range
        if self.text() != self._set_text and not low <= value <= high:
            return f"{text} is outside {low:g} to {high:g}"
        return None

    def value(self) -> float:
        if self.error() or not self.text().strip():
            return math.nan
        return parse_decimal(self.text())

    def setValue(self, value: float) -> None:  # noqa: N802 (matches QDoubleSpinBox's API)
        self._set_text = self._format(value)
        self.setText(self._set_text)

    def _format(self, value: float) -> str:
        text = f"{value:g}" if self._decimals is None else f"{value:.{self._decimals}f}"
        return text if float(text) == value else repr(float(value))

    def _reformat(self) -> None:
        if self.text().strip() and not self.error():
            self.setText(self._format(parse_decimal(self.text())))

    def _on_text_changed(self, _text: str) -> None:
        self.setStyleSheet(_INVALID_STYLE if self.error() else "")
        self.valueChanged.emit(self.value())


class _ExactSpinBox:
    """A spin box that never turns typed text into another number.

    Any text can be typed. It becomes the value only if it spells exactly a
    value the box can hold; otherwise it is marked red, and ending the edit
    keeps the previous value and says so. The value changes when an edit ends,
    so that no leading part of unusable text is ever taken.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setKeyboardTracking(False)
        self.lineEdit().textEdited.connect(self._mark)
        self.valueChanged.connect(lambda _value: self.lineEdit().setStyleSheet(""))

    def _read(self, text: str):
        """The value *text* spells, or None."""
        if text and text == self.specialValueText():
            return self.minimum()
        try:
            value = self._parse(text.removeprefix(self.prefix()).removesuffix(self.suffix()))
        except ValueError:
            return None
        return value if self.minimum() <= value <= self.maximum() else None

    def _mark(self, text: str) -> None:
        self.lineEdit().setStyleSheet("" if self._read(text) is not None else _INVALID_STYLE)

    def validate(self, text, pos):
        usable = self._read(text) is not None
        state = QValidator.State.Acceptable if usable else QValidator.State.Intermediate
        return state, text, pos

    def valueFromText(self, text):  # noqa: N802
        value = self._read(text)
        return self.value() if value is None else value

    def fixup(self, text):
        # Called when an edit ends on unusable text. Qt's own version drops
        # group separators, which would make "0,5" in an integer box 5.
        self.lineEdit().setStyleSheet("")
        QToolTip.showText(
            self.mapToGlobal(self.rect().bottomLeft()),
            f"'{text.strip()}' was not accepted; the value stays "
            f"{self.textFromValue(self.value())}.", self)
        return text

    def keyPressEvent(self, event):  # noqa: N802
        refused = (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                   and self._read(self.text()) is None)
        super().keyPressEvent(event)
        if refused:
            event.accept()  # the dialog's default button must not act


class DecimalSpinBox(_ExactSpinBox, QDoubleSpinBox):
    """Takes either decimal separator and exponents, and shows ".". A number
    with more decimals than the box holds is refused, not rounded."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setLocale(QLocale.c())

    def _parse(self, number: str) -> float:
        value = parse_decimal(number)
        if round(value, self.decimals()) != value:
            raise ValueError(f"{number!r} has too many decimals")
        return value


class IntSpinBox(_ExactSpinBox, QSpinBox):
    """Takes whole numbers only."""

    def _parse(self, number: str) -> int:
        if not _INTEGER.fullmatch(number.strip()):
            raise ValueError(f"{number!r} is not a whole number")
        return int(number)
