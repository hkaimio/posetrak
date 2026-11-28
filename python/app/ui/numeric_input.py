# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Decimal number input shared by the GUI applications.

Both "." and "," are the decimal separator in every locale, and numbers are
shown with ".". These fields hold no thousands separators, so neither character
is ambiguous. Qt's own validators refuse the keystroke of the separator the
locale does not use (and of "e"), which leaves another number in the field:
"0.5" becomes 5 where the locale writes "0,5".
"""

from __future__ import annotations

import math
import re

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QLineEdit

_NUMBER = re.compile(r"[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?")
_OPEN_EXPONENT = re.compile(r"[+-]?(\d+([.,]\d*)?|[.,]\d+)[eE][+-]?")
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


class DecimalSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that also takes either decimal separator and exponents."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setLocale(QLocale.c())

    def _with_point(self, text: str) -> str:
        point = self.locale().decimalPoint()
        return text.replace(",", point).replace(".", point)

    def _number(self, text: str) -> str:
        return text.removeprefix(self.prefix()).removesuffix(self.suffix()).strip()

    def validate(self, text, pos):
        text = self._with_point(text)
        number = self._number(text)
        if _OPEN_EXPONENT.fullmatch(number):
            return QValidator.State.Intermediate, text, pos
        if "e" in number.lower() and _NUMBER.fullmatch(number):
            if self.minimum() <= float(number.replace(",", ".")) <= self.maximum():
                return QValidator.State.Acceptable, text, pos
        return super().validate(text, pos)

    def valueFromText(self, text):  # noqa: N802
        try:
            return parse_decimal(self._number(text))
        except ValueError:
            return super().valueFromText(self._with_point(text))
