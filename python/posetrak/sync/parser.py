# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Parse the wire document once, validating and publishing an immutable snapshot."""

from .wire import validate_wire
from .values import policy_value


def parse(document):
    return validate_wire(document)
