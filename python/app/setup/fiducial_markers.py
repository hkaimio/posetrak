# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Compatibility module for headless marker detection and geometry."""
import sys
from posetrak.calibration import fiducial_markers as _implementation

sys.modules[__name__] = _implementation
