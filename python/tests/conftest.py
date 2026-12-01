# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the whole test suite.

The note of verified files lives beside the user's registry by default. Tests,
and the processes they start, use a store in a temporary directory instead: one
per test, so that no test skips a hash because of another.
"""

import itertools
import os
from pathlib import Path
import tempfile

import pytest

_STORES = Path(tempfile.mkdtemp(prefix="posetrak-verified-files-"))
_numbers = itertools.count()

# Also covers what runs while modules are imported and in wider-scoped fixtures.
os.environ["POSETRAK_VERIFIED_FILES"] = str(_STORES / "shared.db")
os.environ.pop("POSETRAK_FULL_HASH", None)


@pytest.fixture(autouse=True)
def _own_verified_files(monkeypatch):
    monkeypatch.setenv("POSETRAK_VERIFIED_FILES", str(_STORES / f"{next(_numbers)}.db"))
