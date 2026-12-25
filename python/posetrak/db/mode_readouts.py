# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The effective readout of a camera mode (``camera_mode_readouts``).

A static timing target covers too few image rows for the wand decoder to fit a
camera's readout. Left free there, the fit drifts anywhere from 0 to 6 ms and
moves the camera's clock by readout error × (target row − 0.5), up to 1.7 ms
on a target at 0.3 of the image height, while the held-out check still passes.
A static analysis therefore takes the readout of each camera's mode from here,
kept from a moving-wand analysis or entered by hand.
"""

import datetime
from dataclasses import dataclass
from statistics import median

from posetrak.db.wand_analysis import load_wand_analysis

USER = "user"
WAND_ANALYSIS = "wand-analysis"
READOUT_RANGE_MS = (0.0, 12.0)  # the decoder's accepted range; a fit on a bound is not a fit
# Fits of one mode in one analysis that differ by more than this are not kept: at a target row
# 0.3 of the image height from the middle, 2 ms of readout moves a clock by 0.6 ms.
KEEP_MAX_SPREAD_MS = 2.0


@dataclass(frozen=True)
class ModeReadout:
    """A camera mode's stored readout."""

    camera_mode_id: str
    readout_ms: float
    source: str  # USER or WAND_ANALYSIS
    sync_config_id: str | None  # the analysis it was fitted in; None for USER
    set_at: str

    def describe(self, entered="entered manually"):
        """The value and where it came from, in words.

        Args:
            entered: What to say of a value that a person entered.

        Returns:
            Such as ``7.60 ms, kept from wand analysis 7e7ab656``.
        """
        if self.source == WAND_ANALYSIS:
            return f"{self.readout_ms:.2f} ms, kept from wand analysis {(self.sync_config_id or '?')[:8]}"
        return f"{self.readout_ms:.2f} ms, {entered}"


def mode_readout(conn, camera_mode_id):
    """The stored readout of a camera mode.

    Args:
        conn: A session or registry database.
        camera_mode_id: camera_modes.id; None gives None.

    Returns:
        The ``ModeReadout``, or None when the mode has none.
    """
    if camera_mode_id is None:
        return None
    row = conn.execute(
        "SELECT camera_mode_id, readout_ms, source, sync_config_id, set_at "
        "FROM camera_mode_readouts WHERE camera_mode_id = ?", (camera_mode_id,)).fetchone()
    return None if row is None else ModeReadout(*tuple(row))


def set_mode_readout(conn, camera_mode_id, readout_ms, source=USER, sync_config_id=None):
    """Store or replace a camera mode's readout. The caller commits.

    Args:
        conn: A session or registry database holding the mode.
        camera_mode_id: camera_modes.id.
        readout_ms: The effective readout in milliseconds.
        source: ``USER`` or ``WAND_ANALYSIS``.
        sync_config_id: For ``WAND_ANALYSIS``, the analysis it was fitted in.

    Returns:
        The stored ``ModeReadout``.

    Raises:
        ValueError: If the mode is unknown, the value outside the decoder's range, or the
            source and analysis do not go together.
    """
    if conn.execute("SELECT 1 FROM camera_modes WHERE id = ?", (camera_mode_id,)).fetchone() is None:
        raise ValueError(f"Unknown camera mode {camera_mode_id}")
    low, high = READOUT_RANGE_MS
    if not low <= readout_ms <= high:
        raise ValueError(f"Readout {readout_ms} ms is outside {low:g}-{high:g} ms")
    if (source == WAND_ANALYSIS) != (sync_config_id is not None) or source not in (USER, WAND_ANALYSIS):
        raise ValueError("A kept readout names its analysis; a value entered manually names none")
    value = ModeReadout(camera_mode_id, float(readout_ms), source, sync_config_id,
                        datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    conn.execute(
        "INSERT OR REPLACE INTO camera_mode_readouts "
        "(camera_mode_id, readout_ms, source, sync_config_id, set_at) VALUES (?, ?, ?, ?, ?)",
        (value.camera_mode_id, value.readout_ms, value.source, value.sync_config_id, value.set_at))
    return value


def fitted_readouts(session, sync_config_id):
    """The readout a stored wand analysis fitted for each camera mode, or why it gives none.

    A camera's fit counts when the analysis fitted its readout (it was not given one),
    every domain of the camera reached a fine clock, and every fit lies inside the
    decoder's range, not on its bound. The counted fits of a mode's cameras give its
    median, unless they differ by more than ``KEEP_MAX_SPREAD_MS``.

    The analysis must be of a moving target: an analysis given a readout is skipped, but
    one of a static target made from a hand-written request without readouts cannot be
    told apart and must not be kept.

    Args:
        session: The session database.
        sync_config_id: The stored wand analysis (sync_configs.id).

    Returns:
        camera_modes.id -> (readout in ms or None, the fits, the reason when None).

    Raises:
        ValueError: If the configuration is not a stored wand analysis.
    """
    stored = load_wand_analysis(session, sync_config_id)
    cameras = stored["qualification"]["cameras"]
    fits, skipped = {}, {}
    for video in stored["config"].clock().document["videos"].values():
        mode = video["mode_id"]
        fits.setdefault(mode, [])
        values = [(m.get("effective_image_response") or {}).get("readout_ms") for m in video["models"]]
        if video["camera_model"].get("readout_ms") is not None:
            skipped.setdefault(mode, "the analysis was given the readout, it did not fit it")
        elif not cameras.get(video["camera_id"], {}).get("all_domains_fine") or not values:
            skipped.setdefault(mode, "no camera of the mode has a fine clock")
        elif not all(isinstance(v, (int, float)) and READOUT_RANGE_MS[0] < v < READOUT_RANGE_MS[1]
                     for v in values):
            skipped.setdefault(mode, "the fit lies on the bound of the decoder's range")
        else:
            fits[mode].extend(float(v) for v in values)
    result = {}
    for mode, values in fits.items():
        if not values:
            result[mode] = (None, values, skipped[mode])
        elif max(values) - min(values) > KEEP_MAX_SPREAD_MS:
            result[mode] = (None, values, f"the fits differ by more than {KEEP_MAX_SPREAD_MS:g} ms")
        else:
            result[mode] = (median(values), values, None)
    return result
