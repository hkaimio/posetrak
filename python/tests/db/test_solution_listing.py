# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Typed review queries over a capture's stored timing solutions."""

from copy import deepcopy
import json

import numpy as np
import pytest

from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.time_maps import import_time_map
from posetrak.db.wand_analysis import (
    select_wand_candidate,
    store_wand_candidate,
    wand_qualification,
)
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.policy_frames import SUPPORT_ORDER, camera_timing

from .test_wand_analysis import stored_fixture  # noqa: F401 -- fixture


def overlay_document(conn, parent_id):
    """An overlay that promotes one unsupported frame of the parent."""
    parent = SyncConfigRepository(conn).load_policy(parent_id).clock().document
    video_id, base, source = next(
        (video_id, video, interval)
        for video_id, video in parent["videos"].items()
        for interval in video["intervals"]
        if interval["support_kind"] != "observed" and interval.get("model_id")
    )
    first = source["first_frame"]
    replacement = dict(
        first_frame=first, end_frame=first + 1, model_id=source["model_id"],
        evidence="optical_fine", support_kind="observed",
    )
    return {
        **parent,
        "videos": {video_id: {**deepcopy(base), "intervals": [replacement]}},
        "provenance": {**parent["provenance"], "parent_sync_config_id": parent_id,
                       "refinement_overlay": True},
    }


def refinement_child(conn, parent_id):
    return import_time_map(
        conn, "capture", overlay_document(conn, parent_id), verify_sources=False)


def test_capture_configs_are_listed_with_lineage_and_selection(stored_fixture):  # noqa: F811
    conn, bundle, *_ = stored_fixture
    parent = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(conn, "capture", parent, bundle, accept_unknown_uncertainty=True)
    child = refinement_child(conn, parent)
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES ('anchors','capture')")

    configs = SyncConfigRepository(conn).list_capture_configs("capture")

    assert [(c.config_id, c.parent_config_id, c.refinement, c.selected) for c in configs] == [
        (parent, None, False, True),
        (child, parent, True, False),
        ("anchors", None, False, False),
    ]
    assert configs[2].format == "legacy-anchors"
    assert SyncConfigRepository(conn).list_capture_configs("other") == []


def test_qualification_is_typed_and_absent_without_an_analysis(stored_fixture):  # noqa: F811
    conn, bundle, *_ = stored_fixture
    parent = store_wand_candidate(conn, "capture", bundle)

    record = wand_qualification(conn, parent)

    assert record.status == "ready" and record.bundle is None
    assert wand_qualification(conn, refinement_child(conn, parent)) is None

    manifest = json.loads(conn.execute(
        "SELECT manifest_json FROM sync_wand_analyses WHERE sync_config_id=?", (parent,)
    ).fetchone()[0])
    manifest["offline_admission"] = {"bundle": "analysis-directory"}
    conn.execute(
        "UPDATE sync_wand_analyses SET manifest_json=?,manifest_sha256=? WHERE sync_config_id=?",
        (json.dumps(manifest), fingerprint(manifest), parent),
    )
    assert wand_qualification(conn, parent).bundle == "analysis-directory"

    conn.execute(
        "UPDATE sync_wand_analyses SET qualification_sha256='0' WHERE sync_config_id=?",
        (parent,),
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        wand_qualification(conn, parent)


def test_camera_timing_counts_stored_support(stored_fixture):  # noqa: F811
    conn, bundle, *_ = stored_fixture
    parent = store_wand_candidate(conn, "capture", bundle)
    clock = SyncConfigRepository(conn).load_policy(parent).clock()
    video_id = "v2"
    intervals = clock.document["videos"][video_id]["intervals"]
    expected = tuple(
        sum(i["end_frame"] - i["first_frame"] for i in intervals
            if i.get("model_id") and i["support_kind"] == kind)
        for kind in SUPPORT_ORDER
    )
    untimed = sum(i["end_frame"] - i["first_frame"] for i in intervals if not i.get("model_id"))

    timing = camera_timing(clock, video_id)

    assert timing.counts() == (expected, untimed)
    assert sum(expected) + untimed == len(timing.times_s)
    assert expected[0] and (expected[-1] or untimed)

    times = timing.times_s[np.isfinite(timing.times_s)]
    inside, unplaced = timing.counts((times[3], times[7]))
    assert sum(inside) == 4 and unplaced is None  # half-open range
    assert timing.counts((times.max() + 1, times.max() + 2)) == ((0,) * len(SUPPORT_ORDER), None)
