# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Explicit partial acknowledgement, immutable legacy history and atomic selection."""

import json
import pytest
from posetrak.db.db import create_session
from posetrak.db.wand_analysis import (
    store_wand_candidate,
    load_wand_analysis,
    select_wand_candidate,
    selected_wand_config_id,
    requalify_wand_candidate,
)
from posetrak.db.trial_export import (
    export_trials,
    import_trials,
    AnchorSpec,
    ExportScope,
)
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.values import SupportKind
from .test_wand_analysis import seed, write_bundle
from .wand_fixture import make_interval_bundle, make_bundle


@pytest.fixture
def interval_storage(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    c, q, r, args = make_interval_bundle(media)
    bundle = tmp_path / "bundle"
    write_bundle(bundle, c, q, r, args)
    conn = create_session(tmp_path / "session.db")
    seed(conn, c, q, r, args)
    try:
        yield conn, bundle, c, q, r, args
    finally:
        conn.close()


def test_partial_requires_both_acknowledgements_and_returns_exclusions(
    interval_storage,
):
    conn, bundle, c, *_ = interval_storage
    key = store_wand_candidate(conn, "capture", bundle)
    q = load_wand_analysis(conn, key)["qualification"]
    assert q["status"] == "partial" and selected_wand_config_id(conn, "capture") is None
    with pytest.raises(ValueError, match="unknown uncertainty"):
        select_wand_candidate(
            conn, "capture", key, bundle, accept_excluded_intervals=True
        )
    with pytest.raises(ValueError, match="acknowledgement"):
        select_wand_candidate(
            conn, "capture", key, bundle, accept_unknown_uncertainty=True
        )
    assert selected_wand_config_id(conn, "capture") is None
    receipt = select_wand_candidate(
        conn,
        "capture",
        key,
        bundle,
        accept_unknown_uncertainty=True,
        accept_excluded_intervals=True,
    )
    assert (
        receipt["sync_config_id"] == key
        and receipt["excluded_intervals"] == q["excluded_intervals"]
    )
    clock = load_wand_analysis(conn, key)["config"].clock()
    for vid in c["time_map"]["videos"]:
        assert clock.time_for_frame(clock.address(vid, 15)).support_kind == SupportKind.UNQUALIFIED
        assert clock.time_for_frame(clock.address(vid, 75)).support_kind == SupportKind.UNQUALIFIED


def legacy_record(conn, key, status):
    row = conn.execute(
        "SELECT manifest_json,qualification_json FROM sync_wand_analyses WHERE sync_config_id=?",
        (key,),
    ).fetchone()
    manifest = json.loads(row[0])
    manifest["schema"] = "posetrak.wand-analysis-manifest.v1"
    q = json.loads(row[1])
    q.update(
        schema="posetrak.wand-qualification.v1",
        policy="observed-only-v1",
        status=status,
    )
    for name in [
        "selectable",
        "local_rejections",
        "excluded_intervals",
        "validation_evidence_id",
    ]:
        q.pop(name, None)
    q["id"] = fingerprint({k: v for k, v in q.items() if k != "id"})
    conn.execute(
        "UPDATE sync_wand_analyses SET manifest_json=?,manifest_sha256=?,qualification_json=?,qualification_sha256=? WHERE sync_config_id=?",
        (
            json.dumps(manifest),
            fingerprint(manifest),
            json.dumps(q),
            fingerprint(q),
            key,
        ),
    )
    return q


def test_requalification_preserves_old_attention_record_and_selection(
    interval_storage, tmp_path
):
    conn, bundle, c, q, r, args = interval_storage
    no_proof = tmp_path / "legacy-bundle"
    base_args = {k: v for k, v in args.items() if k != "clock_validation"}
    write_bundle(no_proof, c, q, r, base_args)
    old = store_wand_candidate(conn, "capture", no_proof)
    old_q = legacy_record(conn, old, "needs-attention")
    before = conn.execute(
        "SELECT * FROM sync_wand_analyses WHERE sync_config_id=?", (old,)
    ).fetchone()
    assert load_wand_analysis(conn, old)["qualification"] == old_q
    with pytest.raises(ValueError):
        select_wand_candidate(
            conn,
            "capture",
            old,
            bundle,
            accept_unknown_uncertainty=True,
            accept_excluded_intervals=True,
        )
    new = requalify_wand_candidate(conn, old, bundle)
    assert new != old and selected_wand_config_id(conn, "capture") is None
    assert (
        conn.execute(
            "SELECT * FROM sync_wand_analyses WHERE sync_config_id=?", (old,)
        ).fetchone()
        == before
    )
    updated = load_wand_analysis(conn, new)
    assert updated["qualification"]["status"] == "partial"
    assert updated["manifest"]["prior_qualification"] == old_q
    assert (
        updated["config"].clock().document
        == load_wand_analysis(conn, old)["config"].clock().document
        == c["time_map"]
    )


@pytest.mark.parametrize("mutation", ["source", "mode", "artifact"])
def test_partial_failure_keeps_previous_pointer(interval_storage, mutation):
    conn, bundle, c, q, r, args = interval_storage
    first = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(
        conn,
        "capture",
        first,
        bundle,
        accept_unknown_uncertainty=True,
        accept_excluded_intervals=True,
    )
    second = store_wand_candidate(conn, "capture", bundle)
    if mutation == "source":
        from pathlib import Path

        Path(q["videos"][-1]["path"]).write_bytes(b"changed")
    elif mutation == "mode":
        conn.execute("UPDATE camera_modes SET capture_settings='{}'")
    else:
        with (bundle / "video-002/clock-validation-evidence.npz").open("ab") as stream:
            stream.write(b"changed")
    with pytest.raises(ValueError):
        select_wand_candidate(
            conn,
            "capture",
            second,
            bundle,
            accept_unknown_uncertainty=True,
            accept_excluded_intervals=True,
        )
    assert selected_wand_config_id(conn, "capture") == first


def test_partial_export_import_preserves_proof_but_does_not_select(
    interval_storage, tmp_path
):
    conn, bundle, *_ = interval_storage
    key = store_wand_candidate(conn, "capture", bundle)
    select_wand_candidate(
        conn,
        "capture",
        key,
        bundle,
        accept_unknown_uncertainty=True,
        accept_excluded_intervals=True,
    )
    conn.commit()
    exported = create_session(tmp_path / "export.db")
    imported = create_session(tmp_path / "import.db")
    try:
        assert export_trials(
            conn, exported, AnchorSpec(capture_ids=["capture"]), scope=ExportScope.FULL
        ).success
        assert import_trials(
            exported, imported, anchor=AnchorSpec(capture_ids=["capture"])
        ).success
        assert selected_wand_config_id(imported, "capture") is None
        before = load_wand_analysis(conn, key)
        after = load_wand_analysis(imported, key)
        assert (
            before["manifest"] == after["manifest"]
            and before["qualification"] == after["qualification"]
        )
        assert before["config"].clock().document == after["config"].clock().document
        with pytest.raises(ValueError, match="acknowledgement"):
            select_wand_candidate(
                imported, "capture", key, bundle, accept_unknown_uncertainty=True
            )
        receipt = select_wand_candidate(
            imported,
            "capture",
            key,
            bundle,
            accept_unknown_uncertainty=True,
            accept_excluded_intervals=True,
        )
        assert (
            receipt["excluded_intervals"]
            == after["qualification"]["excluded_intervals"]
        )
    finally:
        exported.close()
        imported.close()


def test_legacy_ready_selection_keeps_id_return(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    c, q, r, args = make_bundle(media)
    bundle = tmp_path / "bundle"
    write_bundle(bundle, c, q, r, args)
    conn = create_session(tmp_path / "session.db")
    seed(conn, c, q, r, args)
    try:
        key = store_wand_candidate(conn, "capture", bundle)
        legacy_record(conn, key, "ready")
        assert (
            select_wand_candidate(
                conn, "capture", key, bundle, accept_unknown_uncertainty=True
            )
            == key
        )
    finally:
        conn.close()
