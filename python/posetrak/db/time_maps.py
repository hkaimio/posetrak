# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Transactional, append-only policy time-map storage and frame-space registration."""
from bisect import bisect_right
from copy import deepcopy
import json

from posetrak.sync.time_map import TimeMap
from .db import generate_id
from .sync_storage import encode_model, encode_interval, decode_model, decode_interval
from .video_hashes import verified_sha256
from .run_names import next_sync_config_name
from .sync_repository import _IDENTITY_SQL

FORMAT = "policy-time-map-v2"


def import_analysis_time_map(session, capture_id, result, *, consumer_capabilities, **kwargs):
    from posetrak.sync.from_analysis import compile_time_map
    if result.get("schema") == "sync-device.capture-analysis-result.v3":
        document = compile_time_map(result)
    elif result.get("schema") == "sync-device.capture-analysis-result.v2":
        document = result["time_map"]
        if set(result.get("required_capabilities", [])) != set(document.get("required_capabilities", [])):
            raise ValueError("Analysis envelope/time-map capability mismatch")
    else:
        raise ValueError("Unsupported analysis result/capture identity")
    if result.get("capture_id") != capture_id:
        raise ValueError("Unsupported analysis result/capture identity")
    missing = set(document.get("required_capabilities", []))-set(consumer_capabilities)
    if missing:
        raise ValueError("Consumer lacks required timing capabilities: " + ", ".join(sorted(missing)))
    return import_time_map(session, capture_id, document, **kwargs)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _immutable(session, table, row_id, payload, source=None):
    old = session.execute(f"SELECT payload_json FROM {table} WHERE id=?", (row_id,)).fetchone()
    if old:
        if json.loads(old[0]) != payload:
            raise ValueError("Immutable frame-index identity has conflicting contents")
    elif source is None:
        session.execute(f"INSERT INTO {table}(id,payload_json) VALUES (?,?)", (row_id, encoded(payload)))
    else:
        session.execute(f"INSERT INTO {table}(id,source_sha256,payload_json) VALUES (?,?,?)", (row_id, source, encoded(payload)))


def import_time_map(session, capture_id, document, **kwargs):
    """Store a time map and return its config id: a new config, or the oldest identical one (see
    :func:`import_time_map_result`). Never selects a config or mutates an existing one."""
    return import_time_map_result(session, capture_id, document, **kwargs)[0]


def import_time_map_result(session, capture_id, document, *, video_assignments=None, verify_sources=True, reuse=True):
    """Return ``(config_id, reused)``: the config holding the map.

    A map from the same analysis (``provenance.analysis_sha256``), the same candidate
    (``provenance.candidate_id``) and the same capture videos as a stored time map is not stored again:
    ``reused`` is True and the oldest such config is returned (``reuse=False`` stores a new config anyway). Any other map becomes a new config named
    "Wand sync <n>".
    """
    TimeMap(document)
    payload = deepcopy(document)
    assignments = video_assignments or {key: key for key in payload["videos"]}
    if set(assignments) != set(payload["videos"]) or len(set(assignments.values())) != len(assignments):
        raise ValueError("Exactly one distinct capture video assignment per outcome is required")
    videos = {}
    for key, video in payload["videos"].items():
        video_id = assignments[key]
        rows = session.execute("SELECT shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,camera_mode_id "
                               "FROM capture_videos WHERE id=?", (video_id,)).fetchall()
        if len(rows) != 1 or rows[0][0] != capture_id or rows[0][1] != video["camera_id"]:
            raise ValueError("Time map capture/video/camera association mismatch")
        _, _, path, first, last, mode = rows[0]
        if first > 0 or last < len(video["ledger"]["frames"])-1 or (video.get("mode_id") is not None and video["mode_id"] != mode):
            raise ValueError("Time map source bounds/mode mismatch")
        if verify_sources:
            if verified_sha256(path, video["source_sha256"]) != video["source_sha256"]:
                raise ValueError("Time map source fingerprint mismatch")
        videos[video_id] = video
    payload["videos"] = videos
    TimeMap(payload)
    provenance = payload.get("provenance") or {}
    if (reuse and provenance.get("analysis_sha256") and provenance.get("candidate_id")
            and not provenance.get("refinement_overlay")):
        for old_id, analysis, candidate, old_videos in session.execute(_IDENTITY_SQL, (capture_id, FORMAT)):
            if (analysis, candidate, old_videos) == (provenance["analysis_sha256"], provenance["candidate_id"],
                                                    ",".join(sorted(videos))):
                return old_id, True
    config_id = generate_id()
    # A savepoint composes with caller transactions and rolls back every row on failure.
    # Outside a caller transaction the write lock is taken first: in WAL mode a reader that
    # tries to write after another connection (the video hash job, the CLI) has committed
    # fails at once with "database is locked", whatever the busy timeout.
    own_transaction = not session.in_transaction
    if own_transaction:
        session.execute("BEGIN IMMEDIATE")
    session.execute("SAVEPOINT import_time_map")
    try:
        session.execute("INSERT INTO sync_configs(id,shot_id,created_by,notes,format,name) VALUES (?,?,?,?,?,?)",
                        (config_id, capture_id, "policy-time-map", "Source-qualified timeline; policy-aware readers required", FORMAT,
                         next_sync_config_name(session, capture_id)))
        policy = {key: payload[key] for key in ("policy", "required_capabilities")}
        metadata = {key: value for key, value in payload.items() if key not in ("schema", "policy", "required_capabilities", "videos")}
        session.execute("INSERT INTO sync_map_policies VALUES (?,?,?,?)", (config_id, payload["schema"], encoded(policy), encoded(metadata)))
        for video_id, video in videos.items():
            ledger = deepcopy(video["ledger"])
            translations = ledger.pop("translations", [])
            ledger["translations"] = []
            _immutable(session, "sync_frame_ledgers", ledger["id"], ledger, video["source_sha256"])
            for translation in translations:
                _immutable(session, "sync_index_translations", translation["id"], translation)
            metadata = {key: value for key, value in video.items() if key not in ("ledger", "models", "intervals")}
            metadata["_ledger_translation_ids"] = [t["id"] for t in translations]
            session.execute("INSERT INTO sync_map_videos VALUES (?,?,?,?)", (config_id, video_id, ledger["id"], encoded(metadata)))
            for model in video.get("models", []):
                session.execute("INSERT INTO sync_clock_models VALUES (?,?,?,?,?)", (config_id, video_id, model["id"], model["pts_segment"], encoded(encode_model(model))))
            for ordinal, interval in enumerate(video.get("intervals", [])):
                session.execute("INSERT INTO sync_time_intervals VALUES (?,?,?,?,?,?,?,?)", (config_id, video_id, ordinal,
                    interval["first_frame"], interval["end_frame"], interval.get("model_id"), interval["support_kind"], encoded(encode_interval(interval))))
        session.execute("RELEASE import_time_map")
        if own_transaction:
            session.commit()
    except BaseException:
        session.execute("ROLLBACK TO import_time_map")
        session.execute("RELEASE import_time_map")
        if own_transaction:
            session.rollback()
        raise
    return config_id, False


def load_time_map(session, config_id):
    """Compatibility facade over the configuration repository."""
    from .sync_repository import SyncConfigRepository, PolicyConfig
    config = SyncConfigRepository(session).load(config_id)
    return config.clock() if isinstance(config, PolicyConfig) else None


def _load_policy_payload(session, config_id, *, _legacy_bodies=False, _base_only=False):
    """Decode normalized policy storage after repository format admission."""
    header = session.execute("SELECT schema_id,policy_json,metadata_json FROM sync_map_policies WHERE sync_config_id=?", (config_id,)).fetchone()
    if header is None:
        raise ValueError("Policy configuration has no required policy data")
    payload = dict(json.loads(header[2]), schema=header[0], **json.loads(header[1]), videos={})
    for video_id, ledger_id, metadata in session.execute("SELECT shot_video_id,ledger_id,metadata_json FROM sync_map_videos WHERE sync_config_id=?", (config_id,)):
        video = json.loads(metadata)
        stored = session.execute("SELECT payload_json,source_sha256 FROM sync_frame_ledgers WHERE id=?", (ledger_id,)).fetchone()
        if stored is None:
            raise ValueError("Missing canonical frame ledger")
        video["ledger"] = json.loads(stored[0])
        if video["ledger"]["id"] != ledger_id or video["ledger"]["source_sha256"] != stored[1]:
            raise ValueError("Canonical frame ledger identity mismatch")
        video["ledger"]["translations"] = []
        for translation_id in video.pop("_ledger_translation_ids", []):
            translation = session.execute("SELECT payload_json FROM sync_index_translations WHERE id=?", (translation_id,)).fetchone()
            if translation is None:
                raise ValueError("Missing qualified frame translation")
            video["ledger"]["translations"].append(json.loads(translation[0]))
        video["models"] = []
        for model_id, domain, data in session.execute("SELECT model_id,pts_segment,payload_json FROM sync_clock_models WHERE sync_config_id=? AND shot_video_id=? ORDER BY rowid", (config_id, video_id)):
            model = decode_model(data, model_id, domain, legacy=_legacy_bodies)
            video["models"].append(model)
        video["intervals"] = []
        for first, stop, model_id, support, data in session.execute("SELECT first_frame,end_frame,model_id,support,payload_json FROM sync_time_intervals WHERE sync_config_id=? AND shot_video_id=? ORDER BY ordinal", (config_id, video_id)):
            interval = decode_interval(data, first, stop, model_id, support, legacy=_legacy_bodies)
            video["intervals"].append(interval)
        payload["videos"][video_id] = video
    if payload.get("provenance", {}).get("refinement_overlay") is True:
        if _base_only:
            raise ValueError("A refinement parent must be a base time map")
        parent_id = payload["provenance"].get("parent_sync_config_id")
        owners = session.execute(
            "SELECT id,shot_id,format FROM sync_configs WHERE id IN (?,?)",
            (config_id, parent_id),
        ).fetchall()
        if len(owners) != 2 or owners[0][1:] != owners[1][1:] or owners[0][2] != FORMAT:
            raise ValueError("Refinement parent must belong to the same capture")
        parent = _load_policy_payload(session, parent_id, _base_only=True).document
        payload = _apply_refinement(parent, payload)
    return TimeMap(payload)


def _apply_refinement(parent, child):
    """Assemble the effective view from parent intervals and observed replacements."""
    for video_id, overlay in child["videos"].items():
        base = parent["videos"][video_id]
        if overlay["ledger"] != base["ledger"] or overlay["models"] != base["models"]:
            raise ValueError("Refinement changes the native ledger or parent clock")
        intervals = base["intervals"]
        # The validated parent's intervals are sorted and disjoint, and splicing keeps them so:
        # only the last interval starting at or before a replacement can contain it.
        starts = [row["first_frame"] for row in intervals]
        for replacement in overlay["intervals"]:
            first, end = replacement["first_frame"], replacement["end_frame"]
            index = bisect_right(starts, first) - 1
            container = intervals[index] if index >= 0 else None
            if (container is None or not first < end <= container["end_frame"]
                    or replacement["support_kind"] != "observed"
                    or container["support_kind"] == "observed"
                    or container.get("model_id") != replacement.get("model_id")):
                raise ValueError("Refinement must replace only unsupported parent evidence")
            segments = []
            if container["first_frame"] < first:
                segments.append(dict(container, end_frame=first))
            segments.append(replacement)
            if end < container["end_frame"]:
                segments.append(dict(container, first_frame=end))
            intervals[index:index + 1] = segments
            starts[index:index + 1] = [row["first_frame"] for row in segments]
    parent["provenance"] = child["provenance"]
    return parent


def register_observation_space(session, sequence_id, video_id, index_space_id, verification):
    row = session.execute("SELECT seq.sync_config_id,seq.shot_id,config.shot_id FROM pose_observation_sequences seq "
                          "JOIN sync_configs config ON config.id=seq.sync_config_id WHERE seq.id=?", (sequence_id,)).fetchone()
    if row is None:
        raise ValueError("Unknown observation sequence")
    if row[1] != row[2]:
        raise ValueError("Sequence/capture timing association mismatch")
    timeline = load_time_map(session, row[0])
    if timeline is None or video_id not in timeline.videos:
        raise ValueError("Sequence has no policy time map for this video")
    ledger = timeline.videos[video_id]["ledger"]
    if index_space_id not in {ledger["id"], *(t["id"] for t in ledger.get("translations", []))}:
        raise ValueError("Unverified observation frame-index space")
    if verification.get("source_sha256") != ledger["source_sha256"] or not verification.get("validation_method"):
        raise ValueError("Frame-space source/validation provenance required")
    values = (sequence_id, video_id, ledger["id"], index_space_id, encoded(verification))
    old = session.execute("SELECT ledger_id,index_space_id,verification_json FROM sync_observation_spaces WHERE sequence_id=? AND shot_video_id=?", values[:2]).fetchone()
    if old is not None:
        if tuple(old) != values[2:]:
            raise ValueError("Observation frame-space registration is immutable")
        return
    session.execute("INSERT INTO sync_observation_spaces VALUES (?,?,?,?,?)", values)
