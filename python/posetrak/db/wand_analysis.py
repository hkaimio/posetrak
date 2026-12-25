# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Immutable wand manifests and explicit selection over normalized timing maps."""

from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import zipfile
import numpy as np
from posetrak.analysis.native_video import check_calibration_orientation, file_view
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.values import NATIVE_VIEWS
from posetrak.sync.wand_qualification import LEVELS, qualify_wand_candidate, selects_itself
from .db import check_video_calibration_orientation
from .manual_sync import left_out_cameras, manual_cameras, renew
from .time_maps import import_time_map, import_time_map_result
from .sync_repository import SyncConfigRepository, base_timing, resolve_config_id
from .video_hashes import verified_sha256

MANIFEST_SCHEMA = "posetrak.wand-analysis-manifest.v2"
MAX_FILE_BYTES = 512 * 1024 * 1024
#: Qualifications computed by this process, by the fingerprint of the bundle's file hashes; the newest few.
_QUALIFIED = OrderedDict()
_QUALIFIED_KEPT = 8


def _hash(path):
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
    ):
        raise ValueError("Source/artifact changed while authenticating")
    return digest


def _files(root):
    root = Path(root).resolve()
    records = {}
    total = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError("Artifact escapes immutable bundle")
        size = path.stat().st_size
        total += size
        if size > MAX_FILE_BYTES or total > 4 * MAX_FILE_BYTES:
            raise ValueError("Wand artifact byte limit exceeded")
        if path.suffix == ".npz":
            try:
                with zipfile.ZipFile(path) as z:
                    unpacked = sum(r.file_size for r in z.infolist())
            except zipfile.BadZipFile as error:
                raise ValueError(f"Damaged wand artifact {path.name}: {error}") from error
            if unpacked > MAX_FILE_BYTES:
                raise ValueError("Uncompressed artifact byte limit exceeded")
        records[path.relative_to(root).as_posix()] = dict(
            sha256=_hash(path), bytes=size
        )
    return records


def read_wand_bundle(root):
    """Authenticate the existing atomic bundle; no decoder dependency or media read.

    The files are hashed and read at every call. The qualification, seconds of work for a few cameras, follows
    from their bytes alone, so a process computes it once for the same bytes: storing and selecting a timing reads
    its bundle several times.

    Args:
        root: The bundle folder.

    Returns:
        ``(values, qualification, files)``: the JSON documents by name, the qualification, and hash and size of
        each file.

    Raises:
        ValueError, OSError: If the bundle is incomplete, damaged or changes while it is read.
    """
    root = Path(root).resolve()
    files = _files(root)
    required = {"request.json", "result.json", "candidate.json", "sources.json"}
    if not required <= files.keys():
        raise ValueError("Incomplete wand artifact bundle")
    values = {
        name: json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
        for name in ["request", "result", "candidate", "sources"]
    }
    indexes = {}
    evidence = {}
    for i, v in enumerate(values["result"]["videos"]):
        for name, mapping in [("index", indexes), ("evidence", evidence)]:
            key = f"video-{i:03d}/{name}.npz"
            if key not in files:
                raise ValueError("Incomplete wand numeric artifacts")
            with np.load(root / key, allow_pickle=False) as z:
                mapping[v["video_id"]] = {k: z[k].copy() for k in z.files}
        if f"video-{i:03d}/traces.npz" not in files:
            raise ValueError("Missing wand LED trace artifact")
    validation = None
    if "clock-validation.json" in files:
        manifest = json.loads(
            (root / "clock-validation.json").read_text(encoding="utf-8")
        )
        alternate = {}
        trace_hashes = {}
        for i, v in enumerate(values["result"]["videos"]):
            key = f"video-{i:03d}/clock-validation-evidence.npz"
            if key not in files:
                raise ValueError("Missing clock-validation refit evidence: " + key)
            with np.load(root / key, allow_pickle=False) as z:
                alternate[v["video_id"]] = {k: z[k].copy() for k in z.files}
            trace_hashes[v["video_id"]] = files[f"video-{i:03d}/traces.npz"]["sha256"]
        validation = dict(
            manifest=manifest, evidence=alternate, trace_file_sha256=trace_hashes
        )
    key = fingerprint(files)
    qualification = _QUALIFIED.get(key)
    if qualification is None:
        qualification = qualify_wand_candidate(
            values["candidate"],
            values["request"],
            values["result"],
            sources=values["sources"],
            indexes=indexes,
            evidence=evidence,
            clock_validation=validation,
        )
    if files != _files(root):
        raise ValueError("Wand artifacts changed during validation")
    _QUALIFIED[key] = qualification
    while len(_QUALIFIED) > _QUALIFIED_KEPT:
        _QUALIFIED.popitem(last=False)
    return values, deepcopy(qualification), files


def _row(session, table, key):
    cursor = session.execute(f"SELECT * FROM {table} WHERE id=?", (key,))
    row = cursor.fetchone()
    if row is None:
        raise ValueError(f"Missing host {table} binding")

    def value(v):
        return (
            dict(blob_sha256=hashlib.sha256(v).hexdigest(), bytes=len(v))
            if isinstance(v, bytes)
            else v
        )

    return {col[0]: value(v) for col, v in zip(cursor.description, row)}


def _intrinsics(fx, fy, cx, cy, dist_coeffs, matrix_original):
    """Camera matrix and distortion vector of an intrinsics calibration row."""
    K = (
        np.frombuffer(matrix_original, dtype="<f8").reshape(3, 3)
        if matrix_original is not None
        else np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    )
    dist = (
        np.frombuffer(dist_coeffs, dtype="<f8")
        if dist_coeffs is not None
        else np.zeros(5)
    )
    return K, dist


@dataclass(frozen=True)
class WandVideo:
    """One video of a capture, with what wand analysis needs to know about it."""

    video_id: str
    camera_id: str
    path: str  # as stored
    first_frame: int  # first and last file frame belonging to the capture
    last_frame: int
    fps: float
    sha256: str | None
    verify_status: str | None
    mode_id: str | None
    mode: dict | None  # "mode" of an analysis source; None without mode and intrinsics
    camera_model: dict | None  # "camera_model" of an analysis source; None likewise
    calibration_size: tuple | None = None  # (width, height) the intrinsics calibration states
    readout: object = None  # the mode's stored ``ModeReadout``; None when it has none

    @property
    def duration_s(self):
        """Length of the capture's part of the file, or None without a frame rate."""
        frames = self.last_frame - self.first_frame + 1
        return frames / self.fps if self.fps and self.fps > 0 else None


def _analysis_camera(session, mode_id, intrinsics_id):
    """(declared mode, camera model) as analysis sources hold them, or (None, None)."""
    mode = session.execute(
        "SELECT width_px,height_px,nominal_fps,capture_settings FROM camera_modes WHERE id=?",
        (mode_id,),
    ).fetchone()
    cal = session.execute(
        "SELECT fx,fy,cx,cy,dist_coeffs,matrix_original FROM intrinsics_calibrations WHERE id=?",
        (intrinsics_id,),
    ).fetchone()
    if mode is None or cal is None:
        return None, None
    width, height, fps, settings = mode
    K, dist = _intrinsics(*cal)
    declared = dict(width=width, height=height, fps=fps)
    lens = json.loads(settings or "{}").get("lens")
    if lens:
        declared["lens"] = lens
    return declared, dict(
        id=intrinsics_id,
        width=width,
        height=height,
        coordinates="native-distorted-pixels",
        K=K.tolist(),
        distortion=dist.tolist(),
        provenance="Explicit finalized session intrinsics; independent physical accuracy unverified",
    )


def list_wand_videos(session, capture_id):
    """The capture's videos as ``WandVideo``, ordered by camera and video id."""
    rows = session.execute(
        "SELECT id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps,"
        "sha256,verify_status,camera_mode_id,intrinsics_calibration_id "
        "FROM capture_videos WHERE shot_id=? ORDER BY camera_instance_id,id",
        (capture_id,),
    ).fetchall()
    from posetrak.db.mode_readouts import mode_readout

    sizes = {r[0]: (r[1], r[2]) for r in session.execute(
        "SELECT id,image_width,image_height FROM intrinsics_calibrations")}
    return [
        WandVideo(*tuple(row)[:9], *_analysis_camera(session, row[8], row[9]), sizes.get(row[9]),
                  mode_readout(session, row[8]))
        for row in rows
    ]


def _bindings(session, capture_id, sources, *, verify_sources=True, strict_lens=True):
    """The capture's rows a wand analysis of *sources* is bound to.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        sources: The analysis' ``sources.json``: video id -> camera, hash, mode and camera model.
        verify_sources: Also hash the files and check their orientation.
        strict_lens: Refuse a video whose lens calibration differs from the camera model the
            analysis used. Analysing and admitting on one computer keep this: a changed lens means
            the analysis ran on inputs that are no longer the capture's. A result carried in a
            capture folder (:func:`store_wand_candidate` with ``carried``) passes False: the lens is
            an input of the LED search, not of the clock fit, so the time map stays valid with
            another lens, and the difference is recorded instead (:func:`lens_differences`).

    Returns:
        ``capture_membership`` (the capture's rows of the analysed videos: another camera's video may
        be added later without touching this analysis) and per video the mode, lens and camera
        model rows.

    Raises:
        ValueError: If a video is not the capture's, or its camera, mode, hash or (with
            *strict_lens*) lens differs from the analysis.
    """
    members = [
        list(r)
        for r in session.execute(
            "SELECT id,camera_instance_id,camera_mode_id,intrinsics_calibration_id,first_video_frame,last_video_frame,actual_fps,sha256 FROM capture_videos WHERE shot_id=? ORDER BY id",
            (capture_id,),
        )
        if r[0] in sources
    ]
    bindings = {}
    for vid, source in sources.items():
        cursor = session.execute(
            "SELECT shot_id,camera_instance_id,file_path,camera_mode_id,intrinsics_calibration_id FROM capture_videos WHERE id=?",
            (vid,),
        )
        row = cursor.fetchone()
        if (
            row is None
            or row[0] != capture_id
            or row[1] != source["camera_id"]
            or row[3] != source["mode_id"]
        ):
            raise ValueError("Wand capture membership/camera/mode mismatch")
        if verify_sources and verified_sha256(row[2], source["sha256"]) != source["sha256"]:
            raise ValueError("Wand source hash mismatch")
        mode = _row(session, "camera_modes", row[3])
        camera = _row(session, "camera_instances", row[1])
        cal = _row(session, "intrinsics_calibrations", row[4])
        if (
            mode["camera_model_id"] != camera["camera_model_id"]
            or cal["camera_mode_id"] != row[3]
        ):
            raise ValueError("Wand mode/intrinsics ownership mismatch")
        if verify_sources:
            # The analysis takes the mode's size as the picture size of the camera model.
            check_video_calibration_orientation(session, vid, row[2])
            check_calibration_orientation(row[2], (mode["width_px"], mode["height_px"]), "camera mode")
        model = source["camera_model"]
        expected_mode = source["mode"]
        if [expected_mode.get("width"), expected_mode.get("height")] != [
            mode["width_px"],
            mode["height_px"],
        ]:
            raise ValueError("Wand native mode dimensions mismatch")
        try:
            rate = float(Fraction(str(expected_mode["fps"])))
            nominal = float(mode["nominal_fps"])
        except (ValueError, TypeError, KeyError, ZeroDivisionError) as error:
            raise ValueError("Explicit wand mode frame rate required") from error
        if not all(math.isfinite(v) and v > 0 for v in (rate, nominal)):
            raise ValueError("Positive explicit wand mode frame rate required")
        # Nominal integer and its standard 1000/1001 rate denote the same mode.
        if not any(
            math.isclose(rate, v, rel_tol=1e-12, abs_tol=1e-9)
            for v in (nominal, nominal * 1000 / 1001, nominal * 1001 / 1000)
        ):
            raise ValueError("Wand mode frame rate mismatch")
        if "lens" in expected_mode:
            if (
                not isinstance(expected_mode["lens"], str)
                or not expected_mode["lens"].strip()
            ):
                raise ValueError("Explicit wand lens mode required")
            settings = json.loads(mode["capture_settings"] or "{}")
            if (
                str(settings.get("lens", "")).casefold()
                != str(expected_mode["lens"]).casefold()
            ):
                raise ValueError("Wand lens mode cannot be verified")
        if [mode["width_px"], mode["height_px"]] != [model["width"], model["height"]]:
            raise ValueError("Wand mode dimensions mismatch")
        raw = session.execute(
            "SELECT fx,fy,cx,cy,dist_coeffs,matrix_original FROM intrinsics_calibrations WHERE id=?",
            (row[4],),
        ).fetchone()
        if strict_lens and not _same_lens(raw, model):
            raise ValueError("Wand intrinsics differ from analyzed camera model")
        bindings[vid] = dict(
            mode=mode, intrinsics=cal, camera_model_id=camera["camera_model_id"]
        )
    return dict(capture_membership=members, video_bindings=bindings)


def _same_bindings(stored, current):
    """Whether stored bindings are the *current* ones of the same analysis.

    A stored record may list every video its capture had; only the analysed ones count.
    """
    analysed = stored["video_bindings"]
    members = [m for m in stored["capture_membership"] if m[0] in analysed]
    return dict(stored, capture_membership=members) == current


def _same_lens(raw, model):
    """Whether an ``intrinsics_calibrations`` row has the camera matrix and distortion of *model*."""
    K, dist = _intrinsics(*raw)
    return np.array_equal(K, np.asarray(model["K"])) and np.array_equal(
        dist, np.asarray(model["distortion"]).reshape(-1)
    )


def lens_differences(session, sources):
    """One line per video whose lens calibration differs from the one its analysis used.

    Args:
        session: The session database.
        sources: The analysis' ``sources.json``.

    Returns:
        Lines naming the camera, the lens the video was analysed with and the one it has here.
    """
    lines = []
    for vid, source in sorted(sources.items()):
        row = session.execute(
            "SELECT v.intrinsics_calibration_id,c.fx,c.fy,c.cx,c.cy,c.dist_coeffs,c.matrix_original,"
            "COALESCE(i.label,v.camera_instance_id) FROM capture_videos v "
            "LEFT JOIN intrinsics_calibrations c ON c.id=v.intrinsics_calibration_id "
            "LEFT JOIN camera_instances i ON i.id=v.camera_instance_id WHERE v.id=?",
            (vid,),
        ).fetchone()
        model = source["camera_model"]
        if row is None or (row[1] is not None and _same_lens(row[1:7], model)):
            continue
        lines.append(
            f"{row[7]}: analysed with lens calibration {model.get('id')}, "
            f"the video uses {row[0] or 'none'}"
        )
    return lines


@contextmanager
def _transaction(session, name):
    session.execute("SAVEPOINT " + name)
    try:
        yield
        session.execute("RELEASE " + name)
    except BaseException:
        session.execute("ROLLBACK TO " + name)
        session.execute("RELEASE " + name)
        raise


def store_wand_candidate(session, capture_id, bundle, *, reuse=True, carried=None):
    """Append a validated map and qualification; never select it.

    Partial records require a separate exclusion acknowledgement at selection.
    External bundle files and shared immutable ledgers are not owned by this row. The timing of each
    camera of the bundle is stored by itself too (:func:`posetrak.db.camera_timings.register`); the
    manifest's ``camera_timings`` lists their ids.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        bundle: The analysis bundle folder.
        reuse: Return the existing config of the same time map instead of storing another.
        carried: For a bundle that arrived in a capture folder, what the folder says of it
            (``bundle``, ``state``, ``selected``) and ``path``, the bundle folder on this
            computer. It is stored in the manifest as ``carried``,
            with ``lens_notes`` (:func:`lens_differences`) and ``decoder`` (the decoder identity
            in the bundle's result, None for a bundle made before results recorded it). A lens
            difference does not refuse such a bundle (see :func:`_bindings`).

    Returns:
        ``sync_configs.id`` of the stored map.

    Raises:
        ValueError: If the bundle is incomplete or altered, or its capture, videos, hashes or
            modes are not those of the session.
    """
    values, qualification, files = read_wand_bundle(bundle)
    candidate = values["candidate"]
    if candidate["capture_id"] != capture_id:
        raise ValueError("Wand candidate capture mismatch")
    with _transaction(session, "store_wand_candidate"):
        bindings = _bindings(
            session, capture_id, values["sources"], strict_lens=carried is None
        )
        for vid, video in candidate["time_map"]["videos"].items():
            _require_file_view(session, vid, video["ledger"]["transform_id"])
        from .camera_timings import register

        cameras = [c.id for c in register(session, capture_id, bundle, (values, qualification, files))]
        config_id, reused = import_time_map_result(session, capture_id, candidate["time_map"], reuse=reuse)
        if reused and session.execute("SELECT 1 FROM sync_wand_analyses WHERE sync_config_id=?", (config_id,)).fetchone():
            return config_id
        manifest = dict(
            schema=MANIFEST_SCHEMA,
            capture_id=capture_id,
            candidate_id=candidate["id"],
            candidate_sha256=fingerprint(candidate),
            time_map_sha256=fingerprint(candidate["time_map"]),
            sources=values["sources"],
            artifacts=files,
            bindings=bindings,
            camera_timings=cameras,
        )
        if carried is not None:
            manifest["carried"] = dict(
                carried,
                lens_notes=lens_differences(session, values["sources"]),
                decoder=values["result"].get("decoder"),
            )
        session.execute(
            "INSERT INTO sync_wand_analyses VALUES (?,?,?,?,?)",
            (
                config_id,
                json.dumps(manifest, sort_keys=True),
                fingerprint(manifest),
                json.dumps(qualification, sort_keys=True),
                fingerprint(qualification),
            ),
        )
        load_wand_analysis(session, config_id)
    return config_id


def adopt_wand_analysis(session, config_id, folder):
    """Bind an analysis copied in from a capture folder's database to the capture's rows here.

    The manifest records the videos, modes and lenses of the computer that analysed them, which
    may differ here in ways that do not touch the clock fit (:func:`_bindings`). Its ``carried``
    record becomes that of :func:`store_wand_candidate`. The files are not read.

    Args:
        session: The session database; the caller commits.
        config_id: ``sync_wand_analyses.sync_config_id``.
        folder: The capture folder; the bundle is in its ``timing/<candidate id>``.

    Raises:
        ValueError: If the capture's videos, cameras or modes are not those of the analysis, or
            the record is damaged. The caller must then undo what it wrote.
    """
    raw, qualification = session.execute(
        "SELECT manifest_json,qualification_json FROM sync_wand_analyses WHERE sync_config_id=?",
        (config_id,)).fetchone()
    manifest = json.loads(raw)
    manifest.pop("offline_admission", None)  # paths of the other computer
    bundle = Path(folder) / "timing" / manifest["candidate_id"]
    earlier = manifest.get("carried") or {}
    try:
        decoder = json.loads((bundle / "result.json").read_text(encoding="utf-8")).get("decoder")
    except (OSError, ValueError):  # the bundle did not come along; select and requalify will say so
        decoder = earlier.get("decoder")
    manifest["bindings"] = _bindings(
        session, manifest["capture_id"], manifest["sources"], verify_sources=False, strict_lens=False)
    manifest["carried"] = dict(
        earlier, bundle=f"timing/{bundle.name}", state=json.loads(qualification)["status"],
        path=str(bundle), lens_notes=lens_differences(session, manifest["sources"]), decoder=decoder)
    session.execute(
        "UPDATE sync_wand_analyses SET manifest_json=?,manifest_sha256=? WHERE sync_config_id=?",
        (json.dumps(manifest, sort_keys=True), fingerprint(manifest), config_id))
    load_wand_analysis(session, config_id)


def _require_file_view(session, video_id, transform_id):
    """Refuse timing whose pixels are not those of the file's upright picture."""
    path = session.execute(
        "SELECT file_path FROM capture_videos WHERE id=?", (video_id,)).fetchone()[0]
    view = file_view(path)
    if view is not None and NATIVE_VIEWS[view.rotation] != transform_id:
        raise ValueError(
            f"{path}: the timing was made from picture view {transform_id}, the file's upright "
            f"picture is {NATIVE_VIEWS[view.rotation]}; analyze the video again")


def load_wand_analysis(session, config_id):
    """Media-free manifest integrity and normalized-map load, including after transfer."""
    row = session.execute(
        "SELECT manifest_json,manifest_sha256,qualification_json,qualification_sha256 FROM sync_wand_analyses WHERE sync_config_id=?",
        (config_id,),
    ).fetchone()
    if row is None:
        raise ValueError("Unknown stored wand analysis")
    manifest, qualification = json.loads(row[0]), json.loads(row[2])
    if fingerprint(manifest) != row[1] or fingerprint(qualification) != row[3]:
        raise ValueError("Wand manifest/qualification identity mismatch")
    if manifest.get("schema") not in (
        "posetrak.wand-analysis-manifest.v1",
        MANIFEST_SCHEMA,
    ) or qualification.get("schema") not in (
        "posetrak.wand-qualification.v1",
        "posetrak.wand-qualification.v2",
    ):
        raise ValueError("Unsupported wand manifest/qualification")
    policies = {
        "posetrak.wand-qualification.v1": ("observed-only-v1",),
        "posetrak.wand-qualification.v2": (
            "interval-tested-prediction-v2",
            "interval-tested-prediction-v3",
        ),
    }
    if qualification.get("policy") not in policies[
        qualification["schema"]
    ] or qualification.get("status") not in ("ready", "partial", "needs-attention"):
        raise ValueError("Unsupported wand qualification policy/outcome")
    if fingerprint(
        {k: v for k, v in qualification.items() if k != "id"}
    ) != qualification.get("id"):
        raise ValueError("Wand qualification digest mismatch")
    config = SyncConfigRepository(session).load_policy(config_id)
    if (
        config.capture_id != manifest["capture_id"]
        or fingerprint(config.clock().document) != manifest["time_map_sha256"]
    ):
        raise ValueError("Stored map differs from immutable wand candidate")
    if (
        qualification["candidate_id"] != manifest["candidate_id"]
        or qualification["candidate_sha256"] != manifest["candidate_sha256"]
        or qualification["capture_id"] != manifest["capture_id"]
    ):
        raise ValueError("Wand candidate/qualification reference mismatch")
    if (
        config.clock().document["provenance"]["candidate_id"]
        != manifest["candidate_id"]
    ):
        raise ValueError("Wand candidate identity mismatch")
    if not _same_bindings(
        manifest["bindings"],
        _bindings(
            session,
            manifest["capture_id"],
            manifest["sources"],
            verify_sources=False,
            strict_lens="carried" not in manifest,
        ),
    ):
        raise ValueError("Stored wand host binding changed")
    if qualification["uncertainty"] != dict(
        covariance=None, physical_systematic=None, status="unknown"
    ):
        raise ValueError("Wand qualification cannot invent uncertainty")
    if qualification["schema"] == "posetrak.wand-qualification.v2":
        if qualification.get("selectable") is not (
            qualification["status"] in ("ready", "partial")
        ):
            raise ValueError("Invalid interval qualification selection authority")
        expected = [
            dict(camera_id=v["camera_id"], video_id=vid, **interval)
            for vid, v in config.clock().document["videos"].items()
            for interval in v["intervals"]
            if interval["support_kind"] == "unqualified"
        ]
        key = lambda r: (r["video_id"], r["first_frame"], r["end_frame"])
        if sorted(expected, key=key) != sorted(
            qualification["excluded_intervals"], key=key
        ):
            raise ValueError(
                "Qualification exclusions differ from immutable timing map"
            )
    prior = manifest.get("prior_qualification")
    if prior is not None:
        if (
            fingerprint({k: v for k, v in prior.items() if k != "id"})
            != prior.get("id")
            or prior.get("candidate_sha256") != manifest["candidate_sha256"]
        ):
            raise ValueError("Invalid prior qualification provenance")
    return dict(config=config, manifest=manifest, qualification=qualification)


@dataclass(frozen=True)
class WandQualification:
    """The stored qualification of one wand configuration."""

    status: str  # ready, partial or needs-attention
    reasons: tuple[str, ...]
    excluded_intervals: int | None  # None when the record does not list them
    bundle: str | None  # analysis directory recorded at admission or import, if any
    camera_levels: dict | None = None  # camera id -> fine, coarse or none; None in older records
    quick: frozenset[str] = frozenset()  # ids of the cameras timed from a few stretches of their videos
    left_out: tuple[str, ...] = ()  # ids of the cameras analysed with the others, but kept out of the timing
    manual: frozenset[str] = frozenset()  # ids of the cameras with a manual sync, which camera_levels does not time
    unwanted: dict[str, str] = field(default_factory=dict)  # id -> label of the cameras a person left out


def wand_qualification(session, config_id):
    """Return the stored qualification, or None for a configuration without one.

    A version with fine stretches has that of the timing it was made from. A stored record that fails its
    integrity checks raises ValueError.
    """
    asked, config_id = config_id, base_timing(session, config_id)
    if session.execute(
        "SELECT 1 FROM sync_wand_analyses WHERE sync_config_id=?", (config_id,)
    ).fetchone() is None:
        return None
    stored = load_wand_analysis(session, config_id)
    record = stored["qualification"]
    excluded = record.get("excluded_intervals")
    return WandQualification(
        record["status"],
        tuple(record.get("reasons", ())),
        None if excluded is None else len(excluded),
        stored["manifest"].get("offline_admission", {}).get("bundle")
        or stored["manifest"].get("carried", {}).get("path"),
        record.get("camera_levels"),
        _quick_cameras(record),
        tuple(stored["manifest"].get("offline_admission", {}).get("left_out", {})),
        manual_cameras(session, asked),
        {c: label for c, label in left_out_cameras(session, stored["manifest"]["capture_id"]).items()
         if record.get("camera_levels", {}).get(c, "none") == "none"},
    )


def _quick_cameras(record):
    """The ids of the cameras of a qualification record that were timed from a few stretches."""
    return frozenset(c for c, row in record["cameras"].items() if row.get("quick"))


# Timing-level fields derived from the same evidence; a record stored without them still compares equal.
_LEVEL_FIELDS = {"camera_levels", "level", "coarse_frames"}


def _same_qualification(left, right):
    """Compare admission evidence without the derived limit summary and timing levels."""
    def admission_fields(record):
        return {
            **{key: value for key, value in record.items()
               if key not in {"id", "cameras"} | _LEVEL_FIELDS},
            "cameras": {
                camera: {
                    **{key: value for key, value in row.items()
                       if key not in {"tested_limits", "domains"} | _LEVEL_FIELDS},
                    "domains": [{k: v for k, v in d.items() if k not in _LEVEL_FIELDS}
                                for d in row.get("domains", ())],
                }
                for camera, row in record["cameras"].items()
            },
        }

    return admission_fields(left) == admission_fields(right)


def select_wand_candidate(
    session,
    capture_id,
    config_id,
    bundle,
    *,
    accept_unknown_uncertainty=False,
    accept_excluded_intervals=False,
    return_details=False,
    selected_by="manual",
):
    """Make a stored analysis the capture's selected timing; every check precedes the write.

    The bundle, the source videos and their bindings are checked again. No wand analysis knows
    its physical uncertainty, so for a ``ready`` result acknowledging that would tell nothing
    of the result and is not asked. A ``partial`` one may time a camera only coarsely and
    leaves frames without timing: both have to be acknowledged.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        config_id: ``sync_configs.id`` of the stored analysis.
        bundle: Its bundle folder.
        accept_unknown_uncertainty: Acknowledges that the uncertainty is unknown (``partial``).
        accept_excluded_intervals: Acknowledges that the excluded frames have no timing (``partial``).
        return_details: Return the receipt for a ``ready`` result too.
        selected_by: Who chooses it, stored as ``capture_sync_selections.selected_by``.

    Returns:
        *config_id*, or a receipt with the qualification and the excluded intervals.

    Raises:
        ValueError: If the result is neither ready nor partial, an acknowledgement is missing,
            or the bundle, the videos or their bindings are not the stored ones.
    """
    with _transaction(session, "select_wand_candidate"):
        stored = load_wand_analysis(session, config_id)
        if stored["manifest"]["capture_id"] != capture_id:
            raise ValueError("Selection capture mismatch")
        values, qualification, files = read_wand_bundle(bundle)
        legacy_ready = (
            stored["qualification"]["schema"] == "posetrak.wand-qualification.v1"
            and stored["qualification"]["status"] == qualification["status"] == "ready"
        )
        if (
            (not _same_qualification(qualification, stored["qualification"]) and not legacy_ready)
            or qualification["status"] not in ("ready", "partial")
            or not qualification.get("selectable")
        ):
            raise ValueError(
                "Wand qualification is stale or not ready/partial-selectable"
            )
        if (
            qualification["status"] == "partial"
            and accept_unknown_uncertainty is not True
        ):
            raise ValueError("Consumer must explicitly accept unknown uncertainty")
        if (
            qualification["status"] == "partial"
            and accept_excluded_intervals is not True
        ):
            raise ValueError(
                "Explicit acknowledgement that excluded intervals stay unsupported is required"
            )
        if (
            files != stored["manifest"]["artifacts"]
            or fingerprint(values["candidate"])
            != stored["manifest"]["candidate_sha256"]
        ):
            raise ValueError("Wand artifact identity mismatch")
        if not _same_bindings(
            stored["manifest"]["bindings"],
            _bindings(
                session,
                capture_id,
                values["sources"],
                strict_lens="carried" not in stored["manifest"],
            ),
        ):
            raise ValueError("Wand capture/source/mode binding changed")
        session.execute(
            "INSERT INTO capture_sync_selections(capture_id,sync_config_id,selected_by) VALUES (?,?,?) "
            "ON CONFLICT(capture_id) DO UPDATE SET "
            "sync_config_id=excluded.sync_config_id,selected_by=excluded.selected_by",
            (capture_id, config_id, selected_by),
        )
        renew(session, capture_id, config_id)
    if return_details or qualification["status"] == "partial":
        return dict(
            sync_config_id=config_id,
            qualification_id=stored["qualification"]["id"],
            status=qualification["status"],
            excluded_intervals=qualification["excluded_intervals"],
        )
    return config_id


def _supersedes(session, capture_id, new_id, old_id):
    """Whether a timing covers every video of an older one, has no quick timing where that one was read whole and
    times no camera worse, so that nothing timed before is lost."""
    quick, videos, stored, levels = {}, {}, {}, {}
    for key in (new_id, old_id):
        videos[key] = {r[0] for r in session.execute(
            "SELECT shot_video_id FROM sync_map_videos WHERE sync_config_id=?", (key,))}
        try:
            record = wand_qualification(session, key)
        except ValueError:
            record = None  # taken as whole
        levels[key] = (record and record.camera_levels) or {}
        quick[key] = {v.video_id for v in list_wand_videos(session, capture_id)
                      if record and v.camera_id in record.quick}
        stored[key] = (session.execute("SELECT rowid FROM sync_configs WHERE id=?", (key,)).fetchone() or (0,))[0]
    return (stored[new_id] > stored[old_id] and videos[old_id] <= videos[new_id]
            and not quick[new_id] & (videos[old_id] - quick[old_id])
            and all(LEVELS.index(level) <= LEVELS.index(levels[old_id].get(camera, "none"))
                    for camera, level in levels[new_id].items()))


def select_ready_timing(session, capture_id, config_id, bundle, *, selected_by):
    """Select a stored analysis that needs no decision, if nothing a person chose is in its way.

    That is one that is ``ready``, or whose notes only say what
    :func:`~posetrak.sync.wand_qualification.selects_itself` accepts. It replaces an older automatic
    selection if it covers all videos of that one.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        config_id: ``sync_configs.id`` of the stored analysis.
        bundle: Its bundle folder.
        selected_by: ``daemon`` or ``import`` for an automatic selection; ``manual`` for a
            person's choice that came with the capture folder.

    Returns:
        Whether it was selected: False when the capture has a selected timing that a person chose or
        that covers another video, or when the result needs a decision.

    Raises:
        ValueError: As :func:`select_wand_candidate`; nothing is selected then.
    """
    with _transaction(session, "select_ready_timing"):
        old = session.execute(
            "SELECT sync_config_id,selected_by FROM capture_sync_selections WHERE capture_id=?", (capture_id,)
        ).fetchone()
        if old and (old[1] == "manual" or not _supersedes(session, capture_id, config_id, old[0])):
            return False
        if not selects_itself(load_wand_analysis(session, config_id)["qualification"]):
            return False
        select_wand_candidate(session, capture_id, config_id, bundle, selected_by=selected_by,
                              accept_unknown_uncertainty=True, accept_excluded_intervals=True)
    return True


def renew_selection(session, capture_id, config_id):
    """Let a stored analysis take the place of the capture's automatic selection.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        config_id: ``sync_configs.id`` of the stored analysis.

    Returns:
        Whether it is the capture's selected timing now. A capture without a selection stays without one, and a
        person's choice stays; otherwise as :func:`select_ready_timing`.
    """
    old = session.execute(
        "SELECT sync_config_id,selected_by FROM capture_sync_selections WHERE capture_id=?", (capture_id,)).fetchone()
    if old is None or old[0] == config_id:
        return old is not None
    return old[1] != "manual" and select_ready_timing(
        session, capture_id, config_id, wand_qualification(session, config_id).bundle, selected_by=old[1])


@dataclass(frozen=True)
class StoredTiming:
    """One stored wand analysis of a capture, as a list of them shows it."""

    config_id: str
    name: str | None  # sync_configs.name; None when it has none
    status: str  # ready, partial or needs-attention; "unreadable" for a record that fails its checks
    reasons: tuple[str, ...]  # of the qualification; why the record is unreadable
    selected: bool
    carried: bool  # came with a capture folder, analysed on another computer
    bundle: str | None  # its bundle folder on this computer, if recorded
    words: str = ""  # the state as it is shown (posetrak.sync.qualification_text.timing_words)


def stored_timings(session, capture_id):
    """The capture's stored wand analyses as ``StoredTiming``, oldest first."""
    from posetrak.sync.qualification_text import timing_words

    selected = selected_wand_config_id(session, capture_id)
    cameras, = session.execute(
        "SELECT COUNT(DISTINCT camera_instance_id) FROM capture_videos WHERE shot_id=?", (capture_id,)).fetchone()
    result = []
    for key, name, raw in session.execute(
        "SELECT a.sync_config_id,c.name,a.manifest_json FROM sync_wand_analyses a "
        "JOIN sync_configs c ON c.id=a.sync_config_id "
        "WHERE json_extract(a.manifest_json,'$.capture_id')=? ORDER BY a.rowid",
        (capture_id,),
    ).fetchall():
        try:
            record = wand_qualification(session, key)
        except ValueError as error:
            record = WandQualification("unreadable", (str(error),), None, None)
        result.append(StoredTiming(key, name, record.status, record.reasons, key == selected,
                                   "carried" in json.loads(raw), record.bundle,
                                   timing_words(record.status, record.camera_levels, bool(record.quick), cameras,
                                                len(record.manual), record.unwanted.values())))
    return result


def requalify_wand_candidate(session, config_id, bundle):
    """Append a new qualification/config; preserve the old record and active pointer."""
    with _transaction(session, "requalify_wand_candidate"):
        previous = load_wand_analysis(session, config_id)
        values, _, _ = read_wand_bundle(bundle)
        if fingerprint(values["candidate"]) != previous["manifest"]["candidate_sha256"]:
            raise ValueError("Requalification must retain the immutable candidate")
        carried = previous["manifest"].get("carried")
        new_id = store_wand_candidate(
            session,
            previous["manifest"]["capture_id"],
            bundle,
            reuse=False,
            carried=None
            if carried is None
            else {k: v for k, v in carried.items() if k not in ("lens_notes", "decoder")},
        )
        row = session.execute(
            "SELECT manifest_json FROM sync_wand_analyses WHERE sync_config_id=?",
            (new_id,),
        ).fetchone()
        manifest = json.loads(row[0])
        manifest["prior_qualification"] = previous["qualification"]
        session.execute(
            "UPDATE sync_wand_analyses SET manifest_json=?,manifest_sha256=? WHERE sync_config_id=?",
            (json.dumps(manifest, sort_keys=True), fingerprint(manifest), new_id),
        )
        load_wand_analysis(session, new_id)
    return new_id


def selected_wand_config_id(session, capture_id):
    row = session.execute(
        "SELECT sync_config_id FROM capture_sync_selections WHERE capture_id=?",
        (capture_id,),
    ).fetchone()
    return resolve_config_id(session, row[0]) if row else None


def timing_target(session, capture_id, config_id=None):
    """The beacon or wand a capture's timing was made with, from the analysis' own copy of its request.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        config_id: ``sync_configs.id`` of the timing to look at when none is selected; None for none.

    Returns:
        The target document; None when there is no timing, or its analysis is not on this computer.
    """
    try:
        key = selected_wand_config_id(session, capture_id) or config_id
        stored = key and wand_qualification(session, key)
        if not stored or not stored.bundle:
            return None
        return json.loads((Path(stored.bundle) / "request.json").read_text(encoding="utf-8"))["target"]
    except (OSError, ValueError, KeyError):
        return None


def timing_request(session, capture_id):
    """The analysis request, with the beacon's survey, of the timing a capture has.

    Args:
        session: The session database.
        capture_id: ``captures.id``.

    Returns:
        The path of the ``request.json`` of its selected timing, else of its newest usable one; None when it has
        none or the file is not on this computer.
    """
    usable = [t for t in stored_timings(session, capture_id) if t.bundle and (
        t.selected or t.status in ("ready", "partial"))]
    paths = [Path(t.bundle) / "request.json" for t in sorted(usable, key=lambda t: t.selected)]
    return paths[-1] if paths and paths[-1].is_file() else None


def delete_wand_analysis(session, config_id, *, clear_selection=False):
    """Remove an unused configuration; retain externally owned artifacts/shared indexes."""
    load_wand_analysis(session, config_id)
    for table in ["pose_observation_sequences", "detection_runs", "trial_sync_config_history"]:
        if session.execute(
            f"SELECT 1 FROM {table} WHERE sync_config_id=?", (config_id,)
        ).fetchone():
            raise ValueError("Wand configuration has consumers")
    if session.execute(
        "SELECT 1 FROM sync_map_policies WHERE "
        "json_extract(metadata_json, '$.provenance.parent_sync_config_id')=?",
        (config_id,),
    ).fetchone():
        raise ValueError("Wand configuration has dependent refinement maps")
    selected = session.execute(
        "SELECT 1 FROM capture_sync_selections WHERE sync_config_id=?", (config_id,)
    ).fetchone()
    if selected and not clear_selection:
        raise ValueError("Explicit selection clearing required for cleanup")
    with _transaction(session, "delete_wand_analysis"):
        session.execute(
            "DELETE FROM capture_sync_selections WHERE sync_config_id=?", (config_id,)
        )
        session.execute(
            "DELETE FROM sync_wand_analyses WHERE sync_config_id=?", (config_id,)
        )
        for table in [
            "sync_time_intervals",
            "sync_clock_models",
            "sync_map_videos",
            "sync_map_policies",
        ]:
            session.execute(f"DELETE FROM {table} WHERE sync_config_id=?", (config_id,))
        session.execute("DELETE FROM sync_configs WHERE id=?", (config_id,))
