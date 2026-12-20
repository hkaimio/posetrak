# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""A regenerable cache of the wand decoder's first (sparse scan) pass.

One file holds the native frame list, the scan rows and the marker detections
made while scanning one video. Reusing it leaves only the selected-window pass
to decode, with the same results. Nothing depends on it: a missing, stale or
damaged file means that the video is scanned again.

The file name binds the source SHA-256, which the caller must have verified for
the file's present state (``posetrak.db.video_hashes.verified_sha256``), and a
digest of the other ``FirstPassKey`` fields. The
arrays are typed (``_ARRAYS``) and covered by a checksum, which detects damage,
not deliberate editing.
"""
from contextlib import suppress
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
import hashlib
import importlib.metadata
import os
from pathlib import Path
import tempfile

import av
import numpy as np

FORMAT = 2
KEEP_PER_SOURCE = 4

# Name: (dtype, shape). A letter is a length shared by the arrays that use it;
# "U" is a string of any width.
_ARRAYS = {
    "format": ("<i4", ()),
    "image_size": ("<i4", (2,)),
    "pixel_format": ("U", ()),
    # Native frame list; the row number is the frame ordinal.
    "frame_pts": ("<i8", ("N",)),
    "frame_time_base": ("<i8", ("N", 2)),  # numerator, denominator (seconds)
    "frame_segment": ("<i4", ("N",)),
    # Scan rows.
    "bank_ids": ("<i4", ("B",)),
    "scan_ordinal": ("<i8", ("S",)),
    "scan_time_s": ("<f8", ("S",)),
    "scan_quality": ("<f8", ("S",)),
    "scan_signal": ("|b1", ("S", "B")),  # which of bank_ids carried a signal
    "scan_pose_status": ("U", ("S",)),
    "scan_bounds": ("<f8", ("S", 4)),  # native pixels; NaN where there is no pose
    # Pose of a static target's scan rows (rotation vector, translation in metres);
    # has_pose is false for a moving target, and a row without a pose is NaN.
    "has_pose": ("|b1", ()),
    "scan_pose": ("<f8", ("S", 6)),
    # Marker geometry of the scan rows, present with a coverage profile only.
    "has_geometry": ("|b1", ()),
    "geometry_row": ("<i8", ("G",)),
    "geometry_id": ("<i4", ("G",)),
    "geometry_center": ("<f8", ("G", 2)),
    "geometry_side_px": ("<f8", ("G",)),
    # Marker detections, in the order the detector cache holds them.
    "batch_ordinal": ("<i8", ("E",)),
    "batch_region": ("<i4", ("E", 4)),  # x, y, width, height; -1 for the full frame
    "marker_batch": ("<i8", ("M",)),  # row of batch_*
    "marker_id": ("<i4", ("M",)),
    "marker_corners": ("<f8", ("M", 4, 2)),  # native distorted pixels
}


class FirstPassUnusable(ValueError):
    """A stored first pass cannot be used; the message says why."""


@dataclass(frozen=True)
class FirstPassKey:
    """Everything the first pass depends on."""

    source_sha256: str
    video_id: str
    dictionary: str
    detector_fingerprint: str
    target_sha256: str
    camera: str
    options: str
    algorithm: str
    software: str

    @property
    def digest(self):
        return hashlib.sha256(repr(sorted(asdict(self).items())).encode("utf-8")).hexdigest()


def first_pass_dir(session_path):
    """Where a session's stored first passes live, beside its analysis directories."""
    path = Path(session_path)
    return path.parent / f"{path.stem}.wand-analyses" / "first-pass"


def software_digest(decoder):
    """Identity of the code and libraries that produce a first pass."""
    digest = hashlib.sha256()
    here = Path(__file__).parent
    sources = sorted(Path(decoder.__file__).parent.glob("*.py"))
    for path in [*sources, here / "native_video.py", here / "reusable_wand.py", Path(__file__)]:
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes())
    versions = {name: importlib.metadata.version(name) for name in ("av", "numpy", "scipy")}
    digest.update(repr((versions, sorted(av.library_versions.items()))).encode("utf-8"))
    return digest.hexdigest()


def _checksum(arrays):
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = arrays[name]
        digest.update(f"{name} {value.dtype.str} {value.shape}\n".encode("utf-8"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def _pack(first_pass, batches, bank_ids):
    refs, scan = first_pass.references, first_pass.scan
    banks = {bank: column for column, bank in enumerate(bank_ids)}
    signal = np.zeros((len(scan), len(bank_ids)), bool)
    for row, entry in enumerate(scan):
        signal[row, [banks[bank] for bank in entry["signal_banks"]]] = True
    geometry = [(row, m) for row, entry in enumerate(scan) for m in entry.get("marker_geometry", ())]
    markers = [(row, m) for row, (_, batch) in enumerate(batches) for m in batch.observations]
    values = dict(
        format=FORMAT,
        image_size=(refs[0].width, refs[0].height),
        pixel_format=refs[0].pixel_format,
        frame_pts=[r.pts for r in refs],
        frame_time_base=[(r.time_base.numerator, r.time_base.denominator) for r in refs],
        frame_segment=[r.pts_segment for r in refs],
        bank_ids=bank_ids,
        scan_ordinal=[e["ordinal"] for e in scan],
        scan_time_s=[e["time_s"] for e in scan],
        scan_quality=[e["quality"] for e in scan],
        scan_signal=signal,
        scan_pose_status=[e["pose_status"] for e in scan],
        scan_bounds=[e["search_bounds"] or [np.nan] * 4 for e in scan],
        has_geometry=any("marker_geometry" in e for e in scan),
        has_pose=any("pose" in e for e in scan),
        scan_pose=[e.get("pose") or [np.nan] * 6 for e in scan],
        geometry_row=[row for row, _ in geometry],
        geometry_id=[m["id"] for _, m in geometry],
        geometry_center=[m["center"] for _, m in geometry],
        geometry_side_px=[m["side_px"] for _, m in geometry],
        batch_ordinal=[ref.ordinal for ref, _ in batches],
        batch_region=[batch.region or (-1,) * 4 for _, batch in batches],
        marker_batch=[row for row, _ in markers],
        marker_id=[m.marker_id for _, m in markers],
        marker_corners=[m.corners for _, m in markers],
    )
    arrays = {}
    for name, (dtype, shape) in _ARRAYS.items():
        array = np.asarray(values[name], dtype=None if dtype == "U" else dtype)
        if dtype == "U" and not array.size:
            array = array.astype("U1")
        if not array.size:
            array = array.reshape([0 if isinstance(n, str) else n for n in shape])
        arrays[name] = array
    return arrays


def _check_types(arrays):
    lengths = {}
    for name, (dtype, shape) in _ARRAYS.items():
        array = arrays[name]
        typed = array.dtype.kind == "U" if dtype == "U" else array.dtype.str == dtype
        if not typed or array.ndim != len(shape) or any(
                actual != (lengths.setdefault(n, actual) if isinstance(n, str) else n)
                for n, actual in zip(shape, array.shape)):
            raise FirstPassUnusable(f"stored array {name} has an unexpected type or shape")


class FirstPassStore:
    """The stored first pass of one video under one key."""

    def __init__(self, folder, key, *, decoder, models, contract):
        self.folder, self.key = Path(folder), key
        self.decoder, self.models, self.contract = decoder, models, contract
        self.prefix = key.source_sha256[:16]
        self.path = self.folder / f"{self.prefix}-{key.digest[:16]}.npz"

    def _read(self, path):
        try:
            with np.load(path, allow_pickle=False) as data:
                return {name: data[name] for name in data.files}
        except Exception as error:  # any unreadable cache file is only a reason to rescan
            raise FirstPassUnusable(f"stored file is damaged ({type(error).__name__})") from error

    def _differences(self, arrays):
        return [f.name for f in fields(FirstPassKey)
                if str(arrays.get(f"key_{f.name}")) != getattr(self.key, f.name)]

    def load(self):
        """(FirstPass, marker batches), or None when nothing is stored for the source.

        Raises FirstPassUnusable when something is stored but cannot be used.
        """
        if not self.path.exists():
            others = sorted(self.folder.glob(f"{self.prefix}-*.npz"),
                            key=lambda p: p.stat().st_mtime_ns)
            if not others:
                return None
            changed = ", ".join(self._differences(self._read(others[-1])))
            raise FirstPassUnusable(f"changed since it was stored: {changed or 'file name'}")
        arrays = self._read(self.path)
        checksum = arrays.pop("checksum", None)
        if str(checksum) != _checksum(arrays):
            raise FirstPassUnusable("stored file is damaged (checksum differs)")
        if "format" not in arrays or arrays["format"].tolist() != FORMAT:
            raise FirstPassUnusable("stored file has another format version")
        changed = self._differences(arrays)
        if changed:
            raise FirstPassUnusable(f"stored key differs: {', '.join(changed)}")
        try:
            _check_types(arrays)
            return self._unpack(arrays)
        except FirstPassUnusable:
            raise
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as error:
            raise FirstPassUnusable(f"stored content is invalid ({type(error).__name__})") from error

    def _unpack(self, a):
        width, height = a["image_size"].tolist()
        pixel_format = str(a["pixel_format"])
        refs = tuple(
            self.contract.FrameReference(self.key.video_id, n, pts, Fraction(*base), width, height,
                                         pixel_format, segment)
            for n, (pts, base, segment) in enumerate(zip(
                a["frame_pts"].tolist(), a["frame_time_base"].tolist(), a["frame_segment"].tolist())))
        bank_ids = a["bank_ids"].tolist()
        scan = []
        for row, ordinal in enumerate(a["scan_ordinal"].tolist()):
            bounds = a["scan_bounds"][row]
            entry = dict(
                ordinal=ordinal, pts_segment=refs[ordinal].pts_segment,
                time_s=a["scan_time_s"][row].item(), quality=a["scan_quality"][row].item(),
                signal_banks=[bank for bank, on in zip(bank_ids, a["scan_signal"][row]) if on],
                pose_status=str(a["scan_pose_status"][row]),
                search_bounds=None if np.isnan(bounds).all() else bounds.tolist())
            if a["has_pose"]:
                pose = a["scan_pose"][row]
                entry["pose"] = None if np.isnan(pose).any() else pose.tolist()
            if a["has_geometry"]:
                entry["marker_geometry"] = [
                    dict(id=a["geometry_id"][g].item(), center=a["geometry_center"][g].tolist(),
                         side_px=a["geometry_side_px"][g].item())
                    for g in np.flatnonzero(a["geometry_row"] == row)]
            scan.append(entry)
        observations = [[] for _ in a["batch_ordinal"]]
        for row, marker, corners in zip(a["marker_batch"].tolist(), a["marker_id"].tolist(),
                                        a["marker_corners"].tolist()):
            observations[row].append(self.contract.MarkerObservation(
                refs[a["batch_ordinal"][row]], self.key.dictionary, marker,
                tuple(map(tuple, corners)), self.key.detector_fingerprint, "native-v1"))
        batches = tuple(
            (refs[ordinal], self.models.MarkerBatch(
                tuple(found), None if region[0] < 0 else tuple(region)))
            for ordinal, region, found in zip(
                a["batch_ordinal"].tolist(), a["batch_region"].tolist(), observations))
        return self.decoder.FirstPass(refs, tuple(scan)), batches

    def save(self, first_pass, batches, bank_ids):
        arrays = _pack(first_pass, batches, bank_ids)
        arrays.update({f"key_{name}": np.asarray(value) for name, value in asdict(self.key).items()})
        arrays["checksum"] = np.asarray(_checksum(arrays))
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.folder, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, **arrays)
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        # Bounded growth: only the newest results of one source are kept.
        stored = sorted(self.folder.glob(f"{self.prefix}-*.npz"),
                        key=lambda p: (p == self.path, p.stat().st_mtime_ns), reverse=True)
        for old in stored[KEEP_PER_SOURCE:]:
            old.unlink(missing_ok=True)

    def discard(self):
        with suppress(OSError):  # a file that stays is refused again the same way
            self.path.unlink(missing_ok=True)


def analyze_with_first_pass(store, analyze, markers, bank_ids, progress):
    """Run ``analyze(**first_pass_arguments)``, reusing or storing the first pass."""
    def say(message):
        progress(dict(stage="first_pass", video_id=store.key.video_id, message=message))

    initial = markers.entries()
    try:
        stored = store.load()
    except (FirstPassUnusable, OSError) as error:
        say(f"stored first-pass result not used: {error}")
        stored = None
    if stored is not None:
        first_pass, batches = stored
        markers.restore(batches)
        say("using stored first-pass result")
        try:
            return analyze(first_pass=first_pass)
        except store.decoder.FrameListMismatch as error:
            say(f"stored first-pass result not used: {error}")
            store.discard()
            markers.restore(initial)
    say("analysing video (first time only)")

    def keep(first_pass):
        try:
            store.save(first_pass, markers.entries(), bank_ids)
        except (OSError, ValueError) as error:
            say(f"first-pass result not stored: {error}")

    return analyze(on_first_pass=keep)
