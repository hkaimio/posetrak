# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Optional reusable wand decoder over host-owned native frames and ROI markers.

These per-video components do not publish captures, authenticate growing files or
select synchronization. A capture runner must own those transaction boundaries.
"""
from collections import OrderedDict
from fractions import Fraction
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import tempfile
import os

from .native_source import expected_frames
from .native_video import VideoFrames
from .wand_first_pass import FirstPassKey, FirstPassStore, analyze_with_first_pass, software_digest
from .decoder_configuration import DecoderConfiguration, require_decoder_configuration

CACHE_SCHEMA = "posetrak.wand-marker-cache.v2"


def _decoder_api():
    try:
        decoder = importlib.import_module("sync_device.wand_decoder")
        models = importlib.import_module("sync_device.wand_models")
        contract = importlib.import_module("sync_device.analysis_contract")
        if decoder.ALGORITHM != "rigid-wand-row-clock-v2":
            raise ValueError("Unsupported decoder algorithm")
        models.DecodeOptions(coverage_profile="stop-aware-v2")
        decoder.FirstPass, decoder.FrameListMismatch
        return decoder, models, contract
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        raise RuntimeError("Install a compatible sync-device package providing rigid-wand-row-clock-v2, "
                           "stop-aware-v2 and a reusable first pass") from error


def decoder_identity(decoder=None):
    """Which sync-device decoder produces a wand result, as the result records it.

    A bundle carries this in its ``result.json``, so the identity is covered by the bundle's
    artifact hashes. The source digest changes with any change to the decoder package's code,
    also between builds that report the same version.

    Args:
        decoder: The ``sync_device.wand_decoder`` module; None to import the installed one.

    Returns:
        ``package``, ``version`` (None when the distribution records none), ``algorithm`` and
        ``sources_sha256`` (SHA-256 over the name and bytes of each ``*.py`` file of the package).

    Raises:
        RuntimeError: If no compatible sync-device decoder is installed and *decoder* is None.
    """
    decoder = decoder or _decoder_api()[0]
    package = Path(decoder.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes())
    try:
        version = importlib.metadata.version("sync-device")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return dict(package=package.name, version=version, algorithm=decoder.ALGORITHM,
                sources_sha256=digest.hexdigest())


def decoder_reads_static():
    """Whether the installed sync-device decoder reads a target's ``static`` flag.

    Such a decoder holds a static target's LED positions through a hidden marker and
    decodes every frame, and echoes the flag in its result. An older one ignores the
    key, so its result's target would not equal a request that carries it.

    Returns:
        True when ``WandTarget`` has a ``static`` field.

    Raises:
        RuntimeError: If no compatible sync-device decoder is installed.
    """
    return "static" in _decoder_api()[1].WandTarget.__dataclass_fields__


class NativeWandFrames:
    """Translate exact native identities while borrowing images until advance.

    Each invocation owns one sequential decode. The decoder's complete scan
    supplies its ledger; a selected-window pass does not need an indexing pass.

    A *recorder* (:class:`~posetrak.analysis.video_index.PassRecorder`) keeps what
    the first complete pass shows of the file's frame list. *on_progress* receives
    the video id, the frames decoded and the frames the container states (0 if
    unknown) every 240 frames of a pass.
    """

    def __init__(self, paths, *, decoder_config=None, native_frames=None, cancelled=lambda: False,
                 recorder=None, on_progress=None):
        self.recorder, self.on_progress = recorder, on_progress
        self.paths = paths
        self.configuration = require_decoder_configuration(
            decoder_config if decoder_config is not None else DecoderConfiguration.for_machine())
        self.native_frames, self.cancelled = native_frames, cancelled
        self.metrics = dict(decoded=0, conversions=0, passes=0)

    def __call__(self, video):
        _, _, contract = _decoder_api()
        recorded = self.recorder.start() if self.recorder and not self.native_frames else None
        source = self.native_frames(video) if self.native_frames else VideoFrames(
            self.paths[video.video_id], video.video_id, decoder_config=self.configuration,
            metrics=self.metrics, cancelled=self.cancelled, on_packet=recorded)
        expected = expected_frames(self.paths[video.video_id]) if self.on_progress else 0
        iterator = iter(source)
        try:
            for done, frame in enumerate(iterator, 1):
                if self.cancelled():
                    raise InterruptedError("Native wand analysis cancelled")
                if recorded is not None:
                    self.recorder.key(frame)
                if self.on_progress and not done % 240:
                    self.on_progress(video.video_id, done, expected)
                # The clock model reads sensor rows through the rotation the request states.
                rotation = getattr(source, "rotation", None)  # known for a decoded file
                if rotation is not None and rotation != video.image_rotation_deg:
                    raise ValueError(f"Video {video.video_id}: the request states a rotation of "
                                     f"{video.image_rotation_deg} degrees, the file {rotation}")
                r = frame.reference
                ref = contract.FrameReference(r.video_id, r.ordinal, r.pts, Fraction(r.time_base),
                    r.width, r.height, r.pixel_format, r.pts_segment)
                yield contract.FrameInput(ref, frame.image)
            if recorded is not None:
                self.recorder.finish(source)
        finally:
            getattr(iterator, "close", lambda: None)()
            if recorded is not None:
                self.recorder.reset()


class NativeWandMarkers:
    """One worker's bounded cache; source, detector, transform and coverage are keys.

    Full-frame observations can answer an ROI request with full coverage. An ROI
    entry cannot answer a different ROI or a full-frame request. Duplicate IDs
    remain visible so the rigid-wand consumer can reject ambiguous detections.
    """

    def __init__(self, dictionary, video_id, source_sha256, *, cache_size=4096, max_bytes=16*1024*1024):
        import cv2
        _, _, self.contract = _decoder_api()
        if (not isinstance(source_sha256, str) or len(source_sha256) != 64
                or any(c not in "0123456789abcdef" for c in source_sha256)):
            raise ValueError("Source SHA256 required for marker cache")
        if not video_id or type(cache_size) is not int or cache_size < 1 or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("Positive marker cache limits and video identity required")
        if not hasattr(cv2.aruco, dictionary):
            raise ValueError("Unknown ArUco dictionary")
        self.cv2, self.dictionary, self.video_id, self.source_sha256 = cv2, dictionary, video_id, source_sha256
        self.fingerprint = self.contract.fingerprint(dict(opencv=cv2.__version__, dictionary=dictionary,
            settings="opencv-default-native-perimeter-v1", coverage="explicit-full-or-roi-v1"))
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))
        self.roi_detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))
        self.cache_size, self.max_bytes = cache_size, max_bytes
        self.cache, self.cache_bytes = OrderedDict(), 0
        self.calls, self.full_calls, self.roi_calls = 0, 0, 0

    def _key(self, ref, region):
        if ref.video_id != self.video_id:
            raise ValueError("Marker provider source/video mismatch")
        return self.source_sha256, self.fingerprint, "native-v1", ref, region

    def __call__(self, frame):
        return self._detect(frame, None)

    def for_region(self, frame, region):
        self._region(frame.reference, tuple(region))
        if self._key(frame.reference, None) in self.cache:
            return self._detect(frame, None)
        return self._detect(frame, tuple(region))

    @staticmethod
    def _region(ref, region):
        if region is not None:
            if len(region) != 4 or any(type(n) is not int for n in region):
                raise ValueError("Integer native ROI required")
            x, y, w, h = region
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > ref.width or y+h > ref.height:
                raise ValueError("Marker ROI outside native image")

    def _record(self, batch, ref):
        return dict(frame=[ref.video_id, ref.ordinal, ref.pts, str(ref.time_base), ref.width,
                          ref.height, ref.pixel_format, ref.pts_segment], region=batch.region,
                    markers=[dict(id=m.marker_id, corners=m.corners) for m in batch.observations])

    def _put(self, ref, batch):
        key = self._key(ref, batch.region)
        cost = len(json.dumps(self._record(batch, ref), allow_nan=False).encode("utf-8"))
        if cost > self.max_bytes:
            return
        if key in self.cache:
            self.cache_bytes -= self.cache.pop(key)[1]
        self.cache[key] = batch, cost
        self.cache_bytes += cost
        while len(self.cache) > self.cache_size or self.cache_bytes > self.max_bytes:
            self.cache_bytes -= self.cache.popitem(last=False)[1][1]

    def _detect(self, frame, region):
        import numpy as np
        from sync_device.wand_models import MarkerBatch
        ref = frame.reference
        self._region(ref, region)
        key = self._key(ref, region)
        if key not in self.cache:
            detector = self.detector if region is None else self.roi_detector
            origin = np.zeros(2) if region is None else np.array(region[:2])
            if region is not None:
                params = self.cv2.aruco.DetectorParameters()
                scale = max(ref.width, ref.height)/max(region[2:])
                params.minMarkerPerimeterRate *= scale
                params.maxMarkerPerimeterRate *= scale
                detector.setDetectorParameters(params)
            corners, ids, _ = detector.detectMarkers(self.cv2.cvtColor(frame.image.bgr(region), self.cv2.COLOR_BGR2GRAY))
            self.calls += 1
            self.full_calls += region is None
            self.roi_calls += region is not None
            observations = tuple(self.contract.MarkerObservation(ref, self.dictionary, int(mid),
                tuple(tuple(map(float, p)) for p in quad.reshape(4, 2)+origin), self.fingerprint, "native-v1")
                for mid, quad in zip([] if ids is None else ids.ravel(), corners))
            batch = MarkerBatch(observations, region)
            self._put(ref, batch)
            if key not in self.cache:
                return batch
        self.cache.move_to_end(key)
        return self.cache[key][0]

    def entries(self):
        """The cached detections as (frame reference, batch), least recently used first."""
        return tuple((key[3], batch) for key, (batch, _) in self.cache.items())

    def restore(self, entries):
        """Replace the cache with the result of an earlier ``entries`` call."""
        self.cache, self.cache_bytes = OrderedDict(), 0
        for ref, batch in entries:
            self._put(ref, batch)

    def _identity(self):
        return dict(schema=CACHE_SCHEMA, source_sha256=self.source_sha256, video_id=self.video_id,
                    dictionary=self.dictionary, detector_fingerprint=self.fingerprint,
                    image_transform="native-v1", coverage="native-full-or-roi-v1")

    def save(self, path):
        value = dict(self._identity(), entries=[self._record(batch, key[3]) for key, (batch, _) in self.cache.items()])
        data = json.dumps(value, allow_nan=False).encode("utf-8")
        while value["entries"] and len(data) > self.max_bytes:
            value["entries"].pop(0)
            data = json.dumps(value, allow_nan=False).encode("utf-8")
        if len(data) > self.max_bytes:
            raise ValueError("Serialized marker cache exceeds byte limit")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def load(self, path):
        import numpy as np
        from sync_device.wand_models import MarkerBatch
        path = Path(path)
        if path.stat().st_size > self.max_bytes:
            raise ValueError("Marker cache exceeds byte limit")
        with path.open("rb") as stream:
            data = stream.read(self.max_bytes+1)
        if len(data) > self.max_bytes:
            raise ValueError("Marker cache exceeds byte limit")
        value = json.loads(data)
        if any(value.get(k) != v for k, v in self._identity().items()):
            raise ValueError("Incompatible marker cache provenance/coverage")
        entries = value.get("entries")
        if not isinstance(entries, list) or len(entries) > self.cache_size:
            raise ValueError("Marker cache exceeds entry limit")
        loaded, seen = [], set()
        for row in entries:
            values = row["frame"]
            if len(values) != 8 or values[0] != self.video_id:
                raise ValueError("Marker cache source mismatch")
            ref = self.contract.FrameReference(*values[:3], Fraction(values[3]), *values[4:])
            region = None if row["region"] is None else tuple(row["region"])
            self._region(ref, region)
            key = self._key(ref, region)
            if key in seen:
                raise ValueError("Duplicate marker cache coverage entry")
            seen.add(key)
            observations = []
            for marker in row["markers"]:
                q = np.asarray(marker["corners"], dtype=float)
                if q.shape != (4, 2) or not np.isfinite(q).all() or (q < 0).any() or (q[:, 0] >= ref.width).any() or (q[:, 1] >= ref.height).any():
                    raise ValueError("Invalid native cached marker corners")
                if region is not None:
                    x, y, w, h = region
                    if (q[:,0]<x).any() or (q[:,1]<y).any() or (q[:,0]>=x+w).any() or (q[:,1]>=y+h).any():
                        raise ValueError("Cached marker outside searched ROI")
                observations.append(self.contract.MarkerObservation(ref, self.dictionary, marker["id"],
                    tuple(tuple(map(float, p)) for p in q), self.fingerprint, "native-v1"))
            loaded.append((ref, MarkerBatch(tuple(observations), region)))
        self.cache, self.cache_bytes = OrderedDict(), 0
        for ref, batch in loaded:
            self._put(ref, batch)


def analyze_reusable_wand_video(video, target, frames, markers, *, options=None,
                                cancelled=lambda: False, progress=lambda event: None, observation_sink=None,
                                first_pass_dir=None, clear_of=()):
    """Analyze one host-owned chapter; caller owns source authentication/publication.

    With ``first_pass_dir`` the first pass is reused from, or stored in, that
    directory. The caller must then have verified ``source_sha256`` against the
    whole file. ``clear_of`` lists (start, end) in file seconds not to fit the clock in.
    """
    decoder, models, contract = _decoder_api()
    if isinstance(markers, NativeWandMarkers) and (
            markers.video_id != video["video_id"] or markers.source_sha256 != video["source_sha256"]
            or markers.dictionary != target["dictionary"]):
        raise ValueError("Marker provider source/dictionary differs from the analyzed video")
    spec = models.VideoSpec(video["video_id"], video["camera_id"], video["source_sha256"],
                            models.CameraModel.from_dict(video["camera_model"]), video.get("chapter_index", 0),
                            image_rotation_deg=video.get("image_rotation_deg", 0))
    wand = models.WandTarget.from_dict(target)
    options = models.DecodeOptions(**(options or {}))

    def analyze(**first_pass):
        return decoder.analyze_video(spec, wand, frames, markers,
            options=options, detector_fingerprint=markers.fingerprint,
            cancelled=cancelled, progress=progress, observation_sink=observation_sink,
            native_ranges=video.get("refinement_native_ranges"),
            **(dict(clear_of=clear_of) if clear_of else {}), **first_pass)

    if first_pass_dir is None:
        return analyze()
    key = FirstPassKey(
        source_sha256=spec.source_sha256, video_id=spec.video_id, dictionary=wand.dictionary,
        detector_fingerprint=markers.fingerprint, target_sha256=wand.fingerprint,
        camera=contract.fingerprint(spec.camera.to_dict()),
        options=contract.fingerprint(options.to_dict()),
        algorithm=decoder.ALGORITHM, software=software_digest(decoder))
    store = FirstPassStore(first_pass_dir, key, decoder=decoder, models=models, contract=contract)
    return analyze_with_first_pass(store, analyze, markers, [bank[0] for bank in wand.banks], progress)
