# Wand synchronization and extrinsics — architecture overview

> **Status: outline and map.** This page is the entry point; the pieces below are described
> in the linked notes. Data-flow figures, the extension notes and the performance section
> are completed before merge.

## Purpose

Recover per-camera clock models and camera poses from video of an LED/marker wand, store
them as immutable evidence, and let tracking use them without recomputation.

## Data flow

```text
video -> wand decoder (marker poses, LED phases) -> analysis candidate
      -> qualification record -> sync configuration (time maps, per-frame support)
      -> selection (explicit) -> sequences re-timed -> tracking run pinned to the configuration
video + configuration -> stop detection -> extrinsics candidate -> explicit apply
```

*Figure to be drawn: processes, files and database tables on each arrow.*

## Where each part lives

- Decoder, target and profile files: the `sync-device` repository (`wand_*` modules).
- Analysis, qualification, time maps, selection, binding: `python/posetrak/sync/` and
  `python/posetrak/analysis/`.
- Extrinsics: `python/posetrak/calibration/` (`wand_extrinsics`, `wand_ground_frame`,
  `video_marker_body`) and the setup dialog in `python/app/setup/`.
- C++: time-map reader and `--sync-config` in the tracker.

## Notes by topic

- Time-map format: [time-map-contract.md](time-map-contract.md), policy: [policy-time-maps.md](policy-time-maps.md).
- Predicted support: [predicted-time-support.md](predicted-time-support.md).
- Qualification and selection: [observed-wand-admission.md](observed-wand-admission.md).
- Ingestion hook: [wand-capture-ingestion.md](wand-capture-ingestion.md).
- Offline command: [offline-wand-demonstrator.md](offline-wand-demonstrator.md).
- Optical sync integration: [optical-sync-integration.md](optical-sync-integration.md).
- Extrinsics candidates: [wand-extrinsics-candidates.md](wand-extrinsics-candidates.md).
- Rationale and decisions: the wand design notes in `docs/roadmap/features/`
  (analysis contract, whole-take timing, predicted timing, sync binding, extrinsics, world frame).

## Invariants

- Tracking works from the session database alone; no external file is needed after storage.
- A finished ingestion and a capture import select a `ready` configuration when the capture has none selected;
  every other selection is explicit, and nothing replaces a selection automatically.
- Typed storage, no free-form JSON for data that code reads.
- Every claim is self-consistency only unless an independent reference exists; unknown
  physical uncertainty is stored as unknown, never as zero.
- A request that cannot be met is refused; thresholds are not relaxed to produce a result.
- Runs record the configuration they used; a trial's current configuration may change, past runs do not.

## Extending

*To be written:* adding a wand target or marker count, adding a device with different
readout behaviour, adding a stop-detection input, versioning rules for the time-map wire format.

## Performance

*To be written once measured:* decode cost per camera and per minute of video, where the
time goes, and the cache and reuse points (shared decode, window selection).
