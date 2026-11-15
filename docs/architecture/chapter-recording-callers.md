# Chapter recording caller inventory

This is the production-path audit accompanying [the design](virtual-camera-recordings.md).
Scope: Python app/posetrak and C++ src/include matches for video_frame, first_video_frame,
CAP_PROP_POS_FRAMES/POS_MSEC, VideoCapture, time_to_frame, actual_fps, FrameDecoder,
FrameReader, VideoFrames, iter_frames, frame_idx, get_timestamp and policy_video_id.
The 107 matching paths below are not 107 required rewrites. New schema/repository/source
modules and adjacent callers discovered during implementation must also be audited.
In particular db/detection_producers.py, sync/job.py, C++ core/sync_job.hpp, db/transfer_plan.py
and schema-documentation/drift-guard tests are additional mandatory integration points.

**Adapt** means the complete chapter-support delivery must change or route/guard the applicable path; it does not mean that work is already implemented.
**Carry/audit** means retain opaque identity or tracker-step semantics and verify boundaries;
do not blindly reinterpret every frame_idx as a camera ordinal. **Defer/refuse** means the
full workflow remains unsupported for the new recording policy and must reject at entry,
including shared widgets that otherwise offer a legacy per-file fallback. Existing single-file
and legacy data retain their semantics.

| Path | Scope and required treatment |
|---|---|
| `cpp/include/posetrak/core/camera.hpp` | Implemented: explicit recording selection, separate from policy_video_id; file-only diagnostic access refuses recording cameras. |
| `cpp/include/posetrak/core/observation.hpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/include/posetrak/db/result_writer.hpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/include/posetrak/db/session_reader.hpp` | Adapt: Expose typed recording owner and component-aware loading contract. |
| `cpp/include/posetrak/filters/update_result.hpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/include/posetrak/io/observation_loader.hpp` | Adapt: Document/check global-frame contract and component restrictions. |
| `cpp/include/posetrak/tracking/dot_assignment.hpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/include/posetrak/tracking/keypoint_window_choice.hpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/include/posetrak/tracking/multi_person_tracker.hpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/include/posetrak/tracking/tracker.hpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/core/camera.cpp` | Implemented: explicit file/recording owner; legacy timestamps and file serialization cannot reinterpret a recording. |
| `cpp/src/core/observation.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/db/result_writer.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/db/session_reader.cpp` | Implemented: validate parent/child sequence ownership once per job; all point types share the mapped camera-wide frame result and component window gate. |
| `cpp/src/db/sync_repository.cpp` | Implemented: explicit recording capability admission, immutable normalized manifest and selected proof validation. |
| `cpp/src/filters/ukf.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/io/observation_loader.cpp` | Adapt: Preserve owner-qualified global frame and mapped-window filtering. |
| `cpp/src/io/sync_loader.cpp` | Adapt: Admit only explicit supported format and requested component windows. |
| `cpp/src/tracking/dot_assignment.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/keypoint_choice_phase.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/keypoint_window_choice.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/multi_person_tracker.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/relative_observations.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/tracker.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `python/app/analysis/cpp_vs_python_comparison.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/mcp/tools/coverage.py` | Adapt admission guard: enable only qualified marker recording review; refuse deferred body/Cutie/pose/dot workflows before launching workers. |
| `python/app/mcp/tools/workflow.py` | Adapt admission guard: enable only qualified marker recording review; refuse deferred body/Cutie/pose/dot workflows before launching workers. |
| `python/app/pose/crop_editor.py` | Adapt: Carry recording binding through marker edit/save/reopen; body editor remains guarded. |
| `python/app/pose/cutie_init_panel.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/cutie_worker.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/db_cache.py` | Adapt: Qualify marker review observation/edit cache with immutable index space. |
| `python/app/pose/filmstrip_bar.py` | Adapt: Use recording ordinals for minimum marker review navigation; guard body-specific actions. |
| `python/app/pose/filmstrip_stitcher.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/finalise.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/frame_cache.py` | Adapt: Recording/index/global/view/crop keys and stale request protection. |
| `python/app/pose/frame_service.py` | Adapt: Replace FPS-derived recording seeks with exact resolver/native identity verification. |
| `python/app/pose/frame_view.py` | Adapt: Display identity-qualified frame replies; disable per-file OpenCV fallback for recording. |
| `python/app/pose/job_queue_runner.py` | Adapt admission guard: enable only qualified marker recording review; refuse deferred body/Cutie/pose/dot workflows before launching workers. |
| `python/app/pose/main.py` | Adapt admission guard: enable only qualified marker recording review; refuse deferred body/Cutie/pose/dot workflows before launching workers. |
| `python/app/pose/pose_worker.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/stitcher.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/stitcher_panel.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/timeline_status.py` | Adapt: Display supported components and unresolved boundary status. |
| `python/app/pose/wide_crop_cache.py` | Adapt: Adapt minimum marker review crops; guard full body crop production. |
| `python/app/setup/box_video.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/app/setup/db_context.py` | Adapt: Load recording-aware camera snapshot without collapsing chapters to one file. |
| `python/app/setup/extrinsics_solver.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/app/setup/frame_cache.py` | Adapt: Namespace recording image requests by owner/index/global frame/view. |
| `python/app/setup/intrinsics_calib_dialog.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/setup/led_sync.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/setup/multi_video_scrubber.py` | Adapt: Use per-camera recording addresses and supported inverse-clock queries. |
| `python/app/setup/page_extrinsics.py` | Adapt: Use owner-aware marker review source; full body workflow stays guarded. |
| `python/app/setup/page_sync.py` | Adapt: Expose supported components and boundary refusals; retain legacy workflow guard. |
| `python/app/setup/pair_scrubber.py` | Adapt: Use recording-aware service for minimum marker review path. |
| `python/app/setup/sync_solver.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/setup/video_probe.py` | Carry/audit: probe metadata remains chapter-local and is not continuity proof or camera-wide FPS addressing. |
| `python/app/setup/video_reader.py` | Legacy-only reader. Recording-bound object review routes to policy_video_reader.py before construction; no OpenCV/FPS seeking for recordings. |
| `python/app/setup/video_scrub_bar.py` | Adapt: Route recording requests through typed frame service; suppress raw file fallback. |
| `python/app/ui/content_panels.py` | Implemented for recording-bound object marker review: native seek/crop, shared clock, generation-qualified replies and camera-wide edits. Person/body/Cutie/mask views remain refused for this format. |
| `python/app/ui/hand_redetect_worker.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/analysis/native_source.py` | Adapt: Compose verified chapter indexes through the resolver; shared sequential/selected route. |
| `python/posetrak/analysis/native_video.py` | Adapt: Keep native decoding local; compose recording source without changing decoder identity. |
| `python/posetrak/analysis/optical_wand.py` | Adapt: Supply resolved chapter frames/markers to the sync-device producer; accept its qualified evidence without decoding the beacon. |
| `python/posetrak/calibration/fiducial_markers.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/calibration/marker_domain.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/calibration/rigid_marker_body.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/calibration/session_cameras.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/calibration/video_marker_body.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/cli/detect.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/cli/extrinsics_rig.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/cli/session.py` | Adapt admission only: preserve recording/sequence binding through session loading; refuse unadapted downstream workflows explicitly. |
| `python/posetrak/cli/video.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/db.py` | Adapt: Owner-managed transactional schema migration and typed repository access. |
| `python/posetrak/db/finalise_policy_markers.py` | Adapt: Map chapter/local detections to global camera ordinals and sequence binding. |
| `python/posetrak/db/import_pose_json.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/import_session_yaml.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/import_sync_json.py` | Defer/refuse: legacy anchor/FPS addressing is not a recording clock; reject the recording format before arithmetic or import. |
| `python/posetrak/db/load_session.py` | Adapt admission only: preserve recording/sequence binding through session loading; refuse unadapted downstream workflows explicitly. |
| `python/posetrak/db/object_marker_run.py` | Adapt: Create and validate recording marker-run binding before publication. |
| `python/posetrak/db/seg_revisions.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/sequence_dots.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/sync_repository.py` | Adapt: Load new explicit policy format, scoped records and immutable proofs. |
| `python/posetrak/db/time_maps.py` | Adapt: Add typed recording clock composition and boundary barriers; load once. |
| `python/posetrak/db/timed_observations.py` | Adapt: Resolve owner-qualified global frames through recording clock. |
| `python/posetrak/db/video_export.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/assign_run.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/backends.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/backends_rtmdet.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/box_sources.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/dot_tracklet.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/external_import.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/frame_readers.py` | Adapt: Provide resolver-backed exact reads for marker route; reject unsupported workflow fallback. |
| `python/posetrak/detection/frame_source.py` | Adapt: Add typed recording source and global stride; retain local producer addresses. |
| `python/posetrak/detection/hand_refinement.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/marker_pipeline.py` | Adapt: Use recording source for marker processing; preserve raw local keys. |
| `python/posetrak/detection/pipeline.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/policy_markers.py` | Implemented behind job admission guard: global stride, complete recording parent registration, unchanged chapter-local raw keys. |
| `python/posetrak/detection/proxy_cache.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/stale.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/export/bvh.py` | Carry/audit: exported tracking/output sample index is not a source-video seek address; preserve output semantics and reject any unadapted source-image lookup. |
| `python/posetrak/export/common.py` | Carry/audit: exported tracking/output sample index is not a source-video seek address; preserve output semantics and reject any unadapted source-image lookup. |
| `python/posetrak/export/gltf.py` | Carry/audit: exported tracking/output sample index is not a source-video seek address; preserve output semantics and reject any unadapted source-image lookup. |
| `python/posetrak/export/usd.py` | Carry/audit: exported tracking/output sample index is not a source-video seek address; preserve output semantics and reject any unadapted source-image lookup. |
| `python/posetrak/markers/tracklets.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/sync/legacy.py` | Defer/refuse: legacy anchor/FPS addressing is not a recording clock; reject the recording format before arithmetic or import. |
| `python/posetrak/sync/legacy_bundle.py` | Defer/refuse: legacy anchor/FPS addressing is not a recording clock; reject the recording format before arithmetic or import. |
| `python/posetrak/sync/table.py` | Defer/refuse: legacy anchor/FPS addressing is not a recording clock; reject the recording format before arithmetic or import. |

Implementation review must trace every enabled image reader back to RecordingIndex,
including caches and asynchronous replies. A capability guard must be exercised by tests,
not merely described in a docstring. Shared infrastructure adaptations do not release the
deferred workflows.


Recording binding modules (`db/recording_policy.py`, `sync/recording_clock.py`,
C++ `core/recording_clock.hpp` and `db/recording_policy.cpp`) own explicit
recording selection and child composition. The native reader keeps each native
child estimate, including its source address and unknown uncertainty. Parent
sequence bindings are validated against the detection run before observation
reads; unsupported edges reject a window spanning components. Single-chapter
cameras continue through the existing file binding route. Marker job admission
remains guarded until media review and database transfer gates are complete.

The existing object grid uses `app/setup/policy_video_reader.py` for recording
policies. `RecordingIndex` and `RecordingSource` supply exact native addresses
and images; the persisted sequence job supplies shared-time selection. Replies
carry a file/recording owner, index space, image transform, request serial,
reader generation and crop. Images are copied before the decoder advances.
Changed or missing media clears the displayed image and disables edits for
that request. Existing legacy and single-file policy view admission is unchanged.
