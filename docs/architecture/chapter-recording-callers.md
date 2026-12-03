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
| `cpp/include/posetrak/db/session_reader.hpp` | Implemented: explicit sequence jobs carry file or recording producers, checked camera-wide ordinals and component-window admission. |
| `cpp/include/posetrak/filters/update_result.hpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/include/posetrak/io/observation_loader.hpp` | File-only OpenPose interface. Recording cameras refuse its per-file clock access; camera-wide database observations use SessionReader. |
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
| `cpp/src/io/observation_loader.cpp` | File-only OpenPose route; recording cameras reject per-file timing access. No chapter-local import is relabelled as a global observation. |
| `cpp/src/io/sync_loader.cpp` | File-only sync interface. Recording Camera serialization is refused; normalized recording policies load through SyncConfigRepository. |
| `cpp/src/tracking/dot_assignment.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/keypoint_choice_phase.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/keypoint_window_choice.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/multi_person_tracker.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/relative_observations.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `cpp/src/tracking/tracker.cpp` | Carry/audit: preserve observation global frame identity and checked integer bounds; tracker-step/output indices remain distinct. Ensure relative/history windows cannot cross unsupported components. |
| `python/app/analysis/cpp_vs_python_comparison.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/mcp/tools/coverage.py` | Carry/audit: tracker-step and sequence/camera/edit-frame reports preserve their existing opaque keys; they perform no native seek or FPS conversion. Body-labelled edit summaries are not the marker review UI. |
| `python/app/mcp/tools/workflow.py` | Carry metadata listing; person detection delegates to the existing guarded DetectionPipeline. No recording marker review or per-file clock fallback is added here. |
| `python/app/pose/crop_editor.py` | Deferred body editor. Recording object marker edits use ObjectCropGridWidget and its validated sequence job, not this per-file editor. |
| `python/app/pose/cutie_init_panel.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/cutie_worker.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/db_cache.py` | Carried and verified: observation/edit arrays retain sequence + camera + camera-wide ordinal keys under the validated immutable parent binding. Object review uses no legacy image cache. |
| `python/app/pose/filmstrip_bar.py` | Not used by recording object review; its existing slider is retained. Body filmstrip workflows remain deferred. |
| `python/app/pose/filmstrip_stitcher.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/finalise.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/frame_cache.py` | Not used by recording object review. Legacy per-file image-cache namespaces cannot receive recording IDs. |
| `python/app/pose/frame_service.py` | Not used by recording object review; policy_video_reader uses the shared exact resolver instead of FPS-derived seeks. |
| `python/app/pose/frame_view.py` | Deferred per-file pose preview; recording object views receive typed native replies in ObjectCropGridWidget. |
| `python/app/pose/job_queue_runner.py` | Deferred Cutie queue. Recording object review never constructs these per-file jobs; the legacy person-view entry remains guarded. |
| `python/app/pose/main.py` | Implemented marker worker route: explicit policy preflight and unique completed-camera progress. Deferred pose preview still loads legacy timing and cannot collapse a recording into one file. |
| `python/app/pose/pose_worker.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/stitcher.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/stitcher_panel.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/pose/timeline_status.py` | Deferred body timeline. Object review reports unsupported component windows before creating image readers. |
| `python/app/pose/wide_crop_cache.py` | Deferred body crop producer. Recording marker review copies exact native crops without this per-file cache. |
| `python/app/setup/box_video.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/app/setup/db_context.py` | Existing automatic selection remains legacy-only. Recording object review loads an explicit persisted sequence job instead of collapsing chapters through SyncTable. |
| `python/app/setup/extrinsics_solver.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/app/setup/frame_cache.py` | Not used by recording object review; typed uncached native requests preserve owner/index/view/crop identity. |
| `python/app/setup/intrinsics_calib_dialog.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/setup/led_sync.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/setup/multi_video_scrubber.py` | Deferred legacy scrubber. The minimum recording review path uses the existing object grid and exact policy reader. |
| `python/app/setup/page_extrinsics.py` | Deferred file/legacy extrinsics workflow; the delivered recording marker review is in the object grid. |
| `python/app/setup/page_sync.py` | Existing file analysis/legacy selection UI; recording policy authoring and a qualified join producer remain deferred. No join is inferred from local point fits. |
| `python/app/setup/pair_scrubber.py` | Deferred legacy pair scrubber; it is not constructed by recording object review. |
| `python/app/setup/sync_solver.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/app/setup/video_probe.py` | Carry/audit: probe metadata remains chapter-local and is not continuity proof or camera-wide FPS addressing. |
| `python/app/setup/video_reader.py` | Legacy-only reader. Recording-bound object review routes to policy_video_reader.py before construction; no OpenCV/FPS seeking for recordings. |
| `python/app/setup/video_scrub_bar.py` | Deferred file scrubber; recording object review selects frames through its bound clock and existing time slider. |
| `python/app/ui/content_panels.py` | Implemented for recording-bound object marker review: native seek/crop, shared clock, generation-qualified replies and camera-wide edits. Person/body/Cutie/mask views remain refused for this format. |
| `python/app/ui/hand_redetect_worker.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/analysis/native_source.py` | Implemented lower layer: exact source-qualified native identities, shared by RecordingSource and the object policy reader. |
| `python/posetrak/analysis/native_video.py` | Carried unchanged: local native decode identities and borrowed-image contract; recording composition does not rewrite PTS. |
| `python/posetrak/analysis/optical_wand.py` | File-local producer adapter. A qualified recording-boundary producer remains deferred; only explicit producer-owned evidence can qualify a join. |
| `python/posetrak/calibration/fiducial_markers.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/calibration/marker_domain.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/calibration/rigid_marker_body.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/calibration/session_cameras.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/calibration/video_marker_body.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/cli/detect.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/cli/extrinsics_rig.py` | Defer/refuse standalone video-calibration workflow until resolver-backed. Marker observation/DB calibration output may be consumed without reopening source files; no global ordinal passed to a local reader. |
| `python/posetrak/cli/session.py` | Carry metadata and session IDs; timing consumers delegate to their explicit repositories/loaders. Legacy observation/sync loaders refuse recording input rather than inventing a file clock. |
| `python/posetrak/cli/video.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/db.py` | Implemented: seven-table normalized recording schema and owner-managed transactional migration; no new migration is needed for binding writers. |
| `python/posetrak/db/finalise_policy_markers.py` | Implemented: atomic raw-local to camera-global mapping, immutable sequence parents and complete child verification. |
| `python/posetrak/db/import_pose_json.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/import_session_yaml.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/import_sync_json.py` | Defer/refuse: legacy anchor/FPS addressing is not a recording clock; reject the recording format before arithmetic or import. |
| `python/posetrak/db/load_session.py` | Carry 3D tracker-step results. Legacy Python sync/observation loaders explicitly refuse recording policies; recording marker observations use the native SessionReader route. |
| `python/posetrak/db/object_marker_run.py` | Carried: existing run row and raw local keys. Policy marker processing registers complete child and recording parent proofs before raw publication. |
| `python/posetrak/db/seg_revisions.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/sequence_dots.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/db/sync_repository.py` | Implemented: explicit recording format/capability admission with normalized immutable manifest and proof revalidation. |
| `python/posetrak/db/time_maps.py` | File-only child-clock codec retained. Recording composition is explicit in recording_policy.py and recording_clock.py; old configs keep their keys. |
| `python/posetrak/db/timed_observations.py` | Implemented recording job loads for validation/review. The body reader explicitly refuses recording-bound jobs; native marker reads use SessionReader. |
| `python/posetrak/db/video_export.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/assign_run.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/backends.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/backends_rtmdet.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/box_sources.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/dot_tracklet.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/external_import.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/frame_readers.py` | Routed around for recording markers: policy processing uses NativeSource. Per-file body/dot workflows are deferred. |
| `python/posetrak/detection/frame_source.py` | Routed around for recording markers: global stride and complete child indexes are owned by policy_markers. Local decoder addresses remain unchanged. |
| `python/posetrak/detection/hand_refinement.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/marker_pipeline.py` | Implemented: public recording marker jobs preflight complete normalized selection and qualified component windows; raw file-local proofs remain distinct. |
| `python/posetrak/detection/pipeline.py` | Defer/refuse: full body/pose/Cutie/mask/dot/import or legacy per-file workflow is outside this delivery. Reject recording-bound input at its entry; never reuse its local/FPS/cache frame interpretation. |
| `python/posetrak/detection/policy_markers.py` | Implemented: global stride, complete recording parent registration, unchanged chapter-local raw keys. |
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
cameras continue through the existing file binding route. Marker job admission requires a complete explicit recording policy and a window
inside one qualified component. Unsupported joins remain refused.

The existing object grid uses `app/setup/policy_video_reader.py` for recording
policies. `RecordingIndex` and `RecordingSource` supply exact native addresses
and images; the persisted sequence job supplies shared-time selection. Replies
carry a file/recording owner, index space, image transform, request serial,
reader generation and crop. Images are copied before the decoder advances.
Changed or missing media clears the displayed image and disables edits for
that request. Existing legacy and single-file policy view admission is unchanged.

Transfer explicitly admits recording policy capabilities in `db/transfer_plan.py`
and `db/trial_export.py`. Required recording parents, native children and selected
proof dependencies are copied and revalidated without opening media. Missing
membership, contradictory proof and skipped dependencies fail before destination
writes. Native segmentation file lookup explicitly refuses recording policies;
no first-child mapping is substituted. `sync/job.py` retains the existing
one-file-per-camera invariant; recording jobs compose qualified child clocks in
an explicit separate layer.
