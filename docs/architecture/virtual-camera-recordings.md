# Virtual camera recordings and verified chapter boundaries

Status: proposal for review. No chapter route is enabled by this document.

## Decision and scope

Use a persisted virtual camera recording (option C): keep original chapter files,
map their actual decoded frames into a camera-wide ordinal space, and retain each
chapter's native ledger and clock domains. This avoids capture-sized remux copies
while preserving the existing camera/frame observation key shape. It requires
reader changes; concatenating integers is not evidence of continuous capture.

Option A (remux) is a fallback only if C fails the required gates. It adds storage
and IO and cannot manufacture missing continuity evidence. Option B (video-addressed
observation keys) remains a larger alternative if a camera-wide ordinal becomes
insufficient; it requires a wider persistence and consumer migration.

This delivery covers marker-based detection/finalisation, synchronization, native
tracking and the minimum image-review path needed to seek, crop, edit and reopen
chapter-spanning marker observations. Full body, Cutie, pose, hand, mask and legacy
workflow integration remains deferred and must reject recording policies clearly.
The [caller inventory](chapter-recording-callers.md) assigns each audited path.

## Available material and capture addendum

A read-only inventory of the dated material directories under D:/mocap, its videot,
calib and fiducial-markers directories, and D:/tmp/apa102-test found 340 media files.
There were no same-directory original GoPro filename chapter groups and no
multi-file camera/capture groups in the six inspected databases. There are 61
media files under apa102-test and seven in the earlier sync-tests directory.
Several large renamed files exist; neither size nor renamed filenames establish
an original chapter join. No real join with a continuously running beacon was
confirmed, nor a confirmed raw join without it. This is an inventory of those
roots, not a claim about other machines or storage.

Existing native-marker fixtures render lossless FFV1 images with independent frame
identities, VFR, missing render samples and duplicate native PTS. They do not yet
encode multiple chapters. The producer rejection test adds a second database video
row, not a real decoded join. Camera-control mock clips and long synthetic ledgers
also do not demonstrate chapter continuity.

Add a real qualification capture to the protocol:

1. Use at least three cameras. Preserve original card filenames, order, mode,
   source hashes and a chapter manifest. Record through an automatic file split;
   stopping and restarting the camera is a different experiment. Do not remux or
   re-encode originals. Split limits depend on camera/mode and must be observed.
2. Keep the wand and reference camera stable and visible across the target join.
   Run one logged emission epoch with the same coarse/fine profile and seed on both
   sides. Do not restart the beacon at the join. Retain firmware logs and camera
   settings, including exposure and stabilization/crop mode.
3. Aim for 20–30 seconds of usable beacon signal on either side, with at least
   ten seconds initially planned for each cold-lock window. Duration alone never
   grants acceptance: ambiguity and uncertainty gates still apply. A finite
   firmware run may need to start near the predicted split, or a separately
   prepared longer emission mode may be needed. Existing firmware is not assumed
   to support indefinite emission.
4. Include a stable-mode positive capture and occlusion/long-exposure cases.
   Create dropped/reordered/replaced negatives from copies; retain raw originals.
   If the available signal cannot resolve one missing frame, retain an unsupported
   boundary. A new capture is needed for real qualification, not for this design.

## Identities and proposed schema

All new records below are immutable. Paths remain relocatable locators in
capture_videos; media ingestion/relink verifies source identity explicitly. DB-only
tracking never opens or hashes media. Recording identity includes ordered source
membership and native image identity, excluding paths, decode thread settings,
verification attempts and clock fits. Changing membership/order creates a new
recording and index space; no old run, sequence or edit is reinterpreted.

Proposed columns are listed below. IDs are text content-qualified identities;
ordinals/counts are checked signed 64-bit integers. Ranges are zero-based,
half-open. Every column receives an SQL comment and schema-documentation coverage
when implemented. Composite foreign keys enforce scope, not merely existence.

| Table | Columns and meaning |
|---|---|
| camera_recordings | id (versioned manifest digest), capture_id (capture FK), camera_instance_id (registry identity), identity_version (canonical digest format), manifest_digest (ordered immutable source description) |
| recording_index_spaces | id (versioned map digest), recording_id (FK), format_version (mapping contract), frame_count (retained frames), map_digest (canonical segments) |
| recording_chapters | id (occurrence identity), recording_id (FK), position (unique order), source_video_id (capture_videos FK), source_sha256 (verified bytes), ledger_id (native ledger FK), stream_index (selected stream), transform_id and coordinate_domain (image view), width and height (decoded dimensions), native_frame_count (complete ledger count), local_first and local_end (retained native range) |
| recording_pts_domains | id, chapter_id (FK), position (span order), native_pts_segment (original domain label), local_first/local_end (span), time_base_num/time_base_den (exact rational), first_pts/last_pts (native endpoints) |
| recording_segments | index_space_id (FK), position (map order), chapter_id and pts_domain_id (scoped FKs), global_first/global_end (camera range), local_first/local_end (equal-length chapter range) |
| recording_boundary_verifications | id (immutable proof digest), recording_id, left_chapter_id/right_chapter_id (adjacent scoped FKs), status (supported/unsupported), evidence_kind, reason_code, verifier_version, profile_version, reference_key, emission_epoch_key, delta_lower/delta_upper (nullable time bounds), missing_min/missing_max (nullable count bounds), uncertainty_kind (known/unknown including systematic terms), evidence_digest |
| recording_boundary_samples | verification_id (FK), position, side, chapter_id/ledger_id (scoped FKs), local_ordinal, reference_key/emission_epoch_key, bank_id, time_lower/time_upper (nullable optical bounds), uncertainty_kind, coarse_score/fine_score (nullable diagnostics), measurement_digest |
| recording_boundary_hypotheses | verification_id (FK), hypothesis_code (contiguous/missing/overlap/cadence alternative), feasible, delta_lower/delta_upper (nullable), missing_min/missing_max (nullable), score (nullable), reason_code |
| sync_recording_policies | sync_config_id (FK), camera_instance_id, recording_id/index_space_id (scoped FKs), format_version (recording policy contract) |
| sync_recording_boundaries | sync_config_id, recording_id, left_chapter_id/right_chapter_id, verification_id (scoped proof FK selected by this policy) |
| detection_recording_spaces | detection_run_id (FK), camera_instance_id, recording_id/index_space_id (scoped FKs), verification_digest (producer binding) |
| sync_recording_spaces | sequence_id (FK), camera_instance_id, recording_id/index_space_id (scoped FKs), verification_digest (finalized observation binding) |

Initially chapters retain complete files [0,n); job windows do not renumber frames.
Segments partition [0,N) densely and reversibly, with equal global/local lengths,
no duplicate source occurrence, gaps, overlapping segments or integer overflow.
PTS spans may reset between chapters and remain chapter-qualified. A global
ordinal denotes a retained image, never a synthetic missing frame or global PTS.
Reject counts beyond narrower downstream integer limits until those consumers
are explicitly widened; never truncate an int64 address into an int frame field.

Proof status does not participate in image index identity. New evidence creates a
new verification and policy selection, preserving previous decisions. Critical
relationships/statuses live in normalized columns; versioned diagnostic payloads
may be stored as JSON but are validated once into typed runtime values. Unknown
uncertainty and missing-count bounds remain unknown, never zero.

Raw detections remain chapter/local in detection_keypoints and
`detection_video_spaces`. A parent detection_recording_spaces composes the child
producers; there is no fake capture_videos row or synthetic source SHA. Finalisation
resolves local addresses into camera ordinals for pose_observations/edits and
binds the sequence through sync_recording_spaces. Child sync_observation_spaces
retain source proofs but are not mistaken for independent camera bindings. Old
file-bound runs keep their old integer semantics. New recording formats must be
explicitly discriminated from policy-time-map-v1; proposed format is
policy-recording-map-v1 with required camera-recordings-v1/boundary-support-v1
capabilities. Older readers and deferred workflows fail closed.

Existing native ledgers, per-file clock models and policy intervals remain the
source of chapter timing. New recording policy rows compose them rather than
flattening/resetting their domains. A recording binding is unique per camera/job;
relaxing the current uniqueness check into first-file-wins is prohibited.

Migration belongs in the migration owner's transaction after schema 76, with the
next version reserved there. No helper commits or nested executescript transaction.
Add every table/column to DOCUMENTED_TABLES, SQL documentation, the transfer
CHILDREN/FK and soft-registry closure classifications and the schema drift guard.
Transfer must validate ordered membership, map/proof digests, scoped references,
child ledgers and all producer/sequence bindings. Mutation tests add an unclassified
table, column or reference and require guard failure; incomplete/conflicting copy
plans roll back. IDs hidden in diagnostic JSON cannot substitute for closure edges.

## One typed resolver and clock interface

Python frozen values and matching C++ types:

- RecordingSnapshot/RecordingIndex: immutable manifest, segment map and typed
  selected proofs loaded once per job/session configuration.
- CameraFrameAddress(recording_id, index_space_id, ordinal).
- ChapterFrameAddress(chapter_id, source_video_id, ledger_id, local_ordinal,
  native_pts, rational_time_base, pts_segment, transform_id).
- locate(CameraFrameAddress) -> ChapterFrameAddress;
  camera_address(ChapterFrameAddress, RecordingIndex) -> CameraFrameAddress;
  split_range([first,end)) -> ordered ChapterSlices;
  boundary(left_address,right_address) -> BoundaryDecision.
- RecordingClock.time_for_frame(global_ordinal) resolves a child BoundFrameClock;
  frame_at_time searches qualified components and refuses ambiguity. C++ uses an
  explicit file/recording clock variant instead of overloading policy_video_id.

Lookup is binary search over segments; no per-frame JSON parsing, source scanning
or media IO. Both directions check owner, view, range and ledger identity. Golden
vectors cover identical Python/C++ digest serialization and decisions.

RecordingSource uses the same resolver for sequential and selected decode, opening
NativeSource per chapter. Complete index verification and source checks precede a
canonical producer run. The accepted bounded software decoder configuration is
preserved. Global stride is applied to camera ordinals, not restarted per chapter.
Random review seeks may use indexed native seeking only if decoded identity is
verified; exact sequential fallback is acceptable. FPS arithmetic is not a fallback.

Raw producer writes remain local; finalisation performs the inverse mapping once
for each frame. All observation types in SessionReader use the same recording
clock. Frame caches/review requests include recording ID, index-space ID, global
ordinal, transform and crop rectangle; asynchronous replies also include request
serial so stale images cannot appear under a newer address. Existing local caches
remain local only behind the resolver. Saved edits retain the recording binding.

app/pose/frame_service.py currently derives indices using average FPS even though
it uses PyAV. frame_view.py, frame_cache.py and setup/video_reader.py also have
per-file seek paths. The marker-review route must bypass that arithmetic and
route the shared services, frame view, crop and scrub widgets through the typed
resolver. Disable/refuse any unadapted fallback. Missing media reports image
unavailable; persisted timing, observations, calibration and tracking still work.
This does not imply full pose/Cutie workflow support.

## Boundary evidence and admission

Evaluate each join using native PTS/stream metadata, declared source order and
actual last/first decoded images, plus independent optical timing evidence.
Metadata and image similarity corroborate; neither plausible FPS nor identical
static images proves no missing frame. Resetting PTS never licenses an invented
chapter offset.

Decode the actual boundary-adjacent frames at native cadence, including the last
retained left and first retained right frame; a sparse marker-detection stride is
insufficient. Cold-lock both sides independently to the same emission epoch and
reference, with coarse unwrapping, fine phase and exposure integration. Do not
force their offsets to agree. Include exposure, rolling-shutter/reference-location
changes, correlations and unknown systematic errors. A good residual alone can
hide a missing frame.

For endpoint bounds L and R, derive a conservative joint delta interval (simple
independent bounds give [Rlo-Lhi,Rhi-Llo]; correlated fits require their actual
joint uncertainty). Test H0, exactly one or more missing samples, overlap/reorder
and cadence alternatives against a validated cadence profile. Support requires
uniquely feasible H0, compatible native evidence and qualified optical evidence.
If H0 and a one-frame-loss hypothesis both fit, the join is unsupported. No beacon,
occlusion, periodic ambiguity or unbounded systematic error cannot become support.
Unknown VFR schedules/cadence changes similarly remain unsupported unless an
independently validated schedule distinguishes the hypotheses. Do not derive that
schedule from nominal FPS to make the test pass.

An optically demonstrated missing frame is still an unsupported *bridge*, with
known_missing_sample and bounded gap evidence retained. Camera ordinals remain
dense over actual retained frames, and the measured gap is not compressed.

Clock fits stay within native domains. Unsupported edges split qualified
components; interpolation/extrapolation flags cannot cross them. Individual frames
on either side may retain independently supported timing. Initial marker/tracker
job windows traversing an unsupported edge are refused early, with camera, edge,
reason and usable component ranges; offer separate component windows instead.
Inverse lookup never chooses the first of overlapping/ambiguous chapter times.
Ordinal image browsing may cross an unsupported edge with a warning, but shared
time scrubbing cannot invent a frame inside an unknown gap. Python and C++ consume
the same persisted proof selection and conformance vectors.

The existing chapter-job rejection remains until *all* generated pipeline,
DB-independence and image-review gates pass. Resolver completion alone does not
flip it. Then admit recording-bound jobs with supported requested components;
retain explicit capability refusals for deferred workflows and unsupported joins.

## Generated fixture and release gates

Use at least three cameras and two or three actual encoded chapters. Render an
independent frame barcode/corner pattern and known 3D trajectory, plus the optical
beacon. Encode FFV1 truth and a long-GOP variant to exercise random access; inspect
the decoded PTS/order/identities, not just encoder inputs. Fixture truth is an
assertion oracle, never evidence handed to the continuity classifier.

| Case | Required assertions |
|---|---|
| Contiguous, strong beacon | H0 uniquely supported; decode/detect/finalise/clock/tracker pipeline succeeds; N-1/N round-trip to correct chapter/local images |
| Same truth, no beacon or join occlusion | Unsupported optical bridge despite plausible native cadence; useful single-component timing survives |
| Drop last-left or first-right frame | Unique missing hypothesis when resolvable; bridge unsupported, no synthetic frame or compressed gap; otherwise explicitly unresolved |
| Right PTS reset/nonzero origin | Distinct native domains and exact local identities; only independent optical evidence may qualify continuity |
| Overlap/duplicate/reorder | Ambiguity refused; reordered membership creates new recording/index, cannot rebind existing observations |
| VFR and cadence change | Known validated schedule may support unique H0; unknown schedule/change unsupported; FPS never creates addresses |
| Missing/replaced chapter | Admission/index verification fails, including same-count replacement; after admission hidden media affects images only |
| View/dimension/stream mismatch | Explicit incompatible-view refusal; no accidental intrinsics reuse |
| Long exposure, phase alias, unknown bias | Unsupported whenever one lost frame remains feasible; unknown uncertainty preserved |
| Cancellation/failure | No successful partial index/producer/policy/finalisation; retry uses fresh attempt and restores resources |

Exercise every global/local segment endpoint and out-of-range/owner mismatch in
both languages. Run native duplicate-PTS cases and reversal/selected-vs-sequential
parity, global stride, transfer round trips and closure mutation negatives.

DB-only gate: persist the complete multi-camera run, hide every source file, launch
a fresh process and compare timing decisions, frame identities and new tracker
results to the media-present baseline (numeric tolerance 1e-9 where appropriate).
No hidden media access or replacement-media validation may be necessary.

Separate media-present review gate: actual shared GUI services must seek N-1, N,
N+1, random and backwards; crop, edit, save and reopen across the join. Assert
barcode/corner image identity and retained global owner/index key. Exercise stale
asynchronous replies, cache namespace mismatch, absent media and changed-source
errors. Testing a resolver helper without the review signal/image path is not
this gate. Full body workflow controls remain clearly disabled.

Measure decode wall time and frame counts with default bounded decoder settings,
record source/ledger/map hashes, and separate software fixture success from real
GoPro join qualification. Real qualification remains pending the capture above.

## Proposed cohesive commits after approval

Each commit runs the full Python suite and all native Meson tests without tag
filters; retain the admission guard until the final gates. Estimates are review
planning ranges, not targets or authorization to expand scope.

1. Schema, immutable recording repository and closure/drift-guard tests (about
   400–700 source lines, 400–700 test lines).
2. Typed Python/C++ resolver and parity vectors (400–700 source, 400–600 tests).
3. Generated chapter media and recording source composition, selected/sequential
   parity and cancellation (300–600 source, 600–900 tests).
4. Boundary evidence persistence/classification and hypothesis negatives
   (400–700 source, 500–900 tests). Leave unverifiable cases unsupported.
5. Producer/finaliser and Python/C++ clock bindings, component window admission
   (500–900 source, 500–800 tests). No raw/global key overloading.
6. Minimal shared marker review/crop/cache/edit path and reopen integration tests
   (500–900 source, 500–800 tests); deferred workflow capability refusals included.
7. End-to-end database/media review gates, default-decoder measurements and only
   then enable qualified recording jobs (100–300 source, 400–700 tests).

Expected total: roughly 2.6–4.8k source and 3.3–5.4k test lines across seven commits.
Split a commit further if review cohesion requires it. Discovery of a wider schema
or GUI dependency should return to review rather than silently enabling a legacy
fallback. No implementation is included in this checkpoint.
