# Native marker decode performance

## Scope and invariant

The implemented producer uses bounded software threading and the completed two-pass
verification lifecycle. The alternative decode architectures below are not
implemented. Source-qualified native
presentation ordinals, integer PTS with exact rational time bases and reset domains,
full source SHA-256, image coordinates and immutable producer ownership remain the
contract. Faster decoding must not turn nominal FPS, packet number or a successful
seek into a frame identity. The generated-video and source-replacement gates must
continue to pass unchanged.

The current source scans and decodes the entire file to complete the index, hashes
before/after that scan, then hashes again and decodes sequentially to the last
requested frame for marker detection. The selected pass compares actual frame
identities against the completed index. Lazy BGR conversion runs only on sampled
frames. The reference measurements use slice threading with four codec threads.
The implemented default allows frame threading under a shared codec/OpenCV budget.

## Measurement method

Measure files serially in fresh processes with no simultaneous benchmark or test
suite. Use the installed PyAV/libavcodec implementation, not a separate FFmpeg CLI
build for timing. Record full-file decode-only wall time including open, demux,
decoder drain and CPU-memory delivery; separately accumulate packet demux/decode
calls. Measure hashing and a demux-only packet scan. In a separate analysis pass,
measure full-resolution BGR conversion and the actual ArUco detector every sixth
native ordinal. Detection includes BGR-to-gray conversion. Evidence hashing and
Python identity bookkeeping are reported separately from projected pipeline cost.
Codec frame threads can run while the caller converts/detects an earlier image.
Consequently, decode-call wait time during analysis is not decoder CPU time and
cannot be added to a separate decode-only wall time as if the stages were serial.
Use the measured combined analysis-pass wall time for a one-pass estimate.

Hardware trials disable software fallback and assert hardware activation. Their
decode time includes transfer to host memory, since the current detector consumes
CPU arrays. This is not an on-device decode throughput claim. Preserve all decoded
identities and compare full sequences across modes, plus corner blobs against the
accepted software baseline. Decoder threading and hardware are qualification
variables, not permission to change coordinate/range conversion or corner bytes.

Measurements use a Ryzen 9 9900X3D (12 cores/24 logical processors), about 64 GB RAM,
RTX 4080 SUPER, Windows 11 and NVMe storage. Software is Python 3.13.14, PyAV 17.0.0,
libavcodec 62.11.100, libavformat 62.3.100, libswscale 9.1.100. The installed codec
library exposes CUDA and D3D11VA; support is established by full-file execution,
not by device enumeration alone. Full-file measurements and estimates follow below.

## Full-file measurements and cost model

All three files are MP4 (`mp41`) with HEVC Main, 3840 x 2160, 8-bit
`yuvj420p` software output, average rate 120000/1001 and integer time base
1/120000. The source bit rates are about 59.45/73.90/74.00 Mbit/s. Decoded
images contain I/P pictures and no B-frames; packet PTS are unique/increasing in
these files. This does not qualify B-frame, edit-list or duplicate/reset-PTS cases.

| Camera view | Actual frames | Slice4 decode s / fps | AUTO12 decode s / fps | CUDA to CPU s / fps | D3D11VA to CPU s / fps |
|---|---:|---:|---:|---:|---:|
| gopro11_mini_01 | 11486 | 252.437 / 45.50 | 31.813 / 361.04 | 51.700 / 222.16 | 126.350 / 90.91 |
| gopro13_01 | 11953 | 358.710 / 33.32 | 48.040 / 248.81 | 59.109 / 202.22 | 117.296 / 101.90 |
| gopro13_03 | 12104 | 321.424 / 37.66 | 50.073 / 241.73 | 58.682 / 206.26 | 129.436 / 93.51 |

All four configurations reproduced all 35,543 admitted native identities exactly.
Software AUTO12 also reproduced all 5,926 sampled corner blobs byte-for-byte
against the accepted marker baseline. Hardware is verified active with software
fallback disabled, but its CPU output is NV12 and pixel/range/corner equivalence
has not been qualified. A different format is not itself proof of a pixel error;
identity equality alone is insufficient to accept its marker output. CUDA uses the
NVIDIA device; the D3D11VA trial uses the default adapter and does not independently
identify that adapter. Hardware decode-only numbers include host delivery.

The full-file software candidate is faster than both tested hardware paths here.
No hardware dependency follows from this result. These are one serial full-file
trial per configuration, not a statistical distribution or an optimal-thread-count
study. Source hashing and packet scanning before decode warm the filesystem cache;
no cold-cache eviction was attempted. Background desktop/services remain present,
but no other benchmark, decode, tracking or test workload was running.

| Camera | Hash before/after s | Packet scan s | Slice4 decode-only s | Slice4 analysis decode calls s | BGR s | ArUco s | Analysis wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| gopro11_mini_01 | 0.319 / 0.338 | 0.106 | 252.437 | 296.469 | 7.745 | 57.402 | 364.912 |
| gopro13_01 | 0.480 / 0.468 | 0.155 | 358.710 | 325.791 | 7.859 | 43.235 | 380.338 |
| gopro13_03 | 0.454 / 0.464 | 0.148 | 321.424 | 317.252 | 7.901 | 42.484 | 371.060 |

Hash calls and the separate packet scan exclude image decode. Analysis stages are
measured under the actual slice4 configuration; ArUco includes BGR-to-gray. The
analysis wall includes demux, identity bookkeeping and about 0.6 s per camera of
additional evidence hashing. It is not the sum of independent pure decode and
detector wall times. Stage attribution uses caller elapsed time, not thread CPU
accounting. All slice4 analysis identities/corner blobs match the admitted baseline
and AUTO12; all 149 sampled full-BGR image hashes also match between software modes.

A packet/keyframe calculation reaches every GOP at stride six. With independently
verified recovery points, the optimistic union of reference-decode windows still
covers about **95.86%** of frames (11,010 / 11,458 / 11,603 respectively).
Keyframe packets are 120 frames apart; Mini has additional non-key I pictures,
which must not be promoted to seek anchors from picture type alone. This count
does not prove correct seeking, closed GOPs, or a general packet-to-frame mapping.

The following are **component-based estimates for the three-file marker stage**,
not an implemented optimized pipeline measurement or tracker/runtime promise.
Let D be decode-only wall time, A the measured combined analysis-pass wall, and h
one measured source-hash call. The implemented two-pass shape costs D + A + 3h;
a fresh one-pass shape costs A + 2h plus unmeasured spool/publication overhead.
Keep the native index, transform checks, identity comparison and storage overhead
when verifying implementation. The diagnostic demux-only scan is not an extra
production pass. Internal codec/detector overlap is already present in A.

| Camera | Reference two-pass slice4 s | Recommended two-pass AUTO12 s | Single-pass slice4 s | Single-pass AUTO12 s |
|---|---:|---:|---:|---:|
| gopro11_mini_01 | 618.3 | 98.0 | 365.6 | 65.9 |
| gopro13_01 | 740.5 | 115.3 | 381.3 | 66.8 |
| gopro13_03 | 693.9 | 117.9 | 372.0 | 67.4 |
| Total | 2052.7 | 331.2 | 1118.8 | 200.1 |

The recommendation is about **5.52 min** serial versus a reference
**34.21 min**; a one-pass AUTO12 producer could approach
**3.33 min** before its additional lifecycle costs. Removing a
pass without changing the codec configuration still leaves about 18.65 min.
The dominant gain is the measured codec configuration, not removal of hash reads.

| Option | Expected effect on this corpus | What remains unproven |
|---|---|---|
| Single pass | Per-camera estimates above; AUTO12 total about 3.33 min, slice4 about 18.65 min | Provisional completion/spool/publication implementation, all late-tail failures, production/tracker equality |
| Packet ledger / selected GOPs | A packet-only replacement is not admitted. Exact AUTO12 fallback stays near 5.52 min. Once complete verified anchors exist, skipping 4.14% of reference decode has an optimistic aggregate decode-only saving of about 5.4 s before seek overhead; analysis may hide that entire saving | Complete decoded index from packets, recovery anchors, edit-list/reordering/duplicate-PTS behavior |
| Hash overlap | Retaining present checks gives the same ~5.52 min. Even eliminating all three hash calls would save at most 3.78 s total; immutable-snapshot cost is not included | Equal bytes seen by concurrent readers of a mutable source; no safe replacement of post-decode verification |
| Three parallel cameras | Ideal unlimited-resource bound is the slowest recommended camera, 117.9 s (~1.96 min). Serial is 5.52 min; real bounded-worker time is unmeasured and can worsen with contention | Shared codec/OpenCV thread budget, memory/transfer limits, cancellation and deterministic all-source publication |
| Parallel GOPs | No defensible point estimate before anchor/stitch qualification. Even ideal unlimited decode workers leave about 181.0 s (~3.02 min) of serial conversion/detection across the files, plus hashing/index/stitch costs. Exact serial fallback is ~5.52 min | Closed recovery points, reference preroll, boundary drain/stitch identity, duplicate/reset PTS, actual resource scaling |

These bounds compare options; they are not measurements of concurrent workers.
The implemented two-pass configuration retains the existing admission/publication
behavior. The reference benchmark used 24 OpenCV threads during analysis; the
implemented workstation budget uses 12. Component projections are not a substitute
for the measured production result below.


## Options and contract effects

### One sequential decode with provisional sampled results

Decode the entire source once in presentation order, building the actual native
ledger while synchronously handing sampled borrowed images to the detector. A
known admitted policy ledger permits an independent comparison of every arriving
identity to its expected ordinal/PTS/domain/view; a newly constructed prefix by
itself is only a record of what has arrived, not independent verification. Reject
a mismatching prefix immediately, then compare the full completed sequence at EOF.
Decoder drain is part of completion, including delayed B-frames.

**When frame N is yielded, the source is not verified complete.** Its eventual
frame count, suffix identities, later reset/duplicate-PTS domains, changing view,
truncation, decode failure, cancellation, final hash and complete policy-ledger
match are still unknown. Equality of the prefix cannot establish these facts.
Even with an expected complete ledger, the consumer has not yet checked its tail.
Early yielded results therefore cannot be canonical observations or a completed
producer binding. Display/progress is provisional and must say so.

Proposed typed boundary: a scan session synchronously supplies a provisional native
frame (borrowed image plus actual prefix identity) to a callback, and returns an
owned verified index/completion value only after EOF, full identity comparison and
source verification. The callback never retains the borrowed image. A partial
iterator or a cancelled session cannot manufacture that completion value. Use a
source-owned completion operation and repository revalidation of the frozen result,
not a caller-supplied `verified=True` flag. Preserve typed mismatch, incomplete-index
and cancellation errors; do not collapse them into success with a partial count. Keep
integer PTS/domain identities and view checks at the source boundary; do not move
frame addressing into the detector.

Store compact provisional ordinal/corner blobs in a disposable spool, not full
images or canonical observation tables. For the three-camera marker workload this
is only a few thousand fixed-slot blobs, rather than gigabytes of image buffering.
All camera sources must complete and match before the canonical publication phase.
After publication the session DB remains sufficient for computation: the provisional
spool and any auxiliary seek/pixel cache are disposable and cannot become a runtime
requirement for finalisation or tracking.
Then atomically create the run, register verified producer bindings, publish the
staged corners and mark the run complete. A transactional writer must not silently
commit chunks across that boundary. Finalisation continues to require a completed
run and exact producer ownership; it preserves corner bytes and applies policy
support/windows as it does now.

A failed or cancelled scan discards the provisional spool and publishes no
canonical binding, sequence or successful run. A publication failure rolls back
publication; an optional failed-attempt audit must not be mistaken for a completed
producer. Retry uses a new run identity. Consumer callbacks can neither finalize
nor export staged observations. Cancellation checks apply to hashing, demux/decode,
detection and publication, and all iterators/resources close on early exit.

This removes one complete decode, not the completion barrier. B-frame reordering
is handled by the decoder; equal/reset PTS remain explicit sequential ordinal/domain
cases. Unsupported rotation, changing dimensions and edit-list interpretation are
checked through the same native path. Do not sort timestamps or derive ordinals
from their magnitudes. Source hashes before/after the single decode remain required.

### Packet-level scan and keyframe-selected decode

A demux-only scan cheaply supplies packet PTS/DTS, keyframe hints and byte positions.
It does **not** generally establish a decoded-presentation-frame ledger. Packet
count need not equal image count, PTS can be absent/repeated/reset, packets arrive
in decode order, B-frame output is delayed/reordered, and edit lists/preroll can
change the frames actually presented. Sorting packet PTS loses occurrence/domain
identity and cannot resolve those cases. A keyframe flag alone does not prove that
a GOP is closed or that every reference needed by its first pictures is present.

A safe auxiliary seek index can accelerate selected access only with an already
verified, source-qualified complete presentation ledger and unambiguous anchors.
Seek to a verified preceding recovery point, reset decoder state, decode reference
preroll and compare actual output identities to the expected sequence. Assign the
global ordinal from a qualified anchor/sequence match, never FPS or a PTS quotient.
Ambiguous PTS/domain anchors, wrong seek results, open-GOP dependencies and missing
frames require refusal or the exact sequential fallback. Independently verify a
complete native index when one does not already exist; a packet scan must not be
labelled `full-native-frame-sequence-match`.

For requests every sixth frame, many reference frames between requested images
must still be decoded. Merge selected GOP windows rather than seeking once per
sample, which would repeatedly decode the same references. Measure the union of
required GOP windows; do not assume decode cost falls to one sixth. A packet-ledger
replacement is a separate identity-contract proposal and is not recommended here.

### Hashing overlapped with decode

With an immutable snapshot or equivalent source locking, concurrent hashing and
decode can approach max(hash time, decode time) instead of their sum. Hashing a
separate live-file handle concurrently does not by itself prove that both readers
saw the same version. A hasher can finish reading a region before a later write
changes what the decoder reads, and a mid-decode hash cannot replace the required
post-decode verification. File stat checks are not SHA-256 identity.

Retain the existing before/after full source checks unless the immutable-source
mechanism is separately designed and tested. Hash overlap alone cannot justify
accepting a replacement or weakening source verification. Its upper-bound benefit
is the measured hashing cost; it does not reduce decode or ArUco work.

These checks read a file only when its state differs from one this computer has hashed
([file verification](../roadmap/features/video-ingest-index/design.md#verification-of-a-file-on-this-computer)). That accepts
a replacement which keeps path, identity, size and modification time.

### Parallel cameras and parallel GOPs

Camera workers can own independent decoders/detectors and spool results under a
shared all-sources completion barrier. Use a bounded worker/codec thread budget,
not three independent unrestricted 12-thread decoders. The ideal time approaches
the slowest camera, but CPU, memory bandwidth, GPU decode engines and host-transfer
capacity are shared. Isolated serial times do not prove a threefold wall-time gain.
Cancellation must stop/join workers, and no successful subset is published after
another camera fails. Publication order must preserve deterministic identities
and blob bytes, not worker completion order.

GOP workers need verified recovery anchors, dependency/preroll handling and ordered
stitching against the complete native ledger. Boundaries must neither duplicate nor
drop images; duplicate/reset PTS cannot be deduplicated by timestamp. Open GOPs,
B-frame drain and edit lists make this substantially harder than independent
camera workers. Without those proofs, use sequential decode. Ideal core-count
speedups are bounds, not measurements or a promised implementation time.

## Implemented thread configuration and verification boundary

`DecoderConfiguration` is a frozen typed value passed from the marker pipeline to
`NativeSource` and `VideoFrames`. Callers can provide a configuration explicitly;
native source/pipeline entry points construct a machine-derived value when it is
omitted. Unconfigured low-level `VideoFrames` callers retain their legacy slice4
and independent OpenCV policy; the verified source always passes its typed
configuration explicitly. There is no
module-level configuration override or environment switch. Mode, codec count and
OpenCV count are validated before source/run creation. Invalid mode/type, boolean
or nonpositive counts and an over-budget request produce the typed
`invalid_decoder_configuration` error.

The default uses the available logical CPU count from `os.process_cpu_count()`
(with a conservative fallback of one). The effective resource cap is the minimum
of that availability, 24 and any explicit positive cap. Codec threads are
`min(12, max(1, budget // 2))`; OpenCV gets `max(1, budget - codec_threads)`.
Thus 24 available CPUs give 12+12, eight give 4+4, and four give 2+2. At one CPU,
both counts are one: the one-thread codec and OpenCV execute synchronously on
the caller, so their worker counts do not add. These are pool limits, not OS
CPU affinity or a claim that a particular count is optimal on every machine.

OpenCV has a process-wide pool API. A private synchronization lock serializes
participating native iterators while a scoped context applies their configured
OpenCV limit and restores the previous setting in `finally`. The scope covers
callbacks consuming yielded images; completion, exception, cancellation and early
iterator close release the codec and restore OpenCV. The lock is synchronization
state, not a configuration interface. No parallel camera/GOP producer is added.

The OpenCV limit applies only to iterators on the main thread. Changing the
pool while another thread is inside an OpenCV call makes that call raise
`cv2.error: Unknown exception` or crashes the process (seen with the Windows
Concurrency backend), and a worker thread, for instance a frame reader or a job
beside a user interface, cannot know that no such call is running. Worker-thread
iterators still take the lock and use their codec thread count, with the pool
left as it is. Pose detection from a policy capture decodes on its own threads,
beside the inference thread, and therefore has no OpenCV limit, nor has anything
the user interface decodes. The main-thread rule assumes that nothing else uses
OpenCV while a main-thread iterator starts or ends, which holds for marker
detection and for spawned wand workers.

The effective mode/counts/cap are stored only in
`detection_runs.config_json.native_decoder`. They are audit data, not producer,
ledger, index-space or binding identity. Decoder semantic/version identity remains
unchanged. A completed ledger/binding made with one configuration verifies with
another; generated tests compare complete native images/identities and canonical
corner blobs across serial and threaded configurations. No schema migration is
needed for the audit value.

The implemented change retains completed scanning, source hashing before/after
that scan, rehashing before selected decode, exact selected-frame comparisons and
the existing publication/finalisation lifecycle. No provisional canonical rows,
spool, one-pass implementation or new publication transaction is introduced.

The implemented default was measured with actual three-camera detection, native
producer persistence, policy finalisation and optimized tracking on scratch copies.
One marker job ran serially with no overlapping decode, tracking or test job.
The workstation audit is AUTO / 12 codec threads / 12 OpenCV threads / cap 24.

| Camera | Full index plus hashes s | RGB/detection/writer pass s | Camera total s |
|---|---:|---:|---:|
| gopro11_mini_01 | 34.981 | 80.826 | 115.807 |
| gopro13_01 | 49.989 | 69.534 | 119.523 |
| gopro13_03 | 51.391 | 65.927 | 117.319 |

Measured marker production plus finalisation: **353.774 s (5.90 min)**.
The marker pipeline itself is 353.042 s and finalisation
is 0.732 s. Per-camera totals add the two serial phases;
all indexes complete before any detection, preserving the publication contract.
This is 82.8% below the 34.21-minute reference. It is
22.536 s (6.8%) above the 5.52-minute component projection.
The projection used 24 OpenCV threads and a standalone analysis loop; the actual
default uses a shared 12+12 budget and includes native validation, DB writing and
finalisation. Those contributions have not been separately isolated.

All 5,926 detection rows and 3,597 accepted frame rows match the accepted baseline,
including exact corner blobs, admission identities and unchanged source producer
identity. Native timing/admission snapshots and the normalized optimized tracker
snapshot are byte-identical SHA-256; all 1,798 states therefore also meet the 1e-9
numeric tolerance. All three cameras contribute actual inlier measurements.
Fresh-process files-hidden computation reproduces these outputs from the session
DB without external video, registry or calibration/cache inputs.

A separate isolated optimized-tracker process, including its own DB loading and
result persistence, took **5.662 s** and produced the same
1,798 states. Marker production/finalisation plus that tracker stage sums to
**359.435 s** of serial active compute;
verification-only native-reader/snapshot work and idle gaps are excluded. This
additional timed run has a new tracking identity and the same output hashes.

These are software timing/coverage results. Retained same-target provisional PnP
does not validate spatial calibration, reconstruction or physical shutter timing.

The single-pass design above remains an alternative if the remaining measured
wall time warrants it. It saves another complete frame-threaded decode, but also needs
the provisional/verified typed boundary, spool ownership and atomic all-source
publication barrier reviewed above. Do not implement that lifecycle change merely
to obtain the codec-threading gain. Preserve software-only operation; hardware is
an optional separate qualification, not a new required dependency. Do not begin
with packet-derived ordinals, parallel GOP stitching or concurrent live-source
hashing. Independent-camera parallelism can be measured afterward under a shared
resource budget; parallel GOPs are not recommended for the initial change.

Qualification preserves the generated-video gates and adds typed budget, audit,
cross-configuration binding and cancellation/resource-release checks. If the
single-pass option is chosen, its typed completion/spool transaction boundaries
require qualification before publication can change:

- Preserve the generated-video gate unchanged, including actual duplicate-PTS
  media, VFR/nonzero origins, explicit reset domains, source replacement, unsupported
  transforms, ambiguous lookup, cancellation and early iterator close.
- Add completion failures after the last requested sample: bad/truncated suffix,
  extra/missing tail frame, delayed decoder output, suffix PTS/domain/view mismatch,
  final source-hash mismatch and cancellation between verification/publication.
  No canonical partial run may survive. Test failure of the last camera after other
  cameras have produced provisional corners, plus rollback/retry during publication.
- Qualify codec threading with exact native identity sequences and corner blobs;
  flush all delayed frames. A hardware path must also qualify pixel range/colour,
  rounding and host transfer, not merely PTS equality or advertised support.
- Re-run actual three-camera production/finalisation/tracking on disposable copies
  and compare accepted identities, corner blobs and tracker outputs with the fixed
  baseline (exact discrete/bytes, 1e-9 numeric). Repeat the fresh-process files-hidden
  database-independence gate. Measure serial per-camera and total runtime before
  evaluating bounded parallel camera workers.

## Library references

- [PyAV codec threading and hardware API](https://pyav.basswood.io/docs/develop/api/codec.html).
  API availability was also checked against the installed PyAV implementation.
- [FFmpeg packet timestamp semantics](https://ffmpeg.org/doxygen/trunk/structAVPacket.html).
- [FFmpeg demux and seek API](https://ffmpeg.org/doxygen/trunk/group__lavf__decoding.html).
