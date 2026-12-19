# Time-map wire contract

The packaged [JSON Schema](../../python/posetrak/sync/schemas/time-map-v2.schema.json)
is the structural production-wire contract for `posetrak.time-map.v2`. Its local
references work offline. JSON Schema validation is necessary for exported documents
but cannot establish the semantic rules below. `TimeMap` and the database importer
validate those rules; schema-only acceptance is insufficient. In-memory diagnostic
fixtures can use opaque source labels; production source identities are lowercase
64-character SHA-256 hex strings.

## Capabilities and coordinates

`frame-ledger-v1` requires native frame identity, `support-intervals-v2` requires
observed/predicted/unqualified support decisions and their tested limits, and `spatial-reference-v1` requires explicit temporal
reference and image-coordinate semantics. A consumer must explicitly support every
required capability; unknown capabilities or formats are errors, not legacy timing.

Native `pts` is an exact signed integer tick count; `time_base` is a positive
rational number of seconds per tick. PTS seconds are their product. Ordinals are
zero-based presentation-order indices, not time or an FPS-derived address. PTS reset
domains start at zero and increase consecutively. Native time must increase strictly
within a domain. Repeated timestamps and overlapping epochs cannot be guessed away.

Affine models use `shared_seconds = rate * pts_seconds + offset_s`, with finite
positive rate. Shared seconds refer to the identified emission epoch, not necessarily
UTC. `beacon_effective` references name the physical optical bank and its effective
image location; different banks cannot silently share a clock reference. An optical
bank is a physical strip/face carrying a complete timing pattern, including its fine
and coarse emitters. A reference ID includes the emission-group identity and bank.
A model's source kind, reference, PTS domain and ledger must agree with its intervals.
Frame queries retain that reference. Pixel queries require compatible image transforms
and temporal calibration; an explicitly allowed reference approximation is flagged.

Image coordinates are pixels in the declared transform. Readout is seconds per
pixel; exposure/integration bounds are seconds. Covariance parameter order is
`[rate, time_at_reference_s]`, with units `[s/s, s]` and origin `reference_pts_s`.
Its evaluation vector is `[pts_seconds - reference_pts_s, 1]`; `offset_s` still
means the intercept at PTS zero. Covariance must be finite, symmetric and positive
semidefinite when known. Unknown covariance is null with its reason, never zero.
Empirical gap-error budgets are bounds, not covariance or total synchronization error.

## Support and import semantics

Frame support intervals are half-open `[first_frame, end_frame)`, nonempty,
nonoverlapping and bounded by the canonical ledger. Each interval resolves one
clock model in the same PTS domain and has one support kind: `observed`, `predicted`,
`coarse` or `unqualified`. Predicted intervals carry ordered observed-anchor PTS and inclusive
tested distance/gap limits. A `coarse` interval (evidence `optical_coarse`, and the only
support that evidence may claim besides `unqualified`) is timed by a clock from the wand's
code locks alone: offset the median of agreeing locks, nominal rate. It states its tolerance
as `tolerance_s` at `tolerance_reference_pts_s` growing by `tolerance_growth_s_per_s` per
second of native time from it (the drift the nominal rate leaves out); a query returns that
bound as `tolerance_s`. Consumers that need the fine tier (moving-wand or stop extrinsics)
filter it out. Unqualified intervals still return the model's candidate
time and nearest-anchor distance; ordinary tracking uses that value with its label.
Strict consumers filter by support kind. A missing interval means there is no
candidate model for that frame. Contradictory models, source/epoch mismatches and
unresolvable PTS domains refuse the config/run; there is no per-frame `invalid`
support state. Inverse selection searches all usable model-backed intervals and does
not round a nominal frame-rate calculation across a true coverage gap or reset.

The neutral analysis importer checks capture, camera/video association, request
fingerprint, source hash, mode, waveform, emission group/run, segment/domain and
physical reference. Gap qualifications bind the exact measured segment indices and
independently locked brackets. The consumer verifies both bracket bindings and the
bridge clock derived from their endpoint times. The producer owns empirical optical
qualification; the consumer owns common-reference selection and policy compilation.
Import verifies media identity while sources are available and stores complete
policy data. Loading stored numerical timing never requires media, decoder caches,
the optical decoder, or GUI packages. Existing v2 embedded-map envelopes remain
supported; new results use neutral v3. Database schema and manual timing meanings
are unchanged.

Malformed documents, unsupported capabilities and inconsistent stored bindings raise
`SyncLoadError` (a `ValueError` subclass with `code` and `path`) during Python
wire parsing. Native wire parsing raises `SyncLoadError` (an
`std::invalid_argument` subclass with code/path accessors). Database binding errors retain their
existing `ValueError` behavior in Python. Job construction in both languages
raises `ProducerBindingError` for unverified or incorrect producers and
`SyncReferenceError` for incompatible eligible references or declared epochs.
Both are typed subclasses of `SyncLoadError`. A valid map with unusable frame
support returns an unusable estimate instead of throwing.

Query reasons include `ok`, `outside_tested_envelope`, `reference_approximation`,
`frame_address_mismatch`, `unsupported_interval`, `ambiguous_time_domain`,
`clock_reset`, `temporal_calibration_required`, `temporal_calibration_mismatch`,
`temporal_reference_unknown`, `exposure_calibration_required`, and
`coordinate_transform_required`. Unqualified intervals preserve a candidate time
and may carry a reason such as `outside_tested_envelope`; consumers display their
support label rather than treating them as timing failures.

## Refinement ledger equivalence

Refinement validates each ledger's declared digest against its own serialized
identity. It then compares the source hash, stream, transform, ordered native
frame rows (including time base and PTS segment), and translations exactly.
Decoder labels remain provenance. Once the content matches, the child retains
the parent's ledger and ID.

## Native-ledger digest bytes

`native-frame-ledger-digest-v1` preserves existing ledger identities. Its exact
input object has `source_sha256`, `decoder`, `stream_index`, `transform_id`, `frames`,
and `translations`. Each frame has `ordinal`, `pts`, `time_base`, `pts_segment`.
The schema excludes other ledger/frame members. Remove `id` and set `translations`
to an empty array, regardless of appended translations or whether the member was
absent. Locators, capture/video labels and model/policy metadata are outside this
object and outside its digest. Translation objects have separate identities.

Serialize recursively with object keys in lexicographic Unicode order and arrays in
stored order. Use compact JSON without spaces, BOM or trailing newline. Integers
use exact decimal spelling without a plus sign or leading zeros, retaining values
above 2^53; booleans do not substitute for integers. The ledger contains no floats.
Escape quote and backslash; use JSON short escapes for backspace, formfeed, newline,
carriage return and tab. Other code points below U+0020, U+007F and all non-ASCII
characters use lowercase `\uXXXX` escapes; supplementary characters use UTF-16
surrogate pairs. Slash remains literal. Do not normalize Unicode strings.
Encode those ASCII JSON characters as UTF-8, hash with SHA-256, and render lowercase
hex. This matches Python `json.dumps(sort_keys=True, separators=(",", ":"),
ensure_ascii=True, allow_nan=False)` on the normalized object.

Rational time-base **spelling is retained** for digest v1: `1/120` and `2/240`
compare as equal times but have different identity bytes. There is no reduction
or reformatting before hashing. Changing this rule would invalidate stored ledgers
and requires a new digest version. Numerical comparisons reduce rational values
exactly; they never use the hash spelling as a scale heuristic.

The [literal vectors](../../testdata/frame-ledger-digest-v1.json) record canonical
JSON, UTF-8 hex and SHA-256 for signed ticks, Unicode/escaping, large integers,
appended translations, and equivalent time-base spellings. Independent Python
implementations in producer and consumer and the native reader reproduce them.
