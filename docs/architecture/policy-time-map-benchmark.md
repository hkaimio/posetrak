# Native timing reader benchmark

The fixture generator is `scripts/benchmark_time_map.py`. It creates a disposable
session containing five cameras, 72,000 frames per camera at 120 fps, and two points
per frame for each of `body`, `dots` and `kp_candidates`. Native timestamps use
integer PTS and time base `1/120`; one observed-supported manual clock spans each
video, all on the same reference. Sources have distinct hashes. All media locators
are intentionally missing; numerical reads require only the database.

The benchmark target `time-map-benchmark` opens that database, loads cameras and
then calls the labelled, dot, keypoint-candidate and keypoint-choice readers once
each. All output collections remain alive until peak memory is sampled. It emits
JSON only at its reporting boundary. Per-`SessionReader` diagnostic counters count
actual complete map reconstructions, canonical-ledger JSON parses and whole-map
camera comparisons. Counters belong to the reader and do not create a global cache.

## Reproduction

```powershell
python scripts/benchmark_time_map.py reader-fixture.db
$fixture = Get-Content reader-fixture.json -Raw | ConvertFrom-Json
# Run from the optimized build environment, with required DLL paths available.
time-map-benchmark.exe reader-fixture.db $fixture.config_id
```

Do not overwrite the fixture between before/after runs. The generator refuses an
existing destination. Retain its manifest and database; `--frames` can generate smaller
test databases. The benchmark checks its reported workload of 360,000 frames total.
The preserved fixture SHA-256 is
`e48ebcedd288c67392fc26284cef4decc8a32fd575f73daf1930929d4dd95d96`.
Use an optimized build for timings. Creating a new build directory requires the
operator to confirm its F-Secure exclusion first; these measurements use the existing
approved release build with optimization level 3 and static project libraries.

## Measurements

The baseline reconstructs a map at camera setup and again in each reader.
The shared path builds one job from the snapshot loaded at camera setup and
passes it to all four typed readers. Both runs used the same preserved database,
optimized build settings, subject and source data, and output retention.

| Metric | Reconstruction baseline | Shared job |
|---|---:|---:|
| Camera setup and job binding | 1.501 s | 1.365 s |
| Labelled observations | 11.732 s | 0.566 s |
| Dot candidates | 12.336 s | 0.421 s |
| Keypoint candidates | 12.564 s | 0.452 s |
| Keypoint choice | 12.354 s | 0.538 s |
| Total | 50.488 s | 3.342 s |
| Process peak working set | 821.5 MiB | 448.8 MiB |
| Initial process peak working set | 4.5 MiB | 4.0 MiB |
| Complete map loads | 5 | 1 |
| Canonical ledger parses | 25 | 5 |
| Whole-document comparisons | 20 | 0 |
| Labelled observations retained | 720,000 | 720,000 |
| Dot candidates retained | 720,000 | 720,000 |
| Keypoint candidates retained | 720,000 | 720,000 |
| Choice frames / rows retained | 360,000 / 720,000 | 360,000 / 720,000 |

These are single Windows x64 runs through the database readers, including
observation decoding and retained results. Working set includes transient parse
allocations, allocator overhead and all live outputs. The synthetic fixture
exercises entirely supported timing at two points per source and frame.
Malformed and gapped cases are covered by the correctness fixtures. Higher
point densities or translated ledgers can have a different memory profile;
the shared job still materializes the requested observations.


## Timing-only load and parse memory

These probes read no observation rows. Each measurement is a fresh process
retaining only the timing snapshot at the end. The database is the same preserved
five-camera fixture: 360,000 frames, source identities and clocks unchanged.
The wire input is its serialized time map prepared in a different process, outside
the measurement. All probes verified five videos, 360,000 frames and zero loaded
observations.

| Probe | Initial process peak | Load/parse process peak |
|---|---:|---:|
| Earlier Python JSON/deep-copy timing-only probe | 33.9 MiB | 276.8 MiB |
| Python database load | 35.6 MiB | 222.6 MiB |
| Python wire parse | 35.7 MiB | 214.0 MiB |
| C++ database load | 4.5 MiB | 282.9 MiB |
| C++ wire parse | 4.0 MiB | 280.9 MiB |


The earlier Python figure used the same camera/frame counts and distinct ledgers,
but no models and entirely invalid support. It is a historical comparison, not
a byte-identical before measurement of the current fixture. These figures are
Windows process peak working sets, including transient wire graphs, validation,
hashing, allocator overhead and the snapshot; they are not the retained object
size. Native database loading uses the production camera-setup path, including
its small intrinsics/extrinsics metadata. Direct wire parsing excludes that path.
The native database probe recorded one map load and five ledger parses.

The C++ peaks are higher than Python's on these inputs. Sharing the snapshot
does not eliminate transient JSON parse memory. Observation-output retention,
indexed lookup and streaming are separate concerns; no parser-memory optimization
is claimed here.

Build the time-map-memory target in an already approved optimized build.
Run scripts/benchmark_timing_memory.py and time-map-memory.exe in separate fresh
processes for each input mode:

    python scripts/benchmark_timing_memory.py db reader-fixture.db <config-id>
    python scripts/benchmark_timing_memory.py wire timing-fixture.json <config-id>
    time-map-memory.exe db reader-fixture.db <config-id>
    time-map-memory.exe wire timing-fixture.json <config-id>

The wire input is the explicit document serialization of
load_time_map(connection, config_id), written once before running the probes.
The probes emit JSON with the mode, video/frame counts, elapsed seconds, initial
process peak and load/parse peak. Database files and the wire fixture are inputs,
not generated by the measuring process. Do not regenerate the database between
measurements. On Windows the probes use GetProcessMemoryInfo; on Unix they use
the process maximum RSS with platform-specific units converted to bytes.

The native DOM parse peak of 282.9 MiB exceeds the Python database-load peak of
222.6 MiB. This is a known transient parsing cost for later performance work;
no parser-memory optimization is part of repository admission.
