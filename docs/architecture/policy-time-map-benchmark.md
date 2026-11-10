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
existing destination. Retain its manifest and database; `--frames` permits smaller
correctness checks but the reported load fixture uses 360,000 frames total.
The preserved fixture SHA-256 is
`e48ebcedd288c67392fc26284cef4decc8a32fd575f73daf1930929d4dd95d96`.
Use an optimized build for timings. Creating a new build directory requires the
operator to confirm its F-Secure exclusion first; these measurements use the existing
approved release build with optimization level 3 and static project libraries.

## Baseline

The baseline has the existing JSON query core and separate reader reconstruction.
Instrumentation adds counters only; it does not cache or alter timing decisions.
Camera setup is included in the total. A single Windows x64 optimized run produced:

| Metric | Baseline |
|---|---:|
| Camera setup | 1.501 s |
| Labelled observations | 11.732 s |
| Dot candidates | 12.336 s |
| Keypoint candidates | 12.564 s |
| Keypoint choice | 12.354 s |
| Total | 50.488 s |
| Process peak working set | 821.5 MiB |
| Initial process peak working set | 4.5 MiB |
| Complete map loads | 5 |
| Canonical ledger parses | 25 |
| Whole-document comparisons | 20 |
| Labelled observations retained | 720,000 |
| Dot candidates retained | 720,000 |
| Keypoint candidates retained | 720,000 |
| Choice frames / rows retained | 360,000 / 720,000 |

This is the real database-reader path, including observation decoding and retained
results. It is not the timing-only Python probe or an in-memory query benchmark.
The data are synthetic and entirely supported; malformed/gapped cases remain
correctness tests, not performance qualifications. Working-set measurements include
allocator/process overhead. Times are one-run observations, not latency guarantees.
The after measurement must use the same fixture, selected source/subject, output
cardinalities, build settings and retention rules. Report one shared load including
setup, not merely the disappearance of four redundant loads.
