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
