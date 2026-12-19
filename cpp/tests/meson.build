# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

# Tests
# Phase 0: Set up testing framework

test_sources = files(
  # Phase 0: Basic test to verify framework
  'test_basic.cpp',

  # Phase 1: Core models
  'test_state.cpp',
  'test_skeleton.cpp',
  'test_keypoint_noise.cpp',
  'test_camera.cpp',
  'test_typed_time_map.cpp',
  'test_timing_source_boundary.cpp',
  'test_observation.cpp',
  'test_config.cpp',

  # Phase 2: I/O
  'test_skeleton_loader.cpp',
  'test_camera_loader.cpp',
  'test_sync_loader.cpp',
  'test_observation_loader.cpp',

  # Phase 3: Kinematics
  'test_pinocchio_integration.cpp',
  'test_trajectory_stream.cpp',
  'test_rts_smoother.cpp',
  'test_hand_stage_warning.cpp',
  'test_relative_observations.cpp',
  'test_triangulation.cpp',
  'test_inverse_kinematics.cpp',

  # Phase 4: UKF
  'test_process_model.cpp',
  'test_sigma_points.cpp',
  'test_ukf.cpp',
  'test_ukf_update.cpp',
  'test_skeleton_layout.cpp',
  'test_skeleton_state.cpp',

  # Phase 4.6: Integration tests
  'test_tracker_integration.cpp',

  # Phase 7: Export
  'test_tracking_export.cpp',
  'test_statistics_tracker.cpp',

  # Scale calibration
  'calibration/test_scale_calibration.cpp',
  'calibration/test_scale_regression.cpp',

  # DB read path
  'test_session_reader.cpp',

  # Multi-person tracking orchestrator (error-improvements Phase 5, Stage 1)
  'test_multi_person_tracker.cpp',
  'test_multi_person_contact_gating.cpp',
  'test_marker_projection_std.cpp',

  # Hierarchical solver (PR 6: CLI/config plumbing)
  'test_hierarchical_solver.cpp',

  # DB blob codec
  'test_blob_codec.cpp',

  # DB result writer (hierarchical solver read-modify-write patching)
  'test_result_writer.cpp',

  # Marker-based mocap: dot assignment
  'test_assignment.cpp',
  'test_marker_prediction.cpp',
  'test_tracker_predict_update_split.cpp',
  'test_dot_assignment.cpp',
  'test_tracklet_assignment.cpp',
  'test_streak_k_accumulator.cpp',
  'test_seg_mask.cpp',

  # Keypoint candidates chosen over a time window
  'test_keypoint_window_choice.cpp',
)

test_exe = executable('test_posetrak',
  test_sources,
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep, test_dep, pinocchio_dep, yaml_cpp_dep, sqlite3_dep],
)

test('posetrak_tests', test_exe,
  workdir: meson.project_source_root(),
  # Meson's 30s default has become too tight for this binary's own
  # process/DLL-load overhead on this platform (observed ~25s wall time
  # with ~0.03s of that actually CPU-bound, i.e. not the tests running
  # slowly -- just process startup), not any single slow test. Widened
  # rather than left to intermittently time out as more tests get added.
  timeout: 120,
)

time_map_conformance = executable('time-map-conformance',
  'time_map_conformance.cpp',
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep],
)
test('time_map_conformance', find_program('python3'),
  args: [files('check_time_map_conformance.py'), time_map_conformance,
         meson.project_source_root() / 'testdata/time-map-conformance.json'],
)
time_map_consumer = executable('time-map-consumer', 'time_map_consumer.cpp',
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep, sqlite3_dep],
)

consumer_python = import('python').find_installation('python3',
  modules: ['pytest', 'numpy'], required: false,
)
if consumer_python.found()
  test('sync_anchor_read_boundary', consumer_python,
    args: ['-m', 'pytest', '-q', '-p', 'no:cacheprovider',
           meson.project_source_root() / 'python/tests/db/test_sync_point_boundary.py'],
    env: {'PYTHONPATH': meson.project_source_root() / 'python',
          'PYTHONDONTWRITEBYTECODE': '1'},
    workdir: meson.project_source_root(),
    timeout: 120,
  )
  test('time_map_database_consumer', consumer_python,
    args: ['-m', 'pytest', '-q', '-p', 'no:cacheprovider',
           meson.project_source_root() / 'python/tests/db/test_time_map_cpp_consumer.py'],
    env: {'PYTHONPATH': meson.project_source_root() / 'python',
          'PYTHONDONTWRITEBYTECODE': '1',
          'POSETRAK_TIME_MAP_CONSUMER': time_map_consumer.full_path()},
    depends: time_map_consumer,
    workdir: meson.project_source_root(),
    timeout: 120,
  )
else
  message('Native DB consumer tests omitted: configure with a Python environment containing pytest and NumPy.')
endif

test('frame_ledger_digest_vectors', find_program('python3'),
  args: [files('check_frame_ledger_digests.py'), time_map_conformance,
         meson.project_source_root() / 'testdata/frame-ledger-digest-v1.json'],
)

benchmark_platform_deps = []
if host_machine.system() == 'windows'
  benchmark_platform_deps += meson.get_compiler('cpp').find_library('psapi')
endif
executable('time-map-benchmark', 'time_map_benchmark.cpp',
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep, sqlite3_dep] + benchmark_platform_deps,
)

executable('time-map-memory', 'time_map_memory.cpp',
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep, sqlite3_dep] + benchmark_platform_deps,
)

transfer_reader = executable('transfer-reader', 'transfer_reader.cpp',
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep, sqlite3_dep],
)

if consumer_python.found()
  test('policy_transfer_fixture', consumer_python,
    args: ['-m', 'pytest', '-q', '-p', 'no:cacheprovider',
           meson.project_source_root() / 'python/tests/db/test_policy_transfer_fixture.py',
           meson.project_source_root() / 'python/tests/db/test_transfer_plan.py',
           meson.project_source_root() / 'python/tests/db/test_policy_writer.py',
           meson.project_source_root() / 'python/tests/db/test_public_policy_transfer.py',
           meson.project_source_root() / 'python/tests/db/test_transfer_schema_guard.py',
           meson.project_source_root() / 'python/tests/db/test_sync_storage.py',
           meson.project_source_root() / 'python/tests/db/test_native_marker_source.py',
           meson.project_source_root() / 'python/tests/db/test_detection_producers.py'],
    env: {'PYTHONPATH': meson.project_source_root() / 'python',
          'PYTHONDONTWRITEBYTECODE': '1',
          'POSETRAK_TRANSFER_READER': transfer_reader.full_path(),
          'POSETRAK_TRACKER': tracker_cli.full_path()},
    depends: [transfer_reader, tracker_cli],
    workdir: meson.project_source_root(),
    timeout: 180,
  )
endif

marker_pipeline_reader = executable('marker-pipeline-reader', 'marker_pipeline_reader.cpp',
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep, sqlite3_dep],
)
if consumer_python.found()
  test('native_marker_pipeline', consumer_python,
    args: ['-m', 'pytest', '-q', '-p', 'no:cacheprovider',
           meson.project_source_root() / 'python/tests/db/test_native_marker_pipeline.py',
           meson.project_source_root() / 'python/tests/db/test_recording_marker_pipeline.py',
           meson.project_source_root() / 'python/tests/db/test_recording_transfer_gate.py'],
    env: {'PYTHONPATH': meson.project_source_root() / 'python',
          'PYTHONDONTWRITEBYTECODE': '1',
          'POSETRAK_MARKER_READER': marker_pipeline_reader.full_path(),
          'POSETRAK_TRACKER': tracker_cli.full_path()},
    depends: [marker_pipeline_reader, tracker_cli],
    workdir: meson.project_source_root(),
    timeout: 180,
  )
endif

recording_index_conformance = executable('recording-index-conformance', 'recording_index_conformance.cpp',
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep],
)
test('recording_index_conformance', recording_index_conformance,
  args: [meson.project_source_root() / 'testdata/recording-index-v1.json'],
)

chapter_boundary_conformance = executable('chapter-boundary-conformance', 'chapter_boundary_conformance.cpp',
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep],
)
test('chapter_boundary_conformance', chapter_boundary_conformance,
  args: [meson.project_source_root() / 'testdata/chapter-boundary-v1.json'],
)

wand_stored_query = executable('wand-stored-query', 'wand_stored_query.cpp',
  include_directories: posetrak_inc,
  dependencies: [posetrak_dep, sqlite3_dep],
)
