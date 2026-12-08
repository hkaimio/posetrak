#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

# Full Python suite of a worktree with the native readers and the tracker found.
#
# Usage: scripts/worktree_suite.sh [BUILD_DIR] [-- pytest args]
#   BUILD_DIR  meson build directory holding cpp/cli and cpp/tests
#              (default: $POSETRAK_BUILD, else <repo>/optbuild)
# Environment:
#   POSETRAK_PYTHON  interpreter with the test dependencies (default: the main
#                    checkout's .venv, else `python`)
#   HEAVY_LOG        machine log for heavy jobs. When set, the script waits until
#                    the last line is an end line, writes a start line, and an end
#                    line with the exit code when it finishes.
#   HEAVY_WHO        name in those lines (default wand-integration/$USER)
#   POSETRAK_DLL_DIR  directory holding boost_serialization.dll (conda posetrak-pinocchio Library/bin)
#   SYNC_DEVICE_HOST  sync-device host package dir, on PYTHONPATH (default D:/mocap/sync-device/host)
#   SUITE_LOG        run-time CSV passed to run_python_tests.py --log
# Without a built tracker and readers the native-binary tests fail with
# "Built ... is required"; build first (meson, release) and pass the directory.
set -u
root=$(cd "$(dirname "$0")/.." && { pwd -W 2>/dev/null || pwd; })
build=${POSETRAK_BUILD:-$root/optbuild}
if [ $# -gt 0 ] && [ "$1" != "--" ]; then build=$1; shift; fi
[ "${1:-}" = "--" ] && shift
for f in cli/posetrak-tracker tests/transfer-reader tests/marker-pipeline-reader \
         tests/time-map-conformance tests/time-map-consumer tests/wand-stored-query; do
  [ -f "$build/cpp/$f.exe" ] || [ -f "$build/cpp/$f" ] || { echo "missing $build/cpp/$f" >&2; exit 2; }
done
exe() { [ -f "$build/cpp/$1.exe" ] && echo "$build/cpp/$1.exe" || echo "$build/cpp/$1"; }
py=${POSETRAK_PYTHON:-}
if [ -z "$py" ]; then
  main=$(git -C "$root" worktree list --porcelain | sed -n '1s/^worktree //p')
  py=$main/.venv/Scripts/python.exe; [ -f "$py" ] || py=$main/.venv/bin/python
  [ -f "$py" ] || py=python
fi
scratch=$(mktemp -d)
export POSETRAK_TRACKER=$(exe cli/posetrak-tracker)
export POSETRAK_TRANSFER_READER=$(exe tests/transfer-reader)
export POSETRAK_MARKER_READER=$(exe tests/marker-pipeline-reader)
export POSETRAK_TIME_MAP_CONFORMANCE=$(exe tests/time-map-conformance)
export POSETRAK_TIME_MAP_CONSUMER=$(exe tests/time-map-consumer)
export POSETRAK_WAND_STORED_QUERY=$(exe tests/wand-stored-query)
export POSETRAK_REGISTRY=$scratch/registry.db POSETRAK_VERIFIED_FILES=$scratch/verified.db
sd=${SYNC_DEVICE_HOST:-D:/mocap/sync-device/host}; [ -d "$sd" ] || sd=
export PYTHONPATH="$root/python${sd:+;$sd}"
export QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1
# The tracker needs boost_serialization.dll beside it. Only that file is copied
# from the conda environment: its whole bin directory on PATH shadows DLLs that
# other tests load and makes a decoder test hang.
cli=$(dirname "$POSETRAK_TRACKER")
dlls=${POSETRAK_DLL_DIR:-/c/Users/HarriKaimio/miniconda3/envs/posetrak-pinocchio/Library/bin}
[ -f "$cli/boost_serialization.dll" ] || cp "$dlls/boost_serialization.dll" "$cli/"
export PATH="$cli:$PATH"

heavy() { [ -n "${HEAVY_LOG:-}" ] && echo "$(date '+%Y-%m-%d %H:%M')  ${HEAVY_WHO:-wand-integration/$USER}  HEAVY $1  $2" >> "$HEAVY_LOG"; }
if [ -n "${HEAVY_LOG:-}" ]; then
  until tail -1 "$HEAVY_LOG" | grep -q "HEAVY end"; do sleep 20; done
fi
heavy start "full Python suite ($(basename "$root")), build $(basename "$build")"
cd "$root"
"$py" scripts/run_python_tests.py ${SUITE_LOG:+--log "$SUITE_LOG"} ${1:+-- "$@"}
rc=$?
heavy end "done (exit $rc): full Python suite ($(basename "$root")); slot free"
rm -rf "$scratch"
exit $rc
