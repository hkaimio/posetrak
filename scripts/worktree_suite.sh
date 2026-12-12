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
#   POSETRAK_GOVERNANCE  folder shared by the agents of this machine (default
#                    D:/mocap/posetrak-governance). If it has a machines/ folder
#                    the script takes the heavy-job slot, the directory
#                    machines/heavy.lock, waiting while another job has it, and
#                    releases it on exit. Without that folder there is no lock.
#   HEAVY_LOCK_HOLDER  owner of a heavy.lock the caller already holds. When the
#                    lock's owner file says the same, the script runs under it,
#                    leaving the lock and the log to the caller.
#   HEAVY_LOG        log for the start and end lines written with the lock
#                    (default: machines/<hostname>.md, if it exists)
#   HEAVY_WHO        name in the owner file and those lines (default
#                    wand-integration/$USER)
#   HEAVY_POLL       seconds between attempts to take the lock (default 20)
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
locked=
# shellcheck disable=SC2317,SC2329  # called by the trap
cleanup() {
  rc=$?
  if [ -n "$locked" ]; then
    heavy end "done (exit $rc): full Python suite ($(basename "$root")); slot free"
    rm -rf "$lock"
  fi
  rm -rf "$scratch"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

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

gov=${POSETRAK_GOVERNANCE:-D:/mocap/posetrak-governance}
lock=$gov/machines/heavy.lock
who=${HEAVY_WHO:-wand-integration/${USER:-${USERNAME:-unknown}}}
log=${HEAVY_LOG:-$gov/machines/$(hostname).md}
[ -n "${HEAVY_LOG:-}" ] || [ -f "$log" ] || log=
heavy() { [ -z "$log" ] || echo "$(date '+%Y-%m-%d %H:%M')  $who  HEAVY $1  $2" >> "$log"; }
if [ -d "$gov/machines" ] &&
   ! { [ -n "${HEAVY_LOCK_HOLDER:-}" ] && [ "$(cat "$lock/owner" 2>/dev/null)" = "$HEAVY_LOCK_HOLDER" ]; }; then
  until mkdir "$lock" 2>/dev/null; do
    echo "waiting for the heavy slot, held by $(cat "$lock/owner" 2>/dev/null)" >&2
    sleep "${HEAVY_POLL:-20}"
  done
  locked=1
  echo "$who" > "$lock/owner"
  heavy start "full Python suite ($(basename "$root")), build $(basename "$build")"
fi
cd "$root"
"$py" scripts/run_python_tests.py ${SUITE_LOG:+--log "$SUITE_LOG"} ${1:+-- "$@"}
