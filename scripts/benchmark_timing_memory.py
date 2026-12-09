# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Isolated timing-snapshot peak RSS; no observation payload is read."""
from contextlib import closing
import argparse
import ctypes
import gc
import json
import sqlite3
import sys
import time
from pathlib import Path

from posetrak.sync.time_map import TimeMap
from posetrak.db.time_maps import load_time_map


def peak_bytes():
    if sys.platform == "win32":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        *[(name, ctypes.c_size_t) for name in
                          ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                           "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("db", "wire"))
    parser.add_argument("source", type=Path)
    parser.add_argument("config_id")
    args = parser.parse_args()
    baseline = peak_bytes()
    started = time.perf_counter()
    if args.mode == "db":
        with closing(sqlite3.connect(args.source.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            clock = load_time_map(conn, args.config_id)
    else:
        with args.source.open(encoding="utf-8") as source:
            clock = TimeMap(json.load(source))
    gc.collect()
    print(json.dumps(dict(mode=args.mode, frames=sum(len(v.ledger.frames) for v in clock.videos.values()),
                         videos=len(clock.videos), observations_loaded=0, baseline_peak_bytes=baseline,
                         peak_bytes=peak_bytes(), elapsed_s=time.perf_counter()-started), indent=2))


if __name__ == "__main__":
    main()
