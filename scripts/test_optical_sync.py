# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Run optical-sync core and optional-decoder tests in separate processes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder-source", type=Path, required=True,
                        help="Directory containing the optional sync_device package")
    parser.add_argument("--consumer", type=Path,
                        help="Built time-map-consumer executable for native DB tests")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    decoder = args.decoder_source.resolve()
    if not (decoder / "sync_device" / "__init__.py").is_file():
        parser.error("--decoder-source must contain the sync_device package")
    tests = ["python/tests/analysis/test_native_analysis.py",
             "python/tests/db/test_time_maps.py",
             "python/tests/db/test_time_map_conformance.py",
             "python/tests/db/test_schema_documentation.py",
             "python/tests/db/test_time_map_cpp_consumer.py"]
    core_bootstrap = '''
import importlib.abc
import sys
class NoDecoder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "sync_device" or fullname.startswith("sync_device."):
            raise ModuleNotFoundError("Optional decoder excluded from core-only test environment", name=fullname)
sys.meta_path.insert(0, NoDecoder())
import pytest
raise SystemExit(pytest.main(sys.argv[1:]))
'''
    decoder_bootstrap = '''
import sync_device.wand_profile
import pytest
import sys
raise SystemExit(pytest.main(sys.argv[1:]))
'''
    for name, bootstrap in [("core-only", core_bootstrap), ("with-decoder", decoder_bootstrap)]:
        env = os.environ.copy()
        paths = [str(root / "python")]
        if name == "with-decoder":
            paths.append(str(decoder))
        env["PYTHONPATH"] = os.pathsep.join(paths)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
        if args.consumer:
            env["POSETRAK_TIME_MAP_CONSUMER"] = str(args.consumer.resolve())
        print(f"Testing {name}", flush=True)
        subprocess.run([sys.executable, "-c", bootstrap, *tests, "-q", "-p", "no:cacheprovider"],
                       cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
