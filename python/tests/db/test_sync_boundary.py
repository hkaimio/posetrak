# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Wire-contract, ownership and offline import boundary checks."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import jsonschema
import pytest

from posetrak.sync.from_analysis import compile_time_map, fingerprint
from posetrak.sync.identity import frame_ledger_bytes, frame_ledger_id
from posetrak.sync.time_map import TimeMap

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "testdata/optical-neutral-v3.json"
SCHEMA = ROOT / "python/posetrak/sync/schemas/time-map-v2.schema.json"


def test_literal_ledger_bytes_and_hashes():
    data = json.loads((ROOT / "testdata/frame-ledger-digest-v1.json").read_text())
    for vector in data["vectors"]:
        assert frame_ledger_bytes(vector["ledger"]).hex() == vector["utf8_hex"]
        assert frame_ledger_id(vector["ledger"]) == vector["sha256"]


def test_compiler_preserves_recorded_policy_results_and_schema():
    fixture = json.loads(FIXTURE.read_text())
    document = compile_time_map(fixture["neutral"])
    assert document == fixture["expected_time_map"]
    schema = json.loads(SCHEMA.read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(document)
    timeline = TimeMap(document)
    assert timeline.time_for_frame(timeline.address("a", 0)).usable
    assert timeline.time_for_frame(timeline.address("d", 0)).reason == "unsupported_interval"
    coarse = timeline.time_for_frame(timeline.address("e", 0))
    assert not coarse.usable and coarse.reason == "unsupported_interval"


@pytest.mark.parametrize("field", ["capture", "request", "source", "epoch", "bank"])
def test_compiler_revalidates_identity_and_reference_inputs(field):
    value = deepcopy(json.loads(FIXTURE.read_text())["neutral"])
    if field == "capture":
        value["capture_id"] = "other"
    elif field == "request":
        value["request"]["policy"]["epoch_shift_s"] = 1.
    elif field == "source":
        value["native_indexes"]["a"]["sha256"] = "0" * 64
    elif field == "epoch":
        value["observed_result"]["videos"][0]["segments"][0]["emission_group_id"] = "other"
    else:
        value["observed_result"]["videos"][0]["segments"][0]["identity_chain_bank"] = 999
    with pytest.raises((ValueError, StopIteration)):
        compile_time_map(value)


def test_core_import_and_markers_need_neither_decoder_nor_gui(tmp_path):
    code = '''
import importlib.abc, json, sys
class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'app', 'sync_device', 'PySide6'}:
            raise AssertionError('Forbidden dependency: '+fullname)
sys.meta_path.insert(0, Forbidden())
from posetrak.sync.from_analysis import compile_time_map
from posetrak.db.time_maps import import_analysis_time_map, load_time_map
from posetrak.db.db import create_session
from pathlib import Path
from posetrak.analysis.shared_pass import SharedAruco
import numpy as np, cv2
fixture=json.load(open(sys.argv[1]))
assert compile_time_map(fixture['neutral']) == fixture['expected_time_map']
folder=Path(sys.argv[2]);folder.mkdir()
conn=create_session(folder/'session.db')
conn.execute("PRAGMA foreign_keys=OFF")
conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','test')")
conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)")
for source in fixture['neutral']['request']['videos']:
    path=folder/(source['video_id']+'.mp4');path.write_bytes(b'video')
    conn.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,first_video_frame,last_video_frame,actual_fps) VALUES (?,'capture',?,?,0,240,120)",(source['video_id'],source['camera_id'],str(path)))
caps=fixture['expected_time_map']['required_capabilities']
config=import_analysis_time_map(conn,'capture',fixture['neutral'],consumer_capabilities=caps)
assert load_time_map(conn,config).document == fixture['expected_time_map']
legacy={'schema':'sync-device.capture-analysis-result.v2','capture_id':'capture','required_capabilities':caps,'time_map':fixture['expected_time_map']}
old=import_analysis_time_map(conn,'capture',legacy,consumer_capabilities=caps)
for path in folder.glob('*.mp4'):path.unlink()
assert load_time_map(conn,old).document == fixture['expected_time_map']
try:
    import_analysis_time_map(conn,'capture',fixture['neutral'],consumer_capabilities=[])
except ValueError as error:
    assert 'capabilities' in str(error)
else:
    raise AssertionError('Capabilities were ignored')
conn.close()
detector=SharedAruco('DICT_4X4_1000')
image=np.full((160,160,3),255,dtype=np.uint8)
marker=cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000),51,100)
image[30:130,30:130]=marker[:,:,None]
assert detector.detector.detect(image,'video',0)[0].marker_id == '51'
'''
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"), PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.run([sys.executable, "-c", code, str(FIXTURE), str(tmp_path / "offline")], text=True, capture_output=True, env=env)
    assert process.returncode == 0, process.stdout + process.stderr


def test_application_detector_imports_reuse_library_types():
    from app.setup.fiducial_markers import ArucoDetector as app_detector
    from posetrak.calibration.fiducial_markers import ArucoDetector
    from app.setup.extrinsics_solver import ObsPoint as app_observation
    from posetrak.calibration.marker_domain import ObsPoint
    assert app_detector is ArucoDetector
    assert app_observation is ObsPoint


def test_qualified_gap_compilation_preserves_recorded_queries():
    fixture = json.loads((ROOT / "testdata/optical-gap-v3.json").read_text())
    timeline = TimeMap(compile_time_map(fixture["neutral"]))
    for query in fixture["queries"]:
        assert timeline.time_for_frame(timeline.address(query["video"], query["ordinal"])).to_dict() == query["expected"]


@pytest.mark.parametrize("field", ["source", "epoch", "reference", "clock", "domain"])
def test_gap_qualification_bindings_are_revalidated(field):
    fixture = json.loads((ROOT / "testdata/optical-gap-v3.json").read_text())
    q = fixture["neutral"]["gap_qualifications"]["a"][0]
    if field == "source":
        q["source_sha256"] = "0" * 64
    elif field == "epoch":
        q["independent_brackets"][0]["emission_group_id"] = "other"
    elif field == "reference":
        q["reference_id"] = "other"
    elif field == "clock":
        q["clock"]["offset_s"] += .01
    else:
        q["pts_segment"] = 1
    with pytest.raises(ValueError):
        compile_time_map(fixture["neutral"])


@pytest.mark.parametrize("mutation", ["capability", "support", "source", "rate"])
def test_wire_schema_rejects_invalid_contract_values(mutation):
    document = deepcopy(json.loads(FIXTURE.read_text())["expected_time_map"])
    if mutation == "capability":
        document["required_capabilities"].append("unknown")
    elif mutation == "support":
        document["videos"]["a"]["intervals"][0]["support_kind"] = "guessed"
    elif mutation == "source":
        document["videos"]["a"]["source_sha256"] = "not-a-sha256"
    else:
        document["videos"]["a"]["models"][0]["rate"] = 0
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text())).validate(document)
