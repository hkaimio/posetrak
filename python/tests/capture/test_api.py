# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of the capture daemon's HTTP/WebSocket API and the control lease."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from pipeline.capture.api import create_app  # noqa: E402
from pipeline.capture.lease import ControlLease  # noqa: E402
from pipeline.capture.service import CameraSlot, CaptureController, ChecklistItem  # noqa: E402
from posetrak.db.db import create_mocap_session, create_session  # noqa: E402
from tests.capture.scripted_driver import ScriptedDriver  # noqa: E402

TOKEN = "s3cret-token"
A = {"Authorization": f"Bearer {TOKEN}", "X-Client-Id": "phone-a"}
B = {"Authorization": f"Bearer {TOKEN}", "X-Client-Id": "phone-b"}


def make_app(tmp_path: Path, drivers=None, checklist=None, lease_timeout_s=30.0, web_dir=None):
    drivers = drivers if drivers is not None else [ScriptedDriver("cam0"), ScriptedDriver("cam1")]

    def factory() -> CaptureController:
        session = create_session(tmp_path / "s.db")
        sid = create_mocap_session(session, location="test")
        slots = [CameraSlot(d.label, f"inst-{d.label}", d) for d in drivers]
        return CaptureController(slots, session, sid, checklist=checklist, command_timeout_s=2.0)

    return create_app(factory, TOKEN, lease_timeout_s=lease_timeout_s, web_dir=web_dir), drivers


@pytest.fixture()
def client(tmp_path: Path):
    app, _ = make_app(tmp_path)
    with TestClient(app) as c:
        yield c


def lease(client, headers=A, **body):
    return client.post("/api/lease", json=body, headers=headers)


# -- authentication -----------------------------------------------------------


def test_api_requires_token(client: TestClient) -> None:
    assert client.get("/api/state").status_code == 401
    assert client.get("/api/state", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/state", headers={"Authorization": TOKEN}).status_code == 401
    assert client.get("/api/state", headers=A).status_code == 200
    assert client.get(f"/api/state?token={TOKEN}").status_code == 200
    assert client.post("/api/capture/arm").status_code == 401


def test_websocket_requires_token(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/api/events?token=wrong"):
            pass
    assert exc.value.code == 4401
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/events"):
            pass


def test_empty_token_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        create_app(lambda: None, "")


def test_static_files_need_no_token(tmp_path: Path) -> None:
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<h1>capture</h1>", encoding="utf-8")
    app, _ = make_app(tmp_path, web_dir=web)
    with TestClient(app) as c:
        assert c.get("/").status_code == 200 and "capture" in c.get("/").text
        assert c.get("/api/state").status_code == 401
        assert c.get("/").headers["Cache-Control"] == "no-cache"


# -- state ----------------------------------------------------------------------


def test_state_snapshot(client: TestClient) -> None:
    state = client.get("/api/state", headers=A).json()
    assert state["phase"] == "idle"
    assert set(state["cameras"]) == {"cam0", "cam1"}
    assert state["cameras"]["cam0"]["state"] == "ready"
    assert state["lease"] == {"holder": None, "label": None, "expires_in_s": None}


# -- lease -------------------------------------------------------------------------


def test_commands_need_the_lease(client: TestClient) -> None:
    assert client.post("/api/capture/arm", headers=A).status_code == 409
    no_id = {"Authorization": f"Bearer {TOKEN}"}
    assert client.post("/api/capture/arm", headers=no_id).status_code == 400
    assert lease(client, A, label="Harri's phone").status_code == 200
    assert client.post("/api/capture/arm", headers=A).status_code == 200


def test_second_client_is_view_only_until_takeover(client: TestClient) -> None:
    assert lease(client, A, label="phone").status_code == 200
    denied = lease(client, B, label="tablet")
    assert denied.status_code == 409 and denied.json()["detail"]["lease"]["holder"] == "phone-a"
    assert client.post("/api/capture/arm", headers=B).status_code == 409
    assert client.get("/api/state", headers=B).status_code == 200  # viewing is always allowed

    assert lease(client, B, label="tablet", takeover=True).status_code == 200
    assert client.post("/api/capture/arm", headers=A).status_code == 409
    assert client.post("/api/capture/arm", headers=B).status_code == 200


def test_lease_release_and_refresh(client: TestClient) -> None:
    lease(client, A)
    assert client.delete("/api/lease", headers=B).json()["holder"] == "phone-a"  # not the holder: no effect
    assert client.delete("/api/lease", headers=A).json()["holder"] is None
    assert lease(client, B).status_code == 200


def test_lease_expires_without_refresh(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, lease_timeout_s=0.3)
    with TestClient(app) as c:
        assert lease(c, A).status_code == 200
        assert lease(c, B).status_code == 409
        time.sleep(0.4)
        assert lease(c, B).status_code == 200  # the lapsed lease did not block the operator


def test_lease_unit_semantics() -> None:
    now = [0.0]
    ls = ControlLease(10.0, clock=lambda: now[0])
    assert ls.acquire("a", "A").granted
    assert not ls.acquire("b").granted
    now[0] = 9.0
    assert ls.holds("a")  # a successful check refreshes
    now[0] = 18.0
    assert ls.holds("a")
    now[0] = 40.0
    assert not ls.holds("a") and ls.info().holder is None
    first = ls.acquire("a")
    taken = ls.acquire("b", takeover=True)
    assert first.granted and taken.granted and taken.taken_from == "a"
    assert not ls.release("a") and ls.release("b")


# -- commands -----------------------------------------------------------------------


def test_full_capture_over_http(client: TestClient) -> None:
    lease(client, A)
    armed = client.post("/api/capture/arm", headers=A).json()
    assert armed["ready"] and set(armed["cameras"]) == {"cam0", "cam1"}

    started = client.post("/api/capture/start", json={"label": "take 1"}, headers=A).json()
    assert started["ok"] and started["capture_id"]
    assert started["outcomes"]["cam0"]["confirm_ts"]
    assert client.get("/api/state", headers=A).json()["phase"] == "recording"

    stopped = client.post("/api/capture/stop", headers=A).json()
    assert stopped["ok"] and client.get("/api/state", headers=A).json()["phase"] == "stopped"


def test_wrong_phase_is_a_conflict_not_an_error(client: TestClient) -> None:
    lease(client, A)
    r = client.post("/api/capture/stop", headers=A)
    assert r.status_code == 409 and "cannot stop" in r.json()["detail"]["error"]
    assert client.post("/api/capture/start", json={}, headers=A).status_code == 409


def test_checklist_and_unknown_items(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, checklist=[ChecklistItem("mode", "Mode set")])
    with TestClient(app) as c:
        lease(c, A)
        report = c.post("/api/capture/arm", headers=A).json()
        assert not report["ready"] and report["open_checklist"] == ["mode"]
        assert c.post("/api/checklist/mode", json={"done": True}, headers=A).status_code == 200
        assert c.post("/api/checklist/nope", json={}, headers=A).status_code == 404
        assert c.post("/api/capture/arm", headers=A).json()["ready"]
        item = c.get("/api/state", headers=A).json()["checklist"][0]
        assert item["done"] is True


def test_partial_failure_and_override_over_http(tmp_path: Path) -> None:
    bad = ScriptedDriver("cam1")
    bad.start_error = "camera busy"
    app, _ = make_app(tmp_path, drivers=[ScriptedDriver("cam0"), bad])
    with TestClient(app) as c:
        lease(c, A)
        c.post("/api/capture/arm", headers=A)
        started = c.post("/api/capture/start", json={}, headers=A).json()
        assert not started["ok"] and started["outcomes"]["cam1"]["error"] == "camera busy"
        state = c.get("/api/state", headers=A).json()
        assert [a["kind"] for a in state["alerts"]] == ["start_failed"]
        assert c.post("/api/cameras/cam1/override", json={"recording": True}, headers=A).status_code == 200
        assert c.get("/api/state", headers=A).json()["alerts"] == []
        assert c.post("/api/cameras/nope/override", json={"recording": True}, headers=A).status_code == 404


def test_disable_camera_and_manual_fallback(client: TestClient) -> None:
    lease(client, A)
    assert client.post("/api/cameras/cam1/enabled", json={"enabled": False}, headers=A).status_code == 200
    assert client.get("/api/state", headers=A).json()["cameras"]["cam1"]["enabled"] is False
    assert client.post("/api/cameras/cam0/manual", headers=A).status_code == 200
    assert client.get("/api/state", headers=A).json()["cameras"]["cam0"]["confidence"] == "manual"


# -- event stream --------------------------------------------------------------------


def drain_until(ws, predicate, limit=50):
    seen = []
    for _ in range(limit):
        msg = ws.receive_json()
        seen.append(msg)
        if predicate(msg):
            return seen
    raise AssertionError(f"condition not reached; saw {[m.get('kind') for m in seen]}")


def test_event_stream_delivers_ordered_events(client: TestClient) -> None:
    lease(client, A)
    with client.websocket_connect(f"/api/events?token={TOKEN}") as ws:
        first = ws.receive_json()
        assert first["type"] == "snapshot" and first["phase"] == "idle"
        client.post("/api/capture/arm", headers=A)
        seen = drain_until(ws, lambda m: m.get("kind") == "phase" and m["data"]["phase"] == "armed")
        seqs = [m["seq"] for m in seen]
        assert seqs == sorted(seqs) and seqs[0] > first["seq"]
        assert [m["data"]["phase"] for m in seen if m["kind"] == "phase"] == ["arming", "armed"]


def test_reconnect_snapshot_equals_live_state(client: TestClient) -> None:
    lease(client, A)
    client.post("/api/capture/arm", headers=A)
    client.post("/api/capture/start", json={}, headers=A)
    live = client.get("/api/state", headers=A).json()
    with client.websocket_connect(f"/api/events?token={TOKEN}") as ws:
        snap = ws.receive_json()
    snap.pop("type")
    for state in (snap, live):
        state["lease"].pop("expires_in_s")  # a running countdown
        assert state.pop("recording_s") >= 0  # a running count
    assert snap == live


def test_lease_changes_are_broadcast(client: TestClient) -> None:
    with client.websocket_connect(f"/api/events?token={TOKEN}") as ws:
        ws.receive_json()
        lease(client, A, label="phone")
        msg = drain_until(ws, lambda m: m.get("kind") == "lease")[-1]
        assert msg["data"]["holder"] == "phone-a"


# -- capture modes ----------------------------------------------------------------------------


def test_arm_takes_a_setup_and_mode_overrides(tmp_path: Path) -> None:
    from pipeline.capture.config import SetupConfig
    from pipeline.capture.devices import ModeSpec
    from pipeline.capture.modes import ModePlanner, PlannedCamera, model_keys

    modes = (
        ModeSpec("m1", "4K", 3840, 2160, 120, {"resolution": "4K"}),
        ModeSpec("m2", "1080", 1920, 1080, 30, {"resolution": "1080"}),
    )
    driver = ScriptedDriver("cam0")
    planner = ModePlanner(
        [PlannedCamera("cam0", model_keys("GoPro", "Hero13"), "GoPro Hero13", modes, driver)],
        (SetupConfig("s", {"Hero13": "4K"}),),
    )

    def factory() -> CaptureController:
        session = create_session(tmp_path / "s.db")
        sid = create_mocap_session(session, location="test")
        return CaptureController([CameraSlot("cam0", "inst-cam0", driver)], session, sid, planner=planner)

    app = create_app(factory, TOKEN, web_dir=None)
    with TestClient(app) as client:
        lease(client)
        state = client.get("/api/state", headers=A).json()
        assert state["modes"]["setups"] == ["s"] and state["modes"]["cameras"]["cam0"]["modes"] == ["4K", "1080"]
        assert client.post("/api/capture/arm", json={"setup": "nope"}, headers=A).status_code == 400
        armed = client.post("/api/capture/arm", json={"modes": {"cam0": "1080"}}, headers=A)
        assert armed.status_code == 200 and armed.json()["ready"]
        assert driver.armed_with == {"resolution": "1080"}
        assert client.post("/api/capture/arm", headers=A).json()["ready"]  # no body at all
        assert driver.armed_with == {"resolution": "4K"}


def test_bookmarks_over_http(client: TestClient) -> None:
    assert client.post("/api/bookmarks", json={}, headers=A).status_code == 409  # no lease
    lease(client, A, label="phone")
    r = client.post("/api/bookmarks", json={}, headers=A)
    assert r.status_code == 409 and "while recording" in r.json()["detail"]["error"]
    client.post("/api/capture/arm", headers=A)
    client.post("/api/capture/start", json={"label": "take 1"}, headers=A)
    with client.websocket_connect(f"/api/events?token={TOKEN}") as ws:
        ws.receive_json()  # snapshot
        time.sleep(0.3)  # a press 200 ms ago must fall after the start
        mark = client.post("/api/bookmarks", json={"pressed_ago_ms": 200}, headers=A).json()
        assert (mark["pressed_ago_ms"], mark["created_by"], mark["deleted"]) == (200, "web:phone", 0)
        event = ws.receive_json()
        assert event["kind"] == "bookmark" and event["data"]["id"] == mark["id"]
    assert client.post("/api/bookmarks", json={"pressed_ago_ms": -1}, headers=A).status_code == 422
    assert client.patch(f"/api/bookmarks/{mark['id']}", json={"note": "clap"}, headers=A).json()["note"] == "clap"
    assert client.patch(f"/api/bookmarks/{mark['id']}", json={"deleted": True}, headers=A).json()["deleted"] == 1
    assert client.patch("/api/bookmarks/nope", json={"note": "x"}, headers=A).status_code == 404
    listed = client.get("/api/bookmarks", headers={"Authorization": A["Authorization"]}).json()
    assert [(b["id"], b["note"], b["deleted"]) for b in listed] == [(mark["id"], "clap", 1)]
    assert client.get("/api/state", headers=A).json()["bookmarks"] == listed


def test_a_resent_bookmark_with_the_client_id_is_not_added_twice(client: TestClient) -> None:
    lease(client, A, label="phone")
    client.post("/api/capture/arm", headers=A)
    client.post("/api/capture/start", json={"label": "take 1"}, headers=A)
    press = {"id": str(uuid.uuid4()), "pressed_ago_ms": 0}
    first = client.post("/api/bookmarks", json=press, headers=A)
    assert first.status_code == 200 and first.json()["id"] == press["id"]
    client.post("/api/capture/stop", headers=A)
    client.post("/api/capture/arm", headers=A)
    # the response was lost; the resend comes after the stop, even after the next arm
    again = client.post("/api/bookmarks", json={**press, "pressed_ago_ms": 5000}, headers=A)
    assert again.status_code == 200 and again.json() == first.json()
    capture_id = first.json()["capture_id"]
    listed = client.get(f"/api/bookmarks?capture_id={capture_id}", headers={"Authorization": A["Authorization"]})
    assert [b["id"] for b in listed.json()] == [press["id"]]
    assert client.post("/api/bookmarks", json={"id": "not-a-uuid"}, headers=A).status_code == 422


def test_plans_over_http(client: TestClient) -> None:
    token_only = {"Authorization": A["Authorization"]}
    plans = client.get("/api/plans", headers=token_only).json()
    beacon = next(p for p in plans if p["name"] == "Wand extrinsics (beacon)")
    assert [t["id"] for t in beacon["topics"]] == ["floor-origin", "floor-ends"]
    assert client.get("/api/state", headers=A).json()["plans"] == plans
    assert client.put("/api/next-capture/plan", json={"plan_id": beacon["id"]}, headers=A).status_code == 409  # no lease
    lease(client, A, label="phone")
    assert client.put("/api/next-capture/plan", json={"plan_id": "nope"}, headers=A).status_code == 404
    with client.websocket_connect(f"/api/events?token={TOKEN}") as ws:
        assert ws.receive_json()["next_plan_id"] is None  # snapshot
        assert client.put("/api/next-capture/plan", json={"plan_id": beacon["id"]}, headers=A).json() == {
            "plan_id": beacon["id"]}
        event = ws.receive_json()
        assert (event["kind"], event["data"]) == ("next_plan", {"plan_id": beacon["id"]})
    client.post("/api/capture/arm", headers=A)
    started = client.post("/api/capture/start", json={"label": "wand"}, headers=A).json()
    state = client.get("/api/state", headers=A).json()
    assert (state["capture"]["plan_id"], state["next_plan_id"]) == (beacon["id"], None)
    press = {"id": str(uuid.uuid4()), "topic_id": "floor-origin"}
    mark = client.post("/api/bookmarks", json=press, headers=A).json()
    assert (mark["capture_id"], mark["plan_id"], mark["topic_id"]) == (started["capture_id"], beacon["id"], "floor-origin")
    assert client.post("/api/bookmarks", json={"topic_id": "timing-hold"}, headers=A).status_code == 404
    assert client.put("/api/next-capture/plan", json={"plan_id": None}, headers=A).status_code == 200


# -- timing analysis --------------------------------------------------------------


def test_any_client_retries_a_timing_and_nothing_is_analysed_while_recording(tmp_path: Path) -> None:
    from pipeline.capture.wand_ingestion import WandIngestion

    def factory() -> CaptureController:
        session = create_session(tmp_path / "s.db")
        sid = create_mocap_session(session, location="test")
        ctl = CaptureController([CameraSlot("cam0", "inst-cam0", ScriptedDriver("cam0"))], session, sid,
                                command_timeout_s=2.0)
        ctl._wand = WandIngestion(tmp_path / "s.db", ctl.bus, settling_s=0)  # no target: every analysis says so
        ctl._wand.records["c"] = dict(capture_id="c", number=1, attempts=2, requested={}, state="not_analyzed",
                                      reason="the analysis failed 2 times: no LEDs")
        return ctl

    def view(c):
        return c.get("/api/state", headers=B).json()["wand_analysis"]["captures"]["c"]["view"]

    def until(c, word):
        deadline = time.monotonic() + 5
        while view(c)["word"] != word and time.monotonic() < deadline:
            time.sleep(0.02)
        assert view(c)["word"] == word

    with TestClient(create_app(factory, TOKEN)) as c:
        assert view(c)["can_retry"] and view(c)["reason"] == "the analysis failed 2 times: no LEDs"
        lease(c, A)
        assert c.post("/api/wand/c/retry").status_code == 401
        assert c.post("/api/wand/c/cancel", headers=B).status_code == 409
        assert c.post("/api/wand/unknown/retry", headers=B).status_code == 409
        assert c.post("/api/capture/arm", headers=A).status_code == 200
        assert c.post("/api/capture/start", json={}, headers=A).status_code == 200
        assert c.post("/api/wand/c/retry", headers=B).status_code == 200
        until(c, "Paused while recording")
        time.sleep(0.2)
        assert view(c)["word"] == "Paused while recording"
        assert c.post("/api/capture/stop", headers=A).status_code == 200
        until(c, "Not timed")
        assert "wand_request" in view(c)["reason"]


def test_captures_are_listed_and_an_earlier_one_can_be_named(client: TestClient) -> None:
    lease(client)
    for name in ("first", "second"):
        client.post("/api/capture/arm", headers=A)
        client.post("/api/capture/start", json={"label": name}, headers=A)
        assert client.get("/api/state", headers=A).json()["recording_s"] >= 0
        client.post("/api/capture/stop", headers=A)
    assert client.get("/api/state", headers=A).json()["recording_s"] is None
    newest, first = client.get("/api/captures", headers=B).json()
    assert (newest["number"], newest["label"], first["label"]) == (2, "second", "first")
    assert first["cameras"] == 2 and first["no_video"] == ["cam0", "cam1"] and first["started_utc"]
    assert client.get(f"/api/captures/{first['id']}/videos", headers=B).json() == []  # copying is not set up

    with client.websocket_connect(f"/api/events?token={TOKEN}") as ws:
        ws.receive_json()
        body = {"label": "renamed", "notes": "n", "capture_id": first["id"]}
        assert client.post("/api/capture/info", json=body, headers=B).status_code == 409
        assert client.post("/api/capture/info", json=body, headers=A).status_code == 200
        event = ws.receive_json()
        assert (event["kind"], event["data"]) == ("capture_changed", {"capture_id": first["id"]})
    newest, first = client.get("/api/captures", headers=B).json()
    assert (newest["label"], first["label"], first["notes"]) == ("second", "renamed", "n")
    assert client.post("/api/capture/info", json={**body, "capture_id": "none"}, headers=A).status_code == 404


def test_a_failed_start_is_no_longer_reported_once_the_camera_is_armed_again(tmp_path: Path) -> None:
    app, drivers = make_app(tmp_path)
    drivers[1].start_error = "no answer"
    with TestClient(app) as c:
        lease(c)
        c.post("/api/capture/arm", headers=A)
        c.post("/api/capture/start", json={}, headers=A)
        c.post("/api/capture/stop", headers=A)
        assert [a["kind"] for a in c.get("/api/state", headers=A).json()["alerts"]][:1] == ["start_failed"]
        c.post("/api/capture/arm", headers=A)
        assert c.get("/api/state", headers=A).json()["alerts"] == []
