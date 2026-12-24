# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP + WebSocket API of the capture daemon.

``GET /api/state``                       controller snapshot plus the lease
``WebSocket /api/events?token=...``      snapshot, then every controller event
``POST /api/lease``                      take or refresh the control lease
``DELETE /api/lease``                    release it
``POST /api/capture/{arm,start,stop}``   capture commands (lease holder only)
``POST /api/checklist/{item}``           tick or untick a checklist item
``POST /api/cameras/{label}/override``   record a by-hand start/stop
``POST /api/cameras/{label}/enabled``    include or exclude a camera
``POST /api/cameras/{label}/manual``     fall back to manual operation
``POST /api/bookmarks``                  bookmark the recording capture (``pressed_ago_ms`` ago; ``id`` deduplicates;
                                         ``topic_id`` for a topic button of the capture's plan)
``PATCH /api/bookmarks/{id}``            change a bookmark's note, or undo it
``GET /api/captures``                    the captures of the daemon's session, newest first
``GET /api/captures/{id}``               the videos of a capture's cameras, its folder, what it was timed with and
                                         when it was last exported
``POST /api/captures/{id}/skip-camera``  no video of a camera (``camera_id``) will come; ``skipped`` false: undo
``GET /api/timing-targets``              the beacons and wands that captures can be timed with
``PUT /api/timing-target``               choose the one (``id``) for the captures that start from now on
``POST /api/capture/info``               name and comments of the current (or ``capture_id``) capture
``GET /api/bookmarks``                   the bookmarks of the current (or ``capture_id``) capture
``GET /api/plans``                       the plans that can be chosen for a capture
``PUT /api/next-capture/plan``           choose the next capture's plan (``plan_id``, null for none)
``POST /api/wand/{capture_id}/retry``    analyse a capture's timing again (any client, no lease)
``POST /api/captures/{id}/export``       write a capture to ``capture.db`` in its folder (any client, no lease)
``POST /api/wand/{capture_id}/cancel``   stop the timing analysis of a capture

Every ``/api`` request carries the access token, as ``Authorization: Bearer
<token>`` or a ``token`` query parameter (browsers cannot set headers on a
WebSocket). Commands also carry ``X-Client-Id``, a random id the client keeps;
only the lease holder's id is accepted. Retrying a timing analysis or exporting a capture is not such a
command: it sends nothing to a camera, does not run while a take is recording and does
the same however often it is asked for, so any client may do it. Static files (the web UI) are served
without a token: they contain nothing secret and must load before the page
knows the token.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import logging
import secrets
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pipeline.capture.lease import DEFAULT_TIMEOUT_S, ControlLease
from pipeline.capture.modes import ModeError
from pipeline.capture.service import ArmReport, CaptureController, CaptureReport, CaptureStateError

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"


class _RevalidatedFiles(StaticFiles):
    """Static files a browser must revalidate on every load.

    Without a cache header a browser may reuse an old copy of the UI for hours, which
    leaves it out of step with the API of a newer daemon.
    """

    async def get_response(self, path, scope):  # type: ignore[no-untyped-def]
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


class LeaseRequest(BaseModel):
    label: str | None = None
    takeover: bool = False


class ArmRequest(BaseModel):
    #: setup that chooses the capture modes; None takes the default one
    setup: str | None = None
    #: camera label -> mode name, overriding the setup for this capture
    modes: dict[str, str] | None = None


class AutoOffloadRequest(BaseModel):
    enabled: bool


class ResumeOffloadRequest(BaseModel):
    capture_id: str


class CaptureInfoRequest(BaseModel):
    #: captures.id; None: the current capture
    capture_id: str | None = None
    label: str = ""
    notes: str = ""


class StartRequest(BaseModel):
    label: str | None = None
    notes: str | None = None
    force: bool = False


class TickRequest(BaseModel):
    done: bool = True


class OverrideRequest(BaseModel):
    recording: bool


class EnabledRequest(BaseModel):
    enabled: bool


class BookmarkRequest(BaseModel):
    #: id the client made for the press, so that a resend after a lost response does not add it twice
    id: uuid.UUID | None = None
    #: how long before the request the press happened, for a press the client had to queue
    pressed_ago_ms: int = Field(0, ge=0)
    note: str | None = None
    #: topic of the capture's plan whose button was pressed; None for a plain bookmark
    topic_id: str | None = None


class NextPlanRequest(BaseModel):
    #: capture_plans.id; None: the next capture has no plan
    plan_id: str | None = None


class SkipCameraRequest(BaseModel):
    #: camera_instances.id
    camera_id: str
    #: False: a video may come after all
    skipped: bool = True


class TimingTargetRequest(BaseModel):
    #: id of one of GET /api/timing-targets; never a path
    id: str


class BookmarkChange(BaseModel):
    #: new note; "" clears it; None leaves it
    note: str | None = None
    #: undo the bookmark (it cannot be redone)
    deleted: bool = False


def _arm_report(report: ArmReport) -> dict[str, Any]:
    return {
        "ready": report.ready,
        "cameras": {k: dataclasses.asdict(v) for k, v in report.cameras.items()},
        "problems": {k: list(v) for k, v in report.problems.items()},
        "open_checklist": list(report.open_checklist),
    }


def _capture_report(report: CaptureReport) -> dict[str, Any]:
    return {
        "ok": report.ok,
        "capture_id": report.capture_id,
        "outcomes": {k: dataclasses.asdict(v) for k, v in report.outcomes.items()},
    }


def create_app(
    controller_factory: Callable[[], CaptureController],
    token: str,
    *,
    lease_timeout_s: float = DEFAULT_TIMEOUT_S,
    web_dir: Path | None = WEB_DIR,
) -> FastAPI:
    """Build the API around a controller.

    The controller is created by *controller_factory* on the server's event
    loop thread (its database connection must be used from that thread only)
    and connected during application startup.
    """
    if not token:
        raise ValueError("an access token is required")

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        controller = controller_factory()
        app.state.controller = controller
        app.state.lease = ControlLease(lease_timeout_s)
        await controller.connect()

        async def sweep() -> None:
            while True:
                await asyncio.sleep(1.0)
                if app.state.lease.sweep():
                    controller.bus.publish("lease", **_lease_dict(app.state.lease))

        sweeper = asyncio.create_task(sweep())
        try:
            yield
        finally:
            sweeper.cancel()
            await controller.close()

    app = FastAPI(title="posetrak capture", lifespan=lifespan)

    def check_token(authorization: str | None = Header(None), token_q: str | None = Query(None, alias="token")) -> None:
        supplied = token_q
        if authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:]
        if supplied is None or not secrets.compare_digest(supplied.encode(), token.encode()):
            raise HTTPException(401, "unauthorized")

    def lease_holder(request: Request, x_client_id: str | None = Header(None)) -> str:
        if not x_client_id:
            raise HTTPException(400, "X-Client-Id header required")
        if not request.app.state.lease.holds(x_client_id):
            raise HTTPException(409, {"error": "not lease holder", "lease": _lease_dict(request.app.state.lease)})
        return x_client_id

    def controller_of(request: Request) -> CaptureController:
        return request.app.state.controller

    def _lease_dict(lease: ControlLease) -> dict[str, Any]:
        info = lease.info()
        return {"holder": info.holder, "label": info.label, "expires_in_s": info.expires_in_s}

    api = APIRouter(prefix="/api", dependencies=[Depends(check_token)])

    @api.get("/state")
    async def state(request: Request) -> dict[str, Any]:
        return {**controller_of(request).snapshot(), "lease": _lease_dict(request.app.state.lease)}

    @api.post("/lease")
    async def take_lease(
        body: LeaseRequest, request: Request, x_client_id: str | None = Header(None)
    ) -> dict[str, Any]:
        if not x_client_id:
            raise HTTPException(400, "X-Client-Id header required")
        lease: ControlLease = request.app.state.lease
        result = lease.acquire(x_client_id, body.label, takeover=body.takeover)
        if not result.granted:
            raise HTTPException(409, {"error": "lease held by another client", "lease": _lease_dict(lease)})
        controller_of(request).bus.publish("lease", taken_from=result.taken_from, **_lease_dict(lease))
        return _lease_dict(lease)

    @api.delete("/lease")
    async def release_lease(request: Request, x_client_id: str | None = Header(None)) -> dict[str, Any]:
        lease: ControlLease = request.app.state.lease
        if x_client_id and lease.release(x_client_id):
            controller_of(request).bus.publish("lease", **_lease_dict(lease))
        return _lease_dict(lease)

    @api.get("/bookmarks")
    async def bookmarks(request: Request, capture_id: str | None = None) -> list[dict[str, Any]]:
        return controller_of(request).bookmarks(capture_id)

    @api.get("/captures")
    async def captures(request: Request) -> list[dict[str, Any]]:
        return controller_of(request).captures()


    @api.get("/plans")
    async def plans(request: Request) -> list[dict[str, Any]]:
        return controller_of(request).plans()

    commands = APIRouter(dependencies=[Depends(lease_holder)])

    def _guard(fn):
        @functools.wraps(fn)
        async def run(*args, **kwargs):
            try:
                return await fn(*args, **kwargs)
            except CaptureStateError as exc:
                raise HTTPException(409, {"error": str(exc)}) from exc
            except ModeError as exc:
                raise HTTPException(400, {"error": str(exc)}) from exc
            except KeyError as exc:
                raise HTTPException(404, f"unknown {exc}") from exc

        return run

    @api.get("/captures/{capture_id}")
    @_guard
    async def capture_details(capture_id: str, request: Request) -> dict[str, Any]:
        return await controller_of(request).capture_details(capture_id)

    @api.get("/timing-targets")
    async def timing_targets(request: Request) -> list[dict[str, Any]]:
        return controller_of(request).timing_targets()

    @commands.put("/timing-target")
    @_guard
    async def choose_timing_target(body: TimingTargetRequest, request: Request) -> dict[str, Any]:
        controller_of(request).choose_timing_target(body.id)
        return {"id": body.id}

    @commands.post("/captures/{capture_id}/skip-camera")
    @_guard
    async def skip_camera(capture_id: str, body: SkipCameraRequest, request: Request) -> dict[str, Any]:
        await controller_of(request).skip_camera(capture_id, body.camera_id, body.skipped)
        return {"ok": True}

    @commands.post("/capture/arm")
    @_guard
    async def arm(request: Request, body: ArmRequest | None = None) -> dict[str, Any]:
        body = body or ArmRequest()
        return _arm_report(await controller_of(request).arm(body.setup, body.modes))

    @commands.post("/capture/start")
    @_guard
    async def start(body: StartRequest, request: Request) -> dict[str, Any]:
        return _capture_report(await controller_of(request).start_capture(body.label, force=body.force, notes=body.notes))

    @commands.post("/capture/info")
    @_guard
    async def capture_info(body: CaptureInfoRequest, request: Request) -> dict[str, Any]:
        controller_of(request).set_capture_info(body.label, body.notes, body.capture_id)
        return {"ok": True}

    @commands.post("/capture/offload")
    @_guard
    async def offload(request: Request) -> dict[str, Any]:
        controller_of(request).offload_now()
        return {"ok": True}

    @commands.post("/offload/delete-after")
    @_guard
    async def delete_after_offload(body: AutoOffloadRequest, request: Request) -> dict[str, Any]:
        controller_of(request).set_delete_after_offload(body.enabled)
        return {"ok": True}

    @commands.post("/offload/resume")
    @_guard
    async def resume_offload(body: ResumeOffloadRequest, request: Request) -> dict[str, Any]:
        await controller_of(request).resume_offload(body.capture_id)
        return {"ok": True}

    @commands.post("/offload/cancel")
    @_guard
    async def cancel_offload(request: Request) -> dict[str, Any]:
        controller_of(request).cancel_offload()
        return {"ok": True}

    @commands.post("/wand/{capture_id}/cancel")
    @_guard
    async def cancel_wand(capture_id: str, request: Request) -> dict[str, Any]:
        controller_of(request).cancel_wand(capture_id)
        return {"ok": True}

    @api.post("/wand/{capture_id}/retry")
    @_guard
    async def retry_wand(capture_id: str, request: Request) -> dict[str, Any]:
        controller_of(request).retry_wand(capture_id)
        return {"ok": True}

    @api.post("/captures/{capture_id}/export")
    @_guard
    async def export_capture(capture_id: str, request: Request) -> dict[str, Any]:
        await controller_of(request).export_capture(capture_id)
        return {"ok": True}

    @commands.post("/offload/auto")
    @_guard
    async def auto_offload(body: AutoOffloadRequest, request: Request) -> dict[str, Any]:
        controller_of(request).set_auto_offload(body.enabled)
        return {"ok": True}

    @commands.post("/capture/stop")
    @_guard
    async def stop(request: Request) -> dict[str, Any]:
        return _capture_report(await controller_of(request).stop_capture())

    @commands.post("/checklist/{item}")
    @_guard
    async def tick(item: str, body: TickRequest, request: Request) -> dict[str, Any]:
        controller_of(request).tick(item, body.done)
        return {"item": item, "done": body.done}

    @commands.post("/cameras/{label}/override")
    @_guard
    async def override(label: str, body: OverrideRequest, request: Request) -> dict[str, Any]:
        controller_of(request).operator_override(label, body.recording)
        return {"label": label, "recording": body.recording}

    @commands.post("/cameras/{label}/enabled")
    @_guard
    async def enabled(label: str, body: EnabledRequest, request: Request) -> dict[str, Any]:
        await controller_of(request).set_enabled(label, body.enabled)
        return {"label": label, "enabled": body.enabled}

    @commands.post("/cameras/{label}/manual")
    @_guard
    async def manual(label: str, request: Request) -> dict[str, Any]:
        await controller_of(request).fallback_to_manual(label)
        return {"label": label, "manual": True}

    @commands.post("/bookmarks")
    @_guard
    async def add_bookmark(body: BookmarkRequest, request: Request) -> dict[str, Any]:
        label = request.app.state.lease.info().label
        return controller_of(request).add_bookmark(
            pressed_ago_ms=body.pressed_ago_ms, note=body.note, created_by=f"web:{label}" if label else "web",
            bookmark_id=str(body.id) if body.id else None, topic_id=body.topic_id,
        )

    @commands.put("/next-capture/plan")
    @_guard
    async def next_plan(body: NextPlanRequest, request: Request) -> dict[str, Any]:
        controller_of(request).set_next_plan(body.plan_id)
        return {"plan_id": body.plan_id}

    @commands.patch("/bookmarks/{bookmark_id}")
    @_guard
    async def change_bookmark(bookmark_id: str, body: BookmarkChange, request: Request) -> dict[str, Any]:
        return controller_of(request).update_bookmark(bookmark_id, note=body.note, delete=body.deleted)

    api.include_router(commands)
    app.include_router(api)

    @app.websocket("/api/events")
    async def events(ws: WebSocket, token_q: str | None = Query(None, alias="token")) -> None:
        if token_q is None or not secrets.compare_digest(token_q.encode(), token.encode()):
            await ws.close(code=4401)
            return
        await ws.accept()
        controller: CaptureController = ws.app.state.controller
        # Subscribe before taking the snapshot so no event falls in between;
        # events with seq <= snapshot.seq are already reflected in it.
        async with controller.bus.subscribe() as queue:
            await ws.send_json(
                {"type": "snapshot", **controller.snapshot(), "lease": _lease_dict(ws.app.state.lease)}
            )
            try:
                while True:
                    event = await queue.get()
                    await ws.send_json(
                        {"type": "event", "seq": event.seq, "kind": event.kind, "ts": event.ts, "data": event.data}
                    )
            except (WebSocketDisconnect, RuntimeError):
                return

    if web_dir is not None and web_dir.is_dir():
        app.mount("/", _RevalidatedFiles(directory=web_dir, html=True), name="web")

    return app
