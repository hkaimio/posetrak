// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  armedCount, blockers, bookmarkOffset, bookmarkRows, captureList, capturePlan, captureState, chosenSetup, copyAlerts, doneTopics,
  formatDuration, formatStorage, generalAlerts, initialState, isTaking, landing, leftOut, offloadSummary, parseRoute, permissions, pressBody,
  reduce, tileView, topicLabel, uuid4,
} from "../../../pipeline/capture/web/store.js";

const cam = (label, extra = {}) => ({ label, state: "ready", enabled: true, ...extra });
const snapshot = (extra = {}) => ({
  type: "snapshot",
  seq: 10,
  phase: "idle",
  capture_id: null,
  cameras: { a: cam("a"), b: cam("b") },
  checklist: [{ id: "mode", label: "Mode set", camera: null, done: false }],
  alerts: [],
  lease: { holder: null, label: null, expires_in_s: null },
  ...extra,
});
const event = (seq, kind, data) => ({ type: "event", seq, kind, ts: "t", data });

test("snapshot replaces state and clears staleness", () => {
  const s = reduce({ ...initialState(), stale: true }, snapshot());
  assert.equal(s.seq, 10);
  assert.equal(s.stale, false);
  assert.deepEqual(Object.keys(s.cameras), ["a", "b"]);
});

test("events already covered by the snapshot are ignored", () => {
  const s = reduce(reduce(initialState(), snapshot()), event(9, "phase", { phase: "armed", capture_id: null }));
  assert.equal(s.phase, "idle");
});

test("events apply in order", () => {
  let s = reduce(initialState(), snapshot());
  s = reduce(s, event(11, "phase", { phase: "armed", capture_id: null }));
  s = reduce(s, event(12, "camera", cam("a", { state: "recording" })));
  s = reduce(s, event(13, "checklist", { item: "mode", done: true }));
  assert.equal(s.phase, "armed");
  assert.equal(s.cameras.a.state, "recording");
  assert.equal(s.checklist[0].done, true);
  assert.equal(s.stale, false);
  assert.equal(s.seq, 13);
});

test("a sequence gap marks the state stale", () => {
  const s = reduce(reduce(initialState(), snapshot()), event(15, "phase", { phase: "armed", capture_id: null }));
  assert.equal(s.stale, true);
});

test("alerts are raised and cleared per camera and kind", () => {
  let s = reduce(initialState(), snapshot());
  const alert = { kind: "link_lost", camera: "a", message: "gone", ts: "t" };
  s = reduce(s, event(11, "alert", { active: true, ...alert }));
  s = reduce(s, event(12, "alert", { active: true, ...alert, kind: "battery_low" }));
  assert.equal(s.alerts.length, 2);
  s = reduce(s, event(13, "alert", { active: false, ...alert }));
  assert.deepEqual(s.alerts.map((a) => a.kind), ["battery_low"]);
});

test("lease events update the holder", () => {
  const s = reduce(
    reduce(initialState(), snapshot()),
    event(11, "lease", { holder: "me", label: "Phone", expires_in_s: 30, taken_from: null }),
  );
  assert.equal(s.lease.holder, "me");
  assert.equal("taken_from" in s.lease, false);
});

test("permissions follow the phase and the lease", () => {
  const base = reduce(initialState(), snapshot({ lease: { holder: "me", label: "p", expires_in_s: 30 } }));
  assert.deepEqual(
    [permissions(base, "me").canArm, permissions(base, "me").canStart, permissions(base, "other").canArm],
    [true, false, false],
  );
  const armed = reduce(base, event(11, "phase", { phase: "armed", capture_id: null }));
  assert.equal(permissions(armed, "me").canStart, true);
  const rec = reduce(armed, event(12, "phase", { phase: "recording", capture_id: "c" }));
  assert.equal(permissions(rec, "me").canStop, true);
  assert.equal(permissions(rec, "me").canArm, false);
});

test("formatting", () => {
  assert.equal(formatDuration(75.9), "01:15");
  assert.equal(formatStorage(null), "–");
  assert.equal(formatStorage(300), "5 min");
  assert.equal(formatStorage(7500), "2 h 5 min");
});

test("the snapshot carries the setups and modes, and a plan event updates the checklist and the setup", () => {
  const modes = { setups: ["a", "b"], default: "a", selected: null, cameras: { a: { modes: ["4K"] } } };
  let s = reduce(initialState(), snapshot({ modes }));
  assert.deepEqual(s.modes.setups, ["a", "b"]);
  s = reduce(s, event(11, "plan", { setup: "b", checklist: [{ id: "mode:a", label: "set a", camera: "a", done: false }] }));
  assert.equal(s.modes.selected, "b");
  assert.deepEqual(s.modes.cameras, modes.cameras);
  assert.deepEqual(s.checklist.map((i) => i.id), ["mode:a"]);
});

test("a snapshot without modes keeps the ones known", () => {
  const withModes = reduce(initialState(), snapshot({ modes: { setups: ["a"], default: "a", selected: "a", cameras: {} } }));
  assert.deepEqual(reduce(withModes, snapshot()).modes.setups, ["a"]);
});

test("the chosen setup falls back from the pick to the last arm, the default and the first setup", () => {
  const state = (modes) => ({ ...initialState(), modes: { setups: ["a", "b"], default: null, selected: null, cameras: {}, ...modes } });
  assert.equal(chosenSetup(state({}), null), "a");
  assert.equal(chosenSetup(state({ default: "b" }), null), "b");
  assert.equal(chosenSetup(state({ default: "b", selected: "a" }), null), "a");
  assert.equal(chosenSetup(state({ default: "b", selected: "a" }), "b"), "b");
  assert.equal(chosenSetup(state({ setups: [] }), null), null);
});

const offloadState = (extra = {}) => ({
  available: true,
  auto: true,
  busy: true,
  capture_id: "c1",
  cameras: {
    a: { state: "copying", files: 1, files_done: 0, bytes_done: 50, bytes_total: 100, error: null, videos: [] },
    b: { state: "failed", files: 1, files_done: 0, bytes_done: 0, bytes_total: 100, error: "ejected", videos: [] },
  },
  ...extra,
});

test("offload events replace the offload state, and arming waits until copying is over", () => {
  let s = reduce(initialState(), snapshot({ lease: { holder: "me", label: "x", expires_in_s: 5 } }));
  assert.equal(permissions(s, "me").canArm, true);
  s = reduce(s, event(11, "offload", offloadState()));
  assert.equal(s.offload.busy, true);
  assert.equal(permissions(s, "me").canArm, false);
  s = reduce(s, event(12, "offload", offloadState({ busy: false })));
  assert.equal(permissions(s, "me").canArm, true);
});

test("a snapshot without offload keeps the known state, and the summary adds the cameras up", () => {
  const s = reduce(reduce(initialState(), snapshot({ offload: offloadState() })), snapshot());
  assert.equal(s.offload.available, true);
  const sum = offloadSummary(s.offload);
  assert.deepEqual([sum.done, sum.total, sum.fraction, sum.failed, sum.cameras], [50, 200, 0.25, 1, 2]);
  assert.equal(offloadSummary(initialState().offload).fraction, 0);
});

const mark = (id, t, extra = {}) => ({ id, capture_id: "c1", pressed_utc: `2026-12-20T10:00:0${t}.000+00:00`, note: null, deleted: 0, ...extra });

test("bookmarks follow the recording capture and stay listed until the cameras are armed again", () => {
  let s = reduce(initialState(), snapshot({ phase: "recording", capture_id: "c1", bookmarks: [mark("a", 2)] }));
  s = reduce(s, event(11, "bookmark", mark("b", 1)));
  s = reduce(s, event(12, "bookmark", mark("a", 2, { note: "grip" })));
  s = reduce(s, event(13, "bookmark", { ...mark("x", 3), capture_id: "old" }));
  assert.deepEqual(s.bookmarks.list.map((b) => [b.id, b.note]), [["b", null], ["a", "grip"]]);
  s = reduce(s, event(14, "phase", { phase: "stopped", capture_id: "c1" }));
  assert.equal(s.bookmarks.list.length, 2);
  // Arming clears them, on the page that saw it and on one that learns of it from a snapshot.
  assert.deepEqual(reduce(s, event(15, "phase", { phase: "arming", capture_id: null })).bookmarks, { captureId: null, list: [] });
  s = reduce(s, snapshot({ seq: 16, phase: "armed", capture_id: null, bookmarks: [] }));
  assert.deepEqual(s.bookmarks, { captureId: null, list: [] });
  s = reduce(s, event(17, "phase", { phase: "recording", capture_id: "c2" }));
  assert.deepEqual(s.bookmarks, { captureId: "c2", list: [] });
});

test("a queued press is sent with its age from the monotonic clock and shown as last", () => {
  let s = reduce(initialState(), snapshot({ phase: "recording", capture_id: "c1", bookmarks: [mark("a", 2), mark("b", 3, { deleted: 1 })] }));
  assert.equal(bookmarkRows(s)[0].id, "a"); // an undone bookmark is not the last one
  s = reduce(s, { type: "press", press: { id: "p1", at: 1000.4 } });
  assert.deepEqual(bookmarkRows(s)[0], { id: "p1", at: 1000.4, queued: true });
  assert.deepEqual(bookmarkRows(s).map((b) => b.id), ["p1", "a"]);
  assert.deepEqual(pressBody(s.queue[0], 3500), { id: "p1", pressed_ago_ms: 2500 });
  assert.equal(pressBody(s.queue[0], 900).pressed_ago_ms, 0);
  s = reduce(s, { type: "unqueue", id: "p1" });
  assert.deepEqual(s.queue, []);
});

test("client-made bookmark ids are version 4 UUIDs", () => {
  const ids = new Set(Array.from({ length: 50 }, uuid4));
  assert.equal(ids.size, 50);
  for (const id of ids) assert.match(id, /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
});

test("a bookmark's time counts from the capture's start", () => {
  const capture = { number: 1, started_utc: "2026-12-20T10:00:00.000+00:00" };
  assert.equal(bookmarkOffset(mark("a", 4), capture), 4);
  assert.equal(bookmarkOffset(mark("a", 4), { number: 1, started_utc: null }), null);
});

const pairs = {
  id: "p1",
  name: "Aikido pairs",
  kind: "shot_list",
  topics: [{ id: "katate", label: "Katate-dori" }, { id: "kote", label: "Kote-gaeshi" }, { id: "free", label: "Free", optional: true }],
};
const topicMark = (id, extra = {}) => ({ id, capture_id: "c1", pressed_utc: `2026-12-20T10:00:0${id.length}.000+00:00`, deleted: 0, ...extra });

test("the snapshot carries the plans and the next capture's plan, which a next_plan event changes", () => {
  let s = reduce(initialState(), snapshot({ plans: [pairs], next_plan_id: null }));
  assert.deepEqual(s.plans, [pairs]);
  assert.equal(s.nextPlanId, null);
  s = reduce(s, event(11, "next_plan", { plan_id: "p1" }));
  assert.equal(s.nextPlanId, "p1");
  s = reduce(s, event(12, "next_plan", { plan_id: null })); // a capture started: back to none
  assert.equal(s.nextPlanId, null);
  assert.deepEqual(reduce(s, snapshot()).plans, [pairs]); // a snapshot without plans keeps the known ones
});

test("a topic is done once pressed in this capture and not undone; queued presses count", () => {
  let s = reduce(initialState(), snapshot({ phase: "recording", capture_id: "c1", plans: [pairs],
    capture: { number: 1, label: "", notes: "", started_utc: null, plan_id: "p1" } }));
  assert.equal(capturePlan(s).name, "Aikido pairs");
  assert.deepEqual([...doneTopics(s)], []);
  s = reduce(s, event(11, "bookmark", topicMark("a", { plan_id: "p1", topic_id: "katate" })));
  s = reduce(s, event(12, "bookmark", topicMark("bb", { plan_id: "p1", topic_id: "katate" }))); // pressed again
  s = reduce(s, event(13, "bookmark", topicMark("ccc", { plan_id: "p1", topic_id: "kote", deleted: 1 }))); // undone
  s = reduce(s, event(14, "bookmark", topicMark("dddd"))); // a plain bookmark
  assert.deepEqual([...doneTopics(s)], ["katate"]);
  s = reduce(s, { type: "press", press: { id: "q", at: 0, topic_id: "free" } });
  assert.deepEqual([...doneTopics(s)].sort(), ["free", "katate"]);
  assert.equal(topicLabel(s, s.bookmarks.list[0]), "Katate-dori");
  assert.equal(topicLabel(s, bookmarkRows(s)[0]), "Free");
  assert.equal(topicLabel(s, s.bookmarks.list.at(-1)), null);
  // The next capture starts without a plan: no topic is done and none is shown.
  s = reduce(s, event(15, "phase", { phase: "recording", capture_id: "c2" }));
  s = reduce(s, event(16, "capture_info", { number: 2, label: "", notes: "", started_utc: null, plan_id: null }));
  s = reduce(s, { type: "unqueue", id: "q" });
  assert.equal(capturePlan(s), null);
  assert.deepEqual([...doneTopics(s)], []);
});

test("a topic press is sent with its topic, a plain one without", () => {
  assert.deepEqual(pressBody({ id: "x", at: 100, topic_id: "kote" }, 350), { id: "x", pressed_ago_ms: 250, topic_id: "kote" });
  assert.deepEqual(pressBody({ id: "y", at: 100 }, 100), { id: "y", pressed_ago_ms: 0 });
});

const timed = (id, number, word, extra = {}) => ({ capture_id: id, number, word, count: null, percent: null, notes: [], cameras: [], attention: false, can_retry: false, ...extra });

const L = ["a", "b"];
const row = (extra = {}) => ({ id: "c", number: 3, label: "", notes: "", plan_id: null, started_utc: null, cameras: 2, no_video: [], ...extra });
const stateOf = (snap, r = row()) => captureState(reduce(initialState(), snapshot({ offload: { ...initialState().offload, available: true, auto: true, capture_id: "c" }, ...snap })), r);
const timing = (word, extra = {}) => ({ wand_analysis: { target_configured: true, captures: { c: { view: timed("c", 3, word, { count: "quick · 2 of 2 cameras", active: false,
  cameras: L.map((camera) => ({ camera, state: "timed" })), ...extra }) } } } });
const copying = (extra) => ({ offload: { ...offloadState(), capture_id: "c", incomplete: [], ...extra } });

test("a capture's state: what needs a person first, and nothing is missing while videos are copied", () => {
  assert.deepEqual(stateOf(timing("Ready")), { level: "ok", word: "All ready" });
  assert.deepEqual(stateOf(timing("Ready", { count: "1 of 2 cameras", cameras: [{ camera: "a", state: "timed" }, { camera: "b", state: "left out" }] })),
    { level: "ok", word: "Ready · 1 of 2 cameras" });
  assert.deepEqual(stateOf(timing("Timing…", { active: true, percent: 40 })), { level: "busy", word: "Timing… 40 %" });
  assert.deepEqual(stateOf(timing("Not timed", { attention: true })), { level: "need", word: "Timing: Not timed" });
  assert.deepEqual(stateOf(copying({}), row({ no_video: L })), { level: "busy", word: "Copying videos · 25 %" });
  assert.deepEqual(stateOf({ ...timing("Ready") }, row({ no_video: ["b"] })), { level: "need", word: "Video of b missing" });
  assert.deepEqual(stateOf({}, row({ no_video: L })), { level: "need", word: "Videos of 2 cameras missing" });
  assert.deepEqual(stateOf({}), { level: "ok", word: "Videos copied" });
  assert.deepEqual(stateOf({}, row({ cameras: 0 })), { level: "quiet", word: "Not recorded here" });
});

test("the timing an imported capture came with is shown, also without a beacon chosen here", () => {
  const come = timing("Ready").wand_analysis.captures.c.view;
  const none = { wand_analysis: { target_configured: false, captures: {} } };
  assert.deepEqual(stateOf(none, row({ timing: come })), { level: "ok", word: "All ready" });
  assert.deepEqual(stateOf(none, row({ timing: { ...come, word: "Needs a look", attention: true } })), { level: "need", word: "Timing: Needs a look" });
  assert.equal(stateOf(timing("Timing…", { active: true, percent: 40 }), row({ timing: come })).word, "Timing… 40 %");
});

test("a further file of a camera that has a video is missing too", () => {
  const incomplete = [{ capture_id: "c", number: 3, cameras: { a: { files: ["100GOPRO/GX020001.MP4"], partial: {} } } }];
  assert.equal(stateOf(copying({ busy: false, incomplete })).word, "Video of a missing");
});

test("a copy that has just ended is not called missing before the list is read again", () => {
  const cameras = Object.fromEntries(L.map((l) => [l, { state: "done", bytes_done: 1, bytes_total: 1, error: null, videos: [] }]));
  assert.equal(stateOf(copying({ busy: false, cameras }), row({ no_video: L })).word, "Videos copied");
});

test("before the copy: it is on its way, waits for a person, or is not set up", () => {
  const just = (offload) => stateOf({ phase: "stopped", capture_id: "c", offload: { ...initialState().offload, available: true, ...offload } }, row({ no_video: L }));
  assert.deepEqual(just({ auto: true }), { level: "busy", word: "Waiting for videos" });
  assert.deepEqual(just({ auto: false }), { level: "need", word: "Videos not copied yet" });
  assert.deepEqual(just({ available: false }), { level: "quiet", word: "Videos on the cameras" });
});

test("a daemon without a beacon does not ask a person to look at every timing", () => {
  const off = timing("Not timed", { attention: true });
  off.wand_analysis.target_configured = false;
  assert.deepEqual(stateOf(off), { level: "ok", word: "Videos copied" });
  assert.deepEqual(stateOf({ wand_analysis: { available: false, reason: "no file" } }), { level: "ok", word: "Videos copied" });
});

test("alerts about copying belong to the capture copied last, and to no camera tile", () => {
  const alerts = [{ kind: "video_mode", camera: "a", message: "a: X.MP4: another mode" }, { kind: "offload_failed", camera: null, message: "disk full" }];
  const s = reduce(initialState(), snapshot({ alerts, offload: { ...initialState().offload, available: true, capture_id: "c" } }));
  assert.equal(copyAlerts(s, "c").length, 2);
  assert.equal(copyAlerts(s, "other").length, 0);
  assert.equal(captureState(s, row()).word, "Check the videos");
  assert.deepEqual(tileView(s, s.cameras.a).problems, []);
  assert.deepEqual(generalAlerts(s), []);
  assert.equal(generalAlerts({ alerts: [{ kind: "other", camera: null, message: "m" }] }).length, 1);
});

test("a missing exiftool is told on the first page and in the settings only", () => {
  const s = { ...initialState(), alerts: [{ kind: "exiftool_missing", camera: null, message: "m" }] };
  assert.equal(generalAlerts(s, "captures").length, 1);
  assert.equal(generalAlerts(s, "settings").length, 1);
  assert.deepEqual(generalAlerts(s, "next"), []);
  assert.deepEqual(generalAlerts({ ...s, phase: "recording" }, "captures"), []);
});

test("the list has the capture on the page before it is read again, with its newest name", () => {
  let s = reduce(initialState(), snapshot({ phase: "stopped", capture_id: "d", capture: { number: 4, label: "new", notes: "", started_utc: null, plan_id: null } }));
  assert.deepEqual(captureList(s).map((c) => [c.number, c.label]), [[4, "new"]]);
  s = reduce(s, { type: "captures", captures: [row({ id: "d", number: 4, label: "old", no_video: ["b"] }), row()] });
  assert.deepEqual(captureList(s).map((c) => [c.number, c.label, c.no_video]), [[4, "new", ["b"]], [3, "", []]]);
  s = reduce(s, event(11, "phase", { phase: "armed", capture_id: null }));
  assert.equal(captureList(s)[0].label, "old");
});

test("changes to an earlier capture make the page read it again", () => {
  let s = reduce(initialState(), snapshot({ phase: "stopped", capture_id: "d" }));
  s = reduce(s, event(11, "capture_changed", { capture_id: "c" }));
  s = reduce(s, event(12, "bookmark", { ...mark("x", 3), capture_id: "c" }));
  assert.equal(s.changed, 2);
  assert.equal(reduce(s, event(13, "bookmark", { ...mark("y", 3), capture_id: "d" })).changed, 2);
});

test("a camera that is switched off after a take is off, not stopped", () => {
  const s = reduce(initialState(), snapshot({ phase: "stopped" }));
  assert.equal(tileView(s, cam("a", { state: "stopped", link: "up" })).word, "stopped");
  assert.deepEqual([tileView(s, cam("a", { state: "stopped", link: "down" }))].map((t) => [t.cls, t.word]), [["offline", "off"]]);
  assert.equal(tileView(s, cam("a", { state: "stopped", link: "down", link_on_demand: true })).word, "stopped"); // closed by the computer
});

test("a camera's tile names its problems, and one that does not record is a fault", () => {
  const s = (extra) => reduce(initialState(), snapshot(extra));
  const rec = s({ phase: "recording", capture_id: "c", alerts: [
    { kind: "link_lost", camera: "a", message: "a: link down during capture" }, { kind: "battery_low", camera: "a", message: "a: battery 9%" }] });
  assert.deepEqual(tileView(rec, cam("a", { state: "recording", battery_pct: 9 })),
    { cls: "recording", icon: "●", word: "recording", problems: ["link down during capture"], low: ["battery 9 %"] });
  assert.deepEqual([tileView(rec, cam("b")).cls, tileView(rec, cam("b")).word], ["fault", "not recording"]);
  assert.equal(tileView(rec, cam("b", { enabled: false, fault: "x" })).word, "left out");
  const own = s({ phase: "recording", alerts: [{ kind: "stopped_by_itself", camera: "a", message: "a: camera stopped recording by itself" }] });
  assert.equal(tileView(own, cam("a", { state: "recording" })).word, "not recording");
  const failed = s({ phase: "recording", alerts: [{ kind: "start_failed", camera: "a", message: "start failed: timeout" }] });
  assert.deepEqual(tileView(failed, cam("a", { state: "fault", fault: "timeout" })).problems, ["start failed: timeout"]); // said once
});

test("what keeps the cameras from being ready is told from the daemon's state", () => {
  const s = (phase, cameras) => reduce(initialState(), snapshot({ phase, cameras }));
  const down = cam("b", { state: "fault", fault: "link down" });
  assert.deepEqual(blockers(s("idle", { a: cam("a"), b: down, c: cam("c", { state: "offline" }) })), [{ label: "b", why: "link down" }]);
  const armed = s("armed", { a: cam("a", { state: "armed" }), b: cam("b"), c: { ...down, label: "c", enabled: false } });
  assert.deepEqual(blockers(armed), [{ label: "b", why: "ready" }]); // START would leave it out
  assert.equal(armedCount(armed), 1);
  assert.deepEqual(leftOut(armed).map((c) => c.label), ["c"]);
  assert.deepEqual(blockers(s("arming", { b: down })), []);
});

test("addresses stand for pages; the access token and unknown ones for none", () => {
  assert.deepEqual(parseRoute("#/capture/x%2Fy"), { page: "capture", id: "x/y" });
  assert.deepEqual(parseRoute("#/settings/cameras"), { page: "settings", id: "cameras" });
  assert.deepEqual(["#/captures", "#/next", "#/settings", "", "#/", "#token=abc", "#/capture", "#/other"].map((h) => parseRoute(h).page),
    ["captures", "next", "settings", null, null, null, null, null]);
});

test("the page goes by itself only from an address without a page and at the end of a recording", () => {
  const at = (phase, captureId = null) => ({ ...initialState(), phase, captureId });
  // Opened: the next capture when the cameras are armed, else the list; the recording screen stands anywhere.
  assert.deepEqual(["idle", "arming", "armed", "recording", "stopped"].map((p) => landing(null, at(p, p === "stopped" ? "c" : null), null)),
    ["#/captures", "#/next", "#/next", null, "#/captures"]);
  for (const page of ["captures", "capture", "settings"]) assert.equal(landing(null, at("armed"), page), null);
  assert.equal(landing(null, at("stopped", "c"), "next"), "#/capture/c"); // a reload after another phone's STOP
  assert.equal(landing(null, at("stopped", "c"), "settings"), null);
  // The end, wherever the address was; also when the recording was missed or no camera started.
  for (const before of ["stopping", "recording", "armed"]) assert.equal(landing(before, at("stopped", "a/b"), "next"), "#/capture/a%2Fb");
  assert.equal(landing("starting", at("idle", "c"), "next"), "#/capture/c");
  // Arming from a capture's page, before the daemon has said so, and arming that did not succeed: stay.
  assert.equal(landing("stopped", at("stopped", "c"), "next"), null);
  assert.equal(landing("arming", at("idle"), "next"), null);
});

test("the beacon or wand comes with the snapshot and with its own event", () => {
  const target = { id: "beacon-1", beacon: true };
  let s = reduce(initialState(), snapshot({ wand_analysis: { target_configured: false, target: null, captures: {} } }));
  assert.deepEqual([s.loaded, s.target, s.canTime], [true, null, false]);
  s = reduce(s, event(11, "timing_target", { target }));
  assert.deepEqual([s.target.id, s.canTime], ["beacon-1", true]);
});

test("the time recorded so far comes with a snapshot only", () => {
  let s = reduce(initialState(), snapshot({ phase: "recording", capture_id: "c", recording_s: 42 }));
  assert.equal(s.recordingS, 42);
  assert.equal(isTaking(s), true);
  s = reduce(s, event(11, "phase", { phase: "stopping", capture_id: "c" }));
  assert.deepEqual([s.recordingS, isTaking(s)], [null, true]);
});

const mine = { holder: "me", label: "Phone A", expires_in_s: 30 };
const asking = () => reduce(reduce(initialState(), snapshot({ phase: "recording", capture_id: "c1", lease: mine, bookmarks: [] })), { type: "ask_stop" });

test("the stop question opens, and is dismissed or times out with the same message", () => {
  assert.equal(asking().stopAsked, true);
  assert.equal(reduce(asking(), { type: "keep_recording" }).stopAsked, false);
  const idle = reduce(reduce(initialState(), snapshot()), { type: "ask_stop" });
  assert.equal(idle.stopAsked, false); // there is nothing to stop
});

test("bookmarks are made and listed while the stop question is open", () => {
  let s = reduce(asking(), { type: "press", press: { id: "p", at: 1 } });
  s = reduce(s, event(11, "bookmark", mark("a", 1)));
  s = reduce(s, event(12, "camera", cam("a", { state: "recording" })));
  s = reduce(s, event(13, "lease", mine)); // the lease is renewed
  assert.equal(s.stopAsked, true);
  assert.deepEqual(bookmarkRows(s).map((b) => b.id), ["p", "a"]);
});

test("the stop question closes when another phone takes control or stops the recording", () => {
  assert.equal(reduce(asking(), event(11, "lease", { holder: "other", label: "Phone B", expires_in_s: 30 })).stopAsked, false);
  assert.equal(reduce(asking(), event(11, "phase", { phase: "stopping", capture_id: "c1" })).stopAsked, false);
});

test("a lost connection leaves the stop question open until the state is known again", () => {
  const lost = reduce(asking(), { type: "connection", connected: false });
  assert.equal(lost.stopAsked, true);
  assert.equal(reduce(lost, snapshot({ seq: 20, phase: "recording", capture_id: "c1", lease: mine })).stopAsked, true);
  assert.equal(reduce(lost, snapshot({ seq: 20, phase: "stopped", capture_id: "c1", lease: mine })).stopAsked, false);
});

test("many bookmarks are all listed, newest first, without the undone ones", () => {
  const marks = Array.from({ length: 40 }, (_, i) => mark(`m${i}`, 0, { pressed_utc: `2026-12-20T10:00:${String(i).padStart(2, "0")}.000+00:00`, deleted: i === 5 ? 1 : 0 }));
  const s = reduce(initialState(), snapshot({ phase: "recording", capture_id: "c1", bookmarks: marks }));
  const ids = bookmarkRows(s).map((b) => b.id);
  assert.equal(ids.length, 39);
  assert.deepEqual([ids[0], ids.at(-1), ids.includes("m5")], ["m39", "m0", false]);
});
