// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  bookmarkOffset, bookmarkRows, cameraLine, capturePlan, chosenSetup, doneTopics, folderSummary, formatDuration, formatStorage, initialState,
  offloadSummary, permissions, pressBody, readyLine, reduce, timingSummary, topicLabel, uuid4, videosSummary,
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

test("a new capture drops the previous report", () => {
  let s = reduce(initialState(), snapshot());
  s = reduce(s, { type: "report", report: { title: "Stopped", outcomes: {} } });
  s = reduce(s, event(11, "phase", { phase: "arming", capture_id: null }));
  assert.equal(s.report, null);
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

test("bookmarks follow the recording capture and stay listed until the next take is armed", () => {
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

test("the camera line is quiet unless a camera has a problem", () => {
  const rec = (label, extra = {}) => cam(label, { state: "recording", ...extra });
  assert.deepEqual(cameraLine({ a: rec("a"), b: rec("b"), c: cam("c", { enabled: false }) }), { ok: true, text: "2 cameras recording" });
  assert.deepEqual(cameraLine({ b: rec("b", { battery_pct: 9 }), a: cam("a", { state: "fault" }) }), {
    ok: false,
    text: "a fault · b battery 9 %",
  });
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

test("the timing of the last capture is shown between takes, with the earlier ones to look at", () => {
  const captures = {
    a: { view: timed("a", 1, "Not timed", { attention: true, can_retry: true }) },
    b: { view: timed("b", 2, "Ready") },
    c: { view: timed("c", 3, "Queued") },
  };
  let s = reduce(initialState(), snapshot({ wand_analysis: { captures } }));
  assert.equal(timingSummary(s).last.word, "Queued");
  assert.deepEqual(timingSummary(s).earlier.map((v) => v.number), [1]);

  s = reduce(s, event(11, "wand_analysis", { capture_id: "c", state: "running", view: timed("c", 3, "Timing…", { percent: 40 }) }));
  assert.equal(timingSummary(s).last.percent, 40);

  s = reduce(s, event(12, "phase", { phase: "recording", capture_id: "d" }));
  assert.equal(timingSummary(s), null);
  s = reduce(s, event(13, "phase", { phase: "stopped", capture_id: "d" }));
  assert.equal(timingSummary(s).last.word, "Waiting for videos");
});

test("captures being timed are shown beside the latest one, and their results when they come", () => {
  const view = (id, number, extra) => ({ view: timed(id, number, "Ready", { active: false, attention: false, newest_then: number, ...extra }) });
  const others = (s) => timingSummary(s)?.others.map((v) => `${v.number} ${v.word}`);
  let s = reduce(initialState(), snapshot({ capture_id: "c", phase: "recording", capture: { number: 47 }, wand_analysis: { captures: {
    a: view("a", 45, { attention: true }), b: view("b", 46, { word: "Paused while recording", active: true }) } } }));
  // While recording: only what is being timed, and nothing about other captures' problems.
  assert.equal(timingSummary(s).last, null);
  assert.deepEqual([others(s), timingSummary(s).earlier], [["46 Paused while recording"], []]);

  s = reduce(s, event(11, "phase", { phase: "stopped", capture_id: "c" }));
  s = reduce(s, event(12, "wand_analysis", { capture_id: "c", ...view("c", 47, { word: "Queued", active: true }) }));
  s = reduce(s, event(13, "wand_analysis", { capture_id: "b", ...view("b", 46, { newest_then: 47 }) }));
  assert.equal(timingSummary(s).last.word, "Queued");
  assert.deepEqual(others(s), ["46 Ready"]);
  assert.deepEqual(timingSummary(s).earlier.map((v) => v.number), [45]);

  // Still there after the next take has started at once, and gone with the one after it.
  s = reduce(s, event(14, "wand_analysis", { capture_id: "c", ...view("c", 47, {}) }));
  s = reduce(s, event(15, "phase", { phase: "armed", capture_id: null }));
  assert.deepEqual([timingSummary(s).last.number, others(s)], [47, ["46 Ready"]]);
  const after = (number) => reduce(reduce(s, event(16, "phase", { phase: "stopped", capture_id: "d" })), event(17, "capture_info", { number }));
  assert.deepEqual(others(after(48)), ["46 Ready"]);
  assert.deepEqual(others(after(49)), []);
});

test("a daemon that analyses no timing shows none", () => {
  const s = reduce(initialState(), snapshot({ wand_analysis: { available: false, reason: "no file" } }));
  assert.equal(timingSummary(s), null);
});

test("the folder of the capture on the page is shown between takes, with others that could not be written", () => {
  const folders = {
    a: { number: 1, state: "failed", text: "Folder could not be written: the disk is full" },
    b: { number: 2, state: "pending", text: "Folder: changes not written yet" },
    c: { number: 3, state: "current", text: "Folder up to date · 14:32" },
  };
  let s = reduce(initialState(), snapshot({ capture_id: "c", phase: "stopped", folders }));
  assert.equal(folderSummary(s).current.text, "Folder up to date · 14:32");
  assert.deepEqual(folderSummary(s).failed.map((f) => f.capture_id), ["a"]);

  s = reduce(s, event(11, "folder", { capture_id: "c", number: 3, state: "pending", text: "Folder: changes not written yet" }));
  assert.equal(folderSummary(s).current.state, "pending");
  s = reduce(s, event(12, "phase", { phase: "recording", capture_id: "d" }));
  assert.equal(folderSummary(s), null);
  s = reduce(s, event(13, "phase", { phase: "stopped", capture_id: "d" }));
  assert.equal(folderSummary(s).current, null);

  // Before the first take the last capture's folder is shown, also when this session does not keep it.
  folders.c = { number: 3, state: "unkept", text: "Folder is kept up to date by another session file: D:/s.db", keeper: "D:/s.db" };
  s = reduce(initialState(), snapshot({ folders }));
  assert.deepEqual([folderSummary(s).current.capture_id, folderSummary(s).current.keeper], ["c", "D:/s.db"]);
});

test("cameras without a video are named between copies", () => {
  const cameras = [{ camera: "a", state: "video" }, { camera: "b", state: "copy_failed" }, { camera: "c", state: "skipped" }];
  const videos = { number: 4, summary: "1 of 3 cameras, 1 skipped", cameras };
  assert.deepEqual(videosSummary({ videos }).without.map((c) => c.camera), ["b", "c"]);
  assert.equal(videosSummary({ videos }).summary, "1 of 3 cameras, 1 skipped");
  assert.equal(videosSummary({ videos, busy: true }), null);
  assert.equal(videosSummary({ videos: { ...videos, cameras: cameras.slice(0, 1) } }), null);
  assert.equal(videosSummary({}), null);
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

test("advice is kept as the daemon sends it: a sentence, null or absent", () => {
  let s = reduce(initialState(), snapshot({ wand_analysis: { captures: { a: { view: timed("a", 1, "Needs a look", { advice: "Survey the beacon again." }) } } } }));
  assert.equal(timingSummary(s).last.advice, "Survey the beacon again.");
  s = reduce(s, event(11, "wand_analysis", { capture_id: "a", view: timed("a", 1, "Ready", { advice: null }) }));
  assert.equal(timingSummary(s).last.advice, null);
  s = reduce(s, event(12, "wand_analysis", { capture_id: "a", view: timed("a", 1, "Ready") }));
  assert.equal(timingSummary(s).last.advice, undefined);
});

test("before START, cameras that will not record or run short are named", () => {
  const armed = (label, extra = {}) => cam(label, { state: "armed", ...extra });
  assert.deepEqual(readyLine({ a: armed("a"), b: armed("b"), c: cam("c", { enabled: false }) }), { armed: 2, warnings: [] });
  assert.deepEqual(readyLine({ a: cam("a", { state: "idle" }), b: armed("b", { battery_pct: 10 }) }), {
    armed: 1,
    warnings: ["1 camera will not record: a idle", "b battery 10 %"],
  });
});
