// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

// Client-side mirror of the controller state.
//
// The daemon sends a complete snapshot when a WebSocket connects and then one
// event per change. `reduce` folds both into a plain object, so the view is a
// pure function of the state and the logic can be tested without a browser.
// Every event carries a sequence number; a gap means the daemon dropped events
// for a slow client, and the caller must fetch a fresh snapshot.

export const initialState = () => ({
  connected: false,
  seq: 0,
  phase: "idle",
  captureId: null,
  cameras: {},
  checklist: [],
  // Setups and capture modes the operator can choose from; `selected` is the setup of the last arm.
  modes: { setups: [], default: null, cameras: {}, selected: null },
  // Copying the recordings off the cameras after a capture: whether it is possible, automatic,
  // running, and the progress of every camera.
  // The capture that has started since the cameras were armed: number, name and comments.
  capture: null,
  offload: { available: false, auto: false, delete_after: false, busy: false, capture_id: null, cameras: {}, incomplete: [] },
  // Timing of the captures by capture id, as the daemon words it (`timing_view`); null: no analysis here.
  timing: null,
  // Whether each capture's folder can be copied as it is, by capture id: { state, text }, as the daemon words it.
  folders: {},
  alerts: [],
  lease: { holder: null, label: null, expires_in_s: null },
  // Bookmarks of the capture being recorded, or of the last one until the next take is armed.
  bookmarks: { captureId: null, list: [] },
  // Presses not yet acknowledged by the daemon: { id, at, topic_id? } with `at` from performance.now().
  queue: [],
  // Plans that can be chosen for a capture ({ id, name, kind, topics }), and the one the next capture gets.
  plans: [],
  nextPlanId: null,
  // Whether the question before stopping the recording is open.
  stopAsked: false,
  // Outcome of the last start/stop command, per camera, for the confirmation wall.
  report: null,
  // Set when events were lost and a snapshot is needed.
  stale: false,
});

const alertKey = (a) => `${a.camera ?? ""}/${a.kind}`;

// Insert or replace a bookmark of the listed capture; others are ignored.
function upsertBookmark(state, b) {
  if (b.capture_id !== state.bookmarks.captureId) return state;
  const list = state.bookmarks.list.filter((x) => x.id !== b.id);
  list.push(b);
  list.sort((x, y) => x.pressed_utc.localeCompare(y.pressed_utc));
  return { ...state, bookmarks: { ...state.bookmarks, list } };
}

export function applySnapshot(state, snap) {
  return {
    ...state,
    seq: snap.seq,
    phase: snap.phase,
    captureId: snap.capture_id,
    cameras: snap.cameras,
    checklist: snap.checklist,
    modes: snap.modes ?? state.modes,
    offload: snap.offload ?? state.offload,
    capture: snap.capture ?? null,
    timing: snap.wand_analysis?.captures
      ? Object.fromEntries(Object.entries(snap.wand_analysis.captures).map(([id, r]) => [id, r.view]))
      : null,
    folders: snap.folders ?? {},
    alerts: snap.alerts,
    lease: snap.lease ?? state.lease,
    plans: snap.plans ?? state.plans,
    nextPlanId: snap.next_plan_id ?? null,
    bookmarks: { captureId: snap.capture_id, list: snap.capture_id ? snap.bookmarks ?? [] : [] },
    stale: false,
  };
}

// The stop question closes by itself when the recording is over or control has moved to another device.
export function reduce(state, msg) {
  const next = fold(state, msg);
  const over = next.phase !== "recording" || next.lease.holder !== state.lease.holder;
  return next.stopAsked && over ? { ...next, stopAsked: false } : next;
}

function fold(state, msg) {
  if (msg.type === "ask_stop") return { ...state, stopAsked: true };
  if (msg.type === "keep_recording") return { ...state, stopAsked: false };
  if (msg.type === "snapshot") return applySnapshot(state, msg);
  if (msg.type === "connection") return { ...state, connected: msg.connected };
  if (msg.type === "report") return { ...state, report: msg.report };
  if (msg.type === "bookmark") return upsertBookmark(state, msg.bookmark);
  if (msg.type === "press") return { ...state, queue: [...state.queue, msg.press] };
  if (msg.type === "unqueue") return { ...state, queue: state.queue.filter((p) => p.id !== msg.id) };
  if (msg.type !== "event") return state;

  if (msg.seq <= state.seq) return state; // already reflected in a snapshot
  const next = { ...state, seq: msg.seq, stale: state.stale || msg.seq !== state.seq + 1 };
  const d = msg.data;
  switch (msg.kind) {
    case "phase": {
      const starting = d.phase === "armed" || d.phase === "arming";
      return {
        ...next,
        phase: d.phase,
        captureId: d.capture_id,
        capture: d.capture_id ? next.capture : null,
        report: starting ? null : next.report,
        bookmarks: d.capture_id !== next.bookmarks.captureId ? { captureId: d.capture_id, list: [] } : next.bookmarks,
      };
    }
    case "camera":
      return { ...next, cameras: { ...next.cameras, [d.label]: d } };
    case "checklist":
      return {
        ...next,
        checklist: next.checklist.map((i) => (i.id === d.item ? { ...i, done: d.done } : i)),
      };
    case "capture_info":
      return { ...next, capture: d.number == null ? null : d };
    case "offload":
      return { ...next, offload: d };
    case "wand_analysis":
      return { ...next, timing: { ...next.timing, [d.capture_id]: d.view } };
    case "folder":
      return { ...next, folders: { ...next.folders, [d.capture_id]: d } };
    case "plan":
      return { ...next, checklist: d.checklist, modes: { ...next.modes, selected: d.setup } };
    case "alert": {
      const { active, ...alert } = d;
      const rest = next.alerts.filter((a) => alertKey(a) !== alertKey(alert));
      return { ...next, alerts: active ? [...rest, alert] : rest };
    }
    case "bookmark":
      return upsertBookmark(next, d);
    case "next_plan":
      return { ...next, nextPlanId: d.plan_id };
    case "lease": {
      const { taken_from, ...lease } = d;
      return { ...next, lease };
    }
    default:
      return next;
  }
}

// What the operator may do now, derived from the phase and the lease.
export function permissions(state, clientId) {
  const mine = state.lease.holder === clientId;
  const enabled = Object.values(state.cameras).filter((c) => c.enabled);
  return {
    mine,
    canArm: mine && ["idle", "stopped", "armed"].includes(state.phase) && !state.offload.busy,
    canStart: mine && state.phase === "armed",
    canStop: mine && state.phase === "recording",
    enabledCount: enabled.length,
  };
}

// The setup the next arm uses: the operator's pick, else the one of the last arm, else the
// daemon's default, else the first (the picker shows the first one when nothing is chosen).
export function chosenSetup(state, picked) {
  const { setups, selected, default: fallback } = state.modes;
  return picked ?? selected ?? fallback ?? setups[0] ?? null;
}

// Progress of copying the recordings, for display: bytes copied of the bytes to copy over all cameras.
export function offloadSummary(offload) {
  const cams = Object.values(offload.cameras);
  const done = cams.reduce((n, c) => n + c.bytes_done, 0);
  const total = cams.reduce((n, c) => n + c.bytes_total, 0);
  const failed = cams.filter((c) => c.state === "failed" || c.state === "skipped").length;
  return { done, total, fraction: total > 0 ? Math.min(1, done / total) : 0, failed, cameras: cams.length };
}

// The cameras of the last copied capture that have no video, with how many have one. Null while copying, when
// each camera shows its progress, and when nothing is missing or skipped.
export function videosSummary(offload) {
  const without = (offload.videos?.cameras ?? []).filter((c) => c.state !== "video");
  return offload.busy || !without.length ? null : { number: offload.videos.number, summary: offload.videos.summary, without };
}

// The timing to show: the last capture's (`last`), the other captures that are being timed or wait for it, or
// whose result came while a later capture was the newest (`others`), and the earlier captures someone should look
// at (`earlier`). Such a result stays until the take after the next one has started, as the next one can start at
// once. While a take is being started, recorded or stopped only the captures being timed are shown. Null when
// there is nothing to show or the daemon analyses no timing.
export function timingSummary(state) {
  if (!state.timing) return null;
  const views = Object.values(state.timing).sort((a, b) => (b.number ?? 0) - (a.number ?? 0));
  const waiting = { capture_id: state.captureId, number: state.capture?.number, word: "Waiting for videos", notes: [], cameras: [] };
  if (["starting", "recording", "stopping"].includes(state.phase)) {
    const others = views.filter((v) => v.active);
    return others.length ? { last: null, others, earlier: [] } : null;
  }
  const last = state.captureId ? state.timing[state.captureId] ?? waiting : views[0];
  if (!last) return null;
  const newest = Math.max(last.number ?? 0, views[0]?.number ?? 0);
  const fresh = (v) => v.active || (v.newest_then > v.number && v.newest_then >= newest - 1);
  const rest = views.filter((v) => v.capture_id !== last.capture_id);
  return { last, others: rest.filter(fresh), earlier: rest.filter((v) => v.attention && !fresh(v)) };
}

// The folder of the capture on the page, before the first take that of the last capture, and the others that
// could not be written. Null while a take is being
// started, recorded or stopped: nothing is written then.
export function folderSummary(state) {
  if (["starting", "recording", "stopping"].includes(state.phase)) return null;
  const last = Object.entries(state.folders).sort(([, a], [, b]) => b.number - a.number)[0]?.[0];
  const shown = state.captureId ?? last;
  const failed = Object.entries(state.folders).filter(([id, f]) => id !== shown && f.state === "failed");
  return {
    current: state.folders[shown] ? { capture_id: shown, ...state.folders[shown] } : null,
    failed: failed.map(([capture_id, f]) => ({ capture_id, ...f })),
  };
}

export function formatDuration(totalSeconds) {
  const s = Math.max(0, Math.floor(totalSeconds));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

export function formatStorage(seconds) {
  if (seconds == null) return "–";
  const m = Math.floor(seconds / 60);
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`;
}

// A random (version 4) UUID for a bookmark the client makes. crypto.randomUUID exists only in a secure
// context, and the capture page is usually served over plain http on the capture WLAN.
export function uuid4() {
  const b = crypto.getRandomValues(new Uint8Array(16));
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = [...b].map((x) => x.toString(16).padStart(2, "0")).join("");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

// The body that sends a queued press: how long ago it was pressed by the page's monotonic clock
// (performance.now()), never a wall-clock time, which the phone may have wrong.
export const pressBody = (press, now) => ({
  id: press.id,
  pressed_ago_ms: Math.max(0, Math.round(now - press.at)),
  ...(press.topic_id ? { topic_id: press.topic_id } : {}),
});

export const findPlan = (plans, id) => (id ? plans.find((p) => p.id === id) ?? null : null);

// The plan of the capture being recorded (or the last one), or null.
export const capturePlan = (state) => findPlan(state.plans, state.capture?.plan_id);

// The label of the topic a bookmark or a queued press is for; null for a plain bookmark.
export function topicLabel(state, b) {
  if (!b.topic_id) return null;
  const plan = b.plan_id ? findPlan(state.plans, b.plan_id) : capturePlan(state);
  return plan?.topics.find((t) => t.id === b.topic_id)?.label ?? b.topic_id;
}

// Ids of the topics of the capture's plan that are done: pressed at least once and not undone, or waiting
// in the queue. Done-ness counts per capture; a topic can be pressed again any number of times.
export function doneTopics(state) {
  const plan = capturePlan(state);
  if (!plan) return new Set();
  const marked = state.bookmarks.list.filter((b) => !b.deleted && b.plan_id === plan.id && b.topic_id);
  return new Set([...marked, ...state.queue.filter((p) => p.topic_id)].map((b) => b.topic_id));
}

// The bookmarks shown under the BOOKMARK button, newest first: the presses still waiting to be sent,
// then the bookmarks not undone.
export function bookmarkRows(state) {
  const queued = state.queue.map((p) => ({ ...p, queued: true }));
  return [...state.bookmarks.list.filter((b) => !b.deleted), ...queued].reverse();
}

// Seconds from the start of the capture to a bookmark; null when the start is not known.
export function bookmarkOffset(bookmark, capture) {
  if (!capture?.started_utc || !bookmark.pressed_utc) return null;
  return (Date.parse(bookmark.pressed_utc) - Date.parse(capture.started_utc)) / 1000;
}

const enabledCameras = (cameras) => Object.values(cameras).filter((c) => c.enabled).sort((a, b) => a.label.localeCompare(b.label));

// One entry per camera that is not in the expected state or runs short of something.
const cameraProblems = (cameras, expected) =>
  enabledCameras(cameras).flatMap((c) => {
    const p = [];
    if (c.state !== expected) p.push(c.state);
    if (c.battery_pct != null && c.battery_pct < 15) p.push(`battery ${c.battery_pct} %`);
    if (c.storage_remaining_s != null && c.storage_remaining_s < 300) p.push(`storage ${formatStorage(c.storage_remaining_s)}`);
    if (c.overheating) p.push("hot");
    return p.length ? [`${c.label} ${p.join(", ")}`] : [];
  });

// What the operator should know before START: how many cameras will record, and warnings about the
// cameras that have changed since they were armed. START leaves out a camera that is not armed; those
// are named apart from the cameras that will record but run short of something.
export function readyLine(cameras) {
  const enabled = enabledCameras(cameras);
  const armed = enabled.filter((c) => c.state === "armed");
  const out = enabled.filter((c) => c.state !== "armed");
  const warnings = [];
  if (out.length) warnings.push(`${out.length} camera${out.length === 1 ? "" : "s"} will not record: ${cameraProblems(out, "armed").join(" · ")}`);
  const short = cameraProblems(armed, "armed");
  if (short.length) warnings.push(short.join(" · "));
  return { armed: armed.length, warnings };
}

// One quiet sentence about the cameras while recording, naming only the cameras with a problem.
export function cameraLine(cameras) {
  const active = enabledCameras(cameras);
  const problems = cameraProblems(cameras, "recording");
  return problems.length
    ? { ok: false, text: problems.join(" · ") }
    : { ok: true, text: `${active.length} camera${active.length === 1 ? "" : "s"} recording` };
}
