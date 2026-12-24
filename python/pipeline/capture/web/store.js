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
  // Whether the daemon's state has arrived; until then everything below is made up.
  loaded: false,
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
  // Whether the daemon has a beacon to time the captures with.
  canTime: true,
  // The beacon or wand for the next capture: { id, beacon, markers, surveyed, led_error, note }; null: none.
  target: null,
  // The captures of the daemon's session, newest first (GET /captures), null until read; `changed` counts the
  // events after which a capture other than the current one must be read again.
  captures: null,
  changed: 0,
  // Seconds since START when the last snapshot was made.
  recordingS: null,
  alerts: [],
  lease: { holder: null, label: null, expires_in_s: null },
  // Bookmarks of the capture being recorded, or of the last one until the cameras are armed again.
  bookmarks: { captureId: null, list: [] },
  // Presses not yet acknowledged by the daemon: { id, at, topic_id? } with `at` from performance.now().
  queue: [],
  // Plans that can be chosen for a capture ({ id, name, kind, topics }), and the one the next capture gets.
  plans: [],
  nextPlanId: null,
  // Whether the question before stopping the recording is open.
  stopAsked: false,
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
    loaded: true,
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
    canTime: snap.wand_analysis?.target_configured !== false,
    target: snap.wand_analysis?.target ?? null,
    recordingS: snap.recording_s ?? null,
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
  if (msg.type === "captures") return { ...state, captures: msg.captures };
  if (msg.type === "bookmark") return upsertBookmark(state, msg.bookmark);
  if (msg.type === "press") return { ...state, queue: [...state.queue, msg.press] };
  if (msg.type === "unqueue") return { ...state, queue: state.queue.filter((p) => p.id !== msg.id) };
  if (msg.type !== "event") return state;

  if (msg.seq <= state.seq) return state; // already reflected in a snapshot
  const next = { ...state, seq: msg.seq, stale: state.stale || msg.seq !== state.seq + 1 };
  const d = msg.data;
  switch (msg.kind) {
    case "phase":
      return {
        ...next,
        phase: d.phase,
        captureId: d.capture_id,
        capture: d.capture_id ? next.capture : null,
        recordingS: null,
        bookmarks: d.capture_id !== next.bookmarks.captureId ? { captureId: d.capture_id, list: [] } : next.bookmarks,
      };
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
    case "plan":
      return { ...next, checklist: d.checklist, modes: { ...next.modes, selected: d.setup } };
    case "alert": {
      const { active, ...alert } = d;
      const rest = next.alerts.filter((a) => alertKey(a) !== alertKey(alert));
      return { ...next, alerts: active ? [...rest, alert] : rest };
    }
    case "bookmark":
      return d.capture_id === next.bookmarks.captureId ? upsertBookmark(next, d) : { ...next, changed: next.changed + 1 };
    case "capture_changed":
      return { ...next, changed: next.changed + 1 };
    case "timing_target":
      return { ...next, target: d.target, canTime: d.target != null };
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

// -- captures ----------------------------------------------------------------

// Whether a capture is being started, recorded or stopped: the page then shows nothing but that one.
export const isTaking = (state) => ["starting", "recording", "stopping"].includes(state.phase);

// The captures, newest first; the one on the page is there also before the list has been read again.
export function captureList(state) {
  const { captureId: id, capture } = state;
  const list = state.captures ?? [];
  if (!id || !capture) return list;
  const known = list.find((c) => c.id === id) ?? { id, cameras: 0, no_video: [] };
  return [{ ...known, ...capture }, ...list.filter((c) => c.id !== id)];
}

const COPY_ALERTS = ["offload_failed", "video_mode"];

// What went wrong while copying the videos of a capture. The alerts are of the capture copied last.
export const copyAlerts = (state, id) =>
  id === state.offload.capture_id ? state.alerts.filter((a) => COPY_ALERTS.includes(a.kind)) : [];

// The timing of a capture: the computer's own work on it, else one that the session has, such as an imported one.
export const timingOf = (state, c) => state.timing?.[c.id] ?? c.timing ?? null;

// The state of a capture in a few words: { level, word }. "need": a person has to do something; "busy": it goes
// on by itself; "ok"; "quiet": nothing to do, and nothing to come. What needs a person comes first, except that
// nothing is called missing while videos are being copied.
export function captureState(state, c) {
  const view = timingOf(state, c);
  const canTime = state.canTime || !state.timing?.[c.id]; // a timing made elsewhere needs no beacon here
  const { offload } = state;
  const copied = offload.capture_id === c.id;
  if (copied && offload.busy) return { level: "busy", word: `Copying videos · ${Math.round(offloadSummary(offload).fraction * 100)} %` };
  const arrived = (label) => copied && offload.cameras[label]?.state === "done"; // before the list is read again
  const missing = [...new Set([...c.no_video.filter((l) => !arrived(l)), ...Object.keys(offload.incomplete?.find((i) => i.capture_id === c.id)?.cameras ?? {})])];
  if (missing.length) {
    if (!offload.available) return { level: "quiet", word: "Videos on the cameras" };
    if (c.id === state.captureId && !copied) return offload.auto ? { level: "busy", word: "Waiting for videos" } : { level: "need", word: "Videos not copied yet" };
    return { level: "need", word: missing.length === 1 ? `Video of ${missing[0]} missing` : `Videos of ${missing.length} cameras missing` };
  }
  if (copyAlerts(state, c.id).length) return { level: "need", word: "Check the videos" };
  if (view?.attention && canTime) return { level: "need", word: `Timing: ${view.word}` };
  if (view?.active) return { level: "busy", word: view.percent == null ? view.word : `${view.word} ${view.percent} %` };
  if (view && canTime) return { level: "ok", word: view.cameras.every((x) => x.state.startsWith("timed")) ? "All ready" : `${view.word} · ${view.count}` };
  return c.cameras ? { level: "ok", word: "Videos copied" } : { level: "quiet", word: "Not recorded here" };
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

// -- cameras -----------------------------------------------------------------

const CAMERA_STATE = {
  offline: ["○", "off"], discovered: ["○", "found"], ready: ["✓", "ready"], armed: ["✓", "armed"], recording: ["●", "recording"],
  stopping: ["…", "stopping"], stopped: ["■", "stopped"], fault: ["✗", "fault"],
};
// Shown from the camera's own state instead, or with the capture they are about.
const NOT_IN_TILE = ["battery_low", "storage_low", "overheating", ...COPY_ALERTS];

// What a camera's tile says: { cls, icon, word, problems, low }. `problems` stay until they are solved; `low` is
// what the camera runs short of. A camera that should record and does not is a fault, whatever its state.
export function tileView(state, cam) {
  if (!cam.enabled) return { cls: "disabled", icon: "–", word: "left out", problems: [], low: [] };
  const ended = state.alerts.some((a) => a.camera === cam.label && a.kind === "stopped_by_itself");
  const idle = state.phase === "recording" && (ended || !["recording", "fault"].includes(cam.state));
  // Switched off after the take, unless the computer itself closes the link of such a camera then.
  const now = cam.state === "stopped" && cam.link !== "up" && !cam.link_on_demand ? "offline" : cam.state;
  const [icon, word] = idle ? ["✗", "not recording"] : CAMERA_STATE[now] ?? ["", now];
  const problems = state.alerts
    .filter((a) => a.camera === cam.label && !NOT_IN_TILE.includes(a.kind))
    .map((a) => a.message.replace(`${cam.label}: `, ""));
  if (cam.fault && !problems.some((p) => p.includes(cam.fault))) problems.unshift(cam.fault);
  const low = [];
  if (cam.battery_pct != null && cam.battery_pct < 15) low.push(`battery ${cam.battery_pct} %`);
  if (cam.storage_remaining_s != null && cam.storage_remaining_s < 300) low.push(`storage ${formatStorage(cam.storage_remaining_s)}`);
  if (cam.overheating) low.push("hot");
  return { cls: idle ? "fault" : now, icon, word, problems, low };
}

// Alerts that belong to no camera and no capture.
// What is missing on the computer is shown where there is time to read it: with the list and the settings.
export const generalAlerts = (state, page) =>
  state.alerts.filter((a) => !a.camera && !COPY_ALERTS.includes(a.kind)
    && (a.kind !== "exiftool_missing" || (!isTaking(state) && ["captures", "settings"].includes(page))));

const byLabel = (a, b) => a.label.localeCompare(b.label);
export const allCameras = (state) => Object.values(state.cameras).sort(byLabel);

// The cameras that keep the next capture from being ready, each with why. Once armed, START would leave them out.
export const blockers = (state) =>
  allCameras(state)
    .filter((c) => c.enabled && (state.phase === "armed" ? c.state !== "armed" : c.state === "fault" && state.phase !== "arming"))
    .map((c) => ({ label: c.label, why: c.fault ?? tileView(state, c).word }));

export const leftOut = (state) => allCameras(state).filter((c) => !c.enabled);
export const armedCount = (state) => allCameras(state).filter((c) => c.enabled && c.state === "armed").length;

// -- pages -------------------------------------------------------------------

// The page an address stands for: { page, id }; `page` is null for an address without one. The access token
// arrives in the same place and is no page. The `id` of the settings is the section to show.
export function parseRoute(hash) {
  const [page, id] = hash.replace(/^#\/?/, "").split("/");
  if (page === "capture" && id) return { page, id: decodeURIComponent(id) };
  if (page === "settings") return { page, id: id ?? null };
  return { page: ["next", "captures"].includes(page) ? page : null };
}

export const nextIsOpen = (state) => ["arming", "armed"].includes(state.phase);

// The address the page goes to by itself, or null to stay. A capture that has ended leads to its own page from
// wherever the recording screen stood; an address without a page to the next capture when the cameras are armed,
// else to the list. `before` is the phase seen last, null when the page has just been opened.
export function landing(before, state, page) {
  if (isTaking(state)) return null;
  const ended = before ? !["idle", "stopped"].includes(before) : page === "next" && state.phase === "stopped";
  if (ended && state.captureId) return `#/capture/${encodeURIComponent(state.captureId)}`;
  return page ? null : nextIsOpen(state) ? "#/next" : "#/captures";
}
