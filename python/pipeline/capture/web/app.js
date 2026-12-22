// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

// Operator UI of the capture daemon: device wall, arm/start/stop controls,
// bookmarks, checklist, alerts and the control lease. See api.py for the protocol.

import { html, render, useCallback, useEffect, useMemo, useReducer, useRef, useState } from "./vendor/htm-preact-standalone.js";
import {
  bookmarkOffset, bookmarkRows, cameraLine, capturePlan, chosenSetup, doneTopics, folderSummary, formatDuration, formatStorage,
  initialState, offloadSummary, permissions, pressBody, readyLine, reduce, timingSummary, topicLabel, uuid4, videosSummary,
} from "./store.js";

const LEASE_REFRESH_MS = 10_000;
const RECONNECT_MS = [500, 1000, 2000, 4000];
const PRESS_RETRY_MS = 2000;
const STOP_ASK_MS = 10_000; // an unanswered stop question closes and the recording goes on

// -- identity ----------------------------------------------------------------

function remembered(key, make) {
  try {
    let value = localStorage.getItem(key);
    if (!value) {
      value = make();
      localStorage.setItem(key, value);
    }
    return value;
  } catch {
    return make();
  }
}

const clientId = remembered("posetrak.clientId", () => crypto.randomUUID?.() ?? String(Math.random()).slice(2));
const clientLabel = remembered("posetrak.clientLabel", () => `Phone ${Math.floor(Math.random() * 900 + 100)}`);

// The token arrives in the URL fragment (never sent to the server or logged),
// is kept for later visits and removed from the address bar.
function readToken() {
  const fromHash = new URLSearchParams(location.hash.slice(1)).get("token");
  try {
    if (fromHash) {
      localStorage.setItem("posetrak.token", fromHash);
      history.replaceState(null, "", location.pathname + location.search);
      return fromHash;
    }
    return localStorage.getItem("posetrak.token");
  } catch {
    return fromHash;
  }
}

const token = readToken();

// -- server calls ------------------------------------------------------------

// A request that got no HTTP response (connection down, response lost) throws an error without `status`.
async function call(method, path, body) {
  const response = await fetch(`/api${path}`, {
    method,
    headers: {
      Authorization: `Bearer ${token}`,
      "X-Client-Id": clientId,
      ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = data.detail;
    const message = typeof detail === "string" ? detail : detail?.error ?? response.statusText;
    throw Object.assign(new Error(message), { status: response.status, detail });
  }
  return data;
}

// -- connection --------------------------------------------------------------

function useDaemon() {
  const [state, dispatch] = useReducer(reduce, undefined, initialState);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const snap = await call("GET", "/state");
      dispatch({ type: "snapshot", ...snap });
    } catch (e) {
      setError(e.status === 401 ? "The access token was refused. Scan the QR code again." : e.message);
    }
  }, []);

  useEffect(() => {
    if (!token) {
      setError("No access token. Scan the QR code shown by the daemon.");
      return undefined;
    }
    let socket;
    let attempt = 0;
    let closed = false;
    let timer;

    const open = () => {
      const scheme = location.protocol === "https:" ? "wss" : "ws";
      socket = new WebSocket(`${scheme}://${location.host}/api/events?token=${encodeURIComponent(token)}`);
      socket.onopen = () => {
        attempt = 0;
        setError(null);
        dispatch({ type: "connection", connected: true });
      };
      socket.onmessage = (ev) => dispatch(JSON.parse(ev.data));
      socket.onclose = (ev) => {
        dispatch({ type: "connection", connected: false });
        if (closed) return;
        if (ev.code === 4401) {
          setError("The access token was refused. Scan the QR code again.");
          return;
        }
        timer = setTimeout(open, RECONNECT_MS[Math.min(attempt++, RECONNECT_MS.length - 1)]);
      };
    };
    open();
    return () => {
      closed = true;
      clearTimeout(timer);
      socket?.close();
    };
  }, []);

  // Events were lost for this slow client: ask for the complete state.
  useEffect(() => {
    if (state.stale) refresh();
  }, [state.stale, refresh]);

  return { state, dispatch, error, setError, refresh };
}

function useLeaseKeeper(mine) {
  useEffect(() => {
    if (!mine) return undefined;
    const timer = setInterval(() => call("POST", "/lease", { label: clientLabel }).catch(() => {}), LEASE_REFRESH_MS);
    return () => clearInterval(timer);
  }, [mine]);
}

// Keep the screen on while recording so the operator can see problems without touching the phone.
// Browsers grant a wake lock only in a secure context, so over plain http on the
// capture WLAN this quietly does nothing.
function useWakeLock(active) {
  useEffect(() => {
    if (!active || !("wakeLock" in navigator)) return undefined;
    let sentinel;
    const acquire = () => navigator.wakeLock.request("screen").then((s) => (sentinel = s), () => {});
    acquire();
    const onVisible = () => document.visibilityState === "visible" && acquire();
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      document.removeEventListener("visibilitychange", onVisible);
      sentinel?.release().catch(() => {});
    };
  }, [active]);
}

function useRecordingTimer(phase) {
  const [startedAt, setStartedAt] = useState(null);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (phase === "recording") setStartedAt((t) => t ?? Date.now());
    else setStartedAt(null);
  }, [phase]);
  useEffect(() => {
    if (!startedAt) return undefined;
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, [startedAt]);
  return startedAt ? (now - startedAt) / 1000 : null;
}

// Sends the queued bookmark presses one at a time while connected. A press that got no answer stays
// queued and is resent with the same id, which the daemon does not add twice; a press the daemon
// refused is dropped with its reason shown.
function usePressQueue(state, dispatch, setError) {
  const sending = useRef(false);
  const latest = useRef(state);
  latest.current = state;
  const flush = useCallback(async () => {
    if (sending.current) return;
    sending.current = true;
    try {
      while (latest.current.connected && latest.current.queue.length) {
        const press = latest.current.queue[0];
        try {
          const bookmark = await call("POST", "/bookmarks", pressBody(press, performance.now()));
          dispatch({ type: "bookmark", bookmark });
        } catch (e) {
          if (e.status === undefined) {
            setTimeout(flush, PRESS_RETRY_MS);
            break;
          }
          setError(`Bookmark not saved: ${e.message}`);
        }
        dispatch({ type: "unqueue", id: press.id });
        latest.current = { ...latest.current, queue: latest.current.queue.filter((p) => p.id !== press.id) };
      }
    } finally {
      sending.current = false;
    }
  }, [dispatch, setError]);
  useEffect(() => {
    if (state.connected && state.queue.length) flush();
  }, [state.connected, state.queue.length, flush]);
}

// After a reload between takes the daemon no longer names the last capture: remember it here.
function useLastCaptureBookmarks(state, dispatch) {
  const captureId = state.bookmarks.captureId;
  useEffect(() => {
    if (captureId) {
      try {
        localStorage.setItem("posetrak.lastCaptureId", captureId);
      } catch {}
    }
  }, [captureId]);
  const asked = useRef(false);
  useEffect(() => {
    if (asked.current || !state.connected || state.captureId || captureId) return;
    asked.current = true;
    let last = null;
    try {
      last = localStorage.getItem("posetrak.lastCaptureId");
    } catch {}
    if (last) {
      call("GET", `/bookmarks?capture_id=${encodeURIComponent(last)}`)
        .then((list) => dispatch({ type: "bookmarks", captureId: last, list }))
        .catch(() => {});
    }
  }, [state.connected, state.captureId, captureId, dispatch]);
}

// -- views -------------------------------------------------------------------

const STATE_CLASS = { recording: "rec", ready: "ok", armed: "ok", fault: "bad", offline: "bad", stopped: "", stopping: "warn" };

function CaptureInfo({ capture, plan, info, setInfo, canEdit, onSave }) {
  const changed = capture && (info.label !== capture.label || info.notes !== capture.notes);
  return html`
    <h2>${capture ? `Capture ${capture.number}${plan ? ` · ${plan.name}` : ""}` : "Next capture"}</h2>
    <div class="capture-info">
      <input type="text" placeholder="Name" value=${info.label} disabled=${!canEdit} onInput=${(e) => setInfo({ ...info, label: e.target.value })} />
      <textarea rows="2" placeholder="Comments" value=${info.notes} disabled=${!canEdit} onInput=${(e) => setInfo({ ...info, notes: e.target.value })}></textarea>
      ${changed && canEdit && html`<button class="small" onClick=${onSave}>Save</button>`}
    </div>`;
}

function CameraTile({ cam, options, override, canControl, onAction, onMode }) {
  const lowBattery = cam.battery_pct != null && cam.battery_pct < 15;
  const lowStorage = cam.storage_remaining_s != null && cam.storage_remaining_s < 300;
  const cls = `tile ${cam.state}${cam.enabled ? "" : " disabled"}`;
  return html`
    <div class=${cls}>
      <div class="name">${cam.label}</div>
      <div class=${`pill ${STATE_CLASS[cam.state] ?? ""}`}>${cam.enabled ? cam.state : "excluded"}</div>
      ${cam.fault && html`<div class="fault-text">${cam.fault}</div>`}
      <div class="meta">
        <span><i class=${`dot ${cam.link === "up" ? "on" : ""}`}></i>link</span><span>${cam.link}</span>
        <span>battery</span><span class=${lowBattery ? "low" : ""}>${cam.battery_pct == null ? "–" : `${cam.battery_pct} %`}</span>
        <span>storage</span><span class=${lowStorage ? "low" : ""}>${formatStorage(cam.storage_remaining_s)}</span>
        <span>control</span><span>${cam.confidence}</span>
        ${cam.address && html`<span>address</span><span>${cam.address}${cam.network ? ` (${cam.network})` : ""}</span>`}
        ${cam.enabled && html`<span>mode</span><span>${cam.mode ?? "–"}${cam.settings_control === "manual" ? " (set by hand)" : ""}</span>`}
        ${cam.overheating && html`<span class="low">heat</span><span class="low">hot</span>`}
      </div>
      ${canControl && cam.enabled && options?.modes?.length > 0 &&
      html`
        <select class="mode-select" value=${override ?? ""} onChange=${(e) => onMode(cam.label, e.target.value)}>
          <option value="">mode from setup</option>
          ${options.modes.map((m) => html`<option key=${m} value=${m}>${m}</option>`)}
        </select>`}
      ${canControl &&
      html`
        <div class="actions">
          ${cam.enabled &&
          cam.state === "fault" &&
          html`<button class="small" onClick=${() => onAction("override", cam.label, true)}>It is recording</button>`}
          ${cam.enabled && html`<button class="small" onClick=${() => onAction("manual", cam.label)}>By hand</button>`}
          <button class="small" onClick=${() => onAction("enabled", cam.label, !cam.enabled)}>${cam.enabled ? "Exclude" : "Include"}</button>
        </div>`}
    </div>`;
}

const MB = (bytes) => `${(bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0)} MB`;
const OFFLOAD_STATE = { waiting: "waiting", copying: "copying", registering: "adding to the capture", done: "done", failed: "failed", skipped: "skipped" };

function Offload({ offload, canControl, canCopyNow, canResume, onAuto, onDeleteAfter, onNow, onCancel, onResume }) {
  if (!offload.available) return null;
  const cams = Object.entries(offload.cameras).sort(([a], [b]) => a.localeCompare(b));
  const summary = offloadSummary(offload);
  const videos = videosSummary(offload);
  return html`
    <h2>Videos</h2>
    ${videos &&
    html`<div class="incomplete">
      <strong>Capture ${videos.number}: ${videos.summary}</strong>
      ${videos.without.map((c) => html`<div key=${c.camera_id} class=${c.state === "skipped" ? "muted" : "fault-text"}>${c.camera}: ${c.word}${c.reason && c.state !== "skipped" ? ` – ${c.reason}` : ""}</div>`)}
    </div>`}
    <label class="auto-offload">
      <input type="checkbox" checked=${offload.auto} disabled=${!canControl || offload.busy} onChange=${(e) => onAuto(e.target.checked)} />
      <span>Copy the videos to this computer after stopping</span>
    </label>
    <label class="auto-offload">
      <input type="checkbox" checked=${offload.delete_after} disabled=${!canControl || offload.busy} onChange=${(e) => onDeleteAfter(e.target.checked)} />
      <span>Delete a video from its camera once its copy has been checked</span>
    </label>
    ${offload.busy &&
    html`
      <div class="progress"><div style=${`width:${Math.round(summary.fraction * 100)}%`}></div></div>
      <div class="muted">${MB(summary.done)} of ${MB(summary.total)}</div>
      ${canControl && html`<button class="small" onClick=${onCancel}>Cancel copying</button>`}`}
    ${canCopyNow && html`<button class="small" onClick=${onNow}>Copy the videos now</button>`}
    ${(offload.incomplete ?? []).map(
      (c) => html`
        <div key=${c.capture_id} class="incomplete">
          <strong>Capture ${c.number} is missing videos</strong>
          ${Object.entries(c.cameras).map(
            ([label, cam]) => html`<div class="fault-text">
              ${label}: ${cam.files.map((f) => `${f.split("/").pop()}${cam.partial[f] ? ` (${MB(cam.partial[f])} copied)` : ""}`).join(", ")}
            </div>`,
          )}
          ${canResume && html`<button class="small" onClick=${() => onResume(c.capture_id)}>Copy the missing videos</button>`}
        </div>`,
    )}
    <div class="offload-list">
      ${cams.map(
        ([label, c]) => html`
          <div key=${label} class=${`offload-cam ${c.state}`}>
            <strong>${label}</strong> <span class="pill">${OFFLOAD_STATE[c.state] ?? c.state}</span>
            ${c.state === "copying" && html`<span class="muted"> ${MB(c.bytes_done)} of ${MB(c.bytes_total)}</span>`}
            ${c.error && html`<div class="fault-text">${c.error}</div>`}
            ${c.videos.map(
              (v) => html`<div class=${v.status === "ok" || v.status === "mode_assumed" ? "muted" : "fault-text"}>
                ${v.file}: ${v.mode ?? "no mode"}${v.status === "ok" ? "" : ` (${v.status.replaceAll("_", " ")})`}${v.deleted ? " – deleted from the camera" : ""}${v.notes ? ` – ${v.notes}` : ""}
              </div>`,
            )}
          </div>`,
      )}
    </div>`;
}

function TimingState({ view, onRetry }) {
  return html`
    <details class="timing">
      <summary>
        ${view.number != null && html`<span class="muted">Capture ${view.number} </span>`}<strong>${view.word}</strong>
        ${view.count && ` · ${view.count}`}${view.percent != null && ` · ${view.percent} %`}
        ${view.step && html`<div class="muted">${view.step}</div>`}
        ${view.percent != null && html`<div class="progress"><div style=${`width:${view.percent}%`}></div></div>`}
        ${view.advice && html`<div class="advice">${view.advice}</div>`}
      </summary>
      ${view.cameras.map((c) => html`<div key=${c.camera}><strong>${c.camera}</strong> ${c.state}</div>`)}
    </details>
    ${view.can_retry && html`<button class="small" onClick=${() => onRetry(view.capture_id)}>Retry</button>`}`;
}

function Timing({ state, onRetry }) {
  const summary = timingSummary(state);
  if (!summary?.last) return null;
  const n = summary.earlier.length;
  return html`
    <h2>Timing</h2>
    <${TimingState} key=${summary.last.capture_id} view=${summary.last} onRetry=${onRetry} />
    ${n > 0 &&
    html`
      <details class="timing">
        <summary>${n === 1 ? "1 earlier capture needs" : `${n} earlier captures need`} attention</summary>
        ${summary.earlier.map((v) => html`<${TimingState} key=${v.capture_id} view=${v} onRetry=${onRetry} />`)}
      </details>`}`;
}

function FolderLine({ view, onWrite }) {
  return html`
    <div class="folder">
      <span class=${view.state === "failed" ? "fault-text" : "muted"}>${view.text}</span>
      ${view.state !== "current" && html`<button class="small" onClick=${() => onWrite(view)}>${view.state === "failed" ? "Retry" : "Write now"}</button>`}
    </div>`;
}

const numbered = (view) => ({ ...view, text: `${view.number != null ? `Capture ${view.number}: ` : ""}${view.text}` });

// Whether the capture's folder can be copied to another computer as it is.
function Folders({ state, onWrite }) {
  const summary = folderSummary(state);
  if (!summary) return null;
  return html`
    ${summary.current && html`<${FolderLine} view=${state.captureId ? summary.current : numbered(summary.current)} onWrite=${onWrite} />`}
    ${summary.failed.map((f) => html`<${FolderLine} key=${f.capture_id} view=${numbered(f)} onWrite=${onWrite} />`)}`;
}

// Time into the capture, or the time of day when the capture's start is not known.
function bookmarkWhen(b, capture) {
  const offset = bookmarkOffset(b, capture);
  return offset == null ? new Date(b.pressed_utc).toLocaleTimeString() : formatDuration(offset);
}

// A bookmark's name: its topic, else its note, else "Bookmark"; a note adds to a topic.
function bookmarkName(state, b) {
  const topic = topicLabel(state, b);
  return topic && b.note ? `${topic} – ${b.note}` : topic || b.note || "Bookmark";
}

function CameraLine({ cameras }) {
  const { ok, text } = cameraLine(cameras);
  return html`<div class=${`camera-line ${ok ? "muted" : "bad"}`}>${text}</div>`;
}

// The recording screen's bookmark controls: one large button and the take's bookmarks, newest first,
// in a box of fixed height so that STOP below it stays in place.
function BookmarkBar({ state, canPress, onPress, onUndo, onNote }) {
  const rows = bookmarkRows(state);
  return html`
    <button class="bookmark" disabled=${!canPress} onClick=${onPress}>BOOKMARK</button>
    <div class="live-bookmarks">
      ${!rows.length && html`<div class="muted">No bookmarks in this take yet</div>`}
      ${rows.map(
        (b, i) => html`
          <div key=${b.id} class="bookmark-row">
            <span class="when">${b.queued ? "waiting for the connection" : bookmarkWhen(b, state.capture)}</span>
            <span class="what">${bookmarkName(state, b)}</span>
            ${!b.queued && html`<button class="small" disabled=${!canPress} onClick=${() => onNote(b)}>Note</button>`}
            ${i === 0 && html`<button class="small" disabled=${!canPress} onClick=${() => onUndo(b)}>Undo</button>`}
          </div>`,
      )}
    </div>`;
}

// STOP is the last thing on the page and sticks to the bottom of the screen. It asks first. The question opens above the button's place, and "Keep recording" takes that place:
// a second tap on the same spot goes on recording, and BOOKMARK stays uncovered.
function StopControl({ asked, disabled, busy, onAsk, onKeep, onStop }) {
  return html`
    <div class="stop-control">
      <button class="stop" disabled=${disabled} onClick=${onAsk}>STOP</button>
      ${asked &&
      html`
        <div class="stop-ask" role="alertdialog" aria-label="Stop the recording?">
          <strong>Stop the recording?</strong>
          <button class="stop" disabled=${busy} onClick=${onStop}>Yes, stop</button>
          <button class="keep" onClick=${onKeep}>KEEP RECORDING</button>
        </div>`}
    </div>`;
}

// While recording: one button per topic of the capture's plan. A press is a bookmark with the topic; a
// topic pressed in this capture shows a tick and a colour, and can be pressed again.
function PlanButtons({ state, canPress, onPress }) {
  const plan = capturePlan(state);
  if (!plan) return null;
  const done = doneTopics(state);
  return html`
    <div class="plan">
      ${plan.topics.map(
        (t) => html`
          <button key=${t.id} class=${`topic${done.has(t.id) ? " done" : ""}${t.optional ? " optional" : ""}`}
            disabled=${!canPress} onClick=${() => onPress(t.id)}>
            <span>${done.has(t.id) ? "✓ " : ""}${t.label}</span>
            ${(t.hint || t.optional) && html`<small>${t.hint ?? "optional"}</small>`}
          </button>`,
      )}
    </div>`;
}

// Between takes: the plan the next capture gets, one or none. It holds for one capture only.
function PlanPick({ state, canEdit, onPick }) {
  if (!state.plans.length) return null;
  return html`
    <label class="setup-pick">Plan for the next capture
      <select value=${state.nextPlanId ?? ""} disabled=${!canEdit} onChange=${(e) => onPick(e.target.value || null)}>
        <option value="">None</option>
        ${state.plans.map((p) => html`<option key=${p.id} value=${p.id}>${p.name}</option>`)}
      </select>
    </label>`;
}

// Between takes: the last capture's bookmarks; tapping one edits its note.
function BookmarkList({ state, canEdit, onNote }) {
  const list = state.bookmarks.list.filter((b) => !b.deleted);
  if (!list.length) return null;
  return html`
    <h2>Bookmarks</h2>
    <div class="bookmark-list">
      ${list.map(
        (b) => html`
          <button key=${b.id} class="small" disabled=${!canEdit} onClick=${() => onNote(b)}>
            <span>${bookmarkWhen(b, state.capture)}</span>
            <span class=${b.note || b.topic_id ? "" : "muted"}>${b.topic_id || b.note ? bookmarkName(state, b) : "add a note"}</span>
          </button>`,
      )}
    </div>`;
}

function NoteSheet({ bookmark, onSave, onClose }) {
  const [text, setText] = useState(bookmark.note ?? "");
  return html`
    <div class="sheet" onClick=${onClose}>
      <div onClick=${(e) => e.stopPropagation()}>
        <strong>Note on the bookmark</strong>
        <input type="text" class="note-input" value=${text} autofocus onInput=${(e) => setText(e.target.value)}
          onKeyDown=${(e) => e.key === "Enter" && onSave(text)} />
        <button class="primary" onClick=${() => onSave(text)}>Save</button>
        <button onClick=${onClose}>Cancel</button>
      </div>
    </div>`;
}

function Alerts({ alerts }) {
  return alerts.map(
    (a) => html`
      <div class="banner bad" key=${`${a.camera}/${a.kind}`}>
        <strong>${a.camera ?? "Capture"} · ${a.kind.replaceAll("_", " ")}</strong>
        ${a.message}
      </div>`,
  );
}

function Report({ report }) {
  if (!report) return null;
  const entries = Object.entries(report.outcomes ?? {});
  return html`
    <h2>${report.title}</h2>
    <div class="wall">
      ${entries.map(
        ([label, o]) => html`
          <div class="tile" key=${label}>
            <div class="name">${label}</div>
            <div class=${`outcome ${o.ok ? "ok" : "bad"}`}>${o.ok ? "✓ ok" : `✗ ${o.error ?? "failed"}`}</div>
            <div class="muted">${o.ok ? o.confidence : ""}</div>
          </div>`,
      )}
    </div>`;
}

function Checklist({ items, canControl, onTick }) {
  if (!items.length) return null;
  return html`
    <h2>Checklist</h2>
    <div class="checklist">
      ${items.map(
        (i) => html`
          <label key=${i.id}>
            <input type="checkbox" checked=${i.done} disabled=${!canControl} onChange=${(e) => onTick(i.id, e.target.checked)} />
            <span>${i.label}${i.camera ? html` <span class="muted">(${i.camera})</span>` : ""}</span>
          </label>`,
      )}
    </div>`;
}

function LeaseBar({ state, perms, onTake }) {
  const { holder, label } = state.lease;
  if (perms.mine) return html`<span class="pill ok">you are in control</span>`;
  if (!holder) return html`<button class="primary small" onClick=${() => onTake(false)}>Take control</button>`;
  return html`
    <span class="pill warn">${label ?? "another device"} is in control</span>
    <button class="small" onClick=${() => confirm(`Take control from ${label ?? "the other device"}?`) && onTake(true)}>Take over</button>`;
}

function App() {
  const { state, dispatch, error, setError, refresh } = useDaemon();
  const perms = permissions(state, clientId);
  const [busy, setBusy] = useState(false);
  const [setup, setSetup] = useState(null);
  const [overrides, setOverrides] = useState({});
  const [noteFor, setNoteFor] = useState(null);
  const elapsed = useRecordingTimer(state.phase);
  usePressQueue(state, dispatch, setError);
  useLastCaptureBookmarks(state, dispatch);
  useLeaseKeeper(perms.mine);
  useWakeLock(state.phase === "recording");

  // Name and comments of the capture: the text for the next capture before one has started, then the capture's own.
  const [info, setInfo] = useState({ label: "", notes: "" });
  const captureNumber = state.capture?.number ?? null;
  useEffect(() => setInfo({ label: state.capture?.label ?? "", notes: state.capture?.notes ?? "" }), [captureNumber]);

  const run = useCallback(
    async (fn) => {
      setBusy(true);
      try {
        await fn();
        setError(null);
      } catch (e) {
        setError(e.message);
        if (e.status === 409) refresh();
      } finally {
        setBusy(false);
      }
    },
    [refresh, setError],
  );

  const takeLease = (takeover) => run(() => call("POST", "/lease", { label: clientLabel, takeover }));
  const arm = () =>
    run(async () => {
      const picked = Object.fromEntries(Object.entries(overrides).filter(([, m]) => m));
      const r = await call("POST", "/capture/arm", { setup: chosen, modes: picked });
      if (!r.ready) {
        const problems = Object.entries(r.problems).map(([cam, list]) => `${cam}: ${list.join(", ")}`);
        const open = r.open_checklist.length ? [`checklist open: ${r.open_checklist.join(", ")}`] : [];
        throw new Error(`Not ready. ${[...problems, ...open].join("; ")}`);
      }
    });
  const start = () =>
    run(async () => {
      const r = await call("POST", "/capture/start", { label: info.label, notes: info.notes });
      dispatch({ type: "report", report: { ...r, title: r.ok ? "Started" : "Start incomplete" } });
    });
  const stopAsked = state.stopAsked && perms.canStop;
  useEffect(() => {
    if (!stopAsked) return undefined;
    const timer = setTimeout(() => dispatch({ type: "keep_recording" }), STOP_ASK_MS);
    return () => clearTimeout(timer);
  }, [stopAsked, dispatch]);
  const stop = () =>
    run(async () => {
      dispatch({ type: "keep_recording" }); // the question is answered
      const r = await call("POST", "/capture/stop").catch((e) => {
        throw e.status === undefined ? new Error("No answer from the computer: the cameras may still be recording.") : e;
      });
      dispatch({ type: "report", report: { ...r, title: r.ok ? "Stopped" : "Stop incomplete" } });
    });
  const onAction = (what, label, value) =>
    run(() => {
      const base = `/cameras/${encodeURIComponent(label)}`;
      if (what === "override") return call("POST", `${base}/override`, { recording: value });
      if (what === "enabled") return call("POST", `${base}/enabled`, { enabled: value });
      return call("POST", `${base}/manual`);
    });
  const saveInfo = () => run(() => call("POST", "/capture/info", info));
  const onAuto = (enabled) => run(() => call("POST", "/offload/auto", { enabled }));
  const onDeleteAfter = (enabled) => {
    if (enabled && !window.confirm("Delete each video from its camera after its copy has been checked and added to the capture? Deleted videos cannot be recovered from the camera.")) return;
    run(() => call("POST", "/offload/delete-after", { enabled }));
  };
  const onCopyNow = () => run(() => call("POST", "/capture/offload"));
  const onCancelCopy = () => run(() => call("POST", "/offload/cancel"));
  const onRetryTiming = (id) => run(() => call("POST", `/wand/${encodeURIComponent(id)}/retry`));
  const onWriteFolder = (view) => {
    if (view.keeper && !window.confirm(`${view.keeper} keeps this folder up to date. If you write it now, this session does that from now on and the other one no longer writes there. Write now?`)) return;
    run(() => call("POST", `/folder/${encodeURIComponent(view.capture_id)}/write`));
  };
  const onResumeCopy = (capture_id) => run(() => call("POST", "/offload/resume", { capture_id }));
  // A press is queued first, so that it is kept with its monotonic time if the request cannot be made.
  const pressBookmark = (topicId) => {
    navigator.vibrate?.(40);
    dispatch({ type: "press", press: { id: uuid4(), at: performance.now(), ...(topicId ? { topic_id: topicId } : {}) } });
  };
  const pickPlan = (plan_id) => run(() => call("PUT", "/next-capture/plan", { plan_id }));
  const undoBookmark = (b) =>
    b.queued
      ? dispatch({ type: "unqueue", id: b.id })
      : run(async () => dispatch({ type: "bookmark", bookmark: await call("PATCH", `/bookmarks/${b.id}`, { deleted: true }) }));
  const saveNote = (note) => {
    const b = noteFor;
    setNoteFor(null);
    run(async () => dispatch({ type: "bookmark", bookmark: await call("PATCH", `/bookmarks/${b.id}`, { note }) }));
  };
  const onTick = (id, done) => run(() => call("POST", `/checklist/${encodeURIComponent(id)}`, { done }));

  const chosen = chosenSetup(state, setup);
  const onMode = (label, mode) => setOverrides((o) => ({ ...o, [label]: mode }));

  const cameras = useMemo(() => Object.values(state.cameras).sort((a, b) => a.label.localeCompare(b.label)), [state.cameras]);
  const recording = state.phase === "recording";
  const ready = readyLine(state.cameras);

  return html`
    <header class="top">
      <h1>posetrak capture</h1>
      <span class=${`pill ${state.connected ? "ok" : "bad"}`}>${state.connected ? "connected" : "reconnecting…"}</span>
    </header>
    <div class="banner"><div class="row"><${LeaseBar} state=${state} perms=${perms} onTake=${takeLease} /></div></div>
    ${error &&
    html`<div class="banner bad"><div class="row"><span>${error}</span><button class="small" onClick=${() => setError(null)}>OK</button></div></div>`}
    <${Alerts} alerts=${state.alerts} />

    <div class=${`phase ${state.phase}`}>${state.phase}</div>
    ${elapsed != null && html`<div class="timer">${formatDuration(elapsed)}</div>`}
    ${recording && html`<${CameraLine} cameras=${state.cameras} />`}

    ${perms.canStart && ready.warnings.map((w) => html`<div key=${w} class="camera-line bad">${w}</div>`)}

    <div class="controls">
      ${recording && html`<${PlanButtons} state=${state} canPress=${perms.mine} onPress=${pressBookmark} />`}
      ${recording && html`<${BookmarkBar} state=${state} canPress=${perms.mine} onPress=${() => pressBookmark(null)} onUndo=${undoBookmark} onNote=${setNoteFor} />`}
      ${perms.canStart
        ? html`<button class="go" disabled=${busy} onClick=${start}>START ${ready.armed} camera${ready.armed === 1 ? "" : "s"}</button>`
        : !recording && html`<button class="primary" disabled=${busy || !perms.canArm} onClick=${arm}>${state.phase === "stopped" ? "Arm for next take" : "Arm cameras"}</button>`}
      ${perms.canStart && html`<button disabled=${busy} onClick=${arm}>Re-check cameras</button>`}
    </div>

    ${state.modes.setups.length > 1 &&
    html`
      <label class="setup-pick">setup
        <select value=${chosen ?? ""} disabled=${!perms.canArm} onChange=${(e) => setSetup(e.target.value)}>
          ${state.modes.setups.map((s) => html`<option key=${s} value=${s}>${s}</option>`)}
        </select>
      </label>`}

    ${!recording && html`<${PlanPick} state=${state} canEdit=${perms.mine} onPick=${pickPlan} />`}

    <${CaptureInfo} capture=${state.capture} plan=${capturePlan(state)} info=${info} setInfo=${setInfo} canEdit=${perms.mine} onSave=${saveInfo} />
    <${Folders} state=${state} onWrite=${onWriteFolder} />

    ${!recording && html`<${BookmarkList} state=${state} canEdit=${perms.mine} onNote=${setNoteFor} />`}

    <${Report} report=${state.report} />
    <${Checklist} items=${state.checklist} canControl=${perms.mine} onTick=${onTick} />

    <${Offload}
      offload=${state.offload}
      canControl=${perms.mine}
      canCopyNow=${perms.mine && state.phase === "stopped" && !state.offload.busy && !state.offload.auto && Object.keys(state.offload.cameras).length === 0}
      canResume=${perms.mine && ["idle", "armed", "stopped"].includes(state.phase) && !state.offload.busy}
      onAuto=${onAuto}
      onDeleteAfter=${onDeleteAfter}
      onNow=${onCopyNow}
      onCancel=${onCancelCopy}
      onResume=${onResumeCopy}
    />

    <${Timing} state=${state} onRetry=${onRetryTiming} />

    <h2>Cameras</h2>
    <div class="wall">
      ${cameras.map((cam) => html`<${CameraTile} key=${cam.label} cam=${cam} options=${state.modes.cameras[cam.label]} override=${overrides[cam.label]} canControl=${perms.mine && !recording} onAction=${onAction} onMode=${onMode} />`)}
    </div>
    ${!cameras.length && html`<p class="muted">No cameras configured.</p>`}

    ${recording &&
    html`<${StopControl} asked=${stopAsked} disabled=${busy || !perms.canStop} busy=${busy}
      onAsk=${() => dispatch({ type: "ask_stop" })} onKeep=${() => dispatch({ type: "keep_recording" })} onStop=${stop} />`}

    ${noteFor && html`<${NoteSheet} bookmark=${noteFor} onSave=${saveNote} onClose=${() => setNoteFor(null)} />`}`;
}

render(html`<${App} />`, document.getElementById("app"));
