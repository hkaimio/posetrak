// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

// Operator UI of the capture daemon. See api.py for the protocol. The pages, by the address after "#/":
// the list of captures (captures), one capture (capture/<id>), the next capture, which has no number yet (next),
// and the settings (settings, settings/<section>). While a capture is recorded the recording screen stands in for
// all of them; `landing` in store.js says where an address without a page and the end of a recording lead.

import { html, render, useCallback, useEffect, useReducer, useRef, useState } from "./vendor/htm-preact-standalone.js";
import {
  allCameras, armedCount, blockers, bookmarkOffset, bookmarkRows, captureList, capturePlan, captureState, chosenSetup, copyAlerts,
  doneTopics, findPlan, formatDuration, formatStorage, generalAlerts, initialState, isTaking, landing, leftOut, nextIsOpen, offloadSummary,
  parseRoute, permissions, pressBody, reduce, tileView, topicLabel, uuid4,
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

// Seconds recorded: from the daemon's count in the last snapshot, so that a reload does not start it again.
function useRecordingTimer(phase, recordingS) {
  const [startedAt, setStartedAt] = useState(null);
  const [now, setNow] = useState(0);
  useEffect(() => {
    setNow(performance.now());
    setStartedAt((t) => (phase !== "recording" ? null : recordingS != null ? performance.now() - recordingS * 1000 : t ?? performance.now()));
    if (phase !== "recording") return undefined;
    const timer = setInterval(() => setNow(performance.now()), 500);
    return () => clearInterval(timer);
  }, [phase, recordingS]);
  return startedAt == null ? null : (now - startedAt) / 1000;
}

// The page the address stands for. A scanned QR code can open in the tab that has the page already.
function useRoute() {
  const [route, setRoute] = useState(() => parseRoute(location.hash));
  useEffect(() => {
    const onChange = () => {
      if (location.hash.startsWith("#token=")) location.reload();
      setRoute(parseRoute(location.hash));
      scrollTo(0, 0);
    };
    addEventListener("hashchange", onChange);
    return () => removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

// Reads a path when one of *deps* changes; keeps the last answer when that fails.
function useRead(path, onData, deps) {
  useEffect(() => {
    let current = Boolean(path);
    if (current) call("GET", path).then((data) => current && onData(data), () => {});
    return () => (current = false);
  }, [path, ...deps]);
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

// -- views -------------------------------------------------------------------

const LEVEL = { need: ["⚠", "To do"], busy: ["…", ""], ok: ["✓", ""], quiet: ["–", ""] };

// A state in words with its symbol; one that needs a person says so in words, too.
function StateWord({ state: { level, word } }) {
  const [icon, mark] = LEVEL[level];
  return html`<span class=${`capture-state ${level}`}>${mark && html`<b class="mark">${icon} ${mark}</b> `}${!mark && `${icon} `}${word}</span>`;
}

function CameraTile({ state, cam, children }) {
  const { cls, icon, word, problems, low } = tileView(state, cam);
  return html`
    <div class=${`tile ${cls}`}>
      <div class="name">${cam.label}</div>
      <div class="state">${icon} ${word}</div>
      ${problems.map((p) => html`<div key=${p} class="fault-text">${p}</div>`)}
      ${low.length > 0 && html`<div class="low">⚠ ${low.join(", ")}</div>`}
      <div class="meta">
        <span><i class=${`dot ${cam.link === "up" ? "on" : ""}`}></i>link</span><span>${cam.link}</span>
        <span>battery</span><span>${cam.battery_pct == null ? "–" : `${cam.battery_pct} %`}</span>
        <span>storage</span><span>${formatStorage(cam.storage_remaining_s)}</span>
        <span>control</span><span>${cam.confidence}</span>
        ${cam.address && html`<span>address</span><span>${cam.address}${cam.network ? ` (${cam.network})` : ""}</span>`}
        ${cam.enabled && html`<span>mode</span><span>${cam.mode ?? "–"}${cam.settings_control === "manual" ? " (set by hand)" : ""}</span>`}
      </div>
      ${children}
    </div>`;
}

// Shows a section of the settings; its address may be the present one already, which is no change for the browser.
const showSection = (id) => document.getElementById(id)?.scrollIntoView();

// The status of all cameras, on every page. While recording a tap on it does not leave the screen.
function CameraWall({ state, link }) {
  const tiles = allCameras(state).map((cam) => html`<${CameraTile} key=${cam.label} state=${state} cam=${cam} />`);
  if (!tiles.length) return html`<p class="muted">No cameras configured.</p>`;
  return link ? html`<a class="wall short" href="#/settings/cameras" aria-label="Cameras" onClick=${() => showSection("cameras")}>${tiles}</a>` : html`<div class="wall short">${tiles}</div>`;
}

// All there is to know of each camera, its mode, and what can be done with it.
function Cameras({ state, perms, overrides, act }) {
  return html`
    <div class="wall">
      ${allCameras(state).map((cam) => {
        const modes = state.modes.cameras[cam.label]?.modes ?? [];
        return html`
          <${CameraTile} key=${cam.label} state=${state} cam=${cam}>
            ${perms.mine && cam.enabled && modes.length > 0 &&
            html`
              <select class="mode-select" value=${overrides[cam.label] ?? ""} onChange=${(e) => act.mode(cam.label, e.target.value)}>
                <option value="">mode from setup</option>
                ${modes.map((m) => html`<option key=${m} value=${m}>${m}</option>`)}
              </select>`}
            ${perms.mine &&
            html`
              <div class="actions">
                ${cam.enabled && cam.state === "fault" && html`<button class="small" onClick=${() => act.camera(cam.label, "override", { recording: true })}>It is recording</button>`}
                ${cam.enabled && html`<button class="small" onClick=${() => act.camera(cam.label, "manual")}>By hand</button>`}
                <button class="small" onClick=${() => act.camera(cam.label, "enabled", { enabled: !cam.enabled })}>${cam.enabled ? "Leave out" : "Use again"}</button>
              </div>`}
          <//>`;
      })}
    </div>`;
}

const MB = (bytes) => `${(bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0)} MB`;
const OFFLOAD_STATE = { waiting: "waiting", copying: "copying", registering: "adding to the capture", done: "done", failed: "failed", skipped: "skipped", away: "off or out of reach" };

// The videos of one capture: how each camera stands, the progress of a copy, and the buttons to go on.
function Videos({ state, capture, cameras, perms, act }) {
  const { offload } = state;
  if (!offload.available) return html`<h2>Videos</h2><p class="muted">Copying is not set up on the computer: the videos stay on the cameras.</p>`;
  const copy = offload.capture_id === capture.id ? offload : null;
  const summary = copy?.busy && offloadSummary(copy);
  const left = offload.incomplete?.find((c) => c.capture_id === capture.id)?.cameras ?? {};
  const labels = [...new Set([...cameras.map((c) => c.camera), ...Object.keys(copy?.cameras ?? {})])].sort();
  const free = perms.mine && !offload.busy;
  const fresh = !copy && state.captureId === capture.id && state.phase === "stopped"; // nothing was copied yet
  return html`
    <h2>Videos</h2>
    ${copyAlerts(state, capture.id).filter((a) => !a.camera).map((a) => html`<div class="banner bad">${a.message}</div>`)}
    ${summary &&
    html`
      <div class="progress"><div style=${`width:${Math.round(summary.fraction * 100)}%`}></div></div>
      <div class="muted">${MB(summary.done)} of ${MB(summary.total)}</div>
      ${perms.mine && html`<button class="small" onClick=${act.cancelCopy}>Cancel copying</button>`}`}
    <div class="offload-list">
      ${labels.map((label) => {
        const cam = cameras.find((c) => c.camera === label);
        const now = copy?.cameras[label];
        const away = now?.state === "away"; // it goes on when the camera is back, which nobody can promise
        const coming = now && !away && !["done", "failed", "skipped"].includes(now.state);
        const bad = !coming && cam && !["video", "skipped"].includes(cam.state);
        const why = coming || cam?.state === "skipped" ? null : now?.error ?? cam?.reason;
        return html`
          <div key=${label} class=${`offload-cam ${bad ? "failed" : ""}`}>
            <strong>${label}</strong> ${bad && "✗ "}${!bad && cam?.state === "video" && !coming && "✓ "}${coming || away || !cam ? OFFLOAD_STATE[now.state] : { video: "copied", skipped: "no video will come" }[cam.state] ?? cam.word}
            ${now?.state === "copying" && html`<span class="muted"> ${MB(now.bytes_done)} of ${MB(now.bytes_total)}</span>`}
            ${why && html`<div class=${bad ? "fault-text" : "muted"}>${why}</div>`}
            ${Object.entries(left[label]?.partial ?? {}).map(([f, n]) => html`<div class="muted">${f.split("/").pop()}: ${MB(n)} copied</div>`)}
            ${(now?.videos ?? []).map((v) => {
              const good = v.status === "ok" || v.status === "mode_assumed";
              return html`<div class=${good ? "muted" : "fault-text"}>
                ${v.file}: ${v.mode ?? "no mode"}${v.status === "ok" ? "" : ` (${v.status.replaceAll("_", " ")})`}${v.deleted ? " – deleted from the camera" : ""}${v.notes ? ` – ${v.notes}` : ""}
              </div>`;
            })}
            ${!coming && cam?.state === "skipped" && html`<button class="small" disabled=${!perms.mine} onClick=${() => act.skipCamera(capture, cam, false)}>Undo</button>`}
            ${bad && !fresh && html`<button class="small" disabled=${!perms.mine} onClick=${() => act.skipCamera(capture, cam, true)}>No video will come</button>`}
          </div>`;
      })}
    </div>
    ${free && Object.keys(left).length > 0
      ? html`<p>Make sure that ${Object.keys(left).join(", ")} is on, then copy.</p><button class="primary" onClick=${() => act.resumeCopy(capture.id)}>Copy the missing videos</button>`
      : free && fresh && !offload.auto
        ? html`<button class="primary" onClick=${act.copyNow}>Copy the videos now</button>`
        : !offload.busy && cameras.some((c) => ["missing", "copy_failed"].includes(c.state)) && !Object.keys(left).length &&
          html`<p>Add the missing videos on the computer.</p>`}`;
}

// When a beacon or wand was surveyed: a local time, or only a date.
const surveyedAt = (t) => t.surveyed && (t.surveyed.includes("T") ? new Date(t.surveyed).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })
  : new Date(`${t.surveyed}T12:00`).toLocaleDateString([], { dateStyle: "medium" }));

// What there is to know of a beacon or wand beside its name.
const targetFacts = (t) => [t.beacon ? "beacon" : "wand", t.markers.length > 0 && `markers ${t.markers.join(", ")}`,
  t.surveyed && `surveyed ${surveyedAt(t)}`, t.led_error != null && `largest LED error ${t.led_error.toFixed(2)} of the LED spacing`].filter(Boolean).join(" · ");

// What the next capture will be timed with. None is a warning only: the capture can be recorded all the same.
function TimingSource({ target }) {
  return target
    ? html`<p>Timing from ${target.beacon ? "beacon" : "wand"} <b>${target.id}</b></p>`
    : html`
        <div class="banner warn"><strong>⚠ No beacon or wand is chosen</strong>
          The cameras will not be timed. You can record all the same. <a href="#/settings/timing">Choose one</a></div>`;
}

// The choice of the beacon or wand, from those the computer knows.
function TargetPick({ state, perms, act }) {
  const [targets, setTargets] = useState(null);
  useRead(state.connected ? "/timing-targets" : null, setTargets, [state.target?.id]);
  return html`
    ${!state.target && html`<p class="fault-text">⚠ None is chosen: captures will not be timed.</p>`}
    <div role="radiogroup" aria-label="Beacon or wand">
      ${(targets ?? []).map(
        (t) => html`
          <button key=${t.id} class="choice" role="radio" aria-checked=${t.chosen} disabled=${!perms.mine || t.chosen} onClick=${() => act.target(t.id)}>
            <b>${t.chosen ? "✓ " : ""}${t.id}</b><div class="muted">${targetFacts(t)}</div>${t.note && html`<div>⚠ ${t.note}</div>`}
          </button>`,
      )}
    </div>
    <p class="muted">${targets?.length === 0 ? "The computer knows no beacon or wand. Survey one there first." : "The choice is for captures started from now on. Earlier captures keep theirs."}</p>`;
}

function Timing({ state, id, target, onRetry }) {
  const view = state.timing?.[id];
  if (!view) return null;
  return html`
    <h2>Timing</h2>
    <div class="timing">
      <strong>${view.word}</strong>${view.count && ` · ${view.count}`}${view.percent != null && ` · ${view.percent} %`}
      ${view.step && html`<div class="muted">${view.step}</div>`}
      ${view.percent != null && html`<div class="progress"><div style=${`width:${view.percent}%`}></div></div>`}
      ${view.advice && html`<div class="advice">${view.advice}</div>`}
      ${target && html`<div>Timed with <b>${target.id}</b> <span class="muted">${targetFacts(target)}</span></div>`}
      ${view.cameras.map((c) => html`<div key=${c.camera}>${c.camera} <span class="muted">${c.state}</span></div>`)}
    </div>
    ${view.can_retry && html`<button class="small" onClick=${() => onRetry(id)}>Retry</button>`}`;
}

// The path of a folder on the computer: a tap selects all of it. Copying goes through the selection, as the
// browser's clipboard is closed to a page served over plain http.
function FolderPath({ path }) {
  const text = useRef(null);
  const [copied, setCopied] = useState(false);
  const copy = () => {
    getSelection().selectAllChildren(text.current);
    setCopied(document.execCommand("copy"));
  };
  return html`<div class="path"><code ref=${text}>${path}</code><button class="small" onClick=${copy}>${copied ? "✓ Copied" : "Copy"}</button></div>`;
}

// Where the videos of the coming captures go.
const Destination = ({ offload }) =>
  !offload.available ? html`<p class="muted">Copying is not set up on the computer: the videos stay on the cameras.</p>`
    : offload.destination && html`<p class="muted">Captures go to this folder on the computer${offload.auto ? "" : ", when you copy them"}:</p><${FolderPath} path=${offload.destination} />`;

// Whether the capture's folder can be copied to another computer as it is.
function FolderLine({ view, onWrite }) {
  return view && html`
    <div class="folder">
      <span class=${view.state === "failed" ? "fault-text" : "muted"}>${view.text}</span>
      ${view.state !== "current" && html`<button class="small" onClick=${onWrite}>${view.state === "failed" ? "Retry" : "Write now"}</button>`}
    </div>`;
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

// The bookmarks of the capture, newest first, in a box that scrolls by itself.
function LiveBookmarks({ state, canPress, onUndo, onNote }) {
  const rows = bookmarkRows(state);
  return html`
    <div class="live-bookmarks">
      ${!rows.length && html`<div class="muted">No bookmarks yet</div>`}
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

// STOP asks first. The question opens above BOOKMARK, which stays uncovered in its place, and "Keep recording"
// takes the place of STOP: a second tap on the same spot goes on recording.
function StopControl({ asked, disabled, busy, onAsk, onKeep, onStop }) {
  if (!asked) return html`<button class="stop" disabled=${disabled} onClick=${onAsk}>STOP</button>`;
  return html`
    <div class="stop-ask" role="alertdialog" aria-label="Stop the recording?">
      <strong>Stop the recording?</strong>
      <button class="stop" disabled=${busy} onClick=${onStop}>Yes, stop</button>
    </div>
    <button class="keep" onClick=${onKeep}>KEEP RECORDING</button>`;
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

// Before START: the plan the next capture gets, one or none. It holds for one capture only.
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

// A capture's bookmarks after it was recorded; tapping one edits its note.
function BookmarkList({ state, capture, list, canEdit, onNote }) {
  const shown = list.filter((b) => !b.deleted);
  return html`
    <h2>Bookmarks</h2>
    ${!shown.length && html`<p class="muted">None</p>`}
    <div class="bookmark-list">
      ${shown.map(
        (b) => html`
          <button key=${b.id} class="small" disabled=${!canEdit} onClick=${() => onNote(b)}>
            <span>${bookmarkWhen(b, capture)}</span>
            <span class=${b.note || b.topic_id ? "" : "muted"}>${b.topic_id || b.note ? bookmarkName(state, b) : "add a note"}</span>
          </button>`,
      )}
    </div>`;
}

// The page's own question before something that cannot be taken back or takes something from another person.
function AskSheet({ ask, onClose }) {
  return html`
    <div class="sheet" onClick=${onClose}>
      <div role="alertdialog" aria-label=${ask.title} onClick=${(e) => e.stopPropagation()}>
        <strong>${ask.title}</strong>
        ${ask.text && html`<span>${ask.text}</span>`}
        <button class="primary" onClick=${() => (onClose(), ask.run())}>${ask.yes}</button>
        <button onClick=${onClose}>Cancel</button>
      </div>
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

// The cameras whose mode a person has to set, each ticked when it is done. Arming asks for them.
function Checklist({ items, canControl, onTick }) {
  if (!items.length) return null;
  return html`
    <h2>${items.some((i) => !i.done) && "⚠ "}Set by hand, then tick</h2>
    <div class="checklist">
      ${items.map(
        (i) => html`
          <label key=${i.id}>
            <input type="checkbox" checked=${i.done} disabled=${!canControl} onChange=${(e) => onTick(i.id, e.target.checked)} />
            <span>${i.label}</span>
          </label>`,
      )}
    </div>`;
}

// Who is in control, and the way to take it. Shown in place of the main button to those who are not.
function LeaseBar({ state, onTake }) {
  const { holder, label } = state.lease;
  if (!holder) return html`<button class="primary main" onClick=${() => onTake(false)}>Take control</button>`;
  return html`
    <div class="lease"><span>${label ?? "Another device"} is in control</span>
      <button class="small" onClick=${() => onTake(true)}>Take over</button></div>`;
}

const Connection = ({ state }) =>
  html`<span class=${`pill ${state.connected ? "ok" : "bad"}`}>${state.connected ? "✓ connected" : "✗ reconnecting…"}</span>`;

const toDo = (state) => captureList(state).filter((c) => captureState(state, c).level === "need").length;

const PHASE = { arming: "arming…", armed: "armed" };

// The same on every page, with the page one is on marked.
function PageTop({ state, page }) {
  const count = toDo(state);
  const here = (name) => (page === name ? "page" : null);
  return html`
    <nav class="top">
      <a class=${`nav ${count ? "need" : ""}`} href="#/captures" aria-current=${here("captures")}>Captures${count > 0 && ` · ⚠ ${count} to do`}</a>
      <a class="nav" href="#/settings" aria-current=${here("settings")}>Settings</a>
    </nav>`;
}

// At the bottom of the pages other than the next capture's: the way to that page. It arms the cameras, and once
// they are being armed it only leads there, also for those who are not in control.
function NextBar({ state, perms, busy, act, arm }) {
  if (nextIsOpen(state)) return html`<div class="bottom"><a class="nav open" href="#/next">Go to the next capture · ${PHASE[state.phase]}</a></div>`;
  if (!arm) return null;
  return html`
    <div class="bottom">
      ${!perms.mine
        ? html`<${LeaseBar} state=${state} onTake=${act.takeLease} />`
        : html`
            ${state.offload.busy && html`<span class="muted">The cameras can be armed when the videos are copied.</span>`}
            <button class="primary main" disabled=${busy || !perms.canArm} onClick=${act.armNext}>Arm for next capture</button>`}
    </div>`;
}

// The time of day a capture started, with the date when that is not today.
function captureTime(c) {
  if (!c.started_utc) return "";
  const at = new Date(c.started_utc);
  const time = at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return at.toDateString() === new Date().toDateString() ? time : `${at.toLocaleDateString()} ${time}`;
}

function CaptureRow({ state, capture }) {
  const now = captureState(state, capture);
  return html`
    <a class=${`capture-row ${now.level}`} href=${`#/capture/${encodeURIComponent(capture.id)}`}>
      <span class="line"><b>${capture.number}</b> <span class="what">${capture.label || html`<span class="muted">no name</span>`}</span> <span class="muted">${captureTime(capture)}</span></span>
      <${StateWord} state=${now} />
    </a>`;
}

function CapturesPage(props) {
  const { state } = props;
  const list = captureList(state);
  const n = toDo(state);
  return html`
    <p class="muted">${!state.captures ? "Reading…" : !list.length ? "No captures yet." : n ? `${n} of ${list.length} need you.` : "Nothing to do."}</p>
    <div class="capture-list">${list.map((c) => html`<${CaptureRow} key=${c.id} state=${state} capture=${c} />`)}</div>
    <p class="muted">These are the captures of the session the computer records into now. Those of other sessions are not listed.</p>
    <${NextBar} ...${props} arm=${true} />`;
}

function CapturePage(props) {
  const { state, id, perms, act, onNote } = props;
  const capture = captureList(state).find((c) => c.id === id);
  const [{ videos, folder, target }, setDetails] = useState({ videos: [] });
  const [marks, setMarks] = useState([]);
  const [edit, setEdit] = useState(null);
  useRead(state.connected ? `/captures/${encodeURIComponent(id)}` : null, setDetails, [state.captures, state.timing?.[id]?.word]);
  const live = state.bookmarks.captureId === id;
  useRead(state.connected && !live ? `/bookmarks?capture_id=${encodeURIComponent(id)}` : null, setMarks, [state.changed]);
  // The text being typed is given up once it is stored.
  useEffect(() => setEdit((e) => (e && e.label.trim() === capture?.label && e.notes.trim() === capture?.notes ? null : e)), [capture?.label, capture?.notes]);
  if (!capture) return html`<p class="muted">${state.captures ? "This capture is not in the computer's session." : "Reading…"}</p>`;
  const plan = findPlan(state.plans, capture.plan_id);
  return html`
    <h1>Capture ${capture.number} <span class="muted">${[captureTime(capture), capture.label, plan?.name].filter(Boolean).join(" · ")}</span></h1>
    <div class="now"><${StateWord} state=${captureState(state, capture)} /></div>
    <${Videos} state=${state} capture=${capture} cameras=${videos} perms=${perms} act=${act} />
    <${Timing} state=${state} id=${id} target=${target} onRetry=${act.retryTiming} />
    <${BookmarkList} state=${state} capture=${capture} list=${live ? state.bookmarks.list : marks} canEdit=${perms.mine} onNote=${onNote} />
    <h2>Name and comments</h2>
    <${CaptureInfo} info=${edit ?? capture} setInfo=${setEdit} canEdit=${perms.mine} />
    ${edit && html`<button class="primary small" disabled=${!perms.mine} onClick=${() => act.saveInfo(id, edit)}>Save</button>`}
    ${folder && html`<h2>Folder on the computer</h2><${FolderPath} path=${folder} />`}
    <${FolderLine} view=${state.folders[id]} onWrite=${() => act.writeFolder(id, state.folders[id])} />
    <${NextBar} ...${props} arm=${true} />`;
}

function CaptureInfo({ info, setInfo, canEdit }) {
  const change = (key) => (e) => setInfo({ label: info.label, notes: info.notes, [key]: e.target.value });
  return html`
    <div class="capture-info">
      <input type="text" placeholder="Name" aria-label="Name" value=${info.label} disabled=${!canEdit} onInput=${change("label")} />
      <textarea rows="2" placeholder="Comments" aria-label="Comments" value=${info.notes} disabled=${!canEdit} onInput=${change("notes")}></textarea>
    </div>`;
}

function SettingsPage(props) {
  const { state, perms, setup, act, section } = props;
  const { offload, modes } = state;
  useEffect(() => section && showSection(section), [section]);
  return html`
    <h2>Control</h2>
    ${perms.mine ? html`<p>✓ This device is in control.</p>` : html`<${LeaseBar} state=${state} onTake=${act.takeLease} />`}
    ${modes.setups.length > 1 &&
    html`
      <h2>Setup</h2>
      <label class="setup-pick">Capture modes from
        <select value=${setup ?? ""} disabled=${!perms.canArm} onChange=${(e) => act.setup(e.target.value)}>
          ${modes.setups.map((s) => html`<option key=${s} value=${s}>${s}</option>`)}
        </select>
      </label>`}
    <h2 id="cameras">Cameras</h2>
    <${Cameras} ...${props} />
    <h2 id="timing">Beacon or wand for the timing</h2>
    <${TargetPick} state=${state} perms=${perms} act=${act} />
    <h2>Copying</h2>
    ${offload.available &&
    html`
      <label class="auto-offload">
        <input type="checkbox" checked=${offload.auto} disabled=${!perms.mine || offload.busy} onChange=${(e) => act.auto(e.target.checked)} />
        <span>Copy the videos to this computer after stopping</span>
      </label>
      <label class="auto-offload">
        <input type="checkbox" checked=${offload.delete_after} disabled=${!perms.mine || offload.busy} onChange=${(e) => act.deleteAfter(e)} />
        <span>Delete a video from its camera once its copy has been checked</span>
      </label>`}
    <${Destination} offload=${offload} />
    <${NextBar} ...${props} />`;
}

// The capture to come: what keeps the cameras from being ready, its name, and one main button.
function NextPage({ state, perms, busy, setup, next, setNext, act }) {
  const armed = state.phase === "armed";
  const problems = blockers(state);
  const n = armedCount(state);
  const can = perms.mine && !busy;
  return html`
    <h1>Next capture <span class="muted">${PHASE[state.phase] ?? "not armed"}${state.modes.setups.length > 1 && ` · ${setup}`}</span></h1>
    ${problems.length > 0 &&
    html`
      <div class="banner bad">
        <strong>${armed ? "These will not record" : "Not ready"}</strong>
        ${problems.map(
          (p) => html`
            <div key=${p.label} class="problem">${p.label}: ${p.why}
              <button class="small" disabled=${!can} onClick=${() => act.without(p.label, problems.length === 1)}>Record without ${p.label}</button>
            </div>`,
        )}
      </div>`}
    ${leftOut(state).map(
      (c) => html`
        <div key=${c.label} class="left-out"><span>– ${c.label} is left out</span>
          <button class="small" disabled=${!can} onClick=${() => act.takeIn(c.label)}>Use ${c.label} again</button></div>`,
    )}
    <${Checklist} items=${state.checklist} canControl=${perms.mine} onTick=${act.tick} />
    <${TimingSource} target=${state.target} />
    <${CaptureInfo} info=${next} setInfo=${setNext} canEdit=${perms.mine} />
    <${PlanPick} state=${state} canEdit=${perms.mine} onPick=${act.pickPlan} />
    <${Destination} offload=${state.offload} />
    <div class="bottom">
      ${!perms.mine
        ? html`<${LeaseBar} state=${state} onTake=${act.takeLease} />`
        : armed
          ? html`
              <button class="small" disabled=${busy} onClick=${act.arm}>Check the cameras again</button>
              <button class="go" disabled=${busy || !n} onClick=${act.start}>START ${n} camera${n === 1 ? "" : "s"}</button>`
          : html`<button class="primary main" disabled=${busy || !perms.canArm} onClick=${act.arm}>${state.phase === "arming" ? "Arming…" : "Arm cameras"}</button>`}
    </div>`;
}

// From START to the end of STOP: this capture and nothing else. It fills the screen; the topics and the bookmarks
// scroll in boxes of their own, so that BOOKMARK and STOP stay where they are.
function RecordingScreen({ state, perms, busy, elapsed, asked, act, onNote, dispatch }) {
  const recording = state.phase === "recording";
  const canPress = perms.mine && recording;
  return html`
    <div class="recording-top">
      <span class="timer">${recording ? `● ${formatDuration(elapsed ?? 0)}` : state.phase === "starting" ? "Starting…" : "Stopping…"}</span>
      <span class="muted">${state.capture && `Capture ${state.capture.number}`}</span>
      <${Connection} state=${state} />
    </div>
    <${CameraWall} state=${state} />
    <${PlanButtons} state=${state} canPress=${canPress} onPress=${act.press} />
    <div class="marks"><${LiveBookmarks} state=${state} canPress=${canPress} onUndo=${act.undo} onNote=${onNote} /></div>
    <div class="bottom">
      <button class="bookmark" disabled=${!canPress} onClick=${() => act.press(null)}>BOOKMARK</button>
      ${perms.mine
        ? html`<${StopControl} asked=${asked} disabled=${busy || !perms.canStop} busy=${busy}
            onAsk=${() => dispatch({ type: "ask_stop" })} onKeep=${() => dispatch({ type: "keep_recording" })} onStop=${act.stop} />`
        : html`<${LeaseBar} state=${state} onTake=${act.takeLease} />`}
    </div>`;
}

const NO_INFO = { label: "", notes: "" };

// Name and comments typed for the next capture, kept over a reload of the page until START.
function useNextInfo() {
  const [info, setInfo] = useState(() => {
    try {
      return { ...NO_INFO, ...JSON.parse(sessionStorage.getItem("posetrak.next")) };
    } catch {
      return NO_INFO;
    }
  });
  const change = useCallback((value) => {
    setInfo(value);
    try {
      sessionStorage.setItem("posetrak.next", JSON.stringify(value));
    } catch {
      // without storage it lasts as long as the page
    }
  }, []);
  return [info, change];
}

function App() {
  const { state, dispatch, error, setError, refresh } = useDaemon();
  const route = useRoute();
  const perms = permissions(state, clientId);
  const [busy, setBusy] = useState(false);
  const [setup, setSetup] = useState(null);
  const [overrides, setOverrides] = useState({});
  const [noteFor, setNoteFor] = useState(null);
  const [ask, setAsk] = useState(null);
  const [next, setNext] = useNextInfo();
  const taking = isTaking(state);
  const elapsed = useRecordingTimer(state.phase, state.recordingS);
  usePressQueue(state, dispatch, setError);
  useLeaseKeeper(perms.mine);
  useWakeLock(state.phase === "recording");
  useRead(state.connected && !taking ? "/captures" : null, (captures) => dispatch({ type: "captures", captures }),
    [state.phase, state.changed, state.offload.busy, JSON.stringify(state.offload.videos), state.capture]);
  const phaseBefore = useRef(null);
  useEffect(() => {
    if (!state.loaded) return;
    const to = landing(phaseBefore.current, state, route.page);
    phaseBefore.current = state.phase;
    if (to) location.replace(to);
  }, [state.loaded, state.phase, state.captureId, route.page]);
  // A question or note does not stay over the recording screen when another phone starts, nor the other way.
  useEffect(() => (setAsk(null), setNoteFor(null)), [taking]);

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
  const post = (path, body) => run(() => call("POST", path, body));

  const chosen = chosenSetup(state, setup);
  const armNow = async () => {
    const picked = Object.fromEntries(Object.entries(overrides).filter(([, m]) => m));
    const r = await call("POST", "/capture/arm", { setup: chosen, modes: picked });
    // What the cameras and the checklist lack is shown from the daemon's state, on every phone.
    if (!r.ready && !Object.keys(r.problems).length && !r.open_checklist.length) throw new Error("Not ready. Is every camera left out?");
  };
  const enable = (label, enabled) => call("POST", `/cameras/${encodeURIComponent(label)}/enabled`, { enabled });
  const lease = (takeover) => post("/lease", { label: clientLabel, takeover });
  const stopAsked = state.stopAsked && perms.canStop;
  useEffect(() => {
    if (!stopAsked) return undefined;
    const timer = setTimeout(() => dispatch({ type: "keep_recording" }), STOP_ASK_MS);
    return () => clearTimeout(timer);
  }, [stopAsked, dispatch]);

  const act = {
    takeLease: (takeover) =>
      takeover ? setAsk({ title: `Take control from ${state.lease.label ?? "the other device"}?`, yes: "Take control", run: () => lease(true) }) : lease(false),
    arm: () => run(armNow),
    armNext: () => {
      location.hash = "#/next";
      run(armNow);
    },
    // One tap leaves the camera out, and arms the others when it was the only one in the way.
    without: (label, last) =>
      run(async () => {
        await enable(label, false);
        if (last && state.phase === "idle") await armNow();
      }),
    takeIn: (label) =>
      run(async () => {
        await enable(label, true);
        if (state.phase === "armed") await armNow();
      }),
    start: () =>
      run(async () => {
        await call("POST", "/capture/start", next); // what failed is shown by the cameras
        setNext(NO_INFO);
      }),
    stop: () =>
      run(async () => {
        dispatch({ type: "keep_recording" }); // the question is answered
        await call("POST", "/capture/stop").catch((e) => {
          throw e.status === undefined ? new Error("No answer from the computer: the cameras may still be recording.") : e;
        });
      }),
    camera: (label, what, body) => post(`/cameras/${encodeURIComponent(label)}/${what}`, body),
    mode: (label, mode) => setOverrides((o) => ({ ...o, [label]: mode })),
    setup: setSetup,
    tick: (id, done) => post(`/checklist/${encodeURIComponent(id)}`, { done }),
    auto: (enabled) => post("/offload/auto", { enabled }),
    deleteAfter: (e) => {
      const enabled = e.target.checked;
      if (!enabled) return post("/offload/delete-after", { enabled });
      e.target.checked = false; // until it is answered
      return setAsk({ title: "Delete videos from the cameras?", yes: "Delete after copying", run: () => post("/offload/delete-after", { enabled }),
        text: "Each video is deleted from its camera after its copy has been checked and added to the capture. Deleted videos cannot be recovered from the camera." });
    },
    copyNow: () => post("/capture/offload"),
    cancelCopy: () => post("/offload/cancel"),
    resumeCopy: (capture_id) => post("/offload/resume", { capture_id }),
    skipCamera: ({ id, number }, { camera, camera_id }, skipped) => {
      const send = () => post(`/captures/${encodeURIComponent(id)}/skip-camera`, { camera_id, skipped });
      if (!skipped) return send();
      return setAsk({ title: `No video of ${camera} will come?`, yes: "No video will come", run: send,
        text: `Capture ${number} is then complete without it. You can undo this on the same page.` });
    },
    target: (id) => run(() => call("PUT", "/timing-target", { id })),
    retryTiming: (id) => post(`/wand/${encodeURIComponent(id)}/retry`),
    writeFolder: (id, view) => {
      const write = () => post(`/folder/${encodeURIComponent(id)}/write`);
      if (!view.keeper) return write();
      return setAsk({ title: "Write this folder now?", yes: "Write now", run: write,
        text: `${view.keeper} keeps this folder up to date. If you write it now, this session does that from now on and the other one no longer writes there.` });
    },
    saveInfo: (capture_id, info) => post("/capture/info", { ...info, capture_id }),
    pickPlan: (plan_id) => run(() => call("PUT", "/next-capture/plan", { plan_id })),
    // A press is queued first, so that it is kept with its monotonic time if the request cannot be made.
    press: (topicId) => {
      navigator.vibrate?.(40);
      dispatch({ type: "press", press: { id: uuid4(), at: performance.now(), ...(topicId ? { topic_id: topicId } : {}) } });
    },
    undo: (b) =>
      b.queued
        ? dispatch({ type: "unqueue", id: b.id })
        : run(async () => dispatch({ type: "bookmark", bookmark: await call("PATCH", `/bookmarks/${b.id}`, { deleted: true }) })),
  };
  const saveNote = (note) => {
    const b = noteFor;
    setNoteFor(null);
    run(async () => dispatch({ type: "bookmark", bookmark: await call("PATCH", `/bookmarks/${b.id}`, { note }) }));
  };

  const common = { state, perms, busy, act };
  const page = taking
    ? html`<${RecordingScreen} ...${common} elapsed=${elapsed} asked=${stopAsked} onNote=${setNoteFor} dispatch=${dispatch} />`
    : !state.loaded || !route.page ? null
    : route.page === "captures" ? html`<${CapturesPage} ...${common} />`
    : route.page === "capture" ? html`<${CapturePage} key=${route.id} ...${common} id=${route.id} onNote=${setNoteFor} />`
    : route.page === "settings" ? html`<${SettingsPage} ...${common} setup=${chosen} overrides=${overrides} section=${route.id} />`
    : html`<${NextPage} ...${common} setup=${chosen} next=${next} setNext=${setNext} />`;
  return html`
    <main class=${taking ? "recording" : "page"}>
      ${!taking && !state.connected && html`<${Connection} state=${state} />`}
      ${error &&
      html`<div class="banner bad"><div class="row"><span>${error}</span><button class="small" onClick=${() => setError(null)}>OK</button></div></div>`}
      ${generalAlerts(state).map((a) => html`<div class="banner bad" key=${a.kind}><strong>⚠ ${a.kind.replaceAll("_", " ")}</strong>${a.message}</div>`)}
      ${!taking && html`<${PageTop} state=${state} page=${route.page} />`}
      ${!taking && html`<${CameraWall} state=${state} link=${true} />`}
      ${taking ? page : html`<div class="content" key=${route.page}>${page}</div>`}
    </main>
    ${noteFor && html`<${NoteSheet} bookmark=${noteFor} onSave=${saveNote} onClose=${() => setNoteFor(null)} />`}
    ${ask && html`<${AskSheet} ask=${ask} onClose=${() => setAsk(null)} />`}`;
}

render(html`<${App} />`, document.getElementById("app"));
