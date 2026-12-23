// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

// Drives the capture page in a headless Chromium at phone size over the DevTools protocol.
// Run by test_web_ui.py: node page.browser.mjs <browser> <page url> <empty profile directory>

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";

const [browser, url, profile] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const proc = spawn(browser, ["--headless=new", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0",
  `--user-data-dir=${profile}`, "about:blank"], { stdio: "ignore" });
let id = 0;
const pending = new Map();
const errors = [];
let ws;

const send = (method, params = {}, sessionId) =>
  new Promise((resolve, reject) => {
    pending.set(++id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params, sessionId }));
  });

async function connect() {
  const portFile = `${profile}/DevToolsActivePort`;
  while (!existsSync(portFile) || !readFileSync(portFile, "utf8").includes("\n")) await sleep(100);
  const [port, path] = readFileSync(portFile, "utf8").split("\n");
  ws = new WebSocket(`ws://127.0.0.1:${port}${path}`);
  await new Promise((r) => (ws.onopen = r));
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description);
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    if (m.error) p.reject(new Error(m.error.message));
    else p.resolve(m.result);
  };
}

// Injected before the page's scripts. `__offline` cuts the page off from the daemon; `__fastAsk`
// shortens the stop question's timeout.
const HOOKS = `
  const W = WebSocket, F = fetch, T = setTimeout;
  window.__sockets = []; window.__posts = []; window.__asked = [];
  window.WebSocket = class extends W {
    constructor(u) { super(window.__offline ? "ws://127.0.0.1:1" : u); window.__sockets.push(this); }
  };
  window.fetch = (u, o) => {
    if (window.__offline) return Promise.reject(new TypeError("Failed to fetch"));
    if (o?.method === "POST") window.__posts.push(u);
    return F(u, o);
  };
  window.setTimeout = (f, ms, ...a) => {
    if (ms === 10000) window.__asked.push(ms);
    return T(f, ms === 10000 && window.__fastAsk ? 300 : ms, ...a);
  };`;

// One phone: a browser context of its own, so a client id of its own.
async function phone() {
  const { browserContextId } = await send("Target.createBrowserContext");
  const { targetId } = await send("Target.createTarget", { url: "about:blank", browserContextId });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  const s = (method, params) => send(method, params, sessionId);
  await s("Runtime.enable");
  await s("Page.enable");
  await s("Emulation.setDeviceMetricsOverride", { width: 360, height: 560, deviceScaleFactor: 1, mobile: true });
  await s("Page.addScriptToEvaluateOnNewDocument", { source: HOOKS });
  await s("Page.navigate", { url });

  const js = async (expression) => {
    const r = await s("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception.description);
    return r.result.value;
  };
  const button = (label) =>
    `[...document.querySelectorAll("button")].find((b) => b.textContent.trim().startsWith(${JSON.stringify(label)}))`;
  const api = {
    js,
    async wait(expression) {
      const end = Date.now() + 10_000;
      while (!(await js(expression))) {
        if (Date.now() > end) throw new Error(`timed out: ${expression}\n${await js("document.body.innerText")}`);
        await sleep(50);
      }
    },
    see: (text) => api.wait(`document.body.innerText.includes(${JSON.stringify(text)})`),
    async tap(label) {
      await api.wait(`!!${button(label)} && !${button(label)}.disabled`);
      await js(`${button(label)}.click()`);
      await sleep(100);
    },
    count: (selector) => js(`document.querySelectorAll(${JSON.stringify(selector)}).length`),
    rect: (selector) => js(`(({ top, bottom }) => ({ top, bottom }))(document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect())`),
    stops: () => js(`window.__posts.filter((u) => u.endsWith("/capture/stop")).length`),
  };
  return api;
}

const asking = ".stop-ask";

async function run() {
  await connect();
  const a = await phone();
  await a.tap("Take control");
  await a.tap("Arm cameras");

  // Start: one tap.
  await a.tap("START 2 cameras");
  await a.see("BOOKMARK");
  assert.equal(await a.count(".sheet"), 0);

  // Many bookmarks leave STOP where it was, on the screen.
  const stopBefore = await a.rect(".stop-control > .stop");
  for (let i = 0; i < 12; i++) await a.tap("BOOKMARK");
  await a.wait(`document.querySelectorAll(".bookmark-row").length === 12`);
  const stop = await a.rect(".stop-control > .stop");
  assert.deepEqual(stop, stopBefore);
  assert.ok(stop.bottom <= 560, `STOP ends at ${stop.bottom}`);

  // Asked: nothing is stopped, BOOKMARK stays uncovered and works, "Keep" is where STOP was.
  await a.tap("STOP");
  const [keep, question, bookmark] = [await a.rect(".keep"), await a.rect(asking), await a.rect(".bookmark")];
  assert.ok(keep.top <= stop.top + 1 && keep.bottom >= stop.bottom - 1, "Keep covers STOP's place");
  assert.ok(question.top >= bookmark.bottom, "the question does not cover BOOKMARK");
  await a.tap("BOOKMARK");
  await a.wait(`document.querySelectorAll(".bookmark-row").length === 13`);
  assert.equal(await a.count(asking), 1);
  assert.deepEqual(await a.js("window.__asked"), [10000]);

  // Dismissed.
  await a.tap("KEEP RECORDING");
  assert.equal(await a.count(asking), 0);

  // A plan with 12 topics: STOP stays on the screen wherever the page is scrolled, and BOOKMARK can be
  // scrolled clear of the open question.
  await a.js(`(async () => {
    const state = await (await fetch("/api/state?token=" + localStorage.getItem("posetrak.token"))).json();
    const topics = Array.from({ length: 12 }, (_, i) => ({ id: "t" + i, label: "Topic " + i }));
    window.__sockets.at(-1).onmessage({ data: JSON.stringify({ ...state, type: "snapshot",
      plans: [{ id: "p", name: "Long", kind: "shot_list", topics }], capture: { ...state.capture, plan_id: "p" } }) });
  })()`);
  await a.wait(`document.querySelectorAll("button.topic").length === 12`);
  // Whether the button is wholly on the screen with nothing over its middle.
  const usable = (selector) => a.js(`(() => {
    const el = document.querySelector(${JSON.stringify(selector)}), r = el.getBoundingClientRect();
    return r.top >= 0 && r.bottom <= innerHeight && document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2) === el;
  })()`);
  const STOP = ".stop-control > .stop";
  for (const scroll of ["0", "document.body.scrollHeight / 2", "document.body.scrollHeight"]) {
    await a.js(`scrollTo(0, ${scroll})`);
    assert.ok(await usable(STOP), `STOP at scroll ${scroll}`);
  }
  await a.tap("STOP");
  await a.js(`document.querySelector(".bookmark").scrollIntoView({ block: "center" })`);
  assert.ok(await usable(".bookmark"), "BOOKMARK with the question open");
  await a.tap("BOOKMARK");
  await a.wait(`document.querySelectorAll(".bookmark-row").length === 14`);
  await a.tap("KEEP RECORDING");

  // Timed out.
  await a.js("window.__fastAsk = true");
  await a.tap("STOP");
  await a.wait(`!document.querySelector(".stop-ask")`);
  await a.js("window.__fastAsk = false");
  assert.equal(await a.stops(), 0);

  // The connection lost while the question is open: the stop is reported as not done.
  await a.tap("STOP");
  await a.js("window.__offline = true; window.__sockets.forEach((w) => w.close())");
  await a.see("reconnecting");
  await a.tap("Yes, stop");
  await a.see("No answer from the computer");
  await a.js("window.__offline = false");
  await a.see("connected");
  await a.see("RECORDING");

  // Two phones: the second takes control while the first one's question is open, and stops.
  await a.tap("STOP");
  const b = await phone();
  await b.js("window.confirm = () => true");
  await b.tap("Take over");
  await a.wait(`!document.querySelector(".stop-ask")`);
  assert.equal(await a.js(`document.querySelector(".stop-control > .stop").disabled`), true);
  await b.tap("STOP");
  await b.tap("Yes, stop");
  await a.see("STOPPED");
  await b.see("STOPPED");
  assert.equal(await b.stops(), 1);

  // Timing: state words and the advice, camera names, no internal reasons; with advice null or absent too.
  for (const advice of ["Survey the beacon again.", null, undefined]) {
    await a.js(`(async () => {
      const state = await (await fetch("/api/state?token=" + localStorage.getItem("posetrak.token"))).json();
      const view = { capture_id: state.capture_id, number: 1, word: "Needs a look", count: "0 of 2 cameras",
        percent: null, step: null, reason: "internal_reason", notes: ["domain0:insufficient_calibration"],
        cameras: [{ camera: "cam0", state: "not timed", reason: "none_timing" }], can_retry: false, attention: true,
        advice: ${advice === undefined ? "undefined" : JSON.stringify(advice)} };
      window.__sockets.at(-1).onmessage({ data: JSON.stringify(
        { ...state, type: "snapshot", wand_analysis: { captures: { [state.capture_id]: { view } } } }) });
    })()`);
    await sleep(100);
    const text = await a.js(`(document.querySelector("details.timing").open = true, document.querySelector("details.timing").innerText)`);
    assert.match(text, /Needs a look · 0 of 2 cameras/);
    assert.match(text, /cam0 not timed/);
    assert.doesNotMatch(text, /internal_reason|domain0|none_timing|null|undefined/);
    assert.equal(await a.count(".timing .advice"), advice ? 1 : 0);
  }

  // An earlier capture that is timed while a later one is on the page: its state, then its result.
  const timing = (word, active, extra = {}) => a.js(`(async () => {
    const state = await (await fetch("/api/state?token=" + localStorage.getItem("posetrak.token"))).json();
    const view = { percent: null, notes: [], cameras: [], can_retry: false, attention: false, active: false };
    const captures = { old: { view: { ...view, capture_id: "old", number: 0, word: ${JSON.stringify(word)}, active: ${active}, newest_then: 1 } },
      [state.capture_id]: { view: { ...view, capture_id: state.capture_id, number: 1, word: "Queued", active: true, step: "waits for the timing of capture 0" } } };
    window.__sockets.at(-1).onmessage({ data: JSON.stringify({ ...state, type: "snapshot", wand_analysis: { captures }, ...${JSON.stringify(extra)} }) });
  })()`);
  const shown = () => a.js(`[...document.querySelectorAll("details.timing")].map((d) => d.innerText.replace(/\\s+/g, " ").trim())`);
  await timing("Timing…", true);
  await sleep(100);
  assert.deepEqual(await shown(), ["Capture 1 Queued waits for the timing of capture 0", "Capture 0 Timing…"]);
  await timing("Ready", false);
  await sleep(100);
  assert.deepEqual((await shown())[1], "Capture 0 Ready");
  await timing("Paused while recording", true, { phase: "recording" });
  await sleep(100);
  assert.ok((await shown()).includes("Capture 0 Paused while recording"));
  await timing("Ready", false);

  // Arming the next take clears the old take's bookmarks: on both phones, and after a reload.
  assert.equal(await a.count(".bookmark-list button"), 14);
  assert.equal(await b.count(".bookmark-list button"), 14);
  await b.tap("Arm for next take");
  for (const phone of [a, b]) {
    await phone.see("ARMED");
    assert.equal(await phone.count(".bookmark-list"), 0);
  }
  await b.js("location.reload()");
  await sleep(300);
  await b.see("ARMED");
  assert.equal(await b.count(".bookmark-list"), 0);
  assert.deepEqual(errors, []);
}

try {
  await run();
} finally {
  proc.kill();
  ws?.close();
}
process.exit(0);
