// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

// Drives the capture page in a headless Chromium at phone size over the DevTools protocol, for the *.browser.mjs
// scripts. test_web_ui.py runs them: node <script> <browser> <page url> <empty profile directory>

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
  window.__dialogs = 0;
  window.confirm = window.alert = window.prompt = () => { window.__dialogs++; return false; };
  window.WebSocket = class extends W {
    constructor(u) { super(window.__offline ? "ws://127.0.0.1:1" : u); window.__sockets.push(this); }
  };
  window.fetch = (u, o) => {
    if (window.__offline) return Promise.reject(new TypeError("Failed to fetch"));
    if (["POST", "PUT"].includes(o?.method)) window.__posts.push(u);
    return F(u, o);
  };
  window.setTimeout = (f, ms, ...a) => {
    if (ms === 10000) window.__asked.push(ms);
    return T(f, ms === 10000 && window.__fastAsk ? 300 : ms, ...a);
  };`;

// One phone: a browser context of its own, so a client id of its own.
export async function phone() {
  const { browserContextId } = await send("Target.createBrowserContext");
  const { targetId } = await send("Target.createTarget", { url: "about:blank", browserContextId });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  const s = (method, params) => send(method, params, sessionId);
  await s("Runtime.enable");
  await s("Page.enable");
  await s("Emulation.setDeviceMetricsOverride", { width: 360, height: 640, deviceScaleFactor: 1, mobile: true });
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
    async type(selector, text) {
      await api.wait(`!!document.querySelector(${JSON.stringify(selector)}) && !document.querySelector(${JSON.stringify(selector)}).disabled`);
      await js(`(() => { const i = document.querySelector(${JSON.stringify(selector)}); i.value = ${JSON.stringify(text)}; i.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    },
    // Waits until the page is at an address: its start, or all of it for one that ends with "$".
    at: (hash) => api.wait(`(location.hash + "$").startsWith(${JSON.stringify(hash)})`),
    count: (selector) => js(`document.querySelectorAll(${JSON.stringify(selector)}).length`),
    rect: (selector) => js(`(({ top, bottom }) => ({ top, bottom }))(document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect())`),
    text: () => js("document.body.innerText"),
    // Opens a page of the app by its address, as a link or the Back button does.
    go: (hash) => js(`location.hash = ${JSON.stringify(hash)}`),
    async reload() {
      await js("window.__old = true");
      await s("Page.reload");
      await api.wait(`!window.__old && !!document.querySelector("main") && document.querySelectorAll(".tile").length > 0`);
    },
    // Opens an address in a page that is not there yet, as a bookmark does.
    async open(hash) {
      await s("Page.navigate", { url: "about:blank" });
      await s("Page.navigate", { url: new URL(hash, url).href });
      await api.wait(`document.querySelectorAll(".tile").length > 0`);
    },
    async missing(text) {
      assert.ok(!(await api.text()).includes(text), `${text} is shown:\n${await api.text()}`);
    },
    // Whether the button is wholly on the screen with nothing over its middle.
    usable: (selector) => js(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)}), r = el.getBoundingClientRect();
      return r.top >= 0 && r.bottom <= innerHeight && el.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
    })()`),
    // Gives the page the daemon's state with changes: `change` is the body of a function of the state.
    async inject(change) {
      await js(`(async () => {
        const state = await (await fetch("/api/state?token=" + localStorage.getItem("posetrak.token"))).json();
        (() => { ${change} })();
        window.__sockets.at(-1).onmessage({ data: JSON.stringify({ ...state, type: "snapshot" }) });
      })()`);
      await sleep(100);
    },
    stops: () => js(`window.__posts.filter((u) => u.endsWith("/capture/stop")).length`),
  };
  await api.wait(`document.querySelectorAll(".tile").length > 0`);
  await sleep(100); // an address without a page is replaced once the state is there
  return api;
}

// Sets a scripted camera: whether it is on, and how long one of its videos takes to copy.
export const camera = (label, settings) => fetch(new URL(`/test/camera/${label}`, url), { method: "POST", body: JSON.stringify(settings) });

export { sleep };

export async function main(run) {
  try {
    await connect();
    await run();
    assert.deepEqual(errors, []);
  } finally {
    proc.kill();
    ws?.close();
  }
  process.exit(0);
}
