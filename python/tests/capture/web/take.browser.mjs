// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

// From arming to STOP: a camera that is off, the name, recording with and without a plan, the stop question, and
// the capture's page after it, on two phones and over reloads.

import assert from "node:assert/strict";
import { camera, main, phone, sleep } from "./harness.mjs";

const [STOP, BOOKMARK] = [".bottom > .stop", ".bookmark"];
const asking = ".stop-ask";

main(async () => {
  const a = await phone();
  await a.at("#/captures$"); // nothing is armed: an address without a page is the list
  await a.see("No captures yet");
  await a.tap("Take control");

  // A camera that is off: named where it can be left out, never left out by itself, and taken in again as easily.
  await camera("cam2", { on: false });
  await a.see("○ off");
  await a.tap("Arm for next capture");
  await a.at("#/next$");
  await a.see("Not ready");
  await a.see("cam2: link down");
  assert.match(await a.js(`document.querySelector(".problem button").textContent`), /^Record without cam2$/);
  await a.reload();
  await a.at("#/next$");
  await a.see("cam2: link down");
  await a.tap("Record without cam2");
  await a.see("START 2 cameras");
  const b = await phone();
  await b.at("#/next$"); // armed: an address without a page is the next capture
  for (const p of [a, b]) await p.see("cam2 is left out");
  await b.reload();
  await b.see("cam2 is left out");
  await a.tap("Use cam2 again");
  await a.see("cam2: link down"); // still off
  await camera("cam2", { on: true });
  await a.tap("Arm cameras");
  await a.see("START 3 cameras");
  await a.missing("left out");

  // A camera lost once armed: said before START, and left out with one tap.
  await camera("cam2", { on: false });
  await a.see("These will not record");
  await a.tap("Record without cam2");
  await a.see("cam2 is left out");
  await a.missing("These will not record");

  // While armed the other pages lead back in one way, and Back does, too. What was typed outlives a reload.
  await a.type("[aria-label=Name]", "Walk");
  for (const page of ["Captures", "Settings"]) {
    await a.js(`[...document.querySelectorAll("nav.top a")].find((l) => l.textContent.startsWith("${page}")).click()`);
    await a.see("Go to the next capture · armed");
    assert.equal(await a.js(`document.querySelector("nav.top [aria-current]").textContent`), page);
    assert.equal(await a.count(".bottom > *"), 1);
    await a.reload();
    await a.see("Go to the next capture · armed");
  }
  await a.js("history.back()");
  await a.at("#/captures$");
  await a.js(`document.querySelector("a.open").click()`);
  await a.at("#/next$");
  await a.reload();
  await a.wait(`document.querySelector("[aria-label=Name]")?.value === "Walk"`);

  // Start: one tap, with the name typed before.
  await a.tap("START 2 cameras");
  await a.see("● recording");
  assert.equal(await a.count(".sheet"), 0);
  assert.equal(await a.js(`getComputedStyle(document.querySelector(".tile.recording")).borderColor`),
    await a.js(`getComputedStyle(document.querySelector(".tile.disabled")).borderColor`)); // red is for trouble only
  for (const text of ["Captures", "to do", "Settings", "Started", "armed"]) await a.missing(text);
  await b.see("BOOKMARK"); // also on the phone that only looks

  // Many bookmarks leave STOP and BOOKMARK where they were, on the screen.
  const before = [await a.rect(STOP), await a.rect(BOOKMARK)];
  for (let i = 0; i < 12; i++) await a.tap("BOOKMARK");
  await a.wait(`document.querySelectorAll(".bookmark-row").length === 12`);
  assert.deepEqual([await a.rect(STOP), await a.rect(BOOKMARK)], before);
  assert.ok(await a.usable(STOP) && await a.usable(BOOKMARK));

  // Asked: nothing is stopped, BOOKMARK stays uncovered in its place and works, "Keep" is where STOP was.
  await a.tap("STOP");
  assert.deepEqual([await a.rect(".keep"), await a.rect(BOOKMARK)], before);
  assert.ok(await a.usable(BOOKMARK) && await a.usable(".stop-ask .stop"));
  await a.tap("BOOKMARK");
  await a.wait(`document.querySelectorAll(".bookmark-row").length === 13`);
  assert.equal(await a.count(asking), 1);
  assert.deepEqual(await a.js("window.__asked"), [10000]);
  await a.tap("KEEP RECORDING");
  assert.equal(await a.count(asking), 0);

  // A reload goes on with the same recording, its time and its bookmarks, whatever page the address names.
  const seconds = () => a.js(`(([m, s]) => 60 * m + +s)(document.querySelector(".timer").textContent.replace("● ", "").split(":"))`);
  await sleep(1000);
  const recorded = await seconds();
  assert.ok(recorded >= 2);
  await a.go("#/captures");
  await a.reload();
  await a.see("BOOKMARK");
  assert.ok((await seconds()) >= recorded);
  assert.equal(await a.count(".bookmark-row"), 13);
  await a.go("#/next");

  // A plan with 12 topics: BOOKMARK and STOP are on the screen without scrolling, also with the question open.
  await a.inject(`state.plans = [{ id: "p", name: "Long", kind: "shot_list", topics: Array.from({ length: 12 }, (_, i) => ({ id: "t" + i, label: "Topic " + i })) }];
    state.capture.plan_id = "p";`);
  await a.wait(`document.querySelectorAll("button.topic").length === 12`);
  assert.equal(await a.js("document.documentElement.scrollHeight <= innerHeight && document.querySelector('main').scrollHeight <= innerHeight"), true);
  assert.ok(await a.usable(BOOKMARK) && await a.usable(STOP));
  await a.js(`[...document.querySelectorAll("button.topic")].at(-1).scrollIntoView()`);
  assert.ok(await a.usable(".topic:last-child") && await a.usable(BOOKMARK));
  await a.tap("STOP");
  assert.ok(await a.usable(BOOKMARK) && await a.usable(".stop-ask .stop"));

  // Timed out.
  await a.tap("KEEP RECORDING");
  await a.js("window.__fastAsk = true");
  await a.tap("STOP");
  await a.wait(`!document.querySelector(".stop-ask")`);
  await a.js("window.__fastAsk = false");
  assert.equal(await a.stops(), 0);

  // The connection lost while the question is open: the stop is reported as not done, a press waits.
  await a.tap("STOP");
  await a.js("window.__offline = true; window.__sockets.forEach((w) => w.close())");
  await a.see("reconnecting");
  await a.tap("BOOKMARK");
  await a.see("waiting for the connection");
  await a.tap("Yes, stop");
  await a.see("No answer from the computer");
  await a.js("window.__offline = false");
  await a.see("✓ connected");
  await a.wait(`document.querySelectorAll(".bookmark-row").length === 14 && !document.body.innerText.includes("waiting for")`);

  // A camera that stops by itself: its tile says so, and nothing else changes.
  await camera("cam1", { recording: false });
  await a.see("✗ not recording");
  await a.see("camera stopped recording by itself");
  await camera("cam1", { recording: true });

  // Two phones: the second takes control while the first one's question is open, and stops.
  await a.tap("STOP");
  await b.see("is in control");
  assert.equal(await b.count(STOP), 0);
  await b.tap("Take over");
  await b.tap("Take control");
  await a.wait(`!document.querySelector(".stop-ask") && !document.querySelector(${JSON.stringify(STOP)})`);
  await b.tap("STOP");
  await b.tap("Yes, stop");

  // After STOP both phones are on the page of that capture, also after a reload.
  for (const p of [a, b]) {
    await p.at("#/capture/");
    await p.see("Capture 1");
    await p.see("Walk");
  }
  assert.equal(await b.stops(), 1);
  const first = await b.js("location.hash");
  await b.reload();
  await b.see("Capture 1");

  // Arming from there: the next capture has no name yet, and none of the old bookmarks. The phone that looks stays
  // where it is and is shown the way.
  await b.tap("Arm for next capture");
  await b.at("#/next$");
  await a.see("Go to the next capture");
  assert.equal(await a.js("location.hash"), first);
  await b.type("[aria-label=Name]", "Turn");
  await b.tap("START 2 cameras");
  await a.see("No bookmarks yet");
  await b.tap("STOP");
  await b.tap("Yes, stop");
  for (const p of [a, b]) {
    await p.see("Capture 2");
    await p.see("Turn");
  }
  await b.js("history.back()"); // the recording left no page of its own behind
  await b.at(`${first}$`);
  await b.see("Capture 1");
  await b.go("#/next"); // nothing is armed: the page offers to arm, and a reload shows the last capture
  await b.see("not armed");
  await b.reload();
  await b.see("Capture 2");
  for (const p of [a, b]) assert.equal(await p.js("window.__dialogs"), 0);
});
