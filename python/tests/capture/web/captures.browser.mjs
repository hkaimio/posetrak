// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

// After STOP: copying, a camera missing or given up, timing, all ready, the list, the settings with the beacon, and every
// page after a reload.

import assert from "node:assert/strict";
import { camera, main, phone, sleep } from "./harness.mjs";

main(async () => {
  const a = await phone();
  await a.tap("Take control");
  for (const label of ["cam0", "cam1"]) await camera(label, { delay: 2 });
  await a.tap("Arm for next capture");
  await a.see("No beacon"); // a warning that stops nobody
  await a.wait(`[...document.querySelectorAll(".path code")].some((c) => c.textContent.endsWith("videos"))`);
  await a.tap("START 3 cameras");
  await a.tap("BOOKMARK");

  // A camera that is lost while recording: said in its tile, and it stays.
  await camera("cam2", { on: false });
  await a.see("link down during capture");
  await sleep(300);
  await a.see("link down during capture");
  await a.tap("STOP");
  await a.tap("Yes, stop");

  // Just stopped, then copying: the capture's page, with the path of its folder.
  await a.see("Capture 1");
  await a.see("Copying videos");
  await a.wait(`document.querySelector(".path code")?.textContent.endsWith("capture-001")`);
  await a.tap("Copy"); // selects it, whether or not the browser lets the page copy
  assert.match(await a.js("getSelection().toString()"), /capture-001$/);
  await a.see("copying");
  await a.see("Cancel copying");
  const page = await a.js("location.hash");
  assert.match(page, /^#\/capture\/.+/);
  await a.reload();
  await a.see("Capture 1");

  // A camera missing: marked in words on its page, in the list and on every page's link.
  await a.see("Video of cam2 missing");
  await a.see("Make sure that cam2 is on, then copy.");
  await a.see("✓ copied");
  assert.equal(await a.js(`document.querySelector(".now .mark").textContent`), "⚠ To do");
  await a.see("⚠ 1 to do");

  // No video will come: asked in the page, no longer to do, and undone.
  await a.tap("No video will come");
  await a.see("No video of cam2 will come?");
  await a.tap("Cancel");
  await a.tap("No video will come");
  await a.js(`document.querySelector(".sheet .primary").click()`);
  await a.see("✓ Videos copied");
  await a.missing("to do");
  await a.reload();
  await a.tap("Undo");
  await a.see("Video of cam2 missing");
  await a.js(`[...document.querySelectorAll("a.nav")].find((l) => l.textContent.includes("to do")).click()`);
  await a.see("1 of 1 need you");
  await a.see("⚠ To do");
  await a.reload();
  await a.see("Video of cam2 missing");
  await a.js("history.back()");
  await a.see("Capture 1");
  assert.equal(await a.js("location.hash"), page);

  // The name, on two phones, and a note on a bookmark of a capture that is no longer the newest.
  const b = await phone();
  await b.go(page);
  await a.tap("Arm for next capture");
  await a.see("Record without cam2");
  await a.tap("Record without cam2");
  await a.see("START 2 cameras");
  await a.go(page);
  await a.type("[aria-label=Name]", "Walk");
  await a.tap("Save");
  await b.wait(`document.querySelector("[aria-label=Name]")?.value === "Walk"`);
  await a.wait(`![...document.querySelectorAll("button")].some((x) => x.textContent === "Save")`);
  await a.tap("00:0");
  await a.type(".note-input", "grip");
  await a.js(`[...document.querySelectorAll(".sheet button")].find((x) => x.textContent === "Save").click()`);
  for (const p of [a, b]) await p.see("grip");

  // The camera is on again: its video is copied by the button.
  await camera("cam2", { on: true });
  await a.tap("Copy the missing videos");
  await a.see("✓ Videos copied");
  await a.missing("to do");
  await b.see("✓ Videos copied");

  // Timing: its state, the advice when it needs a person, and no internal reasons.
  const timing = (word, extra) => a.inject(`const id = ${JSON.stringify(page.split("/")[2])};
    state.wand_analysis = { target_configured: true, captures: { [id]: { view: { capture_id: id, number: 1, word: ${JSON.stringify(word)}, count: null, percent: null, step: null,
      reason: "internal_reason", notes: ["domain0:insufficient_calibration"], cameras: [{ camera: "cam0", state: "timed", reason: "none_timing" }], can_retry: false, attention: false,
      active: false, advice: null, ...${JSON.stringify(extra)} } } } };`);
  await timing("Timing…", { active: true, percent: 40 });
  await a.see("… Timing… 40 %");
  await a.inject(`state.phase = "recording"; state.wand_analysis = {};`);
  for (const text of ["Capture 1 ", "Timing", "to do"]) await a.missing(text);
  await timing("Needs a look", { attention: true, can_retry: true, advice: "Survey the beacon again." });
  await a.see("Timing: Needs a look");
  await a.see("Survey the beacon again.");
  await a.see("Retry");
  await a.see("⚠ 1 to do");
  // What the capture is timed with, in words that hold before and after.
  for (const beacon of [true, false]) {
    await a.js(`window.__fetch ??= fetch; window.fetch = async (url, ...rest) => {
      const answer = await window.__fetch(url, ...rest);
      return /[/]captures[/][^/?]+([?]|$)/.test(url)
        ? new Response(JSON.stringify({ ...await answer.json(), target: { id: "the-target", beacon: ${beacon}, markers: [] } })) : answer;
    }; 0`);
    await timing(beacon ? "Timing…" : "Queued", { active: true });
    await a.see(`Using ${beacon ? "beacon" : "wand"}: the-target`);
  }
  await a.js("window.fetch = window.__fetch; 0");
  await timing("Ready", {});
  await a.see("✓ All ready");
  assert.doesNotMatch(await a.text(), /internal_reason|domain0|none_timing|null|undefined/);

  // The cameras are a section of the settings, which a tap on the tiles shows, also from the settings themselves.
  const shown = (section) => a.wait(`(({ top }) => top >= -1 && top < innerHeight)(document.getElementById("${section}").getBoundingClientRect())`);
  await a.js(`document.querySelector("a.wall").click()`);
  await a.at("#/settings/cameras$");
  await shown("cameras");
  await a.reload();
  await shown("cameras");
  await a.js(`scrollTo(0, 0); document.querySelector("a.wall").click()`);
  await shown("cameras");
  await a.see("By hand");
  await a.tap("Use again");
  await a.wait(`!document.body.innerText.includes("left out")`);
  await a.see("This device is in control");
  await a.missing("Checklist");

  // A beacon is chosen by the phone in control; both phones and the next capture's page show it.
  await b.go("#/settings/timing");
  await b.see("beacon-58-59-20261221-081807");
  await b.wait("scrollY > 0");
  await b.open("#/settings/timing"); // the section stays in view when the list of beacons has been read
  await b.see("beacon-58-59-20261221-081807");
  await b.wait("scrollY > 0");
  assert.equal(await b.count(".choice:not(:disabled)"), 0);
  await a.see("beacon · markers 58, 59 · surveyed ");
  await a.see("largest LED error 0.14 of the LED spacing");
  await a.tap("beacon-58-59-20261221-081807");
  for (const p of [a, b]) await p.see("✓ beacon-58-59-20261221-081807");
  await a.reload();
  await a.see("✓ beacon-58-59-20261221-081807");
  await b.go("#/next");
  await b.see("Timing from beacon beacon-58-59-20261221-081807");
  const box = `document.querySelectorAll(".auto-offload input")[1]`;
  await a.js(`${box}.click()`);
  await a.see("Delete videos from the cameras?");
  await a.tap("Cancel");
  assert.equal(await a.js(`${box}.checked`), false);
  await a.js(`${box}.click()`);
  await a.tap("Delete after copying");
  await a.wait(`${box}.checked`);

  // A camera whose mode is set by hand is asked for on the next capture's page.
  await a.go("#/next");
  await a.inject(`state.checklist = [{ id: "mode:cam1", label: "cam1: 4K 120 (fps 120)", camera: "cam1", done: false }];`);
  await a.see("cam1: 4K 120 (fps 120)");
  assert.equal(await a.count(".checklist input:not(:disabled)"), 1);
  await a.js("history.back()");
  await a.see("By hand");

  // An address of a capture that is not there.
  await a.go("#/capture/none");
  await a.see("not in the computer's session");
  for (const p of [a, b]) assert.equal(await p.js("window.__dialogs"), 0);
});
