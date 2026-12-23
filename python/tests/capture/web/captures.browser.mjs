// SPDX-FileCopyrightText: 2026 Harri Kaimio
//
// SPDX-License-Identifier: Apache-2.0

// After a take: just stopped, copying, a camera missing, timing, all ready, the list, and every page after a reload.

import assert from "node:assert/strict";
import { camera, main, phone, sleep } from "./harness.mjs";

main(async () => {
  const a = await phone();
  await a.tap("Take control");
  await a.go("#/captures");
  await a.see("No captures yet");
  await a.go("#/");
  for (const label of ["cam0", "cam1"]) await camera(label, { delay: 2 });
  await a.tap("Arm cameras");
  await a.tap("START 3 cameras");
  await a.tap("BOOKMARK");

  // A camera that is lost while recording: said in its tile, and it stays.
  await camera("cam2", { on: false });
  await a.see("link down during capture");
  await sleep(300);
  await a.see("link down during capture");
  await a.tap("STOP");
  await a.tap("Yes, stop");

  // Just stopped, then copying: the capture is one tap from the page.
  await a.see("LAST CAPTURE");
  await a.see("Copying videos");
  await a.js(`document.querySelector(".capture-row").click()`);
  await a.see("Capture 1");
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
  await a.js(`[...document.querySelectorAll("a.nav")].find((l) => l.textContent.includes("to do")).click()`);
  await a.see("1 of 1 need you");
  await a.see("⚠ To do");
  await a.reload();
  await a.see("Video of cam2 missing");
  await a.js("history.back()");
  await a.see("Capture 1");
  assert.equal(await a.js("location.hash"), page);

  // The name, on two phones, and a note on a bookmark of a capture that is no longer the newest take.
  const b = await phone();
  await b.go(page);
  await a.go("#/");
  await a.tap("Arm for next take");
  await a.see("Record without cam2");
  await a.tap("Record without cam2");
  await a.see("START 2 cameras");
  await a.go(page);
  await a.js(`(() => { const i = document.querySelector("input[type=text]"); i.value = "Walk"; i.dispatchEvent(new Event("input", { bubbles: true })); })()`);
  await a.tap("Save");
  await b.wait(`document.querySelector("input[type=text]")?.value === "Walk"`);
  await a.wait(`![...document.querySelectorAll("button")].some((x) => x.textContent === "Save")`);
  await a.tap("00:0");
  await a.js(`(() => { const i = document.querySelector(".note-input"); i.value = "grip"; i.dispatchEvent(new Event("input", { bubbles: true })); })()`);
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
  await timing("Ready", {});
  await a.see("✓ All ready");
  assert.doesNotMatch(await a.text(), /internal_reason|domain0|none_timing|null|undefined/);

  // Cameras and settings: each on its own page after a reload; the page asks by itself before deleting.
  await a.go("#/cameras");
  await a.reload();
  await a.see("By hand");
  await a.tap("Take in");
  await a.wait(`!document.body.innerText.includes("left out")`);
  await a.go("#/settings");
  await a.reload();
  await a.see("This device is in control");
  const box = `document.querySelectorAll(".auto-offload input")[1]`;
  await a.js(`${box}.click()`);
  await a.see("Delete videos from the cameras?");
  await a.tap("Cancel");
  assert.equal(await a.js(`${box}.checked`), false);
  await a.js(`${box}.click()`);
  await a.tap("Delete after copying");
  await a.wait(`${box}.checked`);
  await a.js("history.back()");
  await a.see("By hand");

  // An address of a capture that is not there.
  await a.go("#/capture/none");
  await a.see("not in the computer's session");
  for (const p of [a, b]) assert.equal(await p.js("window.__dialogs"), 0);
});
