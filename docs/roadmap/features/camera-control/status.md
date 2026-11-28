```toml
name = "Camera Control"
status = "proposal"
description = """
A system to start/stop and confirm a heterogeneous set of capture cameras (GoPro Hero13 \
first, then Hero11, Insta360, Android phones, eventually iPhone) from a single controller PC \
over a wireless capture LAN, with per-camera start-time accuracy, remote control of the \
marker-lighting LEDs, automatic video offload, and a mobile web UI for field operation.
"""
categories = ["capture-hardware"]
target_release = "TBD"
last_updated = 2026-11-28
```

# Camera Control — Implementation Status

See:
- [camera-control-brief.md](camera-control-brief.md) — problem statement and requirements
- [camera-control-analysis.md](camera-control-analysis.md) — per-camera control/timing/offload
  options analysis and communication-architecture evaluation
- [camera-control-design.md](camera-control-design.md) — resulting system design proposal
- [node-protocol.md](node-protocol.md) — wire contract with the ESP32 node firmware
  (developed in a separate repository)

## Current state

Implemented on the controller side (`python/pipeline/capture/`, run as `posetrak-capture`):

- **Daemon and API.** Controller state machines with confidence levels, a control lease, an
  event stream, and the HTTP/WebSocket API with a mobile web UI (device wall, arm, start and
  stop with confirmation, checklist, alerts). `run --demo N` serves simulated cameras.
- **Hero13 over COHN.** Driver with link monitoring and fallback between WLANs, mode and
  settings verification at arm time, and start and stop confirmed from the camera's encoding
  flag. Provisioning over Bluetooth stores the credentials in the user configuration
  directory. Exercised against a fake camera and provisioned on one real camera; a capture
  with several real cameras has not been run.
- **Registry integration.** `provision <label>` links a registry camera to the physical
  camera (`control_endpoints`), and the daemon reads the control method and device from the
  registry. Capture modes are named registry modes with driver-specific `capture_settings`;
  configured setups choose a mode per camera or camera model, the operator can override it
  per capture, and the mode and settings each camera was armed with are recorded in
  `capture_events`. Cameras whose settings cannot be set remotely get a checklist item.
  Design: section 3.6 of the design document.

Credentials are kept in a registry table that sessions never get (`control_credentials`).

`posetrak-capture offload <label>...` copies the recordings of Hero13s over the network, with
resume, size checking, a SHA-256 and the camera's metadata in a JSON file beside each copy.

After a capture stops the daemon can copy the capture's recordings by itself (`auto_offload`,
or the switch in the web UI). The recordings that appeared on a camera between arming and
stopping are the capture's; they are copied to `<offload dir>/capture-<number>/<camera>/`
and registered in the capture with their capture mode, a video in another mode than the
camera was armed with raises an alert, and the cameras cannot be armed again until copying
has finished or been cancelled. Matching files that were recorded without the daemon to
captures (by time) is not built. Chaptered recordings (a long recording split by the
camera) become one registered video per file.

`posetrak-capture detect-mode <file>...` tells which registry camera and capture mode a video
file was recorded in, from what the file states about itself (needs `exiftool`). It is
checked on Hero13 files only, and is not yet wired into the setup wizard or the offload.

Measured on one real Hero13: a 30 s 4K 120 recording (284 MB, about 76 Mbit/s) copied in a
little over 30 s over the WLAN, i.e. about real time. Copying a 10 minute take therefore takes
about 10 minutes per camera. With the default of two cameras copying at once, whether the
rate holds per camera is not yet measured.

Not built yet: registering files that were recorded without the daemon, the other camera
drivers (Hero11, Insta360, Android, iPhone), node peripherals (LED rings, sync beacon) and the
Qt integration. The beacon and node firmware are developed separately in Rust.

Camera priority: Hero13, then Hero11 and Insta360 Ace Pro 2, then Android, then iPhone.

## Next steps

Hero13 capture, with four cameras, works in field use: several mocap sequences have been
recorded through the web UI and copied and registered automatically. The next steps follow
what that use showed.

1. **Make copying recoverable.** A copy that stalls mid-file (the camera stops answering for
   more than the retry window; on some occasions two cameras at the same moment, which points
   at the access point or the PC's WLAN) leaves a `.part` file, and a later capture does not
   finish it because the files present at arming count as earlier recordings. Keep a list of
   the expected files of every capture on disk, offer "copy the missing videos" (and check for
   incomplete captures when arming), show incomplete captures in the UI until they are
   fixed, retry a stalled copy for longer, and log the camera's temperature, battery and link
   state when a copy fails.
2. **Capture name and notes, and camera addresses in the UI.** `captures.label` and
   `captures.notes` exist already. The camera tile shows the address and network in use.
3. **Delete from the camera after a verified copy** (opt-in): only files whose size matches
   what the camera announced, whose SHA-256 is computed and which are registered; confirmed
   in the UI the first time. Needs a check of the delete command on a real camera.
4. **Camera addresses that change.** The stored address is the one the camera had when it
   was provisioned; a new DHCP lease makes the camera look lost. Reserve addresses in the
   router and list them in `[network.addresses]`, or refresh the address over Bluetooth. The
   daemon should do the refresh itself when a camera has been unreachable for a while.
5. **Other camera models** (see below).
6. **Synchronization wand integration.** The wand (developed separately: mechanics, algorithm,
   firmware) produces sync data between cameras; it is not yet connected to Posetrak. Three
   steps, in this order: store a capture's sync result with the capture (needs a data model
   decision shared with the wand work, before either side adds schema versions); run the sync
   analysis automatically on the videos once they are copied and registered; and let the
   capture daemon start the wand's sync mechanism as part of a capture, like the marker LEDs.
7. **Setup wizard integration**: make the wizard's video probe call exiftool directly, pre-fill
   the mode of videos added by hand, and a `register` command for files recorded without the
   daemon (needs a tolerance for clock differences and a camera clock check).
8. **Usability**: reload modes and setups without a restart; try the web UI on a phone; keep
   registry credentials in the OS keystore or encrypted; join the chapters of a long recording.
9. **Minimal desktop integration** (Qt): capture state and starting a capture.
10. **Field setup guide and acceptance run** with 2 or 3 cameras, including more than one WLAN.

More sample footage in other lenses and resolutions would complete the format detection.

### Other camera models

Remote start and stop matters most for them: pressing the shutter by hand moves the camera
and invalidates its extrinsic calibration. The cameras in use next are Hero11 and Insta360
Ace Pro 2; phones follow.

1. **Hero11 start and stop from the PC over Bluetooth**, confirmed from the camera's status
   (the encoding flag). The Hero11 has no COHN, so there is no WLAN control. The Bluetooth
   pairing code of the Hero13 provisioning is reused. A PC Bluetooth adapter limits the
   range and the number of simultaneous connections, so this suits a few cameras; more need
   the control devices below. Needs a Hero11 for testing (design spikes S4, S5).
2. **Ace Pro 2 spike**: does start and stop work over Bluetooth, and can it be confirmed?
   The protocol is reverse engineered and untested on the camera (S1, S2). Its files appear
   as a USB drive.
3. **Copying from Hero11 and Ace Pro 2.** The Hero11 over a USB cable through a powered hub
   on the PC: each camera appears as its own network adapter with an address derived from
   its serial, and the Open GoPro media commands apply. USB should be much faster than the
   camera's WLAN (to be measured). The Open GoPro wired control mode would give control,
   power and copying in one cable, at the cost of a cable that can move the camera (to be
   tried once). Files of cameras that are started by hand or appear as a drive (Ace Pro 2,
   phones) are imported into a capture from a folder (items 7 and 1 of the steps above).
4. **Control devices** (later): remote control by small devices next to the cameras.
   Copying files through an ESP32 node is not realistic: its USB host is full speed (about
   1 MB/s in practice, against recordings of about 9.5 MB/s) and USB network adapters are
   poorly supported. If copying through a control device is wanted, it needs a small Linux
   computer (Raspberry Pi 4 or 5, not a Zero) that runs the same Python drivers as the PC
   behind a small API, controls its cameras over Bluetooth and USB, and sends the files to
   the PC over Ethernet or 5 GHz WLAN. It also lifts the PC's Bluetooth limits.

## Known issues / open questions

- Hero13 COHN behaviour is only partly verified on hardware: the link was stable over a 38
  minute poll, but a camera with WiFi active reached its thermal limit within about 25 minutes
  of recording. Wake from off at capture distances, behaviour with several cameras and WLANs,
  and aggregate download throughput are untested (spikes S7–S9 in the design doc).
- Whether a Hero13 can hold credentials for several WLANs and pick the one it finds is untested.
- Setups and modes are read when the daemon starts; editing modes in the registry needs a restart.
- Chaptered recordings (the camera splits files at about 4 GB, roughly 7 minutes at 4K 120)
  register as one video per file.
- Insta360 Ace Pro 2 control is based on a reverse-engineered protocol (GPS Action Remote
  emulation) and is untested against the actual hardware (S1/S2).
- Rust BLE on ESP32 needs to cover both central (GoPro) and peripheral (Insta360 remote)
  roles (S11).
- Method for sub-ms node synchronization is open (S10); the protocol only reserves the
  slots for it.
- iPhone control path is sketched (BLE HID volume-key remote) but not designed.
- The LED ring hardware and its power and driver requirements are not yet specified.
- No estimate yet of build cost/time for the nodes or the controller.
