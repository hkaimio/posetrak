# Node Protocol

Wire contract between the Posetrak capture controller
([camera-control-design.md](camera-control-design.md)) and ESP32 nodes (camera-mounted
bridges and LED rings, sync beacons). The controller is implemented in this repository;
node firmware is developed in a separate repository and implements this document.

Status: draft, protocol version `1.1`.

## 1. Principles

- **Nodes are peripherals with roles**, not camera bridges. A node declares the roles it
  supports; the controller activates and configures them.
- **Actuation is scheduled.** A command that drives an output carries the time it must
  take effect, expressed on the node clock. "As soon as possible" is the special case of
  a time in the past.
- **Nodes report truth.** Every response carries the time the node actually executed the
  command and its clock error estimate at that moment. The controller logs both.
- **Transport is replaceable, semantics are not.** Messages are JSON, carried over MQTT
  or a USB serial line; command semantics do not depend on which.
- **Compatibility by version gate.** The protocol version is in node status; the
  controller refuses to arm with a node whose major version it does not support.

## 2. Transport

A node supports MQTT, USB serial or both. The payloads are the same.

### 2.1 MQTT

- MQTT 3.1.1 or 5 against the broker on the controller PC, on the capture WLAN.
- Command and response messages: QoS 1. Status: retained, QoS 1.
- Each node sets a last-will on its status topic publishing `{"state":"offline"}`
  (retained).
- Node ids are stable strings (for example derived from the MAC address) and are the
  `<node_id>` segment in topics below.

### 2.2 USB serial

For a node on a cable to the controller: no WLAN or broker is needed.

- 115200 baud, 8N1, no flow control.
- One message per line: a UTF-8 JSON object ending in `\n` (a `\r` before it is ignored).
  A message contains no raw newline.
- The envelope replaces the topic. `t` is the last segment of the topic (`status`, `cmd`,
  `resp`, `event`, `time_sync`), `m` is the payload, and messages from the node also carry
  its id:

  ```
  {"t":"cmd","m":{"seq":1761000000,"op":"start"}}
  {"t":"resp","node":"a1b2c3","m":{"seq":1761000000,"ok":true,"confirmed":true}}
  ```

- Lines that do not start with `{` are log output; the receiver ignores them (a board
  prints such lines when it boots). A line that starts with `{` and does not parse is
  dropped. The controller learns of a lost command by the missing response and sends it
  again with the same `seq`.
- A node accepts lines of at least 2048 bytes. It reports a longer one with a `fault` event.
- There is no retained status or last will. The controller sends `get_status` after opening
  the port and treats the node as offline when the port disappears or no status has arrived
  for 15 s.
- Opening a serial port resets many ESP32 boards, which drops their camera links. The
  controller opens the port with DTR and RTS low and does not assume the node kept its state.

## 3. Topics

```
posetrak/node/<node_id>/status      node → controller, retained
posetrak/node/<node_id>/cmd         controller → node
posetrak/node/<node_id>/resp        node → controller
posetrak/node/<node_id>/event       node → controller, unsolicited (button press, fault)
posetrak/time/sync                  controller → all nodes, clock reference (see §5)
```

All payloads are UTF-8 JSON objects.

## 4. Messages

### 4.1 Status

Published on connect, on every change, and at least every 5 s. Over serial `ip` is omitted.

```json
{
  "proto": "1.0",
  "state": "online",
  "fw_version": "0.3.1",
  "roles": ["ble_bridge", "ble_gatt", "led_ring"],
  "role_config": {
    "ble_bridge": {"target": "insta360_remote"},
    "led_ring":   {"channels": 1, "max_brightness": 255}
  },
  "battery_v": 3.92,
  "ip": "192.168.8.41",
  "clock": {"method": "sntp", "err_us": 12000, "synced": true},
  "led": {"on": false, "brightness": 0},
  "camera": {"link": "connected", "recording": false, "mode": "4K|120|L"}
}
```

- `roles` lists what the firmware supports; `role_config` holds the active configuration
  assigned by the controller (persisted in node NVS).
- `camera` is present only when a `ble_bridge` role is active. Fields the target camera
  does not report are omitted, not zeroed.
- `clock.method` is one of `none`, `sntp`, `radio_sync` (broadcast sync frame) or
  `wired`. `err_us` is the node's current estimate of its offset error relative to the
  controller clock (1σ).

### 4.2 Commands

Every command has a controller-assigned `seq` (unique per node), and an optional `at`.
A controller starts `seq` from a value it has not used before (for example the current time
in seconds), so that a restarted controller is not taken to repeat old commands. A node
remembers the last commands by `seq` and does not execute one twice: it answers a repeated
`seq` with the earlier response, or not at all while the command is still running.

```json
{"seq": 42, "op": "led_set", "at": 1760712345.250, "on": true, "brightness": 200}
```

- `at` is a time on the node clock mapped to Unix seconds with fractional part
  (controller time scale). Omitted or in the past means "now".
- If a command's `at` is more than 5 s ahead the node rejects it with `too_far`.
- A node executes commands for the same output in `at` order.

Operations:

| `op` | Roles | Parameters | Effect |
|---|---|---|---|
| `assign` | any | `role`, `config` | Set and persist role configuration |
| `get_status` | any | | Publish the status now |
| `identify` | any | `duration_s` | Flash status LED |
| `led_set` | `led_ring` | `on`, `brightness` (0-255) | Set LED state |
| `blink` | `beacon` | `pattern` (see §6), `at` required | Play a pattern |
| `wake` | `ble_bridge` | | Wake the target camera |
| `arm` | `ble_bridge` | `preset`/`settings` | Apply camera settings and read back |
| `start` | `ble_bridge` | | Start recording on the target camera |
| `stop` | `ble_bridge` | | Stop recording |
| `time_probe` | any | | Reply immediately with the node clock (§5) |

Camera-control ops (`wake`, `arm`, `start`, `stop`) are not scheduled for sub-ms
precision: `at` is honored but only to the precision of the BLE link.

### 4.3 Responses

```json
{"seq": 42, "ok": true, "ts_executed": 1760712345.2503,
 "clock_err_us": 12000, "ts_camera_ack": null}
{"seq": 43, "ok": false, "error": "too_far"}
```

- `ts_executed`: the node clock time at which the output actually changed (or the command
  was issued to the camera).
- `ts_camera_ack`: for `ble_bridge`, the time the camera acknowledged, when it does.
- `confirmed`: for `start` and `stop`, true when the camera has reported that it records or
  has stopped. Omitted for cameras that report nothing.
- A node whose `clock.method` is `none` sends `ts_executed` and `ts_camera_ack` as null, and
  the controller uses the time it received the response. It rejects a command carrying `at`
  with `not_synced`.
- `error` is one of: `bad_request`, `unsupported_role`, `too_far`, `busy`,
  `camera_unreachable`, `camera_rejected`, `internal`, `not_synced`, `already_recording`,
  `state_unknown`, `not_confirmed`.
- For `blink`, the response additionally carries `ts_actual: [...]`, the time of each
  flash edge.

### 4.4 Events

Unsolicited: `{"event": "button", "ts": ...}`, `{"event": "fault", "reason": "...",
"ts": ...}`, `{"event": "camera_link", "link": "lost", "ts": ...}`.

## 5. Clock model

The controller needs to schedule actions on many nodes at the same instant and to relate
node-reported times to its own clock.

- **Reference.** The controller PC clock. Time values on the wire are Unix seconds with
  fractional part.
- **Current method (`sntp`).** The controller publishes an NTP-style reference over SNTP
  on the capture WLAN; nodes track it. Expected error is tens of ms with jitter. Nodes
  report `err_us` including the observed round-trip spread.
- **`time_probe`.** The controller can measure each node's offset at any time: it sends
  `time_probe` with its own send time and the node answers with its receive and send
  times, NTP-style. The controller records offsets in the event log for post-hoc
  correction regardless of which synchronization method is in use.
- **Future methods.** `radio_sync` (all nodes timestamp a broadcast frame, ESP-NOW or
  WiFi TSF) and `wired` are reserved values for `clock.method`. They need no protocol
  change other than the firmware reporting them; the broadcast frame itself is
  firmware-internal and not carried on MQTT. `posetrak/time/sync` is reserved for
  methods that distribute a reference over MQTT.
- **Over serial** a node has no time reference: `clock.method` is `none` until a time
  exchange over the serial line is specified, so scheduled outputs need MQTT.
- **Arming rule.** The controller compares `err_us` of the nodes involved in a capture
  with the precision the capture plan needs (loose for LED on/off and beacon blinks,
  tight for structured lighting) and refuses to arm if any node is worse.

## 6. Blink patterns

A pattern is a list of `[on_us, off_us]` pairs for the beacon LED, starting at `at`:

```json
{"seq": 7, "op": "blink", "at": 1760712400.0,
 "pattern": {"id": "start", "steps": [[200000, 200000], [200000, 600000], [600000, 200000]]}}
```

Pattern ids are chosen by the controller and echoed in the response so that the sync
pipeline can match detected transitions to the commanded pattern. The node plays the
steps against its clock and reports each edge in `ts_actual`.

## 7. Versioning and compatibility

- `proto` is `major.minor`. Minor increments add optional fields, ops or `error` values
  that a peer may ignore. A major increment is breaking.
- Unknown fields must be ignored. Unknown `op`s are rejected with `bad_request`.
- The controller records the `proto` and `fw_version` of every node in the capture's
  event log.

## 8. Testing

- The controller repository provides a **mock node** (Python) that implements this
  protocol, including an adjustable clock error, injected failures and delays, and is
  used for the controller test suite.
- The firmware repository is expected to run the same message fixtures (JSON examples
  under `python/tests/fixtures/node_protocol/` in this repository) against its
  serialization layer.
- Hardware-in-the-loop checks (blink timing against a logic analyzer, `err_us` accuracy)
  belong to the firmware repository.

## 9. Open questions

- Whether `time_probe` suffices for post-hoc correction or a continuous offset stream
  should be published by nodes.
- MQTT QoS 1 duplicates: commands are idempotent per `seq`; nodes must de-duplicate by
  `seq` for the last N commands.
- Authentication of nodes to the broker (shared secret for now; per-node credentials if
  the capture WLAN is ever shared).

## 10. Insta360 remote target

`ble_bridge` with `{"target": "insta360_remote"}` makes the node the camera's Bluetooth
remote (the Insta360 GPS Action Remote). Measured on an Ace Pro 2. Here the node is the
Bluetooth peripheral: the user pairs it from the camera's remote menu, and the camera
connects to it. One node serves one camera.

### 10.1 Configuration and status

```json
{"seq": 1, "op": "assign", "role": "ble_bridge",
 "config": {"target": "insta360_remote", "camera_serial": "ABC123"}}
```

`camera_serial` is the six characters the camera looks for when it is woken; optional, and
needed only for `wake`.

```json
"camera": {"link": "connected", "recording": true, "record_s": 7}
"camera": {"link": "connected", "recording": false, "mode": "4K|120|L", "remaining_text": "3h45m"}
```

- `link` is `connected` once the camera has subscribed to the remote's notifications.
- `recording` is omitted until the camera has sent a display text, and while there is no link.
- `record_s` is the camera's recording timer.
- `mode` is the camera's text as shown: resolution, frame rate and lens. It does not tell
  about image stabilisation.
- `remaining_text` is shown by the camera when idle; whether it is battery or card time is
  not established.

A change of `link` or `recording` is published at once.

### 10.2 Commands

The camera's shutter is one button that toggles, so the node presses it only when it knows
the state.

| `op` | Behaviour |
|---|---|
| `start` | Recording: `already_recording`. State unknown: `state_unknown`. Else press the shutter and answer when the timer appears; `not_confirmed` after 3 s |
| `stop` | Not recording: `ok`, without pressing. State unknown: `state_unknown`. Else press and answer when an idle text returns; `not_confirmed` after 4.5 s |
| `arm` | `ok` when connected and not recording (`already_recording` otherwise). The remote cannot change settings; the controller checks `camera.mode` |
| `wake` | Advertise the wake-up beacon for 5 s (not yet verified on an Ace Pro 2) |

With no camera connected, `start`, `stop` and `arm` answer `camera_unreachable`. On an Ace
Pro 2 the timer appeared 0.6 to 0.8 s after a start, and the idle text 2 to 3.5 s after a stop.

A camera in photo mode takes a picture on the shutter press and shows no timer, so `start`
ends in `not_confirmed`.

### 10.3 Bluetooth details

The protocol is reverse engineered
([pchwalek/insta360_ble_esp32](https://github.com/pchwalek/insta360_ble_esp32),
[zTischii/insta360-remote-android](https://github.com/zTischii/insta360-remote-android)).

- Device name `Insta360 GPS Remote`, in the scan response. The advertisement lists both
  services.
- Service `ce80`: `ce81` (write, camera to remote), `ce82` (notify, remote to camera),
  `ce83` (read, bytes `01 02`).
- Service `0000D0FF-3C17-D293-8E48-14FE2E4DA212`: `ffd1`, `ffd8`, `fff2` (write);
  `ffd2`, `ffd5`, `fff1`, `ffe0` (read, `00`); `ffd3` (read, `01 90 1e 30`); `ffd4` (read,
  `01 20 00 18`).
- Button press, notified on `ce82`: `FC EF FE 86 <n> 03 01 <button> <param>`. `<n>` starts
  at 0 on each connection and grows by 2. Shutter is `02 00`, mode `01 00`, screen `00 00`,
  power off `00 03`.
- Frames from the camera on `ce81`: `FE EF FE <type> <flag> <len> <payload>`, `len` payload
  bytes. Type `0x10` is display text: 4 control bytes, then ASCII. A recording timer reads
  `.HH:MM:SS`; a mode text contains `|`; a remaining time reads like `3h45m`.
- Wake-up beacon: manufacturer data `4C 00 02 15 09 'O' 'R' 'B' 'I' 'T' 09 FF 0F 00`, the six
  serial characters, `00 00 00 00 E4 01`.

## 11. Bluetooth pass-through (`ble_gatt`)

The node lends its Bluetooth radio to the controller as a GATT client: the controller finds,
pairs and talks to cameras through it, and all knowledge of the camera stays in the
controller. It serves GoPro control (Hero11) and COHN pairing (Hero13) from a computer
without Bluetooth, and puts the radio near the cameras. The node interprets none of the data.

### 11.1 Commands

`data` is base64. `conn` is a small integer the node gives each connection.

| `op` | Parameters | Response adds |
|---|---|---|
| `gatt_scan` | `duration_s`, `name_prefix` (optional) | `devices`: `[{"addr", "addr_type", "name", "rssi", "services"}]` |
| `gatt_connect` | `addr`, `addr_type`, `timeout_s` | `conn`, `mtu` |
| `gatt_pair` | `conn` | |
| `gatt_discover` | `conn` | `chars`: `[{"service", "uuid", "props": ["read", "write", "notify", ...]}]` |
| `gatt_read` | `conn`, `uuid` | `data` |
| `gatt_write` | `conn`, `uuid`, `data`, `with_response` | |
| `gatt_subscribe` | `conn`, `uuid` | |
| `gatt_disconnect` | `conn` | |
| `gatt_forget` | `addr` | (deletes the stored bond) |

These are not scheduled (`at` is not allowed). The node runs the commands of one connection
in the order received, and answers when the operation has finished. Errors:
`camera_unreachable` (no such link, or it was lost), `camera_rejected` (the camera answered
with a GATT error), `busy` (no free link).

### 11.2 Events and status

```json
{"event": "gatt_notify", "conn": 1, "n": 42, "uuid": "b5f90073-aa8d-11e3-9046-0002a5d5c51b", "data": "AgEA"}
{"event": "gatt_disconnected", "conn": 1}
```

Notifications are sent in the order the camera sent them. `n` counts them per connection
from 0, so that the controller can drop a repeat delivered by MQTT and notice a gap; after a
gap it drops the connection, because a message split over several notifications cannot be
repaired.

```json
"gatt": {"max_links": 3, "links": [{"conn": 1, "addr": "AA:BB:CC:DD:EE:FF", "name": "GoPro 1234"}]}
```

### 11.3 Rules

- Bonds are stored on the node, so a camera is paired with the board, not with a computer.
- A node does not reconnect by itself; the controller decides when to connect.
- Lines from a node can be long (a discovery response is a few kilobytes): a controller
  accepts serial lines of at least 16 KiB.
- The pass-through gives full control of a camera, and pairing sends WLAN credentials to it.
  The controller does that only over serial, unless the MQTT link is encrypted and
  authenticated.
- Offering `ble_gatt` and `ble_bridge` `insta360_remote` on one node means being a Bluetooth
  central and peripheral at once. A node lists only what it can do at the same time, or
  refuses the second `assign` with `unsupported_role`.
