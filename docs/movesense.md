# Movesense Flash with BatPose

BatPose can start an **onboard** Movesense log at the same moment as a video
recording, let the subject leave Bluetooth range, and later stop and download
the log and show ECG / HR / IMU plots under the 3D view.

## Install

```bash
uv sync --inexact --extra movesense        # bleak (Bluetooth) + sbem-tools (.sbem decoding)
```

Both are in the lock file. sbem-tools (MIT) is not on PyPI; it comes from
Movesense's git repository, pinned to a commit in `[tool.uv.sources]` in
`pyproject.toml`. `--inexact` keeps the PySpin wheel installed.

Without `bleak` only the simulator works (serial `SIM…`). Without `sbem-tools`
logs still download (`.sbem` is kept) but cannot be plotted until it is installed.
The sensor must run Movesense firmware with the GATT SensorData Protocol
DataLogger (as shipped for the Movesense Flash datalogger tools).

## Workflow (Live Capture tab → "Movesense sensor")

1. Enter the sensor serial (or its last digits), or press **Scan** to list the
   advertising sensors (5 s; strongest first) and pick one. A sensor that is
   asleep or connected to a phone app does not advertise. Choose channels and rates —
   defaults: ECG 250 Hz (mV), accelerometer + gyroscope 52 Hz, HR + RR. Rates come
   from a dropdown or can be typed; unsupported or risky rates show a warning.
   In **Onboard log** mode that is Movesense's datalogger caveat (ECG > 200 Hz /
   IMU > 104 Hz may drop samples). In **Stream** mode the limit is the Bluetooth
   link instead: a warning appears above ~4 kB/s of payload (ECG 250 Hz + IMU6
   52 Hz is ~2.2 kB/s and lost < 1 % in our test); the live chart shows the actual
   packet loss.
2. Optional: **Connect** first, so the log starts instantly with the video
   (otherwise BatPose connects when recording starts, which takes a few seconds).
   Erase the sensor memory if it holds old logs.
3. **Start Recording** starts the video and the sensor log together
   ("Start sensor log with video recording"). With **Wait for the sensor before
   starting the video**, the video starts only once the sensor confirms it is
   logging; if the sensor fails, no video is recorded. Unticked, the video
   starts immediately whatever the sensor does.
   The sensor state (starting / ● logging / stopped / NOT recording) shows next
   to the video's ● REC and in the Movesense section title.
4. The subject may walk away; the sensor keeps logging. Stopping the video does
   not stop the sensor, unless **Stop the sensor log when the video stops** is
   ticked (the sensor must then be in range; if it cannot be reached it keeps
   logging and the panel says so). Download stays a separate step.
5. When the subject is back, press **Stop sensor log**: BatPose reconnects,
   reads the sensor clock (drift) and stops the log. The log stays on the sensor.
6. **Download…** asks where to save it. The default is the video's folder and
   name (`<prefix>_movesense…`), so it is found with the video. The panel then
   shows the folder with an **Open folder** link, and decodes the log. If the
   link drops, press Download… again — it resumes. Erase the sensor memory
   yourself (**Erase sensor memory…**) when you no longer need its logs.

A started-but-not-downloaded log survives a BatPose restart: opening the project
picks it up again (Capture tab shows "…was not downloaded yet").

### Sensor-only recordings

**Start sensor log** records with the sensor alone, with no video (for
example to check the sensor). The recording is saved in the capture folder as
`ms_<date>_<time>`. The same button then reads **Stop sensor log** (onboard;
then **Download…**) or **Stop stream** (stream mode, saved immediately).

**Files on sensor…** lists the logs stored on the sensor (id, date, size). From
there you can:

- **Download selected…**: saves each log as a sensor-only recording
  `ms_log<id>_<date>`. Its timing is the sensor's own UTC clock only.
- **Erase all…**: the sensor cannot delete single logs.

The sensor lists only its first few logs. When more are stored, the dialog says
so: download the listed logs and erase them to see the rest.

Open any recording with **File → Open sensor recording…** (`*_movesense.json`).
It shows in both the Reconstruction and the Analysis tab. In the Analysis tab,
drag on the plots to select a segment.

### Stream mode (live)

**Stream (live)** subscribes to the channels over Bluetooth (connecting first if
needed). **Start sensor stream** (or Start Recording with video) opens a
resizable **Movesense live** window charting the last 5 / 10 / 30 s (ECG, acc
x/y/z + |acc|, |gyro|, HR) with per-channel rate and packet loss. The panel keeps
a one-line status, an |acc| sparkline and **Chart…** to reopen a closed window.
A stream started **with a video recording** is saved with it, to
`<prefix>_movesense.npz` plus a raw dump of every notification,
`<prefix>_movesense_stream_raw.bin`, and stops with the video. A **sensor-only**
stream (Start sensor stream, or the Live Pose panel) is kept in memory only:
after **Stop stream** the panel says "not saved" and **Save stream…** writes it
(name of your choice, default `ms_<date>_<time>_<ID>`). Starting a new stream,
or a video recording's sensor session, discards an unsaved one; closing BatPose
asks. A lost link stops the stream and keeps the received data. The sensor must
stay in range; at high rates, expect losses.

**Live Pose panel → Movesense live.** **Stream sensor** streams the sensor next
to the live pose (ECG, acc, HR charted inline, no separate window). This works
whichever of Onboard / Stream is selected. It is a sensor-only stream, not saved
unless you press **Save…** after stopping. When Start Recording starts the
recording's own sensor session, this check stream is stopped (not saved). The
plots carry small legends instead of axis titles. While the Live Pose panel is
open, any stream is shown there instead of popping up the chart window.

Streamed samples are timed by the sensor timestamps, mapped to the host clock
through the earliest packet arrivals. Payload layouts for raw ECG and IMU9
follow Movesense's GSP sample client. The layouts for Acc, Gyro, IMU6, ECG mV
and HR are inferred and still need confirming on a real sensor:
`scripts/movesense_check.py stream` prints decoded values and decode errors.
Streaming ECG uses the raw path `/Meas/ECG/<hz>` (scaled to mV).

### Sensor data in the Analysis tab

- A recording's sensor data loads by itself with its pose (same prefix as the
  videos), under the angle chart and as overlays on it.
- **Load sensor data…** (next to Load pose3d.npz…) opens any `*_movesense.json`:
  with a pose loaded it is attached to it; without one the sensor recording is
  shown on its own (Sensor stats tab).
- **File → Open sensor recording…** does the same for both the Reconstruction and
  the Analysis tab.
- **Export full CSV…** adds the ticked overlay channels to the angle CSV, sampled
  at each video frame (see docs/quickstart.md, Export).

## Files (next to the videos)

| File | Content |
|---|---|
| `<prefix>_movesense.json` | session: serial, channels, log ids, clock anchors, manual offset |
| `<prefix>_movesense_log<N>.sbem` (+ `.json`) | raw log (and its decoded JSON) |
| `<prefix>_movesense.npz` | per channel: sensor ms, host wall time (ns), values |
| `<prefix>_movesense_<channel>.csv` | "Export CSV" in the 3D view |
| `<prefix>_sync.json` | now also `rec_start_perf_ns` / `rec_start_unix_ns` (video ↔ wall clock) |

## Synchronisation

Sensor samples are placed on the video timeline through:
log `TimeDetailed` (sensor ms ↔ sensor UTC) → clock anchors taken when BatPose
set the sensor UTC at start and read it at stop (offset + crystal drift) →
host wall time → video frame times. Expect alignment to within ~100 ms.

To refine it by hand in the Reconstruction / 3D view or the Analysis tab:

- **Sensor offset**: set it in ms, with ±10 / ±100 buttons.
- **Drag to shift**: drag the data on the plots.
- **Pose vertical acc**: draws the torso's vertical acceleration from the 3D pose on
  the Acc plot, to help line the two up.

The offset is shared by both tabs and saved in `<prefix>_movesense.json`.

The Analysis tab shows the sensor plots under the angle curves, on the same time
axis. Its **Sensor** stats tab lists, for the whole recording and for the
selected segment:

- samples, rate and gaps
- HR mean / min / max
- RR mean, SDNN and RMSSD
- |acc| and |gyro| mean / max

Logs downloaded with another tool can be attached with **Import log…**; they are
aligned through the sensor's UTC clock only (no BatPose anchors).

## Troubleshooting: the trace log

Every Bluetooth request and reply (command, ref, status, latency, hex bytes),
connect / disconnect events and session steps go to
`~/.config/BatPose/movesense.log`. A timeout names the command that got no
answer (e.g. `sensor did not answer 'configure DataLogger' within 10 s`), and
GUI error messages point to the log. The sensor firmware keeps no error log the
host can read over this protocol, so this trace is the diagnostic.

Firmware quirks found with Default Firmware 1.0.1 (handled; the simulator
reproduces them):

- Replies to set-time, DataLogger start/stop and reboot carry ref 0 instead of
  the request's ref. BatPose gives such a reply to the oldest outstanding command.
- UNSUBSCRIBE is never answered. BatPose waits 0.5 s per channel, then moves on.

## Hardware check without the GUI

Add `-v` to print the trace on the console.

```bash
uv run python scripts/movesense_check.py scan
uv run python scripts/movesense_check.py status   -s 123456
uv run python scripts/movesense_check.py start    -s 123456 --out data/ms_test/rec1
uv run python scripts/movesense_check.py download --out data/ms_test/rec1 --erase
uv run python scripts/movesense_check.py stream   -s 123456 --seconds 10
```

## Not yet

- Automatic offset from cross-correlating sensor and pose acceleration.
- Hardware confirmation of the inferred stream payload layouts (see above).

## Licence note

`third_party/movesense/` (Movesense samples, SDK evaluation licence) is for local
reference only and is git-ignored. BatPose's GSP client in `app/movesense/` is its
own implementation.
