# Movesense Flash with BatPose

BatPose can start an **onboard** Movesense log at the same moment as a video
recording, let the subject leave Bluetooth range, and later stop and download
the log and show ECG / HR / IMU plots under the 3D view.

## Install

```bash
uv pip install bleak                       # Bluetooth (or: the "movesense" extra)
uv pip install "git+https://bitbucket.org/movesense/sbem-tools.git"   # decode .sbem logs
```

Without `bleak` only the simulator works (serial `SIM…`). Without `sbem-tools`
logs still download (`.sbem` is kept) but cannot be plotted until it is installed.
The sensor must run Movesense firmware with the GATT SensorData Protocol
DataLogger (as shipped for the Movesense Flash datalogger tools).

## Workflow (Live Capture tab → "Movesense sensor")

1. Enter the sensor serial (or its last digits). Choose channels and rates —
   defaults: ECG 250 Hz (mV), accelerometer + gyroscope 52 Hz, HR + RR. Rates come
   from a dropdown or can be typed; unsupported or risky rates show a warning
   (Movesense warns that ECG > 200 Hz / IMU > 104 Hz may drop samples).
2. Optional: **Connect** first, so the log starts instantly with the video
   (otherwise BatPose connects when recording starts, which takes a few seconds).
   Erase the sensor memory if it holds old logs.
3. **Start Recording** starts the video and the sensor log together
   ("Start sensor log with video recording").
4. The subject may walk away; the sensor keeps logging. Stopping the video does
   not stop the sensor.
5. When the subject is back, press **Stop & download**: BatPose reconnects,
   reads the sensor clock (drift), stops the log, downloads it and decodes it.
   If the link drops, press it again — it resumes.

A started-but-not-downloaded log survives a BatPose restart: opening the project
picks it up again (Capture tab shows "…was not downloaded yet").

### Sensor-only recordings

**Start sensor-only log** records with the sensor alone, with no video (for
example to check the sensor). The recording is saved in the capture folder as
`ms_<date>_<time>` and stopped with **Stop & download** as usual.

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

### Stream mode (live check)

**Stream (check)** subscribes to the channels over Bluetooth, with a live view
of the last 10 s and per-channel rate and packet loss. It needs **Connect** first
and the sensor in range. At high rates, expect losses.

| Action | Result |
|---|---|
| **Live view** | stream only, nothing is saved |
| **Start sensor-only stream** / Start Recording (video) | streams and saves what arrives to `<prefix>_movesense.npz`. It also writes a raw dump of every notification, `<prefix>_movesense_stream_raw.bin`. A video stream stops with the video; a lost link stops it and keeps the data. |

Streamed samples are timed by the sensor timestamps, mapped to the host clock
through the earliest packet arrivals. Payload layouts for raw ECG and IMU9
follow Movesense's GSP sample client. The layouts for Acc, Gyro, IMU6, ECG mV
and HR are inferred and still need confirming on a real sensor:
`scripts/movesense_check.py stream` prints decoded values and decode errors.
Streaming ECG uses the raw path `/Meas/ECG/<hz>` (scaled to mV).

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
- **Pose overlay**: draws the torso's vertical acceleration from the 3D pose on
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

## Hardware check without the GUI

```bash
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
