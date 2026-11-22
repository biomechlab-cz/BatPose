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

In the Reconstruction / 3D view, refine it by hand: **Sensor offset** (ms,
±10 / ±100 buttons) or **Drag to shift** on the plots. "Pose overlay" draws the
torso's vertical acceleration from the 3D pose on the Acc plot to help line the
two up. The offset is saved in `<prefix>_movesense.json`.

Logs downloaded with another tool can be attached with **Import log…**; they are
aligned through the sensor's UTC clock only (no BatPose anchors).

## Hardware check without the GUI

```bash
uv run python scripts/movesense_check.py status   -s 123456
uv run python scripts/movesense_check.py start    -s 123456 --out data/ms_test/rec1
uv run python scripts/movesense_check.py download --out data/ms_test/rec1 --erase
```

## Not yet

- Live streaming mode (needs the payload formats from Movesense's GSP Python client).
- Automatic offset from cross-correlating sensor and pose acceleration.

## Licence note

`third_party/movesense/` (Movesense samples, SDK evaluation licence) is for local
reference only and is git-ignored. BatPose's GSP client in `app/movesense/` is its
own implementation.
