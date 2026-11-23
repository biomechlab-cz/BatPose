# Quickstart Guide

## Requirements

- Python 3.11+
- `uv` (recommended) or `pip`
- No GPU required — all processing runs on CPU.

## Installation

```bash
# Clone the repo
git clone <repo-url> BatPose
cd BatPose

# Install with uv (recommended)
uv pip install -e ".[dev]"

# Or with pip
pip install -e ".[dev]"
```

### Optional extras

```bash
# RTMPose backend (higher accuracy, ~50 fps on i7):
pip install -e ".[rtmpose]"
# Downloads onnxruntime + rtmlib; models auto-download on first run.

# FLIR cameras: install the spinnaker-python wheel (from FLIR's website, kept in
# external/) matching your Python version. NOT `pip install PySpin` (unrelated package).
uv pip install external/spinnaker_python-*-cp312-*.whl
# Later: `uv sync --inexact` keeps it (plain `uv sync` removes it).

# Movesense sensor: Bluetooth (bleak) + .sbem log decoding (sbem-tools, from git):
uv sync --inexact --extra movesense
```

---

## First Run

### 1. Launch the GUI

```bash
python -m app.gui
# or: make run-gui
```

Create or open a **project folder** via `File → New Project…` or `File → Open Project…`.
Every default path then points into it:

| What | Where |
|---|---|
| Recordings (videos, `_timestamps.csv`, `_sync.json`) and Movesense data | `<project>/capture/` |
| Calibration | `<project>/calibration.yml` |
| Masks / MediaPipe ROI | `<project>/preprocess.json` |
| Subject (name / ID / notes) | `<project>/subject.json` |
| Saved camera placement | `<project>/placement.yml` (see docs/camera_placement.md) |
| 2D / 3D results | `<project>/pose2d_*.npz`, `<project>/<recording>.npz` |
| CSV exports | `<project>/exports/` |

Switching project resets these fields; paths remembered from the last session are
used only when they lie inside the project.

**Subject** (Live Capture tab): name, ID and notes go into every recording's
`_sync.json` and the Movesense sidecar. Only the ID is used in file names: an empty
File prefix gives `YYYYMMDD_HHMMSS_<ID>_left.avi` (date and time first).
All intermediate files (calibration.yml, pose2d_*.npz, pose3d.npz) are written there.

---

## Stereo Calibration

### Via GUI

1. Open the **Calibration** tab.
2. Select left and right camera videos of your calibration board.
3. Configure the board (ChArUco is recommended):
   - `squares_x`, `squares_y`: board dimensions
   - `square_size`: physical size of each square (metres)
   - `marker_size`: ArUco marker size (metres, must be < `square_size`)
4. Click **Run Calibration**.
5. Inspect the RMS reprojection error in the results panel.
   - **< 0.5 px** = excellent
   - **0.5–1.5 px** = acceptable
   - **> 1.5 px** = re-calibrate (check lighting, board flatness, coverage)

### Via CLI

```bash
python -m app.calib \
  --left  /path/to/left_calib.mp4 \
  --right /path/to/right_calib.mp4 \
  --board charuco \
  --squares-x 5 --squares-y 7 \
  --square-size 0.04 --marker-size 0.024 \
  --aruco-dict DICT_6X6_250 \
  --lens fisheye \
  --out calibration.yml
```

`--lens` selects the distortion model (`standard` ≤ 90° FOV, `wide-angle` 90–150°,
`fisheye` > 150°) and **must match the physical lens** — a fisheye rig calibrated
with the standard model produces a calibration that silently breaks 3D reconstruction.

Output: `calibration.yml` containing K1, D1, K2, D2, R, T, the lens model and quality metrics.

### Checking calibration repeatability

`quality.rms` is the residual of the fit that produced it — it cannot tell you how
*reproducible* a calibration is. Calibrate the same rig two or more times (separate board
sweeps, each saved to its own file) and compare:

```bash
python -m app.calib.validate repeat --calib runA.yml runB.yml runC.yml --out out/repeat
```

This prints a table of every parameter — fx, fy, cx, cy, distortion coefficients, baseline
`|T|` in mm, relative rotation in degrees, plus the reported RMS and frame count — with
mean, SD, range and CoV across the runs, followed by the pairwise relative-rotation
differences. `--out` also writes `repeat_parameters.csv` and `repeat_metrics.json`.

Parameter SDs are hard to interpret on their own, so you can additionally triangulate one
2D pose recording with each calibration and compare the resulting body-segment lengths:

```bash
python -m app.calib.validate repeat \
  --calib runA.yml runB.yml runC.yml \
  --pose2d-left project/pose2d_left.npz \
  --pose2d-right project/pose2d_right.npz \
  --out out/repeat
```

The summary line then reads e.g. *"Worst-case segment-length agreement: SD = 3.8 mm"* —
the disagreement in millimetres that repeated calibration causes in the actual 3D output.
The `median reproj err` row is a useful sanity check per calibration: a run with a much
higher value is geometrically worse regardless of its board RMS (see ADR-006's note on
short baseline / high vergence).

Calibrations with different lens models, image sizes, or distortion-coefficient counts are
rejected — those are not the same quantity and comparing them would be meaningless. A
differing `board_cfg` is allowed but warned about, since it mixes board differences into
the spread.

---

## 2D Pose Extraction

### Via CLI

```bash
python -m app.pose2d \
  --left  /path/to/left_exercise.mp4 \
  --right /path/to/right_exercise.mp4 \
  --outdir /path/to/project/ \
  --backend mediapipe
```

**First run note:** MediaPipe will download the `pose_landmarker_full.task` model (~28 MB)
to `~/.cache/BatPose/` on first use.

**Single person:** BatPose tracks one person. MediaPipe detects one pose; RTMPose keeps
the most confident one. Pose files keep a person axis of size 1 (`[T, 1, 17, …]`).

Output files:
- `pose2d_left.npz`  — keypoints `[T, P, 17, 2]` + conf `[T, P, 17]`
- `pose2d_right.npz` — same structure

### Via GUI

In the **Reconstruction** tab, click **Run Pipeline** — this runs pose2d extraction
and 3D reconstruction in sequence.

---

## 3D Reconstruction

### Via CLI

```bash
python -m app.recon3d \
  --calib  /path/to/calibration.yml \
  --pose2d /path/to/project/ \
  --out    /path/to/project/pose3d.npz
```

Optional flags:
| Flag | Default | Description |
|------|---------|-------------|
| `--min-conf` | 0.3 | Minimum 2D confidence to accept a joint |
| `--max-reproj-err` | 20.0 | Max reprojection error (px) before marking joint invalid |
| `--min-cutoff` | 1.0 | OneEuro min_cutoff (Hz) — lower = smoother (matches the GUI default) |
| `--beta` | 0.5 | OneEuro beta — higher = less lag on fast motion (matches the GUI default) |

Output: `pose3d.npz` with `joints3d [T, P, 17, 3]`, `conf3d`, `repro_err`, `meta`.

---

## Full Pipeline (one command)

```bash
# 1. Calibrate
python -m app.calib --left left_calib.mp4 --right right_calib.mp4 --out project/calibration.yml

# 2. Extract 2D poses
python -m app.pose2d --left left_exercise.mp4 --right right_exercise.mp4 --outdir project/

# 3. Reconstruct 3D
python -m app.recon3d --calib project/calibration.yml --pose2d project/ --out project/pose3d.npz
```

---

## Export

In the GUI, use the **Export CSV…** button in the Reconstruction tab.
The CSV contains columns: `frame, time_s, person, j0_x, j0_y, j0_z, j0_conf, …, j16_conf`.

The Analysis tab's **Export full CSV…** / segment export writes the **ticked** angles
and the **ticked sensor overlay channels** (Movesense, when loaded), one row per video
frame: `frame, time_s, person, <angles…>, HR_bpm, acc_norm_m_s2, gyro_norm_deg_s, ECG_mV`.
Sensor values are interpolated at each frame time with the current sensor offset, and
left blank where the sensor has no data. ECG is therefore at the video frame rate here;
for full-rate sensor data use **Export CSV** under the sensor plots. A segment export
keeps the recording's frame numbers.

---

## Realtime Capture (MVP)

If FLIR cameras are connected and PySpin is installed:

```python
from app.capture.flir import FlirCapture

with FlirCapture(serial_left="12345678", serial_right="87654321") as cap:
    while True:
        frame = cap.read()
        if frame is None:
            break
        # frame.frame_left, frame.frame_right, frame.timestamp
```

If PySpin is not installed, the GUI's Live Capture tab uses the synthetic simulator
automatically. You can also exercise the capture interface directly:

```python
from app.capture import SimulatorCapture

with SimulatorCapture(fps=30.0) as cap:
    frame = cap.read()
    # frame.frame_left, frame.frame_right, frame.timestamp
```

---

## Caching

The app automatically caches intermediate results:

| File | Created by | Re-used by |
|------|-----------|-----------|
| `calibration.yml` | `app.calib` | `app.recon3d`, GUI |
| `pose2d_left.npz` | `app.pose2d` | `app.recon3d` |
| `pose2d_right.npz` | `app.pose2d` | `app.recon3d` |
| `pose3d.npz` | `app.recon3d` | GUI viewer |

On **File → Open Project**, the GUI auto-detects and loads these files.

---

## Troubleshooting

| Problem | Solution |
|---------|---------|
| High RMS (>2 px) | Check board flatness, improve lighting, use more frames with better coverage |
| MediaPipe download fails | Set `http_proxy` / `https_proxy` or manually copy `pose_landmarker_full.task` to `~/.cache/BatPose/` |
| 3D joints scattered / noisy | Decrease `--min-cutoff` (more smoothing) or decrease `--beta` |
| GUI freezes | Should not happen; if it does, file a bug — all heavy work runs in QThread |
| `No valid paired frames found` | Board not detected: check board config, ensure board fills >30% of frame |
| `cv2.aruco` not found | Install `opencv-contrib-python` (not plain `opencv-python`) |

---

## Development

```bash
make lint     # ruff check + format
make test     # pytest tests/unit
make e2e      # pytest tests/e2e (end-to-end smoke test)
```

See `docs/decisions.md` for architecture decisions.
See `docs/skeleton_mapping.md` for the COCO-17 joint spec.
