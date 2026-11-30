"""
QThread workers for long-running pipeline stages.

Each worker:
- Accepts task parameters in __init__
- Runs the pipeline in a background thread (non-blocking UI)
- Emits: progress(int, str), finished(object), error(str)
- Is cancellable via cancel()
"""

from __future__ import annotations

import queue
import traceback
from typing import Any

import cv2 as _cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class _BaseWorker(QThread):
    progress = Signal(int, str)
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _check_cancelled(self) -> bool:
        return self._cancelled

    def _progress(self, pct: int, msg: str = "") -> None:
        self.progress.emit(pct, msg)

    # Exceptions that carry a user-readable message — show cleanly, no traceback.
    _USER_EXCEPTIONS = (RuntimeError, ValueError, FileNotFoundError, OSError)

    def run(self) -> None:
        try:
            result = self._run()
            # Always emit finished (result=None when cancelled) so UI re-enables buttons.
            self.finished.emit(result if not self._cancelled else None)
        except self._USER_EXCEPTIONS as exc:
            self.error.emit(str(exc))
        except Exception:
            self.error.emit(traceback.format_exc())

    def _run(self) -> Any:
        raise NotImplementedError


#: Lens model index → (lens_model string, intrinsics_flags, use_fisheye).
#: Shared by the offline (CalibWorker) and live (LiveCalibWorker) calibration
#: paths so both produce identically-tagged calibration.yml files.
LENS_MODELS = [
    ("standard", 0, False),
    ("wide-angle", _cv2.CALIB_RATIONAL_MODEL, False),
    ("fisheye", 0, True),
]


def _load_fixed_intrinsics(spec) -> dict | None:
    """Load reusable intrinsics for an extrinsics-only calibration (None = calibrate).

    *spec* is a file path (intrinsics.yml / calibration.yml) or
    ``("library", serial_left, serial_right)`` for the per-camera library.
    """
    if not spec:
        return None
    from app.calib.intrinsics import load_intrinsics, load_library_intrinsics

    if isinstance(spec, (tuple, list)) and spec and spec[0] == "library":
        return load_library_intrinsics(spec[1], spec[2])
    return load_intrinsics(spec)


class CalibWorker(_BaseWorker):
    """Run the full stereo calibration pipeline in a background thread."""

    # Emits (left_bgr, right_bgr) numpy arrays when a good frame pair is detected.
    frame_ready = Signal(object)

    def __init__(
        self,
        video_left: str,
        video_right: str,
        board_cfg: dict,
        output_path: str,
        max_frames: int = 60,
        sample_every: int = 5,
        lens_model: int = 0,  # index into LENS_MODELS (0=standard, 1=wide, 2=fisheye)
        masks_left: tuple | list = (),
        masks_right: tuple | list = (),
        intrinsics_path=None,  # file path or ("library", serial_l, serial_r) → extrinsics only
        camera_serials: dict | None = None,  # {"left": serial, "right": serial}
        pool_serials: dict | None = None,  # calibrate + add frames to the camera library
        parent=None,
    ):
        super().__init__(parent)
        self._camera_serials = camera_serials
        self._pool_serials = pool_serials
        self._video_left = video_left
        self._video_right = video_right
        self._board_cfg = board_cfg
        self._output_path = output_path
        self._max_frames = max_frames
        self._sample_every = sample_every
        self._lens_model = lens_model
        self._masks_left = tuple(masks_left)
        self._masks_right = tuple(masks_right)
        self._intrinsics_path = intrinsics_path

    def _run(self) -> Any:
        from app.calib.stereo import run_calibration_pipeline

        fixed_intrinsics = _load_fixed_intrinsics(self._intrinsics_path)

        def _scan_cb(frame_l, frame_r, det_l_ok, det_r_ok) -> None:
            ann_l = frame_l.copy()
            ann_r = frame_r.copy()
            color_l = (0, 255, 0) if det_l_ok else (0, 0, 200)
            _cv2.putText(
                ann_l,
                "OK" if det_l_ok else "\u2014",
                (10, 36),
                _cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                color_l,
                2,
            )
            color_r = (0, 255, 0) if det_r_ok else (0, 0, 200)
            _cv2.putText(
                ann_r,
                "OK" if det_r_ok else "\u2014",
                (10, 36),
                _cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                color_r,
                2,
            )
            self.frame_ready.emit((ann_l, ann_r))

        lens_name, intrinsics_flags, _use_fisheye = LENS_MODELS[self._lens_model]
        result = run_calibration_pipeline(
            self._video_left,
            self._video_right,
            self._board_cfg,
            self._output_path,
            max_frames=self._max_frames,
            sample_every=self._sample_every,
            progress_cb=self._progress,
            cancel_check=self._check_cancelled,
            frame_cb=None,
            scan_cb=_scan_cb,
            intrinsics_flags=intrinsics_flags,
            lens_model="fisheye" if _use_fisheye else "standard",
            masks_left=self._masks_left,
            masks_right=self._masks_right,
            fixed_intrinsics=fixed_intrinsics,
            camera_serials=self._camera_serials,
            pool_serials=self._pool_serials,
        )
        return result


class Pose2DWorker(_BaseWorker):
    """Run 2D pose extraction for both cameras in parallel.

    Uses IMAGE (stateless, per-frame) mode for the offline pipeline so that
    fast-movement frames are analysed independently without MediaPipe's
    built-in temporal smoothing, which introduces lag on quick gestures.
    Temporal smoothing is handled explicitly by the OneEuro filter in the
    3D reconstruction step.

    Both camera videos are processed concurrently in separate threads —
    IMAGE-mode backends have no cross-frame state so they are fully
    independent and safe to parallelize.
    """

    def __init__(
        self,
        video_left: str,
        video_right: str,
        out_left: str,
        out_right: str,
        backend_name: str = "mediapipe",
        preprocess_left=None,
        preprocess_right=None,
        parent=None,
    ):
        super().__init__(parent)
        self._video_left = video_left
        self._video_right = video_right
        self._out_left = out_left
        self._out_right = out_right
        self._backend_name = backend_name
        # CameraPreprocess (masks + square ROI) per camera; None = raw frames.
        self._preprocess = {"left": preprocess_left, "right": preprocess_right}

    def _make_backend(self):
        if self._backend_name == "mediapipe":
            from app.pose2d.mediapipe_backend import MediaPipeBackend

            # IMAGE (stateless) mode for offline reconstruction: each frame is
            # analysed independently, which avoids MediaPipe's internal temporal
            # smoothing that blurs fast-movement keypoints.  Temporal coherence
            # is restored afterwards by the OneEuro filter in the 3D pipeline.
            return MediaPipeBackend(running_mode="image")
        elif self._backend_name == "rtmpose":
            from app.pose2d.rtmpose_backend import RTMPoseBackend

            return RTMPoseBackend()
        else:
            raise ValueError(f"Unknown backend: {self._backend_name!r}")

    def _run(self) -> Any:
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from app.capture.preprocess import describe_pose_input, to_full_sensor, translated
        from app.capture.sync_log import (
            invalid_frames,
            load_recording_info,
            load_sync_log,
            mask_invalid,
            sensor_roi,
        )
        from app.pose2d.pipeline import process_video, save_pose2d
        from app.pose2d.roi import preprocess_meta, wrap_backend

        # Gap-aware recordings mark placeholder frames (camera had no image);
        # their detections must not reach triangulation.
        sync_rows = load_sync_log(self._video_left, self._video_right)
        # Recordings made with a camera-side crop: images are smaller than the
        # sensor, so detections are shifted back to full-sensor pixels (the
        # calibration's coordinates) and full-sensor masks / ROI are shifted in.
        rec_info = load_recording_info(self._video_left, self._video_right)

        results: dict = {}

        # Shared progress state — protected by _lock so the combined value
        # is always consistent regardless of which thread updates it.
        _lock = threading.Lock()
        _pct: dict[str, int] = {"left": 0, "right": 0}

        def _process_one(label: str, vid: str, out: str) -> None:
            """Process one camera video in its own thread with its own backend."""
            preprocess = self._preprocess[label]
            crop = sensor_roi(rec_info, label)
            if crop is not None:
                self.progress.emit(0, f"[{label.upper()}] camera crop offset {crop[:2]} applied")
            elif rec_info is None:
                self.progress.emit(0, f"[{label.upper()}] no recording info (_sync.json) found")
            if crop is not None and preprocess is not None:
                preprocess = preprocess.shifted(-crop[0], -crop[1], crop[2], crop[3])
            info, warning = describe_pose_input(self._preprocess[label], preprocess, crop)
            self.progress.emit(0, f"[{label.upper()}] {info}")
            if warning:
                self.progress.emit(0, f"[{label.upper()}] WARNING: {warning}")
            backend = wrap_backend(self._make_backend(), preprocess)
            try:
                _last_milestone: list[int] = [-1]  # per-camera milestone tracker

                def _cb(pct: int, msg: str) -> None:
                    # Update this camera's progress and derive the combined
                    # average so the bar advances smoothly without jumps.
                    with _lock:
                        _pct[label] = pct
                        combined = (_pct["left"] + _pct["right"]) // 2
                    # Log only at 0 / 25 / 50 / 75 / 100% milestones to
                    # avoid flooding the log with per-frame messages.
                    log_msg = ""
                    milestone = (pct // 25) * 25
                    if milestone != _last_milestone[0]:
                        _last_milestone[0] = milestone
                        log_msg = f"[{label.upper()}] {pct}%  {msg}"
                    self.progress.emit(combined, log_msg)

                kps, conf, meta = process_video(
                    vid,
                    backend,
                    progress_cb=_cb,
                    cancel_check=self._check_cancelled,
                )
                if not self._cancelled:
                    if preprocess is not None and not preprocess.is_noop:
                        # what MediaPipe actually got, in full-sensor coords
                        used = preprocess
                        if crop is not None:
                            used = translated(preprocess, crop[0], crop[1])
                        meta["preprocess"] = preprocess_meta(used)
                    if crop is not None:
                        kps = to_full_sensor(kps, conf, (crop[0], crop[1]))
                        meta["sensor_roi"] = list(crop)
                        if rec_info.get("sensor_size"):
                            meta["image_size"] = list(rec_info["sensor_size"])
                    invalid = invalid_frames(sync_rows, label)
                    if invalid.size:
                        mask_invalid(conf, invalid)
                        meta["invalid_frames"] = invalid.tolist()
                    save_pose2d(kps, conf, meta, out)
                    results[label] = out
                    with _lock:
                        _pct[label] = 100
                        combined = (_pct["left"] + _pct["right"]) // 2
                    self.progress.emit(combined, f"[{label.upper()}] done")
            finally:
                backend.close()

        # Both cameras run concurrently.  Each reports its own 0-100% progress;
        # the combined average is emitted so the progress bar advances smoothly
        # and the log only shows milestone lines (not every frame).
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pose2d") as pool:
            fut_l = pool.submit(_process_one, "left", self._video_left, self._out_left)
            fut_r = pool.submit(_process_one, "right", self._video_right, self._out_right)
            # Collect results / re-raise the first exception from either thread.
            for fut in (fut_l, fut_r):
                fut.result()

        if self._cancelled:
            return None
        return results


#: Sidecar columns.  The first four are the original format (kept first so older
#: readers keep working); the rest carry the sync bookkeeping of each slot.
TIMESTAMP_COLUMNS = (
    "frame",
    "hw_left_ns",
    "hw_right_ns",
    "abs_delta_us",
    "frame_id_left",
    "frame_id_right",
    "t_left_ns",
    "t_right_ns",
    "valid_left",
    "valid_right",
)

#: Queue token telling a writer thread to store a black frame for a slot whose
#: image could not be queued (write backlog full) — keeps the video index-aligned.
_GAP = object()


def _csv_value(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


class CaptureWorker(_BaseWorker):
    """
    Live stereo capture worker.

    Streams frames from any BaseCapture source.
    Emits frame_ready for UI preview at a throttled rate (~15 fps).
    Recording to AVI can be toggled at runtime via begin_recording / end_recording.
    When recording stops (or the worker is cancelled while recording), recording_finished
    is emitted with the output file paths.

    Write architecture (parallel JPEG encoding, one file writer PER CAMERA)
    ----------------------------------------------------------------------
    The read thread never encodes: it copies each image and submits it to a
    shared JPEG encoder pool (``cv2.imencode``, which releases the GIL, so the
    pool scales with the cores).  Each camera has a writer thread that takes the
    encoded frames in order and appends them to an MJPEG AVI
    (:class:`app.capture.mjpeg_avi.MjpegAviWriter`).

    ``cv2.VideoWriter`` used to encode on the writer thread (~16 ms per
    1920×1200 frame even on a fast desktop): a laptop could not sustain 50 fps,
    the write queue filled after a few seconds and — because black gap frames
    also counted as queued — every later frame was black (field report, 2026-11).
    Now only *real* images count toward the backlog limit and a gap costs no
    encoding (one pre-encoded black JPEG), so a machine that is briefly too slow
    gets a few black frames and then records normally again.

    The per-frame timestamp sidecar is written by the capture (producer) thread
    itself — it is tiny (one CSV line) and keeps the recorded timestamps exactly
    in step with the frames actually enqueued for writing.

    Every slot the source delivers becomes exactly one video frame and one CSV row
    in both files — including slots where a camera lost the exposure (the source
    hands a black placeholder, ``valid_*=0``) and slots whose images could not be
    queued because the writers fell behind (a black frame is stored instead and
    the row is marked ``valid_left=valid_right=0``; ``gap_frames`` counts them
    live for the GUI).  Video frame *n* is therefore
    always frame period *n*, and gaps are explicit instead of silently shortening
    the clip.  A ``<prefix>_sync.json`` summary is written next to the CSV.

    On stop, the achieved fps is computed from the hardware timestamps and a
    loud warning is emitted if it falls short of nominal or any frame was
    dropped, so a time-compressed clip can never pass silently.
    """

    frame_ready = Signal(object)  # CaptureFrame
    recording_finished = Signal(str, str)  # left_path, right_path

    #: Per-camera limit of images waiting to be encoded / written.  At 50 fps this
    #: is ~1.8 s of headroom for transient I/O spikes.
    _WRITE_QUEUE_FRAMES = 90
    #: JPEG quality of recorded frames (85 ≈ the image error of the former
    #: cv2.VideoWriter MJPG output).
    JPEG_QUALITY = 85

    def __init__(self, source, parent=None):
        super().__init__(parent)
        self._source = source
        # Live recording health, read by the GUI thread (plain ints/floats).
        self.gap_frames = 0  # slots stored black because writing fell behind
        self.write_backlog = 0.0  # 0..1 of _WRITE_QUEUE_FRAMES
        # These are written by the main thread and read by the worker thread.
        # Plain bool/str assignments are atomic under the GIL.
        self._do_record: bool = False
        self._out_left: str = ""
        self._out_right: str = ""
        self._subject: dict | None = None

    def begin_recording(self, out_left: str, out_right: str, subject: dict | None = None) -> None:
        """Start writing; *subject* (name / id / notes) goes into ``_sync.json``."""
        self._out_left = out_left
        self._out_right = out_right
        self._subject = dict(subject) if subject else None
        self._do_record = True

    def end_recording(self) -> None:
        self._do_record = False

    @staticmethod
    def _timestamps_path(out_left: str, out_right: str) -> str:
        """Derive the sidecar CSV path (e.g. '…/session_timestamps.csv')."""
        from app.capture.recording_paths import timestamps_path

        return timestamps_path(out_left, out_right)

    @staticmethod
    def _sync_summary_path(out_left: str, out_right: str) -> str:
        """Derive the sync summary path (e.g. '…/session_sync.json')."""
        from app.capture.recording_paths import sync_summary_path

        return sync_summary_path(out_left, out_right)

    # ------------------------------------------------------------------
    # Per-camera writer thread
    # ------------------------------------------------------------------

    @staticmethod
    def _open_video_writer(out_path: str, fps: float, frame_w: int, frame_h: int):
        """Create the MJPEG AVI writer and FAIL LOUDLY if the file cannot be made.

        A broken recording must never look like a saved one.
        """
        from app.capture.mjpeg_avi import MjpegAviWriter

        try:
            return MjpegAviWriter(out_path, fps, frame_w, frame_h)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Could not open video writer for {out_path!r} "
                f"(check the output folder exists and is writable): {exc}"
            ) from exc

    @staticmethod
    def _encoder_threads() -> int:
        """JPEG encoder pool size: half the cores, 2..8 (both cameras share it)."""
        import os

        return max(2, min(8, (os.cpu_count() or 4) // 2))

    @staticmethod
    def _camera_writer(
        q: queue.Queue[Any],
        writer,
        errors: list,
        blank: bytes | None = None,
        done: list | None = None,
    ) -> None:
        """Drain *q* and append frames for ONE camera via an already-open writer.

        Items are, in frame order: a Future of JPEG bytes (from the encoder pool),
        JPEG bytes, or ``_GAP`` (stores *blank*); ``None`` is the stop sentinel.
        ``done[0]`` counts real images written (only this thread updates it; the
        producer reads it to measure the backlog).  On an error the queue keeps
        being drained (discarding frames) — a dead consumer would deadlock the
        producer's ``q.put(None)`` sentinel at stop time.
        """
        try:
            while True:
                item = q.get()
                if item is None:  # sentinel — flush and exit
                    break
                if item is _GAP:
                    writer.write_jpeg(blank)
                    continue
                writer.write_jpeg(item.result() if hasattr(item, "result") else item)
                if done is not None:
                    done[0] += 1
        except Exception as exc:
            errors.append(exc)
            while True:  # keep draining so stop can't deadlock
                if q.get() is None:
                    break
        finally:
            writer.close()

    # ------------------------------------------------------------------
    # Main capture loop
    # ------------------------------------------------------------------

    def _run(self) -> Any:
        import queue
        import threading

        self._source.start()

        was_recording = False
        frame_idx = 0
        rec_idx = 0
        dropped_frames = 0
        preview_stride = max(1, round(self._source.fps / 15))

        # Per-camera write state.
        q_l: queue.Queue[Any] | None = None
        q_r: queue.Queue[Any] | None = None
        thread_l: threading.Thread | None = None
        thread_r: threading.Thread | None = None
        errors_l: list = []
        errors_r: list = []
        pool: Any = None  # JPEG encoder pool shared by both cameras
        done_l: list = [0]  # real images written (writer threads update these)
        done_r: list = [0]
        sent = [0, 0]  # real images submitted per camera (this thread)
        last_gap_msg = [0]
        ts_fh: Any = None  # timestamp sidecar, owned by THIS (producer) thread
        rec_stats: dict = {}  # per-recording sync counters for <prefix>_sync.json
        first_hw_ns: int | None = None
        last_hw_ns: int | None = None

        def _start_writers(size_l: tuple[int, int], size_r: tuple[int, int]) -> None:
            # Each camera has its own frame size (camera crops may differ).
            nonlocal q_l, q_r, thread_l, thread_r, ts_fh, pool
            from concurrent.futures import ThreadPoolExecutor

            from app.capture.mjpeg_avi import encode_jpeg

            fps = self._source.fps
            # Open both writers HERE (producer thread) so a bad path aborts
            # recording with a visible error instead of a silently missing file.
            # The opened writers are handed to the threads.
            writer_l = self._open_video_writer(self._out_left, fps, size_l[1], size_l[0])
            try:
                writer_r = self._open_video_writer(self._out_right, fps, size_r[1], size_r[0])
            except Exception:
                writer_l.close()
                raise
            # Unbounded queues: the image limit is enforced by the producer
            # (backlog check below); tiny _GAP tokens and the stop sentinel must
            # always fit, so neither can block or be lost.
            q_l = queue.Queue()
            q_r = queue.Queue()
            errors_l.clear()
            errors_r.clear()
            done_l[0] = done_r[0] = 0
            sent[0] = sent[1] = 0
            pool = ThreadPoolExecutor(self._encoder_threads(), thread_name_prefix="capture-jpeg")
            # One black JPEG per camera, encoded once: a gap costs no encoding.
            blank_l = encode_jpeg(np.zeros((*size_l, 3), dtype=np.uint8), self.JPEG_QUALITY)
            blank_r = encode_jpeg(np.zeros((*size_r, 3), dtype=np.uint8), self.JPEG_QUALITY)
            thread_l = threading.Thread(
                target=self._camera_writer,
                args=(q_l, writer_l, errors_l, blank_l, done_l),
                name="capture-writer-left",
                daemon=True,
            )
            thread_r = threading.Thread(
                target=self._camera_writer,
                args=(q_r, writer_r, errors_r, blank_r, done_r),
                name="capture-writer-right",
                daemon=True,
            )
            thread_l.start()
            thread_r.start()
            ts_fh = open(
                self._timestamps_path(self._out_left, self._out_right),
                "w",
                encoding="utf-8",
                newline="",
            )
            ts_fh.write(",".join(TIMESTAMP_COLUMNS) + "\n")
            rec_stats.update(
                invalid_left=0, invalid_right=0, queue_full=0, clock="none", max_backlog=0
            )
            self.gap_frames = 0
            self.write_backlog = 0.0
            # Wall-clock anchor: frame times are perf_counter_ns; this pair maps
            # them to UTC so external sensors (Movesense) can be aligned later.
            from app.movesense.timesync import clock_pair

            pair = clock_pair()
            rec_stats.update(rec_start_perf_ns=pair.perf_ns, rec_start_unix_ns=pair.unix_ns)

        def _stop_writers() -> None:
            nonlocal q_l, q_r, thread_l, thread_r, ts_fh, pool
            for q in (q_l, q_r):
                if q is not None:
                    q.put(None)  # sentinel
            for th in (thread_l, thread_r):
                if th is not None:
                    th.join(timeout=30.0)
                    if th.is_alive():
                        self._progress(0, "WARNING: writer thread did not finish in 30 s")
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            if ts_fh is not None:
                ts_fh.close()
                _write_sync_summary()
            q_l = q_r = thread_l = thread_r = ts_fh = pool = None
            self.write_backlog = 0.0

        def _write_sync_summary() -> None:
            import json

            info = getattr(self._source, "sync_info", None)
            summary = {
                "fps": float(self._source.fps),
                "frames": rec_idx,
                "invalid_left": rec_stats.get("invalid_left", 0),
                "invalid_right": rec_stats.get("invalid_right", 0),
                "queue_full_slots": rec_stats.get("queue_full", 0),
                "write_backlog_max": rec_stats.get("max_backlog", 0),
                "write_backlog_limit": self._WRITE_QUEUE_FRAMES,
                "jpeg_quality": self.JPEG_QUALITY,
                "encoder_threads": self._encoder_threads(),
                "clock_alignment": rec_stats.get("clock", "none"),
                "source": type(self._source).__name__,
                "rec_start_perf_ns": rec_stats.get("rec_start_perf_ns"),
                "rec_start_unix_ns": rec_stats.get("rec_start_unix_ns"),
                **(info() if callable(info) else {}),
            }
            if self._subject:
                summary["subject"] = self._subject
            try:
                with open(
                    self._sync_summary_path(self._out_left, self._out_right),
                    "w",
                    encoding="utf-8",
                ) as fh:
                    json.dump(summary, fh, indent=2)
            except OSError as exc:
                self._progress(0, f"Could not write sync summary: {exc}")

        def _report_recording_quality() -> None:
            """Warn loudly if frames were dropped or the achieved fps fell short.

            A clip recorded below its nominal fps (because frames were dropped)
            is time-compressed: it plays too fast and every derived velocity /
            joint-angle rate is scaled wrong.  Surface that explicitly.
            """
            nominal = float(self._source.fps)
            achieved = 0.0
            if (
                first_hw_ns is not None
                and last_hw_ns is not None
                and last_hw_ns > first_hw_ns
                and rec_idx > 1
            ):
                achieved = (rec_idx - 1) / ((last_hw_ns - first_hw_ns) / 1e9)
            if dropped_frames or (achieved and nominal and achieved < 0.95 * nominal):
                msg = f"⚠ Recording quality: wrote {rec_idx} frames; {dropped_frames} dropped"
                if achieved:
                    msg += (
                        f"; achieved ~{achieved:.1f} fps vs {nominal:.0f} fps nominal. "
                        f"The clip is time-compressed — it will play too fast and "
                        f"its timing is unreliable for biomechanics."
                    )
                self._progress(0, msg)

        try:
            while not self._cancelled:
                frame = self._source.read()
                if frame is None:
                    break

                if frame_idx % preview_stride == 0:
                    self.frame_ready.emit(frame)

                # Transition: idle → recording
                if self._do_record and not was_recording:
                    dropped_frames = 0
                    rec_idx = 0
                    first_hw_ns = last_hw_ns = None
                    _start_writers(frame.frame_left.shape[:2], frame.frame_right.shape[:2])
                    was_recording = True

                # Transition: recording → idle
                if not self._do_record and was_recording:
                    _stop_writers()
                    was_recording = False
                    for errs in (errors_l, errors_r):
                        if errs:
                            self._progress(0, f"Write error: {errs[0]}")
                    _report_recording_quality()
                    self.recording_finished.emit(self._out_left, self._out_right)

                if was_recording and q_l is not None and q_r is not None:
                    # The capture thread only copies pixel data (the GUI may draw
                    # on the frame it is shown), submits it to the encoder pool and
                    # writes the tiny CSV row.  Both cameras are gated together so
                    # left/right frame indices stay aligned with the sidecar.
                    valid_l = bool(getattr(frame, "valid_left", True))
                    valid_r = bool(getattr(frame, "valid_right", True))
                    # Backlog = real images not yet written (gaps don't count:
                    # they cost nothing, so counting them would never let it drain).
                    backlog = max(sent[0] - done_l[0], sent[1] - done_r[0])
                    rec_stats["max_backlog"] = max(rec_stats.get("max_backlog", 0), backlog)
                    self.write_backlog = min(1.0, backlog / max(1, self._WRITE_QUEUE_FRAMES))
                    if backlog < self._WRITE_QUEUE_FRAMES:
                        from app.capture.mjpeg_avi import encode_jpeg

                        quality = self.JPEG_QUALITY
                        q_l.put_nowait(pool.submit(encode_jpeg, frame.frame_left.copy(), quality))
                        q_r.put_nowait(pool.submit(encode_jpeg, frame.frame_right.copy(), quality))
                        sent[0] += 1
                        sent[1] += 1
                    else:
                        # Writers fell behind: never stall the camera read (that
                        # would drop at the hardware buffer) and never skip the
                        # slot (that would shorten the clip) — store black frames
                        # and flag the row instead.
                        q_l.put_nowait(_GAP)
                        q_r.put_nowait(_GAP)
                        valid_l = valid_r = False
                        dropped_frames += 1
                        self.gap_frames += 1
                        rec_stats["queue_full"] = rec_stats.get("queue_full", 0) + 1
                        if rec_idx - last_gap_msg[0] >= self._source.fps or self.gap_frames == 1:
                            last_gap_msg[0] = rec_idx
                            self._progress(
                                0,
                                f"⚠ {self.gap_frames} black frame(s): the computer cannot "
                                "write the video fast enough",
                            )
                    rec_stats["invalid_left"] = rec_stats.get("invalid_left", 0) + (not valid_l)
                    rec_stats["invalid_right"] = rec_stats.get("invalid_right", 0) + (not valid_r)
                    rec_stats["clock"] = getattr(frame, "clock_alignment", "none")
                    tl = frame.hw_timestamp_left_ns
                    row = (
                        rec_idx,
                        tl,
                        frame.hw_timestamp_right_ns,
                        frame.hw_delta_us,
                        getattr(frame, "frame_id_left", None),
                        getattr(frame, "frame_id_right", None),
                        getattr(frame, "t_left_ns", None),
                        getattr(frame, "t_right_ns", None),
                        valid_l,
                        valid_r,
                    )
                    ts_fh.write(",".join(_csv_value(v) for v in row) + "\n")
                    if tl is not None:
                        if first_hw_ns is None:
                            first_hw_ns = tl
                        last_hw_ns = tl
                    rec_idx += 1

                frame_idx += 1
                self._progress(0, f"Frame {frame.frame_index}  {frame.timestamp:.1f} s")

        finally:
            already = was_recording
            _stop_writers()
            for errs in (errors_l, errors_r):
                if errs:
                    self._progress(0, f"Write error: {errs[0]}")
            if already:
                _report_recording_quality()
                self.recording_finished.emit(self._out_left, self._out_right)
            self._source.stop()

        return None


class LiveCalibWorker(_BaseWorker):
    """
    Run stereo calibration from frame pairs captured live from the cameras.

    Accepts the list of FrameSelection objects already collected in the UI,
    calls calibrate_stereo() directly (no video I/O), and saves calibration.yml.

    lens_model controls which distortion model is used:
        0 — Standard   (5 coefficients: k1 k2 p1 p2 k3)
        1 — Wide-angle  (8 coefficients: rational model, k1-k6)
        2 — Fisheye    (OpenCV fisheye θ-based model)
    """

    #: Lens model index → (label, intrinsics_flags, use_fisheye) — shared with
    #: the offline CalibWorker so both paths stay in lockstep.
    _LENS_MODELS = LENS_MODELS

    def __init__(
        self,
        selections: list,  # list[FrameSelection] — stereo pairs (extrinsics)
        img_size: tuple[int, int],
        board_cfg: dict,
        output_path: str,
        lens_model: int = 0,  # 0=standard, 1=wide-angle, 2=fisheye
        all_det_l: list | None = None,  # DetectionResult list — left intrinsics pool
        all_det_r: list | None = None,  # DetectionResult list — right intrinsics pool
        intrinsics_path=None,  # file path or ("library", serial_l, serial_r) → extrinsics only
        camera_serials: dict | None = None,  # {"left": serial, "right": serial}
        pool_serials: dict | None = None,  # calibrate + add frames to the camera library
        parent=None,
    ):
        super().__init__(parent)
        self._camera_serials = camera_serials
        self._pool_serials = pool_serials
        self._selections = selections
        self._img_size = img_size
        self._board_cfg = board_cfg
        self._output_path = output_path
        self._lens_model = lens_model
        self._all_det_l = all_det_l
        self._all_det_r = all_det_r
        self._intrinsics_path = intrinsics_path

    def _run(self) -> Any:
        from app.calib.stereo import calibrate_stereo, calibrate_stereo_fisheye, save_calibration

        label, intrinsics_flags, use_fisheye = self._LENS_MODELS[self._lens_model]

        fixed_intrinsics = _load_fixed_intrinsics(self._intrinsics_path)
        if fixed_intrinsics is not None:
            from app.calib.intrinsics import check_compatible

            check_compatible(fixed_intrinsics, self._img_size, label)

        det_l, det_r = self._all_det_l, self._all_det_r
        pool_tags = None
        if self._pool_serials and fixed_intrinsics is None:
            # Solve each camera's intrinsics from this session + its library pool.
            from app.calib.intrinsics import pooled_detections

            det_l, det_r, pool_tags = pooled_detections(
                self._pool_serials, list(det_l or []), list(det_r or []), self._img_size, label
            )
            self._progress(
                2,
                f"Intrinsics from {len(det_l)} left / {len(det_r)} right frames "
                "(this session + camera library pool)",
            )

        if use_fisheye:
            calib = calibrate_stereo_fisheye(
                self._selections,
                self._img_size,
                progress_cb=self._progress,
                cancel_check=self._check_cancelled,
                all_det_l=det_l,
                all_det_r=det_r,
                fixed_intrinsics=fixed_intrinsics,
            )
        else:
            calib = calibrate_stereo(
                self._selections,
                self._img_size,
                intrinsics_flags=intrinsics_flags,
                progress_cb=self._progress,
                cancel_check=self._check_cancelled,
                all_det_l=det_l,
                all_det_r=det_r,
                fixed_intrinsics=fixed_intrinsics,
            )
        if self._cancelled:
            return None
        if fixed_intrinsics is not None:
            calib["intrinsics_source"] = fixed_intrinsics["source"]
        if self._camera_serials:
            calib["camera_serials"] = dict(self._camera_serials)
        if pool_tags is not None:
            from app.calib.intrinsics import store_pools_and_intrinsics

            calib.setdefault("lens_model", "standard")
            store_pools_and_intrinsics(
                self._pool_serials,
                det_l,
                det_r,
                pool_tags,
                self._img_size,
                label,
                calib,
                self._board_cfg,
            )

        save_calibration(calib, self._board_cfg, self._output_path)
        return self._output_path


class OriginWorker(_BaseWorker):
    """Set the floor world frame from recorded video (offline 'Set coordinate system').

    Reads *n_frames* frame pairs (every *stride*-th frame) starting at *start_s*,
    runs the same estimator as the live Capture tab
    (``app.calib.coordinate_system.estimate_world_frame``) and patches the world
    frame into *calib_path*.  *board_cfg* is the floor board; ``None`` uses the
    calibration's own board.

    finished emits ``{"wf", "detail", "nodetect", "error", "preview"}`` where
    *preview* is an annotated (left, right) BGR pair (``None`` without a result).
    """

    def __init__(
        self,
        video_left: str,
        video_right: str,
        calib_path: str,
        board_cfg: dict | None = None,
        start_s: float = 0.0,
        n_frames: int = 15,
        stride: int = 2,
        masks_left: tuple | list = (),
        masks_right: tuple | list = (),
        parent=None,
    ):
        super().__init__(parent)
        self._video_left = video_left
        self._video_right = video_right
        self._calib_path = calib_path
        self._board_cfg = board_cfg
        self._start_s = max(0.0, float(start_s))
        self._n_frames = max(1, int(n_frames))
        self._stride = max(1, int(stride))
        self._masks_left = tuple(masks_left)
        self._masks_right = tuple(masks_right)

    def _read_pairs(self) -> list:
        from app.capture.preprocess import apply_masks

        caps = [_cv2.VideoCapture(self._video_left), _cv2.VideoCapture(self._video_right)]
        try:
            for cap, path in zip(caps, (self._video_left, self._video_right)):
                if not cap.isOpened():
                    raise FileNotFoundError(f"Cannot open video: {path!r}")
                fps = cap.get(_cv2.CAP_PROP_FPS) or 30.0
                cap.set(_cv2.CAP_PROP_POS_FRAMES, int(round(self._start_s * fps)))
            pairs = []
            idx = 0
            while len(pairs) < self._n_frames and not self._cancelled:
                ok_l, fl = caps[0].read()
                ok_r, fr = caps[1].read()
                if not (ok_l and ok_r):
                    break
                if idx % self._stride == 0:
                    pairs.append(
                        (apply_masks(fl, self._masks_left), apply_masks(fr, self._masks_right))
                    )
                idx += 1
        finally:
            for cap in caps:
                cap.release()
        if not pairs:
            raise RuntimeError(
                f"No frames could be read from {self._start_s:.1f} s onwards — "
                "check the start time is within both videos."
            )
        return pairs

    def _run(self) -> Any:
        from app.calib.board import make_detector
        from app.calib.coordinate_system import (
            board_squares,
            draw_axes,
            estimate_world_frame,
            project_world_axes,
        )
        from app.calib.stereo import load_calibration, update_world_frame

        calib = load_calibration(self._calib_path)
        board = self._board_cfg or calib.get("board_cfg") or {}
        if not board:
            raise ValueError("No board configured for the origin.")
        detector = make_detector(board)
        sx, sy, ss = board_squares(board)

        self._progress(10, f"Reading {self._n_frames} frame pairs from {self._start_s:.1f} s…")
        pairs = self._read_pairs()
        if self._cancelled:
            return None

        self._progress(40, "Estimating the floor board pose…")
        res = estimate_world_frame(
            detector, pairs, calib, sx, sy, ss, calib.get("lens_model") == "fisheye"
        )
        res["preview"] = None
        wf = res.get("wf")
        if wf is not None and not self._cancelled:
            wf = {**wf, "board_cfg": board}
            update_world_frame(self._calib_path, wf)
            res["wf"] = wf
            px_l, px_r = project_world_axes(wf, calib)
            fl, fr = pairs[0]
            res["preview"] = (draw_axes(fl.copy(), px_l), draw_axes(fr.copy(), px_r))
        self._progress(100, "Done")
        return res


class Recon3DWorker(_BaseWorker):
    """Run 3D reconstruction in a background thread."""

    def __init__(
        self,
        calib_path: str,
        pose2d_left: str,
        pose2d_right: str,
        output_path: str,
        min_conf: float = 0.3,
        max_reproj_err: float = 20.0,
        min_cutoff: float = 1.0,
        beta: float = 0.5,
        d_cutoff: float = 1.0,
        no_smooth: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._calib = calib_path
        self._left = pose2d_left
        self._right = pose2d_right
        self._out = output_path
        self._min_conf = min_conf
        self._max_reproj_err = max_reproj_err
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._no_smooth = no_smooth

    def _run(self) -> Any:
        from app.recon3d.pipeline import reconstruct3d

        return reconstruct3d(
            calib_path=self._calib,
            pose2d_left_path=self._left,
            pose2d_right_path=self._right,
            output_path=self._out,
            min_conf=self._min_conf,
            max_reproj_err=self._max_reproj_err,
            min_cutoff=self._min_cutoff,
            beta=self._beta,
            d_cutoff=self._d_cutoff,
            no_smooth=self._no_smooth,
            progress_cb=self._progress,
            cancel_check=self._check_cancelled,
        )
