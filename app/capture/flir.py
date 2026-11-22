"""
FLIR camera capture via PySpin (Spinnaker SDK).

This module is imported only if PySpin is available.
If the FLIR SDK is not installed, the import will fail gracefully and
SimulatorCapture remains available (see app/capture/__init__.py).

Install notes:
- Download Spinnaker SDK from FLIR's website.
- Install the Python PySpin wheel matching your Python version.

Hardware sync wiring (BlackflyS 6-pin GPIO):
  Signal : Primary pin 4 (white, Line 1 OPTOOUT) → Secondary pin 1 (green, Line 3 GPI)
  Ground : Primary pin 5 (blue,  OPTO_GND)        → Secondary pin 6 (brown, GND)
  Pull-up: 10 kΩ resistor — Primary pin 3 (red, 3.3 V) → Primary pin 4 + Secondary pin 1

  The primary outputs ExposureActive on Line 1; Line 2 supplies the 3.3 V
  pull-up voltage.  The secondary triggers on the rising edge of Line 3.
  Start secondary acquisition before primary so no pulses are missed.
"""

from __future__ import annotations

import logging
import time
from collections import deque

import numpy as np

from app.logfiles import file_logger

from .base import BaseCapture, CaptureFrame

# File-based logger so crashes leave a trace even when the process is killed.
# Only app.capture.* goes there (not the root logger: OpenGL / matplotlib DEBUG
# output used to flood the file).
_log_path = file_logger("app.capture", "flir.log")
_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level sync helpers — call after cam.Init(), before BeginAcquisition
# ---------------------------------------------------------------------------


def _lock_image_processing(cam, gain_db: float = 0.0, label: str = "?") -> None:
    """Pin photometric settings so both stereo cameras produce comparable images.

    Without this, each FLIR independently auto-adjusts gain, white-balance,
    sharpening, AND retains whatever PixelFormat / Gamma / BlackLevel /
    AdcBitDepth a previous SpinView session left behind → the two cameras
    end up visibly different in brightness, saturation, and edge crispness
    even when ExposureTime and Gain are matched.

    Settings locked, in order of impact on inter-camera consistency:

      • PixelFormat   — force BayerRG8 on both cameras so the demosaicing
                         path in _acquire() is identical.  If the cameras
                         report different formats, one image runs through
                         PySpin's HQ_LINEAR demosaic and the other through
                         OpenCV's, which produce visibly different colour
                         and brightness.
      • AdcBitDepth   — 12-bit on both.  A previous SpinView session can
                         leave one camera at 10-bit and the other at 12-bit,
                         which scales differently into the 8-bit output and
                         shows up as a ~2× brightness mismatch.
      • Gain          — disable GainAuto, set the same dB on both cameras.
      • BlackLevel    — set to 0 on both.  A non-zero pedestal from a
                         previous session adds a digital brightness offset
                         that exposure can't compensate for.
      • Gamma         — enable on both with the same value (0.8 ≈ sRGB).
                         Without this, one camera may have GammaEnable=False
                         (linear, dim mids) and the other GammaEnable=True
                         (curved, bright mids) → looks like an exposure
                         mismatch but isn't.
      • Whitebal      — BalanceWhiteAuto_Continuous on both.  Stereo pair
                         sees the same scene → they converge to similar
                         ratios.  More reliable than _Once and avoids the
                         green cast from forcing 1.0/1.0 ratios.
      • Sharpening    — off on both; in-sensor sharpening differs between
                         units and smears sub-pixel calibration corners.

    Read-back values are logged so a brightness mismatch in the preview can
    be diagnosed by diffing the two cameras' log entries.

    All node operations are wrapped in try/except: node availability varies
    across FLIR model families.
    """
    import PySpin

    def _try(name: str, fn):
        try:
            fn()
            _log.debug("photometric[%s]: %s OK", label, name)
        except Exception as exc:
            _log.debug("photometric[%s]: %s not settable (%s)", label, name, exc)

    # --- PixelFormat: force identical Bayer format on both cameras ----------
    _try("PixelFormat BayerRG8", lambda: cam.PixelFormat.SetValue(PySpin.PixelFormat_BayerRG8))

    # --- AdcBitDepth: same on both (12-bit if supported) --------------------
    _try("AdcBitDepth Bit12", lambda: cam.AdcBitDepth.SetValue(PySpin.AdcBitDepth_Bit12))

    # --- Gain: disable auto, set fixed value (same on both cameras) ----------
    _try("GainAuto Off", lambda: cam.GainAuto.SetValue(PySpin.GainAuto_Off))
    _try(f"Gain {gain_db} dB", lambda: cam.Gain.SetValue(float(gain_db)))

    # --- BlackLevel: zero pedestal on both ----------------------------------
    _try(
        "BlackLevelSelector All",
        lambda: cam.BlackLevelSelector.SetValue(PySpin.BlackLevelSelector_All),
    )
    _try("BlackLevel 0.0", lambda: cam.BlackLevel.SetValue(0.0))

    # --- Gamma: enable, identical value on both -----------------------------
    _try("GammaEnable True", lambda: cam.GammaEnable.SetValue(True))
    _try("Gamma 0.8", lambda: cam.Gamma.SetValue(0.8))

    # --- Colour correction matrix: try to disable, best-effort -------------
    # ColorTransformationEnable is the prime suspect when "right looks
    # oversaturated/unnatural" but exposure/gain/gamma are matched: a
    # previous SpinView session can leave CCM enabled on one camera and
    # disabled on the other, and it's frequently *not writable* on the
    # already-enabled camera (AccessException -2006).  Belt-and-suspenders:
    # we still attempt to disable it AND we bypass PySpin's img.Convert()
    # in _acquire() so the CCM state cannot affect the displayed image
    # regardless of whether this write succeeds.
    _try("ColorTransformationEnable False", lambda: cam.ColorTransformationEnable.SetValue(False))

    # --- Saturation / Hue: identical digital values if exposed -------------
    _try("Saturation 1.0", lambda: cam.Saturation.SetValue(1.0))
    _try("Hue 0.0", lambda: cam.Hue.SetValue(0.0))

    # --- ISP master enable: keep ON; off would bypass demosaic entirely ----
    _try("IspEnable True", lambda: cam.IspEnable.SetValue(True))

    # --- White balance: per-camera auto-converge, then freeze --------------
    # KEY INSIGHT: forcing IDENTICAL BalanceRatio on both cameras does NOT
    # make them look the same — it makes them look DIFFERENT.  White balance
    # exists to compensate each sensor's individual spectral response; two
    # nominally identical Sony sensors still differ slightly in colour-filter
    # transmission and per-channel gain.  Applying the same multipliers to two
    # different raw responses guarantees a residual colour-tone mismatch.
    #
    # The correct approach is to let EACH camera converge its OWN ratios
    # (individually neutralising its sensor) and then lock them.  We start
    # Continuous here; _warmup_white_balance() (called after BeginAcquisition)
    # lets it settle for a fixed number of frames and then switches it to Off,
    # freezing each camera's converged ratios so they don't drift mid-session.
    _try(
        "BalanceWhiteAuto Continuous",
        lambda: cam.BalanceWhiteAuto.SetValue(PySpin.BalanceWhiteAuto_Continuous),
    )

    # --- Sharpening: try to disable; node is often read-only on BlackflyS ---
    # SharpeningEnable is frequently locked unless SharpeningAvailable is True
    # AND ISP is enabled.  PySpin builds without SharpeningAuto_Off skip that
    # one entirely.
    _try("SharpeningEnable False", lambda: cam.SharpeningEnable.SetValue(False))
    if hasattr(PySpin, "SharpeningAuto_Off"):
        _try("SharpeningAuto Off", lambda: cam.SharpeningAuto.SetValue(PySpin.SharpeningAuto_Off))

    # --- LUT: disable (per-camera luminance LUT from a previous SpinView
    #     session is a classic cause of "one camera permanently darker") -----
    _try("LUTEnable False", lambda: cam.LUTEnable.SetValue(False))

    # --- ExposureMode: Timed (not TriggerWidth) -----------------------------
    _try("ExposureMode Timed", lambda: cam.ExposureMode.SetValue(PySpin.ExposureMode_Timed))

    # --- Defect-pixel correction: enabled and same on both ------------------
    _try("DefectCorrectStaticEnable True", lambda: cam.DefectCorrectStaticEnable.SetValue(True))

    # --- Binning / decimation: 1× on both (any difference is a 2-4× scale) --
    _try("BinningHorizontal 1", lambda: cam.BinningHorizontal.SetValue(1))
    _try("BinningVertical 1", lambda: cam.BinningVertical.SetValue(1))
    _try("DecimationHorizontal 1", lambda: cam.DecimationHorizontal.SetValue(1))
    _try("DecimationVertical 1", lambda: cam.DecimationVertical.SetValue(1))

    # --- Full-sensor ROI on both cameras ------------------------------------
    # A previous SpinView session can leave one camera with a cropped ROI
    # (e.g. Width=960/Height=600 instead of full 1920×1200), which makes its
    # preview look "zoomed in" relative to its stereo partner.  Force both
    # cameras to the sensor's max resolution.
    #
    # Order matters: OffsetX/Y must go to 0 BEFORE Width/Height can expand
    # back to max — otherwise SetValue clips silently against the existing
    # offset+size constraint.
    _try("OffsetX 0", lambda: cam.OffsetX.SetValue(0))
    _try("OffsetY 0", lambda: cam.OffsetY.SetValue(0))
    try:
        max_w = cam.WidthMax.GetValue()
        max_h = cam.HeightMax.GetValue()
        _try(f"Width {max_w}", lambda: cam.Width.SetValue(max_w))
        _try(f"Height {max_h}", lambda: cam.Height.SetValue(max_h))
    except Exception as exc:
        _log.debug("photometric[%s]: WidthMax/HeightMax unavailable (%s)", label, exc)


def _set_newest_only_buffer(cam, label: str = "?") -> None:
    """Configure the transport-layer stream buffer to deliver only the latest frame.

    Default mode is OldestFirst (FIFO).  In a stereo pair, if one camera's
    host-side reads are momentarily slow, its FIFO buffer accumulates frames
    while the other camera's stays empty — every subsequent GetNextImage()
    on the slow side then returns a stale frame from the back of the queue.
    The result: hardware exposures are synchronized to microseconds, but the
    two delivered frames are visually several hundred milliseconds apart.

    NewestOnly tells the SDK to always hand us the most recent frame and
    discard older queued ones, so the two streams cannot drift out of phase
    at the buffer-delivery level no matter what the host does.

    The buffer handling mode lives on the TLStream (Transport Layer Stream)
    nodemap, NOT the main camera nodemap, so access goes through
    GetTLStreamNodeMap() rather than the cam.* attribute shortcut.
    """
    _set_stream_buffer(cam, "NewestOnly", label=label)


#: Host-side frames buffered per camera with OldestFirst (≈1–3 s at 20–60 fps).
#: Each buffer holds one raw frame (~2.3 MB at 1920×1200 Bayer8).
STREAM_BUFFER_COUNT = 60


def _snap(value: int, node) -> int:
    """Snap *value* down to the node's increment grid and clamp to [min, max]."""
    lo, hi, inc = int(node.GetMin()), int(node.GetMax()), max(1, int(node.GetInc()))
    value = max(lo, min(int(value), hi))
    return lo + ((value - lo) // inc) * inc


def _apply_sensor_roi(
    cam, roi: tuple[int, int, int, int] | None, label: str = "?"
) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    """Crop the sensor readout to *roi* = (x, y, w, h) in full-sensor pixels.

    Returns ``(applied_roi, (sensor_w, sensor_h))``.  The applied ROI is snapped to
    the camera's increments (often 4–16 px), so it can differ slightly from the
    request; callers must use the returned value.  ``roi=None`` (or any failure)
    leaves the full sensor.  Size is set before the offsets: an offset is only
    valid for the current size.
    """
    try:
        max_w, max_h = int(cam.WidthMax.GetValue()), int(cam.HeightMax.GetValue())
    except Exception as exc:
        _log.warning("roi[%s]: sensor size unavailable (%s) — no ROI", label, exc)
        return (0, 0, 0, 0), (0, 0)
    full = (0, 0, max_w, max_h)
    if roi is None:
        return full, (max_w, max_h)
    x, y, w, h = (int(v) for v in roi)
    try:
        cam.OffsetX.SetValue(0)
        cam.OffsetY.SetValue(0)
        from .preprocess import MEDIAPIPE_MIN_PX

        w_s = _snap(min(max(w, MEDIAPIPE_MIN_PX), max_w), cam.Width)
        h_s = _snap(min(max(h, MEDIAPIPE_MIN_PX), max_h), cam.Height)
        # snapping rounds down — step back up if that crossed the minimum
        while w_s < min(MEDIAPIPE_MIN_PX, max_w):
            w_s += max(1, int(cam.Width.GetInc()))
        while h_s < min(MEDIAPIPE_MIN_PX, max_h):
            h_s += max(1, int(cam.Height.GetInc()))
        cam.Width.SetValue(w_s)
        cam.Height.SetValue(h_s)
        x_s = _snap(min(max(0, x), max_w - w_s), cam.OffsetX)
        y_s = _snap(min(max(0, y), max_h - h_s), cam.OffsetY)
        cam.OffsetX.SetValue(x_s)
        cam.OffsetY.SetValue(y_s)
    except Exception as exc:
        _log.warning("roi[%s]: could not apply %s (%s) — using full sensor", label, roi, exc)
        try:
            cam.OffsetX.SetValue(0)
            cam.OffsetY.SetValue(0)
            cam.Width.SetValue(max_w)
            cam.Height.SetValue(max_h)
        except Exception:
            pass
        return full, (max_w, max_h)
    applied = (x_s, y_s, w_s, h_s)
    _log.info(
        "roi[%s]: requested %s → applied %s (sensor %dx%d)", label, roi, applied, max_w, max_h
    )
    return applied, (max_w, max_h)


def _set_stream_buffer(
    cam, mode: str = "OldestFirst", count: int = STREAM_BUFFER_COUNT, label: str = "?"
) -> str | None:
    """Set the TLStream buffer handling mode (and manual buffer count).

    ``OldestFirst`` (FIFO) delivers every frame the camera produced; it is only safe
    together with timestamp pairing (``app.capture.sync.StereoPairer``) — with
    arrival-order pairing a lagging FIFO desynchronises the pair, which is why the
    old code used ``NewestOnly`` (and silently lost frames instead).
    Returns the mode actually set, or None if the node is not writable.
    """
    import PySpin

    try:
        s_nodemap = cam.GetTLStreamNodeMap()
        node = PySpin.CEnumerationPtr(s_nodemap.GetNode("StreamBufferHandlingMode"))
        if not PySpin.IsAvailable(node) or not PySpin.IsWritable(node):
            _log.debug("buffer[%s]: StreamBufferHandlingMode not writable", label)
            return None
        entry = node.GetEntryByName(mode)
        if not PySpin.IsAvailable(entry) or not PySpin.IsReadable(entry):
            _log.debug("buffer[%s]: %s entry not available", label, mode)
            return None
        node.SetIntValue(entry.GetValue())
        if mode != "NewestOnly":
            cmode = PySpin.CEnumerationPtr(s_nodemap.GetNode("StreamBufferCountMode"))
            manual = cmode.GetEntryByName("Manual") if PySpin.IsAvailable(cmode) else None
            if manual is not None and PySpin.IsWritable(cmode) and PySpin.IsReadable(manual):
                cmode.SetIntValue(manual.GetValue())
            cnt = PySpin.CIntegerPtr(s_nodemap.GetNode("StreamBufferCountManual"))
            if PySpin.IsAvailable(cnt) and PySpin.IsWritable(cnt):
                cnt.SetValue(int(max(cnt.GetMin(), min(count, cnt.GetMax()))))
        _log.info(
            "buffer[%s]: StreamBufferHandlingMode = %s", label, node.GetCurrentEntry().GetSymbolic()
        )
        return mode
    except Exception as exc:
        _log.debug("buffer[%s]: failed to set %s (%s)", label, mode, exc)
        return None


def _enable_chunk_data(cam, label: str = "?") -> bool:
    """Embed FrameID + Timestamp in every image (chunk data).  True if FrameID is on.

    The FrameID is the camera's own exposure counter — on a hardware-triggered
    secondary it counts received triggers — so gaps identify exactly which
    exposure a camera lost.  Must be set before BeginAcquisition.
    """
    import PySpin

    try:
        nodemap = cam.GetNodeMap()
        active = PySpin.CBooleanPtr(nodemap.GetNode("ChunkModeActive"))
        selector = PySpin.CEnumerationPtr(nodemap.GetNode("ChunkSelector"))
        enable = PySpin.CBooleanPtr(nodemap.GetNode("ChunkEnable"))
        if not PySpin.IsAvailable(active) or not PySpin.IsWritable(active):
            _log.debug("chunk[%s]: ChunkModeActive not writable", label)
            return False
        active.SetValue(True)
        frame_id_on = False
        for name in ("FrameID", "Timestamp"):
            entry = selector.GetEntryByName(name)
            if entry is None or not PySpin.IsAvailable(entry) or not PySpin.IsReadable(entry):
                continue
            selector.SetIntValue(entry.GetValue())
            if PySpin.IsWritable(enable):
                enable.SetValue(True)
                frame_id_on = frame_id_on or name == "FrameID"
        _log.info("chunk[%s]: FrameID chunk %s", label, "on" if frame_id_on else "unavailable")
        return frame_id_on
    except Exception as exc:
        _log.debug("chunk[%s]: chunk data unavailable (%s)", label, exc)
        return False


def _latch_clock_offset(cam, label: str = "?") -> int | None:
    """Offset (ns) that maps this camera's timestamp clock onto the host clock.

    Latches the camera clock (``TimestampLatch`` → ``TimestampLatchValue``) between
    two ``time.perf_counter_ns()`` reads; ``host = camera + offset``.  The USB
    round-trip bounds the error (typically well under a millisecond), far below
    half a frame period — enough to pair frames across cameras.  None if the
    camera has no latch nodes.
    """
    import time

    import PySpin

    try:
        nodemap = cam.GetNodeMap()
        cmd = PySpin.CCommandPtr(nodemap.GetNode("TimestampLatch"))
        val = PySpin.CIntegerPtr(nodemap.GetNode("TimestampLatchValue"))
        if not (PySpin.IsAvailable(cmd) and PySpin.IsWritable(cmd)):
            return None
        if not (PySpin.IsAvailable(val) and PySpin.IsReadable(val)):
            return None
        t0 = time.perf_counter_ns()
        cmd.Execute()
        t1 = time.perf_counter_ns()
        return (t0 + t1) // 2 - int(val.GetValue())
    except Exception as exc:
        _log.debug("clock[%s]: timestamp latch failed (%s)", label, exc)
        return None


def _configure_freerun(
    cam, fps: float, exposure_us: float, gain_db: float = 10.0, label: str = "?"
) -> None:
    """Free-running continuous acquisition; no hardware trigger."""
    import PySpin

    _log.debug("freerun: TriggerMode Off")
    cam.TriggerMode.SetValue(PySpin.TriggerMode_Off)
    _log.debug("freerun: AcquisitionMode Continuous")
    cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)
    _log.debug("freerun: FrameRateEnable")
    cam.AcquisitionFrameRateEnable.SetValue(True)
    _log.debug("freerun: FrameRate %s", fps)
    cam.AcquisitionFrameRate.SetValue(fps)
    _log.debug("freerun: ExposureAuto Off")
    cam.ExposureAuto.SetValue(PySpin.ExposureAuto_Off)
    _log.debug("freerun: ExposureTime %s", exposure_us)
    cam.ExposureTime.SetValue(exposure_us)
    _lock_image_processing(cam, gain_db=gain_db, label=label)
    _log.debug("freerun: done")


def _configure_primary(
    cam, fps: float, exposure_us: float, gain_db: float = 10.0, label: str = "primary"
) -> None:
    """
    Primary camera (BlackflyS): free-runs at *fps* and outputs ExposureActive
    on Line 1 (pin 4, white wire — the opto-isolated output) to trigger the
    secondary camera on every frame.

    BlackflyS GPIO wiring:
      Pin 4 white  = Line 1  OPTOOUT  opto-isolated output  ← strobe signal
      Pin 3 red    = Line 2  3.3 V    power rail             ← pull-up supply
      Pin 5 blue             OPTO_GND  opto-isolated ground
      Pin 1 green  = Line 3  GPI      non-isolated input     ← secondary input

    Line 1 IS switchable (LineMode can be set to Output).
    Line 2 is only a 3.3 V power rail (V3_3Enable) — it is NOT a signal line
    and must NOT be used as LineSource.
    """
    import PySpin

    _log.debug("primary: TriggerMode Off")
    cam.TriggerMode.SetValue(PySpin.TriggerMode_Off)
    _log.debug("primary: AcquisitionMode Continuous")
    cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)
    _log.debug("primary: FrameRateEnable")
    cam.AcquisitionFrameRateEnable.SetValue(True)
    _log.debug("primary: FrameRate %s", fps)
    cam.AcquisitionFrameRate.SetValue(fps)
    _log.debug("primary: ExposureAuto Off")
    cam.ExposureAuto.SetValue(PySpin.ExposureAuto_Off)
    _log.debug("primary: ExposureTime %s", exposure_us)
    cam.ExposureTime.SetValue(exposure_us)
    _lock_image_processing(cam, gain_db=gain_db, label=label)

    # Line 1 (pin 4, white) — opto-isolated output — set as strobe
    _log.debug("primary: LineSelector Line1")
    cam.LineSelector.SetValue(PySpin.LineSelector_Line1)
    _log.debug("primary: LineMode Output")
    cam.LineMode.SetValue(PySpin.LineMode_Output)
    _log.debug("primary: LineSource ExposureActive")
    cam.LineSource.SetValue(PySpin.LineSource_ExposureActive)

    # Line 2 (pin 3, red) — enable 3.3 V rail for the pull-up resistor circuit
    _log.debug("primary: LineSelector Line2 for V3_3Enable")
    cam.LineSelector.SetValue(PySpin.LineSelector_Line2)
    _log.debug("primary: V3_3Enable True")
    cam.V3_3Enable.SetValue(True)
    _log.debug("primary: done")


def _configure_secondary(
    cam, exposure_us: float, gain_db: float = 10.0, label: str = "secondary"
) -> None:
    """
    Secondary camera: waits for a rising-edge hardware trigger on Line 3.
    TriggerOverlap_ReadOut keeps throughput high by accepting a new trigger
    while the sensor is still reading out.

    Important: the internal frame-rate limiter must be DISABLED so that the
    trigger rate — not the camera's own oscillator — controls acquisition speed.
    A previous SpinView session may have left AcquisitionFrameRateEnable=True
    with a low value, causing the secondary to skip triggers and appear one
    frame behind the primary.
    """
    import PySpin

    _log.debug("secondary: TriggerSelector FrameStart")
    cam.TriggerSelector.SetValue(PySpin.TriggerSelector_FrameStart)
    _log.debug("secondary: TriggerSource Line3")
    cam.TriggerSource.SetValue(PySpin.TriggerSource_Line3)
    _log.debug("secondary: TriggerActivation RisingEdge")
    cam.TriggerActivation.SetValue(PySpin.TriggerActivation_RisingEdge)
    _log.debug("secondary: TriggerOverlap ReadOut")
    cam.TriggerOverlap.SetValue(PySpin.TriggerOverlap_ReadOut)
    _log.debug("secondary: TriggerMode On")
    cam.TriggerMode.SetValue(PySpin.TriggerMode_On)
    _log.debug("secondary: AcquisitionMode Continuous")
    cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)
    # Disable internal frame-rate limiter — trigger controls the rate.
    _log.debug("secondary: AcquisitionFrameRateEnable False")
    cam.AcquisitionFrameRateEnable.SetValue(False)
    _log.debug("secondary: ExposureAuto Off")
    cam.ExposureAuto.SetValue(PySpin.ExposureAuto_Off)
    _log.debug("secondary: ExposureTime %s", exposure_us)
    cam.ExposureTime.SetValue(exposure_us)
    _lock_image_processing(cam, gain_db=gain_db, label=label)
    # Reset any trigger delay left by a previous SpinView session.
    try:
        _log.debug("secondary: TriggerDelay 0")
        cam.TriggerDelay.SetValue(0.0)
    except Exception as exc:
        _log.debug("secondary: TriggerDelay not available (%s)", exc)
    _log.debug("secondary: done")


def list_camera_serials() -> list[str]:
    """Return serial numbers of all connected FLIR cameras. Raises ImportError if PySpin missing."""
    import PySpin

    system = PySpin.System.GetInstance()
    cam_list = system.GetCameras()
    serials: list[str] = []
    for i in range(cam_list.GetSize()):
        cam = cam_list.GetByIndex(i)
        cam.Init()
        serials.append(cam.DeviceSerialNumber.GetValue())
        cam.DeInit()
        del cam
    cam_list.Clear()
    system.ReleaseInstance()
    return serials


# ---------------------------------------------------------------------------
# FlirCapture
# ---------------------------------------------------------------------------


class _WarmupNoFrames(Exception):
    """Internal: a camera produced no frames during warmup (carries its label).

    Raised from inside the warmup loop and caught in start() so the System is
    released only after the warmup frame (and its live camera refs) has unwound.
    """

    def __init__(self, label: str):
        super().__init__(label)
        self.label = label


class FlirCapture(BaseCapture):
    """
    Live stereo capture from two FLIR cameras using the PySpin (Spinnaker) SDK.

    Cameras are identified by serial number or by index (0 and 1 if serials not given).

    sync=True wires hardware trigger synchronization:
      - Primary camera free-runs and pulses Line 2 on every exposure.
      - Secondary camera triggers on the rising edge of Line 3.
      - Secondary acquisition is started before primary so no frames are missed.
      - Requires the GPIO cable to be connected (Line 2 → Line 3).

    sync=False: both cameras free-run independently (software sync only).
    primary: "left" or "right" — which camera acts as the trigger source.
    """

    # Warmup bails out after this many back-to-back grab timeouts on one camera
    # (× the 1 s GetNextImage timeout → ~3 s).  A correctly-synced camera at
    # ≥20 fps never misses 3 consecutive 1 s windows, so this only fires when a
    # camera genuinely isn't producing frames (e.g. wrong Primary / cable).
    _WARMUP_MAX_CONSEC_TIMEOUTS = 3

    def __init__(
        self,
        serial_left: str | None = None,
        serial_right: str | None = None,
        fps: float = 30.0,
        exposure_us: float = 5000.0,
        gain_db: float = 10.0,
        width: int = 1280,
        height: int = 1024,
        sync: bool = False,
        primary: str = "left",
        buffer_mode: str = "OldestFirst",
        sensor_roi_left: tuple[int, int, int, int] | None = None,
        sensor_roi_right: tuple[int, int, int, int] | None = None,
    ):
        import PySpin  # noqa: F401 — raises ImportError if SDK not installed

        self._serial_left = serial_left
        self._serial_right = serial_right
        self._fps_val = fps
        self._exposure_us = exposure_us
        self._gain_db = gain_db
        self._width = width
        self._height = height
        self._sync = sync
        self._primary = primary  # "left" or "right"

        self._system = None
        self._cam_list = None  # kept alive until stop() to satisfy PySpin refcounting
        self._cam_left = None
        self._cam_right = None
        self._frame_idx = 0
        # Drop-detection state — reset in start()
        self._dropped: int = 0
        self._last_ts_left_ns: int | None = None
        self._last_ts_right_ns: int | None = None
        # Timestamp pairing state — reset in start()
        self._buffer_mode = buffer_mode  # "OldestFirst" (pair by time) or "NewestOnly"
        self._buffer_mode_set: str | None = None
        self._chunk_frame_id = {"left": False, "right": False}
        self._clock_offset: dict[str, int | None] = {"left": None, "right": None}
        self._clock_alignment = "none"
        self._last_latch_ns = 0
        self._timeouts = {"left": 0, "right": 0}
        self._pairer = None
        self._ready: deque = deque()
        self._max_latency_ms = 0.0
        self._last_latency_warn_ns = 0
        # Last image shape per camera — placeholders must match their own camera's
        # size (crops may differ between the cameras).
        self._frame_shapes: dict[str, tuple | None] = {"left": None, "right": None}
        # Camera-side crop (full-sensor coords).  The *applied* ROI (snapped to the
        # camera's increments) is what downstream code must use for offsets.
        self._requested_roi = {"left": sensor_roi_left, "right": sensor_roi_right}
        self.sensor_roi: dict[str, tuple[int, int, int, int] | None] = {
            "left": None,
            "right": None,
        }
        self.sensor_size: tuple[int, int] | None = None
        self.max_fps: float | None = None  # camera limit at this crop / exposure
        self.link_max_fps: float | None = None  # USB link throughput limit at this crop
        self.requested_fps = float(fps)
        self.serials: dict[str, str | None] = {"left": serial_left, "right": serial_right}

    def start(self) -> None:
        import PySpin

        _log.info(
            "start: sync=%s primary=%s fps=%s exposure_us=%s",
            self._sync,
            self._primary,
            self._fps_val,
            self._exposure_us,
        )

        _log.debug("start: GetInstance")
        self._system = PySpin.System.GetInstance()
        _log.debug("start: GetCameras")
        # Keep cam_list as an instance variable — PySpin requires it to stay
        # alive until after all cameras are DeInit'd and cam_list.Clear() is
        # called in stop().  Clearing it early causes the [-1004] error.
        self._cam_list = self._system.GetCameras()

        # Fail early with a clear message when cameras are powered off /
        # unplugged.  Without this check, GetBySerial/GetByIndex returns an
        # invalid camera pointer and Init() crashes with the cryptic
        # "Spinnaker: NULL pointer dereferenced. [-1015]".
        n_cams = self._cam_list.GetSize()
        _log.debug("start: %d camera(s) enumerated", n_cams)
        if n_cams < 2:
            self._release_system_after_failed_start()
            raise RuntimeError(
                f"Only {n_cams} FLIR camera(s) detected — 2 are required.\n\n"
                "Please check that:\n"
                "• Both cameras are powered on.\n"
                "• Both USB 3.0 cables are securely connected.\n"
                "• No other application (e.g. SpinView) is using the cameras.\n\n"
                "Then click 'Detect cameras' again before starting."
            )

        def _get_cam(serial: str | None, idx: int):
            if serial:
                _log.debug("start: GetBySerial %s", serial)
                return self._cam_list.GetBySerial(serial)
            _log.debug("start: GetByIndex %s", idx)
            return self._cam_list.GetByIndex(idx)

        try:
            self._cam_left = _get_cam(self._serial_left, 0)
            self._cam_right = _get_cam(self._serial_right, 1)

            _log.debug("start: Init left")
            self._cam_left.Init()
            _log.debug("start: Init right")
            self._cam_right.Init()
        except PySpin.SpinnakerException as exc:
            _log.error("start: camera init failed (%s)", exc)
            self._release_system_after_failed_start()
            raise RuntimeError(
                "Failed to initialise the FLIR cameras.\n\n"
                "This usually means a camera was switched off or unplugged, "
                "or another application (e.g. SpinView) is currently using it.\n\n"
                "Power-cycle the cameras, close any other capture software, "
                "then click 'Detect cameras' again before starting.\n\n"
                f"(Spinnaker detail: {exc})"
            ) from exc

        self._read_serials()
        # Configure + start acquisition.  A Spinnaker error here (e.g. a frame rate
        # or exposure the camera rejects) must surface as a readable error, not take
        # the app down.  Teardown runs after the except block has unwound, so no
        # camera handle from the configure frame is still alive at ReleaseInstance.
        setup_error: str | None = None
        try:
            self._configure_and_begin()
        except PySpin.SpinnakerException as exc:
            setup_error = str(exc)
        if setup_error is not None:
            _log.error("start: camera setup failed (%s)", setup_error)
            self._release_system_after_failed_start()
            raise RuntimeError(
                "The cameras rejected the capture settings "
                f"({self._fps_val:.0f} fps, exposure {self._exposure_us / 1000:.1f} ms).\n\n"
                "Lower the frame rate or the exposure (exposure must fit in the frame "
                "period), or reduce the camera crop, then start again.\n\n"
                f"(Spinnaker detail: {setup_error})"
            )

        # Drop transient local camera references (prim/sec or the freerun loop
        # vars) before warmup.  If warmup aborts and releases the System, PySpin
        # requires NO live Python camera handle at ReleaseInstance — only
        # self._cam_left/right may hold them (the teardown drops those itself).
        prim = sec = cam = label = None  # noqa: F841 — intentional ref drop

        # Let each camera's auto white-balance converge on live frames, then
        # freeze the converged per-camera ratios so colour tone is matched and
        # stable for the rest of the session.  A wrong Primary / directional
        # sync cable leaves one camera with no frames → warmup signals it and we
        # release + raise an actionable error (after its frame has unwound, so no
        # stray camera ref survives into ReleaseInstance).
        dead_label: str | None = None
        try:
            self._warmup_white_balance()
        except _WarmupNoFrames as nf:
            dead_label = nf.label  # defer teardown — see below
        if dead_label is not None:
            # Tear down only now that the except block has exited: while it was
            # active the exception's traceback pinned the warmup frame (and its
            # live `cams`/`cam` camera refs), and ReleaseInstance() crashes if
            # ANY Python camera handle is still alive.  Here only self._cam_*
            # remain, which the teardown drops itself.
            _log.warning("warmup: no frames from %s camera — aborting start", dead_label)
            self._release_system_after_failed_start()
            raise self._no_frames_error(dead_label)

        self._frame_idx = 0
        self._dropped = 0
        self._last_ts_left_ns = None
        self._last_ts_right_ns = None
        self._start_pairing()
        _log.info("start: acquisition running")

    # ------------------------------------------------------------------
    # Sync: stream config, common clock, timestamp pairing
    # ------------------------------------------------------------------

    def _configure_streams(self) -> None:
        """Sensor ROI, buffer mode and chunk data for both cameras (before acquisition)."""
        self._apply_sensor_rois()
        modes = []
        for side, cam in (("left", self._cam_left), ("right", self._cam_right)):
            modes.append(_set_stream_buffer(cam, self._buffer_mode, label=side))
            self._chunk_frame_id[side] = _enable_chunk_data(cam, label=side)
        self._buffer_mode_set = modes[0] if modes[0] == modes[1] else None
        if self._buffer_mode == "OldestFirst" and self._buffer_mode_set != "OldestFirst":
            _log.warning("buffer: OldestFirst unavailable (%s) — frames may be dropped", modes)

    def _apply_sensor_rois(self) -> None:
        """Apply the requested sensor ROIs, then re-apply the frame rate.

        The configure functions set AcquisitionFrameRate while the camera was still
        at full sensor (where the requested rate may exceed the maximum and get
        clamped).  A smaller ROI raises the maximum, so the rate is set again.
        """
        max_rates, link_rates, applied_rates = [], [], []
        for side, cam in (("left", self._cam_left), ("right", self._cam_right)):
            applied, size = _apply_sensor_roi(cam, self._requested_roi[side], label=side)
            self.sensor_roi[side] = applied
            if size != (0, 0):
                self.sensor_size = size
            try:
                if cam.AcquisitionFrameRateEnable.GetValue():
                    max_rate = float(cam.AcquisitionFrameRate.GetMax())
                    max_rates.append(max_rate)
                    cam.AcquisitionFrameRate.SetValue(min(float(self._fps_val), max_rate))
                    applied_rates.append(float(cam.AcquisitionFrameRate.GetValue()))
                    _log.info(
                        "roi[%s]: %s -> AcquisitionFrameRate max %.1f, set %.1f",
                        side,
                        applied,
                        max_rate,
                        applied_rates[-1],
                    )
                else:
                    # Hardware-triggered secondary: its achievable rate (exposure +
                    # readout at this crop) bounds the pair too.
                    resulting = float(cam.AcquisitionResultingFrameRate.GetValue())
                    max_rates.append(resulting)
                    _log.info(
                        "roi[%s]: %s -> triggered, AcquisitionResultingFrameRate %.1f",
                        side,
                        applied,
                        resulting,
                    )
            except Exception as exc:
                _log.debug("roi[%s]: frame rate limits unavailable (%s)", side, exc)
            try:
                link = float(cam.DeviceLinkThroughputLimit.GetValue())  # bytes / s
                if applied[2] and applied[3]:
                    link_rates.append(link / (applied[2] * applied[3]))  # Bayer8: 1 B/px
            except Exception:
                pass
        self.max_fps = min(max_rates) if max_rates else None
        self.link_max_fps = min(link_rates) if link_rates else None
        _log.info(
            "fps limits: camera %s, link %s (per side %s / %s)",
            self.max_fps,
            self.link_max_fps,
            [round(r, 1) for r in max_rates],
            [round(r, 1) for r in link_rates],
        )
        if applied_rates and min(applied_rates) < self._fps_val - 0.01:
            # The camera clamped the rate: run (and record) at what it really does,
            # so frame pairing and the video's fps tag stay correct.
            _log.warning(
                "fps: requested %.1f, camera runs %.1f (max %.1f at this crop/exposure)",
                self._fps_val,
                min(applied_rates),
                self.max_fps or 0.0,
            )
            self._fps_val = min(applied_rates)

    def _read_serials(self) -> None:
        """Actual serial numbers (also when the cameras were picked by index)."""
        for side, cam in (("left", self._cam_left), ("right", self._cam_right)):
            try:
                self.serials[side] = str(cam.TLDevice.DeviceSerialNumber.GetValue())
            except Exception:
                pass

    def _roi_offset(self, side: str) -> tuple[int, int]:
        roi = self.sensor_roi.get(side)
        return (int(roi[0]), int(roi[1])) if roi else (0, 0)

    def _latch_clocks(self) -> bool:
        offsets = {
            side: _latch_clock_offset(cam, label=side)
            for side, cam in (("left", self._cam_left), ("right", self._cam_right))
        }
        self._last_latch_ns = time.perf_counter_ns()
        if offsets["left"] is None or offsets["right"] is None:
            return False
        self._clock_offset = offsets
        self._clock_alignment = "latch"
        return True

    def _start_pairing(self) -> None:
        from .sync import StereoPairer

        period = int(1e9 / self._fps_val)
        # A camera silent for 10 periods is treated as missing for those slots (so a
        # dead / unplugged secondary still lets the primary stream with placeholders).
        self._pairer = StereoPairer(
            period, max_wait_ns=10 * period, max_fill_frames=int(10 * self._fps_val)
        )
        self._ready = deque()
        self._timeouts = {"left": 0, "right": 0}
        self._max_latency_ms = 0.0
        self._clock_offset = {"left": None, "right": None}
        self._clock_alignment = "none"
        if not self._latch_clocks():
            # Fallback: anchor each camera's clock at its first frame's arrival on the
            # host.  Transfer latency is similar for both cameras, so this is usually
            # within a few ms — fine for pairing at ≤ 60 fps, logged as such.
            self._clock_alignment = "arrival"
            _log.warning("clock: TimestampLatch unavailable — using first-frame arrival")
        _log.info("clock: alignment=%s offsets=%s", self._clock_alignment, self._clock_offset)

    def _timeout_ms(self, side: str) -> int:
        """1 s normally; ~2 frame periods once a camera has timed out (dead camera)."""
        if self._timeouts[side] == 0:
            return 1000
        return max(5, int(2000 / self._fps_val))

    def _push(self, side: str, arr, ts_cam: int | None, frame_id: int | None) -> None:
        from .sync import TaggedFrame

        now = time.perf_counter_ns()
        if ts_cam is None:
            ts_cam = now  # no camera timestamp at all — fall back to arrival time
        if self._clock_offset[side] is None:
            self._clock_offset[side] = now - ts_cam  # "arrival" alignment
        t_ns = ts_cam + self._clock_offset[side]
        latency_ms = (now - t_ns) / 1e6
        self._max_latency_ms = max(self._max_latency_ms, latency_ms)
        if latency_ms > 1000 and now - self._last_latency_warn_ns > 5e9:
            self._last_latency_warn_ns = now
            _log.warning("buffer[%s]: host is %.0f ms behind the camera", side, latency_ms)
        self._frame_shapes[side] = arr.shape
        self._pairer.push(side, TaggedFrame(arr, t_ns, frame_id=frame_id, t_cam_ns=ts_cam))

    def _to_capture_frame(self, slot) -> CaptureFrame:
        left, right = slot.left, slot.right
        blank = {}
        for side, tf in (("left", left), ("right", right)):
            if tf is None:
                shape = (
                    self._frame_shapes[side]
                    or self._frame_shapes["left" if side == "right" else "right"]
                )
                blank[side] = np.zeros(shape or (self._height, self._width, 3), dtype=np.uint8)
                self._dropped += 1
        self._frame_idx = slot.index + 1
        return CaptureFrame(
            frame_left=left.image if left is not None else blank["left"],
            frame_right=right.image if right is not None else blank["right"],
            timestamp=slot.index / self._fps_val,
            frame_index=slot.index,
            hw_timestamp_left_ns=left.t_cam_ns if left is not None else None,
            hw_timestamp_right_ns=right.t_cam_ns if right is not None else None,
            dropped_frames=self._dropped,
            frame_id_left=left.frame_id if left is not None else None,
            frame_id_right=right.frame_id if right is not None else None,
            t_left_ns=left.t_ns if left is not None else None,
            t_right_ns=right.t_ns if right is not None else None,
            valid_left=left is not None,
            valid_right=right is not None,
            clock_alignment=self._clock_alignment,
            roi_offset_left=self._roi_offset("left"),
            roi_offset_right=self._roi_offset("right"),
        )

    def sync_info(self) -> dict:
        """Recording-level sync facts for ``<prefix>_sync.json``."""
        p = self._pairer
        return {
            "hardware_sync": bool(self._sync),
            "primary": self._primary,
            "buffer_mode": self._buffer_mode_set or "unknown",
            "buffer_count": STREAM_BUFFER_COUNT,
            "chunk_frame_id": dict(self._chunk_frame_id),
            "clock_offsets_ns": dict(self._clock_offset),
            "unpaired_frames": dict(p.unpaired) if p else {},
            "empty_slots": p.empty_slots if p else 0,
            "skipped_slots": p.skipped_slots if p else 0,
            "max_host_latency_ms": round(self._max_latency_ms, 1),
            "sensor_size": list(self.sensor_size) if self.sensor_size else None,
            "sensor_roi_left": list(self.sensor_roi["left"]) if self.sensor_roi["left"] else None,
            "sensor_roi_right": (
                list(self.sensor_roi["right"]) if self.sensor_roi["right"] else None
            ),
            "max_fps": self.max_fps,
            "link_max_fps": self.link_max_fps,
            "requested_fps": self.requested_fps,
            "serial_left": self.serials.get("left"),
            "serial_right": self.serials.get("right"),
        }

    def _warmup_white_balance(self, warmup_frames: int = 30) -> None:
        """Run continuous AWB briefly, then lock each camera's converged ratios.

        Set in _lock_image_processing(), BalanceWhiteAuto is Continuous when we
        reach here.  We grab and discard a fixed number of frames so the camera
        firmware can converge its per-sensor balance ratios on the real scene,
        then switch BalanceWhiteAuto to Off — which freezes the last converged
        BalanceRatio values.  Each camera is thus individually neutralised
        (compensating its own sensor) and won't drift during recording.

        Frames are pulled from both cameras in lock-step so a hardware-synced
        secondary still receives its triggers from the primary during warmup.
        """
        import PySpin

        cams = [(lbl, c) for lbl, c in (("left", self._cam_left), ("right", self._cam_right)) if c]
        if not cams:
            return

        _log.debug("white-balance warmup: %d frames", warmup_frames)
        # A misconfigured hardware sync makes one camera deliver NO frames, so its
        # every GetNextImage() blocks the full 1 s timeout — 30 frames × 1 s ≈ 30 s
        # of apparent freeze.  The usual cause is the wrong Primary: the 6-pin GPIO
        # cable is directional (primary ExposureActive OUT → secondary Line3 IN),
        # so if the camera physically wired as the trigger source is set as the
        # secondary it waits forever for a trigger that never comes.  Detect a few
        # consecutive timeouts on any camera and abort with an actionable error
        # instead of grinding through the whole warmup.
        consec: dict[str, int] = {lbl: 0 for lbl, _ in cams}
        for _ in range(warmup_frames):
            for lbl, cam in cams:
                try:
                    img = cam.GetNextImage(1000)
                    # We don't need the pixels — converging AWB just needs the
                    # frames to flow through the ISP.
                    img.Release()
                    consec[lbl] = 0
                except PySpin.SpinnakerException:
                    consec[lbl] += 1
                    if consec[lbl] >= self._WARMUP_MAX_CONSEC_TIMEOUTS:
                        # Signal start() to tear down + raise.  Teardown (incl.
                        # ReleaseInstance) MUST run after this frame unwinds, or
                        # the live `cams`/`cam` refs here crash PySpin's release.
                        raise _WarmupNoFrames(lbl)

        # Freeze: Auto → Off retains the last auto-computed BalanceRatio.
        for label, cam in (("left", self._cam_left), ("right", self._cam_right)):
            if cam is None:
                continue
            try:
                cam.BalanceWhiteAuto.SetValue(PySpin.BalanceWhiteAuto_Off)
                # Log the frozen per-camera ratios so a colour mismatch can be
                # diagnosed from the log if it ever recurs.
                try:
                    cam.BalanceRatioSelector.SetValue(PySpin.BalanceRatioSelector_Red)
                    red = cam.BalanceRatio.GetValue()
                    cam.BalanceRatioSelector.SetValue(PySpin.BalanceRatioSelector_Blue)
                    blue = cam.BalanceRatio.GetValue()
                    _log.info("white-balance[%s] frozen: Red=%.3f Blue=%.3f", label, red, blue)
                except Exception:
                    pass
            except Exception as exc:
                _log.debug("white-balance[%s]: freeze failed (%s)", label, exc)

    def _no_frames_error(self, dead_label: str) -> RuntimeError:
        """Build the actionable error for a camera that produced no frames.

        Pure message construction — the caller (start()) performs the teardown
        first, AFTER the warmup frame has unwound, so ReleaseInstance never sees
        a stray camera reference (PySpin refcount rule).  The dominant cause is a
        hardware-sync misconfiguration: the 6-pin GPIO cable is directional
        (primary ExposureActive OUT → secondary Line 3 IN), so selecting the
        wrong camera as Primary leaves the triggered camera waiting forever.
        """
        if self._sync:
            other = "right" if self._primary == "left" else "left"
            return RuntimeError(
                f"No frames received from the {dead_label} camera.\n\n"
                "Hardware sync is directional: only the camera wired to the trigger "
                "OUTPUT can drive the other. The selected primary "
                f"('{self._primary}') is most likely the wrong one for your cable.\n\n"
                "Try one of:\n"
                f"- Set the primary to '{other}' (Step 3), then Start again.\n"
                "- Check the 6-pin GPIO sync cable is firmly seated on both cameras.\n"
                "- Untick hardware sync to preview both cameras free-running."
            )
        return RuntimeError(
            f"No frames received from the {dead_label} camera.\n\n"
            "Check it is powered on and its USB 3.0 cable is securely connected, "
            "then click 'Detect cameras' and Start again."
        )

    def _configure_and_begin(self) -> None:
        """Configure both cameras (trigger, exposure, crop, streams) and begin acquisition."""
        if self._sync:
            prim = self._cam_left if self._primary == "left" else self._cam_right
            sec = self._cam_right if self._primary == "left" else self._cam_left
            prim_label = self._primary  # "left" or "right"
            sec_label = "right" if self._primary == "left" else "left"
            _log.debug("start: configure primary (%s)", prim_label)
            _configure_primary(
                prim, self._fps_val, self._exposure_us, self._gain_db, label=prim_label
            )
            _log.debug("start: configure secondary (%s)", sec_label)
            _configure_secondary(sec, self._exposure_us, self._gain_db, label=sec_label)
            self._configure_streams()
            # Secondary must begin acquisition before primary sends its first trigger
            _log.debug("start: BeginAcquisition secondary")
            sec.BeginAcquisition()
            _log.debug("start: BeginAcquisition primary")
            prim.BeginAcquisition()
        else:
            for label, cam in (("left", self._cam_left), ("right", self._cam_right)):
                _log.debug("start: configure freerun %s", label)
                _configure_freerun(
                    cam, self._fps_val, self._exposure_us, self._gain_db, label=label
                )
            # Chunk data / buffer mode must be set before either camera acquires.
            self._configure_streams()
            for label, cam in (("left", self._cam_left), ("right", self._cam_right)):
                _log.debug("start: BeginAcquisition %s", label)
                cam.BeginAcquisition()

    def _release_system_after_failed_start(self) -> None:
        """Tear down partially-acquired Spinnaker handles when start() aborts.

        Called before raising a user-facing error so the System instance and
        camera list don't leak — a leaked System keeps the cameras locked and
        makes the *next* start attempt fail too.  Mirrors stop()'s careful
        refcount handling: drop every Python camera reference before clearing
        the list and releasing the system.
        """
        _log.debug("failed-start cleanup: begin")
        cam_left = self._cam_left
        cam_right = self._cam_right
        cam_list = self._cam_list
        system = self._system
        self._cam_left = None
        self._cam_right = None
        self._cam_list = None
        self._system = None

        # EndAcquisition first if a camera was already streaming (the warmup
        # abort happens after BeginAcquisition; the other callers run before it,
        # where IsStreaming() is False → harmless no-op).
        for cam in filter(None, (cam_left, cam_right)):
            try:
                if cam.IsStreaming():
                    cam.EndAcquisition()
            except Exception:
                pass
        for cam in filter(None, (cam_left, cam_right)):
            try:
                if cam.IsInitialized():
                    cam.DeInit()
            except Exception:
                pass
        del cam_left, cam_right
        try:
            del cam  # loop variable, if the loop ran
        except NameError:
            pass

        if cam_list is not None:
            try:
                cam_list.Clear()
            except Exception:
                pass
        del cam_list

        if system is not None:
            try:
                system.ReleaseInstance()
            except Exception:
                pass
        del system
        _log.debug("failed-start cleanup: done")

    def stop(self) -> None:
        # Official PySpin teardown order (AcquisitionMultipleCamera example):
        #   1. EndAcquisition   2. DeInit   3. del *every* Python name that ever
        #   held a camera ref (including loop variables!)   4. cam_list.Clear()
        #   5. system.ReleaseInstance()
        #
        # Key subtlety: a Python `for` loop leaves the loop variable alive after
        # the loop ends.  If we loop over cameras and never `del cam`, that loop
        # variable keeps the last camera's refcount > 0 and ReleaseInstance()
        # raises [-1004].  We avoid this by moving all refs to local variables,
        # clearing instance attributes immediately, then del-ing every local.

        _log.debug("stop: snapshot refs → locals")
        cam_left = self._cam_left
        cam_right = self._cam_right
        cam_list = self._cam_list
        system = self._system
        self._cam_left = None
        self._cam_right = None
        self._cam_list = None
        self._system = None

        _log.debug("stop: EndAcquisition")
        for cam in filter(None, (cam_left, cam_right)):
            try:
                cam.EndAcquisition()
            except Exception:
                pass

        _log.debug("stop: DeInit")
        for cam in filter(None, (cam_left, cam_right)):
            try:
                cam.DeInit()
            except Exception:
                pass

        # Delete every local name that holds (or held) a camera reference,
        # including the `cam` loop variable left by the last `for` loop.
        _log.debug("stop: del camera refs")
        del cam_left, cam_right
        try:
            del cam  # loop variable from last `for` above
        except NameError:
            pass  # both cameras were None — loop never ran

        _log.debug("stop: cam_list.Clear")
        if cam_list is not None:
            cam_list.Clear()
        del cam_list

        _log.debug("stop: ReleaseInstance")
        if system is not None:
            system.ReleaseInstance()
        del system

        _log.info("stop: done")

    def read(self) -> CaptureFrame | None:
        import PySpin

        def _acquire(cam, timeout_ms: int = 1000):
            """Return (bgr_array, hardware_timestamp_ns, frame_id) or (None, None, None).

            The timestamp / frame id come from the chunk data when enabled (camera
            exposure counter), else from the image header.

            img.Release() is called in a finally block so the camera buffer is
            always returned — even if conversion raises.  An unreleased buffer
            keeps the camera locked and causes ReleaseInstance() to fail with
            [-1004] during stop().

            Bayer demosaicing: we deliberately AVOID PySpin's img.Convert().
            Convert() applies the camera's current ISP state (in particular
            ColorTransformationEnable / CCM) during conversion — and that
            node is not always writable, so the two cameras in a stereo pair
            can end up with the CCM in opposite states.  The result is one
            image saturated and bright, the other linear and dim, even when
            every other photometric setting is locked identically.

            Doing the demosaic in OpenCV bypasses the camera's ISP entirely:
            both cameras go through bit-for-bit identical post-processing,
            so any remaining brightness/saturation differences come from the
            scene (parallax, lens vignetting) — not from per-camera state.
            """
            import cv2

            img = None
            try:
                img = cam.GetNextImage(timeout_ms)
                if img.IsIncomplete():
                    return None, None, None  # a lost exposure — the pairer marks it

                hw_ts = img.GetTimeStamp()  # camera internal clock, nanoseconds
                frame_id = None
                try:
                    chunk = img.GetChunkData()
                    frame_id = int(chunk.GetFrameID())
                    chunk_ts = int(chunk.GetTimestamp())
                    if chunk_ts:
                        hw_ts = chunk_ts
                except Exception:
                    try:
                        frame_id = int(img.GetFrameID())
                    except Exception:
                        frame_id = None

                raw = img.GetNDArray()
                if raw.ndim == 3:
                    # Already a colour image (e.g. RGB8 pixel format) — we
                    # configured BayerRG8 so this branch is unusual, but
                    # handle it defensively.  .copy() is required: raw shares
                    # memory with the camera buffer and img.Release() (in the
                    # finally block) frees that buffer.  Without the copy,
                    # NumPy tries to decrement the dtype refcount of freed
                    # memory → "Reference count error detected" at runtime.
                    if raw.shape[2] == 3:
                        arr = raw.copy()
                    else:
                        arr = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
                else:
                    # Raw Bayer pattern — pick the right OpenCV code from PixelFormat.
                    # PySpin and OpenCV use opposite Bayer naming conventions —
                    # PySpin names the first two pixels of the FIRST row,
                    # OpenCV names the first two pixels of the SECOND row.
                    # Result: every PySpin name maps to the "opposite" OpenCV code.
                    _bayer_map = {
                        "BayerRG8": cv2.COLOR_BAYER_BG2BGR,  # BlackflyS default
                        "BayerGB8": cv2.COLOR_BAYER_GR2BGR,
                        "BayerGR8": cv2.COLOR_BAYER_GB2BGR,
                        "BayerBG8": cv2.COLOR_BAYER_RG2BGR,
                        "BayerRG16": cv2.COLOR_BAYER_BG2BGR,
                        "BayerGB16": cv2.COLOR_BAYER_GR2BGR,
                        "BayerGR16": cv2.COLOR_BAYER_GB2BGR,
                        "BayerBG16": cv2.COLOR_BAYER_RG2BGR,
                    }
                    try:
                        fmt_name = PySpin.PixelFormatInterfaceClass_GetName(
                            cam.PixelFormat.GetValue()
                        )
                    except Exception:
                        fmt_name = "BayerRG8"  # BlackflyS default
                    code = _bayer_map.get(fmt_name, cv2.COLOR_BAYER_BG2BGR)
                    arr = cv2.cvtColor(raw, code)

                return arr, hw_ts, frame_id

            except PySpin.SpinnakerException:
                return None, None, None
            finally:
                # Delete raw before releasing the image buffer.  raw is a
                # NumPy array backed by the camera's DMA buffer; img.Release()
                # frees that buffer.  If raw still exists when the GC later
                # collects it, NumPy attempts to decrement the dtype refcount
                # of freed memory → "Reference count error detected (dtype B)".
                try:
                    del raw
                except NameError:
                    pass  # raw was never assigned (e.g. IsIncomplete early-return)
                if img is not None:
                    try:
                        img.Release()
                    except Exception:
                        pass

        # Pull one frame from each camera per pass and pair them on the common
        # clock.  A slot is returned as soon as it is decided; a camera that lost
        # an exposure yields a black placeholder with valid_<side>=False, so the
        # stream (and any recording) stays index-aligned with the frame period.
        for _ in range(64):
            if self._ready:
                break
            got_any = False
            for side, cam in (("left", self._cam_left), ("right", self._cam_right)):
                arr, ts, fid = _acquire(cam, self._timeout_ms(side))
                if arr is None:
                    self._timeouts[side] += 1
                    continue
                self._timeouts[side] = 0
                got_any = True
                self._push(side, arr, ts, fid)
            if self._clock_alignment == "latch" and (
                time.perf_counter_ns() - self._last_latch_ns > 10_000_000_000
            ):
                self._latch_clocks()  # track clock drift
            self._ready.extend(self._pairer.pop_ready())
            if not got_any and not self._ready:
                # Both cameras silent: stop, as before (the worker ends the stream).
                return None
        if not self._ready:
            self._ready.extend(self._pairer.flush())
            if not self._ready:
                return None
        slot = self._ready.popleft()
        if slot.left is not None:
            self._last_ts_left_ns = slot.left.t_cam_ns
        if slot.right is not None:
            self._last_ts_right_ns = slot.right.t_cam_ns
        return self._to_capture_frame(slot)

    @property
    def fps(self) -> float:
        return self._fps_val

    @property
    def frame_size(self) -> tuple[int, int]:
        return (self._width, self._height)
