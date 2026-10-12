"""Frame-rate / exposure / bandwidth limits for live capture (pure, testable).

Exposure and frame rate constrain each other: an exposure must fit inside the frame
period with some headroom (readout + the hardware-trigger handshake of the
secondary camera).  Frame rate is further bounded by what the cameras report for
the current crop and by the USB link.
"""

from __future__ import annotations

#: Fraction of the frame period an exposure may use (rest: readout / trigger margin).
EXPOSURE_FRACTION = 0.95
#: Practical USB3 Gen1 payload per host controller (MB/s).  Two cameras on one
#: controller share it.
USB3_BUDGET_MB_S = 380.0
#: Bayer8: one byte per pixel on the wire.
BYTES_PER_PIXEL = 1


def max_exposure_us(fps: float) -> float:
    """Longest exposure (µs) that fits the frame period at *fps*."""
    return EXPOSURE_FRACTION * 1e6 / max(fps, 1e-6)


def fps_limit(
    exposure_us: float,
    camera_max: float | None = None,
    link_max: float | None = None,
    remembered: float | None = None,
) -> tuple[float, str]:
    """Highest usable frame rate and what limits it.

    Returns ``(fps, reason)`` where reason is e.g. ``"exposure 19.8 ms"``.
    """
    candidates = [
        (EXPOSURE_FRACTION * 1e6 / max(exposure_us, 1.0), f"exposure {exposure_us / 1000:.1f} ms")
    ]
    if camera_max:
        candidates.append((float(camera_max), "camera maximum at this crop"))
    if link_max:
        candidates.append((float(link_max), "USB link bandwidth"))
    if remembered:
        candidates.append((float(remembered), "last measured camera maximum"))
    return min(candidates, key=lambda c: c[0])


def data_rate_mb_s(width: int, height: int, fps: float) -> float:
    """Raw sensor data rate of one camera (MB/s)."""
    return width * height * BYTES_PER_PIXEL * fps / 1e6


def bandwidth_level(total_mb_s: float) -> str:
    """'ok' / 'high' (> 80 % of the USB3 budget) / 'over' (> 100 %)."""
    if total_mb_s > USB3_BUDGET_MB_S:
        return "over"
    if total_mb_s > 0.8 * USB3_BUDGET_MB_S:
        return "high"
    return "ok"
