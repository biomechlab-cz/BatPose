"""Why were joints rejected during triangulation?  Per-joint statistics.

A joint is kept only when both views are confident (``conf >= min_conf``) and the
triangulated point reprojects within ``max_reproj_err`` pixels.  When a body part
disappears from the 3D result, these numbers say which rule removed it:

- **low confidence** in one view → the 2D detector is unsure (occlusion, image edge);
- **high reprojection error** with confident 2D → geometry: calibration quality,
  wrong camera-crop offsets, or a calibration that does not match the cameras.
"""

from __future__ import annotations

import numpy as np

COCO17_NAMES = (
    "nose",
    "l_eye",
    "r_eye",
    "l_ear",
    "r_ear",
    "l_shoulder",
    "r_shoulder",
    "l_elbow",
    "r_elbow",
    "l_wrist",
    "r_wrist",
    "l_hip",
    "r_hip",
    "l_knee",
    "r_knee",
    "l_ankle",
    "r_ankle",
)


def joint_rejection_stats(
    conf_left: np.ndarray,
    conf_right: np.ndarray,
    repro_err: np.ndarray,
    min_conf: float,
    max_reproj_err: float,
) -> list[dict]:
    """Per-joint statistics over all frames × persons where a person was detected.

    Args: arrays ``[T, P, J]`` (2D confidences per view, mean reprojection error).
    Returns one dict per joint with percentages (0–100) and medians.
    """
    cl, cr, err = (np.asarray(a, dtype=np.float64) for a in (conf_left, conf_right, repro_err))
    # Only person-frames where the detector found the person in at least one view.
    present = (cl.max(axis=-1) > 0) | (cr.max(axis=-1) > 0)  # [T, P]
    stats = []
    for j in range(cl.shape[-1]):
        a, b, e = cl[..., j][present], cr[..., j][present], err[..., j][present]
        n = len(a)
        if n == 0:
            stats.append({"joint": _name(j), "n": 0})
            continue
        low_l, low_r = a < min_conf, b < min_conf
        confident = ~low_l & ~low_r
        finite = np.isfinite(e)
        high = confident & finite & (e > max_reproj_err)
        kept = confident & finite & (e <= max_reproj_err)
        ok_err = e[confident & finite]
        stats.append(
            {
                "joint": _name(j),
                "n": int(n),
                "kept_pct": round(100.0 * kept.mean(), 1),
                "low_conf_left_pct": round(100.0 * low_l.mean(), 1),
                "low_conf_right_pct": round(100.0 * low_r.mean(), 1),
                "high_reproj_pct": round(100.0 * high.mean(), 1),
                "median_reproj_px": float(np.median(ok_err)) if ok_err.size else None,
                "median_conf_left": float(np.median(a)),
                "median_conf_right": float(np.median(b)),
            }
        )
    return stats


def _name(j: int) -> str:
    return COCO17_NAMES[j] if j < len(COCO17_NAMES) else f"joint{j}"


def problem_lines(stats: list[dict], threshold_pct: float = 50.0) -> list[str]:
    """Readable lines for joints kept in < *threshold_pct* % of frames, with the reason."""
    lines = []
    for s in stats:
        if not s.get("n") or s["kept_pct"] >= threshold_pct:
            continue
        reasons = {
            "low confidence (left view)": s["low_conf_left_pct"],
            "low confidence (right view)": s["low_conf_right_pct"],
            "reprojection error too high": s["high_reproj_pct"],
        }
        reason, pct = max(reasons.items(), key=lambda kv: kv[1])
        med = s["median_reproj_px"]
        extra = f", median reprojection {med:.0f} px" if med is not None else ""
        lines.append(f"{s['joint']}: {s['kept_pct']:.0f}% kept — {pct:.0f}% {reason}{extra}")
    return lines
