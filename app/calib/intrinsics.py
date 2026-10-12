"""Save / load per-camera intrinsics so a fixed camera pair need not be re-calibrated.

Intrinsics (K, D) depend only on the camera + lens + sensor geometry, so for a rig whose
cameras never change, only the extrinsics (R, T between the cameras) need redoing when
the cameras are moved.  ``load_intrinsics`` accepts either a dedicated ``intrinsics.yml``
(written by :func:`save_intrinsics`) or any full ``calibration.yml``, so every existing
calibration can serve as an intrinsics source.

The calibration produced with fixed intrinsics is still a complete, backward-compatible
``calibration.yml`` (K1, D1, K2, D2, R, T, …).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

INTRINSICS_KIND = "batpose-intrinsics"
INTRINSICS_VERSION = 1


def lens_family(lens_model: str, D: np.ndarray) -> str:
    """'fisheye', 'wide-angle' (rational, ≥8 coeffs) or 'standard' (5 coeffs).

    ``calibration.yml`` tags rational-model calibrations as "standard" (both are
    pinhole), so the coefficient count is what distinguishes them.
    """
    if lens_model == "fisheye":
        return "fisheye"
    return "wide-angle" if np.asarray(D).size >= 8 else "standard"


def _rms(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def save_intrinsics(path: str | Path, calib: dict, board_cfg: dict | None = None) -> Path:
    """Write the left/right intrinsics of *calib* (a calibration dict) to *path*.

    *calib* is what :func:`app.calib.stereo.load_calibration` or ``calibrate_stereo``
    return: it needs ``K1, D1, K2, D2, image_size`` and optionally ``lens_model``,
    ``rms_left`` / ``rms_right`` (or a ``quality`` dict holding them).
    """
    quality = calib.get("quality") or {}
    out = {
        "kind": INTRINSICS_KIND,
        "version": INTRINSICS_VERSION,
        "created": datetime.now().isoformat(timespec="seconds"),
        "lens_model": calib.get("lens_model", "standard"),
        "image_size": [int(v) for v in calib["image_size"]],
        "board_cfg": board_cfg if board_cfg is not None else calib.get("board_cfg"),
        "left": {
            "K": np.asarray(calib["K1"], dtype=np.float64).tolist(),
            "D": np.asarray(calib["D1"], dtype=np.float64).tolist(),
            "rms": _rms(calib.get("rms_left", quality.get("rms_left"))),
        },
        "right": {
            "K": np.asarray(calib["K2"], dtype=np.float64).tolist(),
            "D": np.asarray(calib["D2"], dtype=np.float64).tolist(),
            "rms": _rms(calib.get("rms_right", quality.get("rms_right"))),
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.dump(out, fh, default_flow_style=False, sort_keys=False)
    return path


def load_intrinsics(path: str | Path) -> dict[str, Any]:
    """Load intrinsics from an ``intrinsics.yml`` or a full ``calibration.yml``.

    Returns ``{lens_model, image_size (w, h), K1, D1, K2, D2, rms_left, rms_right,
    source}``.  Raises ``ValueError`` for files that hold neither format.
    """
    path = Path(path)
    with open(path) as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: not a calibration or intrinsics file")

    if data.get("kind") == INTRINSICS_KIND:
        try:
            left, right = data["left"], data["right"]
            K1, D1, K2, D2 = left["K"], left["D"], right["K"], right["D"]
            rms_l, rms_r = left.get("rms"), right.get("rms")
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{path.name}: incomplete intrinsics file ({exc})") from exc
    else:
        missing = {"K1", "D1", "K2", "D2"} - data.keys()
        if missing:
            raise ValueError(
                f"{path.name}: no intrinsics found (missing {sorted(missing)}). "
                "Pick an intrinsics.yml or a calibration.yml."
            )
        K1, D1, K2, D2 = data["K1"], data["D1"], data["K2"], data["D2"]
        quality = data.get("quality") or {}
        rms_l, rms_r = quality.get("rms_left"), quality.get("rms_right")

    if "image_size" not in data:
        raise ValueError(f"{path.name}: missing image_size")

    out = {
        "lens_model": data.get("lens_model", "standard"),
        "image_size": tuple(int(v) for v in data["image_size"]),
        "K1": np.array(K1, dtype=np.float64),
        "D1": np.array(D1, dtype=np.float64),
        "K2": np.array(K2, dtype=np.float64),
        "D2": np.array(D2, dtype=np.float64),
        "rms_left": _rms(rms_l),
        "rms_right": _rms(rms_r),
        "source": str(path),
    }
    for key in ("K1", "K2"):
        if out[key].shape != (3, 3):
            raise ValueError(f"{path.name}: {key} must be 3×3, got {out[key].shape}")
    if out["D1"].size != out["D2"].size:
        raise ValueError(f"{path.name}: left/right distortion models differ")
    return out


def check_compatible(intr: dict, image_size: tuple[int, int], lens_model: str) -> None:
    """Raise ``ValueError`` if *intr* cannot be reused for footage of this size / model.

    *lens_model* is the family the user selected ('standard', 'wide-angle', 'fisheye').
    """
    w, h = (int(v) for v in image_size)
    iw, ih = intr["image_size"]
    if (iw, ih) != (w, h):
        raise ValueError(
            f"Saved intrinsics are for {iw}×{ih} images but this footage is {w}×{h}. "
            "A different resolution, sensor crop or binning changes the intrinsics — "
            "recalibrate them (or pick a matching file)."
        )
    family = lens_family(intr["lens_model"], intr["D1"])
    if family != lens_model:
        raise ValueError(
            f"Saved intrinsics use the '{family}' lens model but '{lens_model}' is selected."
        )


def describe(intr: dict) -> str:
    """One-line summary for the UI, e.g. 'fisheye · 1920×1200 · RMS L 0.41 / R 0.38 px'."""
    w, h = intr["image_size"]
    parts = [lens_family(intr["lens_model"], intr["D1"]), f"{w}×{h}"]
    rl, rr = intr.get("rms_left"), intr.get("rms_right")
    if rl is not None and rr is not None:
        parts.append(f"RMS L {rl:.2f} / R {rr:.2f} px")
    parts.append(Path(intr["source"]).name)
    return " · ".join(parts)
