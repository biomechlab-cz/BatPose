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


# ── Per-camera library (one file per camera serial) ─────────────────────────

CAMERA_KIND = "batpose-camera-intrinsics"


def default_library_dir() -> Path:
    return Path.home() / ".config" / "BatPose" / "intrinsics"


def library_path(serial: str, library_dir: str | Path | None = None) -> Path:
    safe = "".join(ch for ch in str(serial) if ch.isalnum() or ch in "-_") or "unknown"
    return Path(library_dir or default_library_dir()) / f"{safe}.yml"


def save_camera_intrinsics(
    calib: dict,
    serials: dict[str, str],
    library_dir: str | Path | None = None,
    board_cfg: dict | None = None,
) -> list[Path]:
    """Store each camera's K / D under its serial number (``<library>/<serial>.yml``).

    *calib* is a calibration dict (``K1, D1, K2, D2, image_size, lens_model`` and
    optionally per-camera RMS); *serials* maps ``"left"`` / ``"right"`` to serials.
    Intrinsics belong to a physical camera + lens, so keying them by serial keeps
    them valid when the cameras are swapped between the left and right positions.
    """
    quality = calib.get("quality") or {}
    written = []
    for side, k_key, d_key, rms_key in (
        ("left", "K1", "D1", "rms_left"),
        ("right", "K2", "D2", "rms_right"),
    ):
        serial = serials.get(side)
        if not serial:
            raise ValueError(f"No serial number for the {side} camera.")
        out = {
            "kind": CAMERA_KIND,
            "version": INTRINSICS_VERSION,
            "serial": str(serial),
            "created": datetime.now().isoformat(timespec="seconds"),
            "lens_model": calib.get("lens_model", "standard"),
            "image_size": [int(v) for v in calib["image_size"]],
            "board_cfg": board_cfg if board_cfg is not None else calib.get("board_cfg"),
            "K": np.asarray(calib[k_key], dtype=np.float64).tolist(),
            "D": np.asarray(calib[d_key], dtype=np.float64).tolist(),
            "rms": _rms(calib.get(rms_key, quality.get(rms_key))),
        }
        path = library_path(serial, library_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            yaml.dump(out, fh, default_flow_style=False, sort_keys=False)
        written.append(path)
    return written


def load_camera_intrinsics(serial: str, library_dir: str | Path | None = None) -> dict | None:
    """One camera's library entry, or None if the library has no file for *serial*."""
    path = library_path(serial, library_dir)
    if not path.is_file():
        return None
    with open(path) as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or data.get("kind") != CAMERA_KIND:
        raise ValueError(f"{path.name}: not a camera intrinsics file")
    return data


def load_library_intrinsics(
    serial_left: str, serial_right: str, library_dir: str | Path | None = None
) -> dict:
    """Intrinsics for the cameras now at the left / right positions, by serial.

    Returns the same structure as :func:`load_intrinsics`, so it can be passed as
    ``fixed_intrinsics``.  Raises ``ValueError`` naming any camera that has no
    library entry, or when the two entries are not compatible.
    """
    entries = {}
    missing = []
    for side, serial in (("left", serial_left), ("right", serial_right)):
        entry = load_camera_intrinsics(serial, library_dir) if serial else None
        if entry is None:
            missing.append(f"{side} ({serial or 'unknown serial'})")
        entries[side] = entry
    if missing:
        raise ValueError(
            "No saved intrinsics for camera " + " and ".join(missing) + " in the library "
            f"({Path(library_dir or default_library_dir())}). Calibrate intrinsics once and "
            "use 'Save intrinsics to library'."
        )
    left, right = entries["left"], entries["right"]
    if left["lens_model"] != right["lens_model"]:
        raise ValueError("The two cameras' saved intrinsics use different lens models.")
    if list(left["image_size"]) != list(right["image_size"]):
        raise ValueError("The two cameras' saved intrinsics have different image sizes.")
    out = {
        "lens_model": left["lens_model"],
        "image_size": tuple(int(v) for v in left["image_size"]),
        "K1": np.array(left["K"], dtype=np.float64),
        "D1": np.array(left["D"], dtype=np.float64),
        "K2": np.array(right["K"], dtype=np.float64),
        "D2": np.array(right["D"], dtype=np.float64),
        "rms_left": _rms(left.get("rms")),
        "rms_right": _rms(right.get("rms")),
        "source": f"library: {serial_left} (left), {serial_right} (right)",
        "serials": {"left": str(serial_left), "right": str(serial_right)},
    }
    if out["D1"].size != out["D2"].size:
        raise ValueError("The two cameras' saved intrinsics use different distortion models.")
    return out


# ── Frame pool: accumulate board detections per camera across sessions ──────

#: Detections kept per camera.  Larger pools are thinned to a spatially balanced
#: subset (phase-1 calibration subsamples further anyway).
POOL_MAX_FRAMES = 400


def frame_pool_path(serial: str, library_dir: str | Path | None = None) -> Path:
    p = library_path(serial, library_dir)
    return p.with_name(f"{p.stem}_frames.npz")


def load_frame_pool(serial: str, library_dir: str | Path | None = None):
    """``(detections, meta)`` of a camera's pooled board detections, or None.

    *detections* are ``DetectionResult`` objects (metric board points + pixels);
    *meta* holds ``image_size``, ``lens_model`` and ``sessions`` (one tag per frame).
    """
    from .board import DetectionResult

    path = frame_pool_path(serial, library_dir)
    if not path.is_file():
        return None
    d = np.load(path, allow_pickle=False)
    starts = d["starts"]
    obj, img, ids = d["obj_pts"], d["img_pts"], d["ids"]
    dets = []
    for k in range(len(starts) - 1):
        a, b = int(starts[k]), int(starts[k + 1])
        dets.append(
            DetectionResult(
                obj_pts=obj[a:b].astype(np.float32),
                img_pts=img[a:b].astype(np.float32),
                ids=ids[a:b].astype(np.int32),
            )
        )
    meta = {
        "image_size": tuple(int(v) for v in d["image_size"]),
        "lens_model": str(d["lens_model"]),
        "sessions": [str(s) for s in d["sessions"]],
    }
    return dets, meta


def save_frame_pool(
    serial: str,
    detections: list,
    sessions: list[str],
    image_size: tuple[int, int],
    lens_model: str,
    library_dir: str | Path | None = None,
    max_frames: int = POOL_MAX_FRAMES,
) -> Path:
    """Write a camera's pool (thinned to *max_frames* with balanced image coverage)."""
    from .stereo import _spatial_subsample

    if len(detections) != len(sessions):
        raise ValueError("one session tag per detection is required")
    tag = {id(d): s for d, s in zip(detections, sessions)}
    kept = _spatial_subsample(list(detections), tuple(image_size), max_frames)
    sizes = [len(d.img_pts) for d in kept]
    starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    empty2, empty3 = np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float32)
    path = frame_pool_path(serial, library_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        obj_pts=np.concatenate([d.obj_pts.reshape(-1, 3) for d in kept]) if kept else empty3,
        img_pts=np.concatenate([d.img_pts.reshape(-1, 2) for d in kept]) if kept else empty2,
        ids=np.concatenate(
            [
                (np.asarray(d.ids) if d.ids is not None else np.arange(len(d.img_pts))).reshape(-1)
                for d in kept
            ]
        ).astype(np.int32)
        if kept
        else np.zeros(0, np.int32),
        starts=starts,
        sessions=np.array([tag[id(d)] for d in kept]),
        image_size=np.array(image_size, dtype=np.int64),
        lens_model=np.array(lens_model),
    )
    return path


def clear_frame_pool(serial: str, library_dir: str | Path | None = None) -> bool:
    path = frame_pool_path(serial, library_dir)
    if path.is_file():
        path.unlink()
        return True
    return False


def pool_summary(serial: str, library_dir: str | Path | None = None) -> str:
    """e.g. '180 frames from 3 sessions' or 'empty'."""
    pool = load_frame_pool(serial, library_dir)
    if pool is None or not pool[0]:
        return "empty"
    dets, meta = pool
    return f"{len(dets)} frames from {len(set(meta['sessions']))} session(s)"


def merge_with_pool(
    serial: str,
    new_dets: list,
    image_size: tuple[int, int],
    lens_model: str,
    library_dir: str | Path | None = None,
) -> tuple[list, list[str]]:
    """This session's detections + the camera's pool, with one session tag each.

    Raises ``ValueError`` when the pool was collected at another image size or
    with another lens model — mixing those would corrupt the intrinsics.
    """
    session = datetime.now().isoformat(timespec="seconds")
    dets, tags = list(new_dets), [session] * len(new_dets)
    pool = load_frame_pool(serial, library_dir)
    if pool is not None and pool[0]:
        old, meta = pool
        if tuple(meta["image_size"]) != tuple(int(v) for v in image_size):
            raise ValueError(
                f"Camera {serial}: its frame pool is for {meta['image_size'][0]}×"
                f"{meta['image_size'][1]} images, this footage is {image_size[0]}×"
                f"{image_size[1]}. Clear the pool or calibrate without it."
            )
        if meta["lens_model"] != lens_model:
            raise ValueError(
                f"Camera {serial}: its frame pool uses the '{meta['lens_model']}' lens model, "
                f"'{lens_model}' is selected. Clear the pool or pick the same model."
            )
        dets += old
        tags += meta["sessions"]
    return dets, tags


def pooled_detections(
    serials: dict[str, str],
    dets_left: list,
    dets_right: list,
    image_size: tuple[int, int],
    lens_family_name: str,
    library_dir: str | Path | None = None,
):
    """Extend both cameras' detections with their library pools (by serial).

    Returns ``(dets_left, dets_right, tags)`` where *tags* = ``{"left": [...],
    "right": [...]}`` holds one session tag per detection, for
    :func:`store_pools_and_intrinsics`.
    """
    left, tags_l = merge_with_pool(
        serials["left"], dets_left, image_size, lens_family_name, library_dir
    )
    right, tags_r = merge_with_pool(
        serials["right"], dets_right, image_size, lens_family_name, library_dir
    )
    return left, right, {"left": tags_l, "right": tags_r}


def store_pools_and_intrinsics(
    serials: dict[str, str],
    dets_left: list,
    dets_right: list,
    tags: dict[str, list[str]],
    image_size: tuple[int, int],
    lens_family_name: str,
    calib: dict,
    board_cfg: dict | None = None,
    library_dir: str | Path | None = None,
) -> None:
    """After a successful calibration: save the grown pools and the new K / D."""
    save_frame_pool(
        serials["left"], dets_left, tags["left"], image_size, lens_family_name, library_dir
    )
    save_frame_pool(
        serials["right"], dets_right, tags["right"], image_size, lens_family_name, library_dir
    )
    save_camera_intrinsics(calib, serials, library_dir, board_cfg=board_cfg)
