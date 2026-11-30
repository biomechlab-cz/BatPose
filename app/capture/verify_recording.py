"""
Verify a recorded stereo pair: frame counts, gaps, sync quality and frame slips.

Usage:
    python -m app.capture.verify_recording LEFT.avi RIGHT.avi [--max-jitter-us 1000] [--json]

Frame-count check works on any pair.  Sync verification additionally requires the
per-frame timestamp sidecar written during recording, '<prefix>_timestamps.csv'
next to the videos.  Two sidecar formats exist:

- **v1** (older recordings): ``frame, hw_left_ns, hw_right_ns, abs_delta_us`` —
  raw camera clocks only.  The two clocks have independent origins, so the mean
  left−right difference is a meaningless constant; sync quality is its *jitter*.
  A **slip** — one camera's frames shifted by whole frames relative to the other,
  the failure the old arrival-order pairing could produce — shows up as a step
  in that difference of about one frame period, and is detected here.
- **v2** (adds ``frame_id_*, t_*_ns, valid_*``): host-aligned exposure times, the
  cameras' own frame counters and per-slot validity.  Gaps are explicit rows
  (``valid_*=0``) and the aligned left−right offset is directly meaningful.

Exit status is non-zero when the recording fails (count mismatch, slips, or jitter
above the limit).  Gaps alone do not fail a v2 recording — they are explicit and
downstream processing ignores those frames — but they are reported.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from typing import Any


def _frame_count(path: str) -> int:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def _timestamps_path(left: str, right: str) -> str:
    from .recording_paths import timestamps_path

    return timestamps_path(left, right)


def _queue_full_slots(left: str, right: str) -> int:
    """Black frames stored because writing fell behind (``_sync.json``), or 0."""
    from .recording_paths import sync_summary_path

    try:
        with open(sync_summary_path(left, right), encoding="utf-8") as fh:
            return int(json.load(fh).get("queue_full_slots") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


def _rate_jitter(jitter_us: float) -> str:
    """Same rating bands as the live Sync Δt indicator."""
    if jitter_us < 50:
        return "excellent"
    if jitter_us < 200:
        return "good"
    if jitter_us < 1000:
        return "marginal"
    return "poor - check trigger wiring"


def _int(v: str | None) -> int | None:
    v = (v or "").strip()
    return int(v) if v else None


def _estimate_drops(ts_ns: list[int]) -> int:
    """Frames missing within one camera stream, from timestamp gaps > 1.5× period."""
    gaps = [b - a for a, b in zip(ts_ns, ts_ns[1:]) if b > a]
    if len(gaps) < 2:
        return 0
    period = statistics.median(gaps)
    return sum(max(0, round(g / period) - 1) for g in gaps if g > 1.5 * period)


def find_slips(deltas_ns: list[int], period_ns: float) -> list[int]:
    """Row indices where the left−right offset steps by more than half a period."""
    return [
        i for i in range(1, len(deltas_ns)) if abs(deltas_ns[i] - deltas_ns[i - 1]) > period_ns / 2
    ]


def _id_gaps(ids: list[int | None]) -> int:
    seen = [i for i in ids if i is not None]
    return sum(max(0, b - a - 1) for a, b in zip(seen, seen[1:]))


def read_sidecar(path: str) -> list[dict[str, Any]]:
    """Rows of a timestamps CSV as dicts of ints / bools (missing values → None)."""
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            row: dict[str, Any] = {
                k: _int(raw.get(k))
                for k in (
                    "frame",
                    "hw_left_ns",
                    "hw_right_ns",
                    "frame_id_left",
                    "frame_id_right",
                    "t_left_ns",
                    "t_right_ns",
                )
            }
            for side in ("left", "right"):
                v = (raw.get(f"valid_{side}") or "").strip()
                row[f"valid_{side}"] = None if v == "" else v != "0"
            rows.append(row)
    return rows


def analyze(left: str, right: str, max_jitter_us: float = 1000.0) -> dict[str, Any]:
    """Check a recording; return a JSON-serialisable report (no printing)."""
    rep: dict[str, Any] = {"left": left, "right": right, "problems": [], "warnings": []}
    nl, nr = _frame_count(left), _frame_count(right)
    rep["frames_left"], rep["frames_right"] = nl, nr
    if nl != nr:
        rep["problems"].append(f"frame count mismatch: left={nl} right={nr}")

    ts_path = _timestamps_path(left, right)
    rep["sidecar"] = ts_path if os.path.exists(ts_path) else None
    if rep["sidecar"] is None:
        rep["format"] = None
        rep["warnings"].append("no timestamp sidecar - sync cannot be checked")
        rep["passed"] = not rep["problems"]
        return rep

    rows = read_sidecar(ts_path)
    v2 = bool(rows) and rows[0].get("valid_left") is not None
    rep["format"] = "v2" if v2 else "v1"
    rep["csv_rows"] = len(rows)
    if v2 and len(rows) != nl:
        rep["problems"].append(f"sidecar has {len(rows)} rows but the video has {nl} frames")

    if v2:
        rep["invalid_left"] = sum(1 for r in rows if r["valid_left"] is False)
        rep["invalid_right"] = sum(1 for r in rows if r["valid_right"] is False)
        rep["id_gaps_left"] = _id_gaps([r["frame_id_left"] for r in rows])
        rep["id_gaps_right"] = _id_gaps([r["frame_id_right"] for r in rows])
        pairs = [
            (r["t_left_ns"], r["t_right_ns"])
            for r in rows
            if r["valid_left"]
            and r["valid_right"]
            and r["t_left_ns"] is not None
            and r["t_right_ns"] is not None
        ]
        clock = "aligned"
        own = [r["t_left_ns"] for r in rows if r["t_left_ns"] is not None]
        if rep["invalid_left"] or rep["invalid_right"]:
            rep["warnings"].append(
                f"gaps: {rep['invalid_left']} left / {rep['invalid_right']} right frame(s) "
                "missing (explicit placeholders; ignored downstream)"
            )
        rep["write_gaps"] = _queue_full_slots(left, right)
        if rep["write_gaps"]:
            rep["warnings"].append(
                f"{rep['write_gaps']} frame(s) stored black because the computer could not "
                "write the video fast enough (lower the frame rate, crop, or stop Live Pose)"
            )
    else:
        pairs = [
            (r["hw_left_ns"], r["hw_right_ns"])
            for r in rows
            if r["hw_left_ns"] is not None and r["hw_right_ns"] is not None
        ]
        clock = "raw"
        own = [p[0] for p in pairs]
        rep["drops_left"] = _estimate_drops([p[0] for p in pairs])
        rep["drops_right"] = _estimate_drops([p[1] for p in pairs])
        if rep["drops_left"] or rep["drops_right"]:
            rep["warnings"].append(
                f"~{rep['drops_left']} left / ~{rep['drops_right']} right frame(s) lost "
                "before recording (timestamp gaps)"
            )

    if len(pairs) < 2:
        rep["warnings"].append("too few frame pairs with timestamps to check sync")
        rep["passed"] = not rep["problems"]
        return rep

    intervals = [b - a for a, b in zip(own, own[1:]) if b > a]
    period = statistics.median(intervals) if intervals else 0.0
    deltas = [lt - rt for lt, rt in pairs]
    jitter = statistics.stdev(d / 1000.0 for d in deltas)
    rep["clock"] = clock
    rep["pairs"] = len(pairs)
    rep["period_ms"] = round(period / 1e6, 3)
    rep["jitter_us"] = round(jitter, 1)
    rep["jitter_rating"] = _rate_jitter(jitter)
    rep["mean_offset_us"] = round(statistics.mean(deltas) / 1000.0, 1)
    slips = find_slips(deltas, period) if period else []
    rep["slips"] = slips
    if slips:
        bounds = [0, *slips, len(deltas)]
        segs = [(a, b - 1) for a, b in zip(bounds, bounds[1:])]
        rep["slip_segments"] = segs
        big = max(segs, key=lambda s: s[1] - s[0])
        shifts = [round((deltas[i] - deltas[i - 1]) / period) for i in slips]
        rep["problems"].append(
            f"{len(slips)} frame slip(s) between the cameras (rows {slips[:5]}"
            f"{'...' if len(slips) > 5 else ''}, shifts {shifts[:5]} frame(s)): the "
            f"left/right pairing differs between row segments {segs[:4]}"
            f"{'...' if len(segs) > 4 else ''}. The longest segment (rows {big[0]}-{big[1]}) "
            "is most likely paired correctly; raw camera clocks cannot prove which."
        )
    # A slip inflates the stdev; judge jitter on the steady segments only.
    if slips:
        segs, start = [], 0
        for i in slips + [len(deltas)]:
            if i - start >= 2:
                segs.append(statistics.stdev(d / 1000.0 for d in deltas[start:i]))
            start = i
        jitter = max(segs) if segs else jitter
        rep["jitter_us"] = round(jitter, 1)
        rep["jitter_rating"] = _rate_jitter(jitter)
    if jitter > max_jitter_us:
        rep["problems"].append(f"sync jitter {jitter:.0f} us exceeds {max_jitter_us:.0f} us")
    rep["passed"] = not rep["problems"]
    return rep


def summary_line(rep: dict[str, Any]) -> str:
    """One-line verdict for the GUI, e.g. '966 frames - 0 gaps - sync OK'."""
    parts = [f"{rep['frames_left']} frames"]
    if rep.get("format") == "v2":
        parts.append(f"{rep.get('invalid_left', 0) + rep.get('invalid_right', 0)} gaps")
        if rep.get("write_gaps"):
            parts.append(f"{rep['write_gaps']} black: writing too slow")
    if "jitter_us" in rep:
        parts.append(f"jitter {rep['jitter_us']:.0f} us")
    if rep["passed"]:
        parts.append("sync OK" if rep.get("format") else "sync not checked")
    else:
        parts.append("FAIL: " + "; ".join(rep["problems"]))
    return " - ".join(parts)


def format_report(rep: dict[str, Any]) -> list[str]:
    """Human-readable report lines (ASCII only — safe on cp1250 consoles)."""
    lines = [f"Frame count:  left={rep['frames_left']}  right={rep['frames_right']}"]
    if rep.get("format"):
        lines.append(f"Sidecar:      {os.path.basename(rep['sidecar'])} (format {rep['format']})")
    if "jitter_us" in rep:
        what = "aligned clocks" if rep.get("clock") == "aligned" else "raw camera clocks"
        lines.append(
            f"Sync:         {rep['pairs']} pairs, period {rep['period_ms']:.2f} ms, "
            f"jitter {rep['jitter_us']:.1f} us ({rep['jitter_rating']})"
        )
        note = "" if rep.get("clock") == "aligned" else " (constant clock offset, not an error)"
        lines.append(f"              mean L-R offset {rep['mean_offset_us']:.1f} us [{what}]{note}")
    for w in rep["warnings"]:
        lines.append(f"Warning:      {w}")
    for p in rep["problems"]:
        lines.append(f"Problem:      {p}")
    return lines


def verify(left: str, right: str, max_jitter_us: float = 1000.0) -> bool:
    """Print a sync/frame-count report. Return True if the pair passes."""
    from app.console import console_safe

    rep = analyze(left, right, max_jitter_us)
    for line in format_report(rep):
        print(console_safe(line, sys.stdout))
    return rep["passed"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify stereo recording sync + frame counts.")
    ap.add_argument("left", help="left .avi path")
    ap.add_argument("right", help="right .avi path")
    ap.add_argument(
        "--max-jitter-us",
        type=float,
        default=1000.0,
        help="max acceptable sync jitter (stdev of per-frame Δt) in microseconds (default 1000)",
    )
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)

    if args.json:
        rep = analyze(args.left, args.right, args.max_jitter_us)
        print(json.dumps(rep, indent=2))
        return 0 if rep["passed"] else 1
    passed = verify(args.left, args.right, args.max_jitter_us)
    print("\nRESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
