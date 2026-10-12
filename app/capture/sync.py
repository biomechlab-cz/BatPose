"""Stereo frame pairing on a common clock, with explicit gaps.

The two cameras deliver frames independently.  Pairing them in *arrival order* (the
old behaviour) silently shifts every later pair by one frame as soon as either camera
drops a frame.  :class:`StereoPairer` instead matches frames by their host-aligned
exposure timestamps:

- frames whose timestamps differ by less than half a frame period are one pair;
- a frame with no partner is emitted alone (the other side marked missing);
- the output *index* advances by the elapsed number of frame periods, and exposures
  missing on **both** sides are emitted as empty slots, so output index ``n`` is
  always the ``n``-th frame period since the first frame (a uniform time base).

Pure Python — no PySpin — so it is fully unit-testable.
"""

from __future__ import annotations

import logging
import statistics
from collections import deque
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger(__name__)


@dataclass
class TaggedFrame:
    """One camera frame with its identity on the shared timeline."""

    image: Any
    t_ns: int  # exposure time on the common (host-aligned) clock
    frame_id: int | None = None  # camera's own frame counter (chunk FrameID), if known
    t_cam_ns: int | None = None  # raw camera-clock timestamp


@dataclass
class PairedFrames:
    """Output slot ``index``: either side may be missing (``None``)."""

    index: int
    t_ns: int
    left: TaggedFrame | None
    right: TaggedFrame | None


class StereoPairer:
    """Pair left/right frames by timestamp; emit slots in time order with gaps filled.

    Args:
        period_ns: nominal frame period.  It is refined from the observed intervals,
            so a slightly-off nominal frame rate does not accumulate index errors.
        max_wait_ns: how long a frame waits for a partner while the *other* camera
            delivers nothing at all (dead / unplugged camera), before it is emitted
            alone.
        max_fill_frames: longest gap that is filled with empty slots; a longer gap
            is logged and the index jumps without filling (prevents writing minutes
            of placeholders after e.g. a cable unplug).
    """

    def __init__(
        self,
        period_ns: int,
        max_wait_ns: int | None = None,
        max_fill_frames: int | None = None,
    ):
        if period_ns <= 0:
            raise ValueError(f"period_ns must be positive, got {period_ns}")
        self._nominal = int(period_ns)
        self._intervals: deque[int] = deque(maxlen=64)
        self._max_wait = int(max_wait_ns if max_wait_ns is not None else 10 * period_ns)
        self._max_fill = int(max_fill_frames if max_fill_frames is not None else 0)
        self._pending: dict[str, deque[TaggedFrame]] = {"left": deque(), "right": deque()}
        self._last_t: dict[str, int | None] = {"left": None, "right": None}
        self._newest: dict[str, int | None] = {"left": None, "right": None}
        self._prev_index: int | None = None
        self._prev_t: int | None = None
        self.unpaired = {"left": 0, "right": 0}  # frames emitted without a partner
        self.empty_slots = 0  # slots missing on both sides
        self.skipped_slots = 0  # slots in gaps too long to fill

    # ── Timing ───────────────────────────────────────────────────────

    @property
    def period_ns(self) -> int:
        """Current period estimate (median of recent single-period intervals)."""
        if len(self._intervals) >= 8:
            return int(statistics.median(self._intervals))
        return self._nominal

    def _observe(self, side: str, t_ns: int) -> None:
        last = self._last_t[side]
        if last is not None:
            dt = t_ns - last
            # Only intervals close to one period refine the estimate (gaps excluded).
            if 0.5 * self._nominal < dt < 1.5 * self._nominal:
                self._intervals.append(dt)
        self._last_t[side] = t_ns

    # ── Input / output ───────────────────────────────────────────────

    def push(self, side: str, frame: TaggedFrame) -> None:
        if side not in self._pending:
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self._observe(side, frame.t_ns)
        self._pending[side].append(frame)
        newest = self._newest[side]
        self._newest[side] = frame.t_ns if newest is None else max(newest, frame.t_ns)

    def pop_ready(self) -> list[PairedFrames]:
        """Return every slot that can be decided now, in time order."""
        out: list[PairedFrames] = []
        tol = self.period_ns // 2
        L, R = self._pending["left"], self._pending["right"]
        while L or R:
            if L and R:
                tl, tr = L[0].t_ns, R[0].t_ns
                if abs(tl - tr) <= tol:
                    left, right = L.popleft(), R.popleft()
                    self._emit(out, (tl + tr) // 2, left, right)
                elif tl < tr:  # right has already moved past this left frame
                    self.unpaired["left"] += 1
                    self._emit(out, tl, L.popleft(), None)
                else:
                    self.unpaired["right"] += 1
                    self._emit(out, tr, None, R.popleft())
                continue
            # Only one side has frames: wait for the other unless it seems dead.
            side, q = ("left", L) if L else ("right", R)
            other = "right" if side == "left" else "left"
            head = q[0]
            other_newest = self._newest[other]
            if other_newest is not None and other_newest > head.t_ns + tol:
                pass  # the other camera already delivered later frames → no partner
            elif (self._newest[side] or head.t_ns) - head.t_ns < self._max_wait:
                break  # partner may still arrive
            self.unpaired[side] += 1
            frame = q.popleft()
            self._emit(
                out,
                frame.t_ns,
                frame if side == "left" else None,
                frame if side == "right" else None,
            )
        return out

    def flush(self) -> list[PairedFrames]:
        """Emit everything still pending (end of stream)."""
        saved = self._max_wait
        self._max_wait = 0
        try:
            return self.pop_ready()
        finally:
            self._max_wait = saved

    def _emit(
        self,
        out: list[PairedFrames],
        t_ns: int,
        left: TaggedFrame | None,
        right: TaggedFrame | None,
    ) -> None:
        if self._prev_index is None:
            index = 0
        else:
            step = max(1, round((t_ns - self._prev_t) / self.period_ns))
            index = self._prev_index + step
            missing = step - 1
            if missing > 0:
                if self._max_fill and missing > self._max_fill:
                    _log.warning(
                        "sync: %d-frame gap (%.2f s) — not filled",
                        missing,
                        missing * self.period_ns / 1e9,
                    )
                    self.skipped_slots += missing
                else:
                    for k in range(1, step):
                        t_k = self._prev_t + k * (t_ns - self._prev_t) // step
                        out.append(PairedFrames(self._prev_index + k, t_k, None, None))
                    self.empty_slots += missing
        out.append(PairedFrames(index, t_ns, left, right))
        self._prev_index, self._prev_t = index, t_ns


def frame_id_gaps(ids: list[int | None]) -> int:
    """Number of camera frames missing from a sequence of FrameIDs (None ignored)."""
    seen = [i for i in ids if i is not None]
    return sum(max(0, b - a - 1) for a, b in zip(seen, seen[1:]))
