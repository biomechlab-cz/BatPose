"""FlirCapture.read() pairing logic against a fake PySpin (no hardware needed).

The fake cameras have independent clocks (right ≈ 2.07 s ahead, like the real rig),
expose chunk FrameIDs and a working TimestampLatch, and can lose exposures.
"""

from __future__ import annotations

import sys
import time
import types

import numpy as np
import pytest

P = 50_000_000  # 20 fps
RIGHT_CLOCK_ORIGIN = 2_067_000_000


class _SpinErr(Exception):
    pass


def _fake_pyspin():
    m = types.ModuleType("PySpin")
    m.SpinnakerException = _SpinErr
    m.PixelFormatInterfaceClass_GetName = lambda _v: "BayerRG8"
    m.CCommandPtr = m.CIntegerPtr = m.CBooleanPtr = m.CEnumerationPtr = lambda node: node
    m.IsAvailable = m.IsWritable = m.IsReadable = lambda node: node is not None
    return m


class _Node:
    def __init__(self, execute=None, value=None):
        self._execute, self._value = execute, value

    def Execute(self):  # noqa: N802
        self._execute()

    def GetValue(self):  # noqa: N802
        return self._value()


class _Img:
    def __init__(self, ts, fid):
        self._ts, self._fid = ts, fid
        self._raw = np.full((8, 8), fid % 255, np.uint8)

    def IsIncomplete(self):  # noqa: N802
        return False

    def GetTimeStamp(self):  # noqa: N802
        return self._ts

    def GetChunkData(self):  # noqa: N802
        return types.SimpleNamespace(GetFrameID=lambda: self._fid, GetTimestamp=lambda: self._ts)

    def GetNDArray(self):  # noqa: N802
        return self._raw

    def Release(self):  # noqa: N802
        pass


class _Cam:
    """Delivers exposures k (minus *drops*) stamped on its own clock."""

    def __init__(self, t0_host, n, clock_origin=0, drops=()):
        self._origin = clock_origin
        self._latched = 0
        self._imgs = [
            _Img(t0_host + k * P + clock_origin, k) for k in range(n) if k not in set(drops)
        ]
        self.PixelFormat = types.SimpleNamespace(GetValue=lambda: 0)

    def GetNodeMap(self):  # noqa: N802
        def latch():
            self._latched = time.perf_counter_ns() + self._origin

        nodes = {
            "TimestampLatch": _Node(execute=latch),
            "TimestampLatchValue": _Node(value=lambda: self._latched),
        }
        return types.SimpleNamespace(GetNode=lambda name: nodes.get(name))

    def GetNextImage(self, _timeout):  # noqa: N802
        if not self._imgs:
            raise _SpinErr("timeout")
        return self._imgs.pop(0)


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setitem(sys.modules, "PySpin", _fake_pyspin())
    from app.capture.flir import FlirCapture

    def make(n=12, drops_left=(), drops_right=()):
        cap = FlirCapture(fps=20.0, sync=True)
        t0 = time.perf_counter_ns() - 5 * 10**9  # exposures 5 s ago (any past time works)
        cap._cam_left = _Cam(t0, n, drops=drops_left)
        cap._cam_right = _Cam(t0 + 300_000, n, RIGHT_CLOCK_ORIGIN, drops=drops_right)
        cap._start_pairing()
        return cap

    return make


def _drain(cap):
    out = []
    while (f := cap.read()) is not None:
        out.append(f)
    return out


def test_pairs_by_common_clock_despite_clock_offset(capture):
    cap = capture()
    frames = _drain(cap)
    assert cap.sync_info()["unpaired_frames"] == {"left": 0, "right": 0}
    assert [f.frame_index for f in frames] == list(range(12))
    assert all(f.frame_id_left == f.frame_id_right == f.frame_index for f in frames)
    assert frames[0].clock_alignment == "latch"
    # Raw clocks are ~2.07 s apart; aligned times differ only by the true 0.3 ms.
    assert abs(frames[0].hw_timestamp_right_ns - frames[0].hw_timestamp_left_ns) > 2e9
    assert all(abs(f.hw_delta_us - 300) < 50 for f in frames)


def test_lost_exposure_marked_not_shifted(capture):
    cap = capture(drops_right=(4,))
    frames = _drain(cap)
    assert [f.frame_index for f in frames] == list(range(12))
    slot4 = frames[4]
    assert slot4.valid_left and not slot4.valid_right
    assert slot4.frame_right.shape == slot4.frame_left.shape
    # every other slot still pairs the same exposure on both cameras
    assert all(f.frame_id_left == f.frame_id_right for f in frames if f.valid_right)
    assert frames[-1].dropped_frames == 1


def test_without_latch_falls_back_to_arrival(capture, monkeypatch):
    import app.capture.flir as flir

    monkeypatch.setattr(flir, "_latch_clock_offset", lambda cam, label="?": None)
    cap = capture()
    frames = _drain(cap)
    assert frames[0].clock_alignment == "arrival"
    assert len(frames) == 12  # pairs still found (arrival offsets ≈ equal here)
