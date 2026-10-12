"""StereoPairer: timestamp pairing, one-sided drops, gap filling (app.capture.sync)."""

from __future__ import annotations

from app.capture.sync import StereoPairer, TaggedFrame, frame_id_gaps

P = 50_000_000  # 20 fps


def _f(k, jitter=0, fid=None):
    return TaggedFrame(image=k, t_ns=k * P + jitter, frame_id=k if fid is None else fid)


def _run(left_ks, right_ks, **kw):
    p = StereoPairer(P, **kw)
    out = []
    for kl, kr in zip(left_ks, right_ks):  # lockstep reads, like FlirCapture.read()
        if kl is not None:
            p.push("left", _f(kl, jitter=200))
        if kr is not None:
            p.push("right", _f(kr, jitter=-300))
        out += p.pop_ready()
    out += p.flush()
    return p, out


def _sides(slot):
    return (
        None if slot.left is None else slot.left.image,
        None if slot.right is None else slot.right.image,
    )


def test_in_order_pairs():
    p, out = _run(range(10), range(10))
    assert [s.index for s in out] == list(range(10))
    assert all(_sides(s) == (s.index, s.index) for s in out)
    assert p.unpaired == {"left": 0, "right": 0} and p.empty_slots == 0


def test_left_drop_is_marked_and_later_pairs_stay_aligned():
    left = [0, 1, 2, 4, 5, 6, 7]  # left camera lost exposure 3
    right = [0, 1, 2, 3, 4, 5, 6, 7]
    p, out = _run(left + [None], right)
    by_index = {s.index: _sides(s) for s in out}
    assert by_index[3] == (None, 3)
    assert all(by_index[k] == (k, k) for k in (0, 1, 2, 4, 5, 6, 7))
    assert p.unpaired["right"] == 1


def test_late_burst_still_pairs_by_time():
    # right arrives two reads late (host hiccup) but timestamps are intact
    p = StereoPairer(P)
    out = []
    for k in range(6):
        p.push("left", _f(k))
        out += p.pop_ready()
    for k in range(6):
        p.push("right", _f(k, jitter=100))
        out += p.pop_ready()
    out += p.flush()
    assert [_sides(s) for s in out] == [(k, k) for k in range(6)]


def test_both_side_gap_is_filled():
    p, out = _run([0, 1, 4, 5], [0, 1, 4, 5])
    assert [s.index for s in out] == [0, 1, 2, 3, 4, 5]
    assert _sides(out[2]) == (None, None) and _sides(out[3]) == (None, None)
    assert p.empty_slots == 2


def test_long_gap_not_filled_beyond_cap():
    p, out = _run([0, 1, 50], [0, 1, 50], max_fill_frames=10)
    assert [s.index for s in out] == [0, 1, 50]
    assert p.skipped_slots == 48


def test_dead_camera_frames_emitted_alone_after_wait():
    p = StereoPairer(P, max_wait_ns=3 * P)
    out = []
    for k in range(8):
        p.push("left", _f(k))
        out += p.pop_ready()
    assert [s.index for s in out] == [0, 1, 2, 3, 4]  # newest 3 periods still waiting
    assert all(s.right is None for s in out)


def test_period_refined_from_observed_intervals():
    # actual rate 1 % slower than nominal: over 500 frames a fixed nominal period
    # would mis-index by 5 frames; the refined period keeps indices exact.
    actual = int(P * 1.01)
    p = StereoPairer(P)
    out = []
    for k in range(500):
        p.push("left", TaggedFrame(k, k * actual))
        p.push("right", TaggedFrame(k, k * actual + 500))
        out += p.pop_ready()
    assert out[-1].index == 499


def test_frame_id_gaps():
    assert frame_id_gaps([10, 11, 12, 15, None, 16]) == 2
    assert frame_id_gaps([]) == 0
