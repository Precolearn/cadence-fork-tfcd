"""Credit belongs to the action whose outcome the observer actually evaluated."""

import hashlib
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from attribution_eval import FIELDS, RUNS, check_path, metrics, reduce_paths, relay, select
from check_attribution import MODES, borrow, pool, summarize
from check_attribution_bound import examples


@pytest.mark.parametrize(("a", "i", "target"), tuple(product([0, 1], repeat=3)))
def test_unique_virtual_credit_and_raw_or_echo_error(a, i, target):
    observed, inferred, bit = relay(a, i, target, "linked", False)
    assert observed == int(i == target)
    assert bit == (a == target)
    assert inferred == target
    raw = relay(a, i, target, "raw", False)
    assert raw[:2] == (observed, target)
    assert raw[2] == (i == target)
    echo = relay(a, i, target, "echo", False)
    assert echo[0] == int(a == target)
    assert echo[1] == target ^ (a ^ i)
    assert echo[2] == raw[2]
    assert relay(a, i, target, "once", False) == echo
    assert relay(a, i, target, "once", True) == (observed, inferred, bit)
    assert len({relay(a, a, target, key, False) for _, key in RUNS}) == 1


def test_table_is_exclusive_and_agrees_with_conversion():
    bits, cases = examples()
    assert len(cases) == 8
    for a, i, r in product([0, 1], repeat=3):
        target = i if r else 1 - i
        assert (bits >> (4 * a + 2 * i + r)) & 1 == relay(a, i, target, "linked", False)[2]


@pytest.mark.parametrize(
    ("last", "n", "old", "recent", "base", "ok"),
    [
        (42, 60, 9, 6, 3, True),
        (42, 60, 10, 6, 3, False),
        (41, 60, 9, 6, 3, False),
        (50, 69, 9, 6, 3, True),
        (50, 70, 9, 6, 3, False),
        (50, 69, 9, 5, 1, False),
        (50, 69, 9, 6, 4, False),
        (50, 69, 9, 8, 5, True),
    ],
)
def test_observable_window_boundaries(last, n, old, recent, base, ok):
    c, h = np.zeros(n, int), np.zeros(n, int)
    c[last - 40 : last - 40 + old] = 1
    c[n - recent :] = 1
    h[n - base :] = 1
    assert bool(borrow(last, list(zip(c, h, strict=True)))) == ok
    for name in ("CA", "CH"):
        assert select(n, last, 0, 0, 1, name, np.r_[0, c.cumsum()], np.r_[0, h.cumsum()]) == int(ok)
    assert select(n, last, 0, 1, 0, "H", [], []) == 1
    assert select(59, 57, 1, 0, 0, "CH", [], []) == 1


def test_an_unexposed_stream_cannot_drift_at_the_end():
    x = np.zeros((680, 8), np.uint8)
    a = x, np.zeros(4).tobytes(), hashlib.sha256(b"baseline").digest()
    bad = x, a[1], hashlib.sha256(b"different").digest()
    with pytest.raises(RuntimeError, match="unexposed"):
        check_path(bad, a, a, x[:, 4], "echo")
    x[82, 4] = 1
    altered = x.copy()
    altered[81, 1] = 1
    with pytest.raises(RuntimeError, match="premature"):
        check_path((altered, *a[1:]), a, a, x[:, 4], "once")
    with pytest.raises(RuntimeError, match="credit"):
        check_path(bad, a, a, x[:, 4], "linked")


@pytest.mark.parametrize("seed", [3, 6, 77])
def test_independent_loss_and_misassignment_accounting(seed):
    r = np.random.default_rng(seed)
    x, y = r.integers(2, size=(2, 680), dtype=np.uint8)
    pair = r.integers(2, size=(680, 8), dtype=np.uint8)
    changed = r.integers(2, size=(680, 8), dtype=np.uint8)
    focus = np.zeros(680, bool)
    focus[161:181] = True
    for policy in ["A", "H", "CH", "CA"]:
        path = (changed, b"", b"new")
        ref = (pair, b"", b"old")
        record = metrics(path, ref, policy, x, y, focus)
        actual = summarize(
            ([bytes(row) for row in changed], *path[1:]),
            ([bytes(row) for row in pair], *ref[1:]),
            policy,
            (None, x.tolist(), y.tolist()),
            160,
        )
        assert actual == record
        assert len(record) == len(FIELDS)
        assert record[10] + record[11] + record[12] == 1
        assert abs(record[15]) <= record[9]


def test_cell_requires_all_trajectories_and_direct_gain_is_attainable():
    assert MODES == RUNS
    row = [620, 500, 500, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 18, 0, 0]
    a = np.tile(row, (60, 13, 1))
    assert reduce_paths(a) == pool(a.tolist())
    with pytest.raises(RuntimeError, match="sample count"):
        reduce_paths(a[:-1])
    a[0, 2, 1] += 2
    with pytest.raises(RuntimeError, match="swap balance"):
        reduce_paths(a)


def test_single_world_contributes_one_digest_even_with_thirteen_paths(monkeypatch):
    import check_attribution as audit

    records = [(0,) * 7] * 680
    world = (records, [0] * 680, [0] * 680)
    packet = [bytes([0, 0, 0, 0, 0, 1, 0, 1])] * 680
    frames, state = bytes(32), bytes([1]) * 32
    monkeypatch.setattr(audit, "checklist", lambda *args: [([False] * 9,)] * 680)
    monkeypatch.setattr(audit, "shadow", lambda *args: (packet, frames, state))
    group = hashlib.sha256(b"inputs")
    scores = audit.study(None, None, None, world, -100, group)
    assert len(scores) == 13
    one = b"".join(packet) + frames + state
    digest = hashlib.sha256(one * 13).digest()
    assert group.digest() == hashlib.sha256(b"inputs" + digest).digest()
    assert group.digest() != hashlib.sha256(b"inputs" + one * 13).digest()
