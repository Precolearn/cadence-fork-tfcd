import itertools
import json
import subprocess
import sys

import numpy as np
import pytest

from tfcd.cutoff import ActivityWindow
from tfcd.motion_stream import Collector
from tfcd.movement import CHANNELS
from tfcd.rhythm import pattern


def frame(i, x):
    return {"at_ns": i * 40000000, **dict(zip(CHANNELS, x, strict=True))}


def compare(items):
    plain = Collector()
    stream = ActivityWindow()
    prev = 0
    for line in items:
        dense, gap = plain.append(line)
        mask, cut = stream.append(line)
        assert gap == cut
        if gap:
            prev = 0
        if dense is None:
            assert mask is None
            assert stream.mask & prev == prev
            prev = stream.mask
        else:
            assert mask == pattern(dense, relative=False)
            assert mask & prev == prev
            assert stream.mask == 0 and stream.n == 0
            prev = 0
    return stream


def test_quantization_ties_and_offsets():
    rng = np.random.default_rng(7057)
    a = rng.integers(-19968, 19968, (60, 25, 3, 3))
    edges = rng.choice([-1.0, 0.0, 1.0], a.shape)
    u = (a + 0.5) / 128
    x = np.where(edges == 0, u, np.nextafter(u, edges * 157))
    y = rng.uniform(-156, 156, (10, 25, 3, 3))
    # A single first-axis impulse plus baseline variations near the trigger.
    p = np.zeros((12, 25, 3, 3))
    for i in range(12):
        p[i, : i + 1, :, 0] = 1 + i / 20
        p[i, i + 1 :, :, 0] = -(1 + i / 20)
    z = np.concatenate((x, y, p)).reshape(-1, 3, 3).tolist()
    r = compare(frame(i, v) for i, v in enumerate(z))
    assert r.early > 120 and r.checked < len(z) * 3


def test_boundary_triples_and_dead_bands():
    values = list(itertools.product((-156, -0.5, 0.0, 0.5, 156), repeat=3))
    r = compare(frame(i, [list(v)] * 3) for i, v in enumerate(values))
    assert r.early > 0
    for raw in range(648, 660):
        a = np.zeros((25, 3, 3))
        a[12, :, 0] = raw / 128
        compare(frame(i, v) for i, v in enumerate(a.tolist()))


def test_early_success_never_allows_invalid_suffix():
    r = ActivityWindow()
    r.append(frame(0, [[156] * 3] * 3))
    r.append(frame(1, [[-156] * 3] * 3))
    assert r.mask == 7 and r.early == 3
    for x in (float("inf"), float("nan"), -157, True, "0"):
        with pytest.raises(ValueError):
            r.append(frame(2, [[x, 0, 0]] * 3))
        assert r.n == 2 and r.mask == 7
    with pytest.raises(ValueError):
        r.append(frame(1, [[0] * 3] * 3))
    assert r.append(frame(9, [[0] * 3] * 3)) == (None, True)
    assert r.mask == 0 and r.n == 1 and r.checked == 9


def test_per_row_ack_does_not_claim_durability(tmp_path):
    rows = [frame(i, [[1, 0, 0]] * 3) for i in range(51)]
    rows.insert(26, {"segment": True})
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "tfcd.life_feed",
            "--listen",
            "--receipts",
            "--store",
            str(tmp_path / "my"),
        ],
        input=b"".join(json.dumps(row).encode() + b"\n" for row in rows),
        capture_output=True,
        check=True,
    )
    receipts = [json.loads(line) for line in p.stdout.splitlines()]
    assert len(receipts) == 52 and all(not item["physical_authority"] for item in receipts)
    assert receipts[26]["pending"] == 0 and receipts[26]["at_ns"] == 25 * 40000000
    assert [i for i, ack in enumerate(receipts) if "sha256" in ack] == [24, 51]
    assert receipts[-1]["segment"] and receipts[-1]["discarded"] == 1
    assert receipts[-1]["changes"] == 0 and receipts[-1]["revision"] == 2
