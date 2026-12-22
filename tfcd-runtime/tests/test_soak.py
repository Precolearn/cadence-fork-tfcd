"""The physical boundary must be fail-closed even with plausible summaries."""

import json
import os
import struct

import pytest

from tfcd import soak
from tfcd.artifacts import digest
from tfcd.energy import Reading


def test_monotone_tail_wrap_and_damage():
    n = soak.RING + 3
    start = 10**9
    buf = bytearray(soak.SIZE)
    soak.HEAD.pack_into(buf, 0, start, n, start + n * soak.PERIOD, 0)
    for i in range(n):
        due = start + i * soak.PERIOD
        fields = [
            due,
            due + 1,
            due + 101,
            0,
            0,
            i,
            i - 1 if i else 0,
            due - soak.PERIOD if i else 0,
            0,
            0,
            0,
            0,
            18,
            5,
            0,
            0,
            0,
            int(not i),
            due + 99,
            0,
            0,
        ]
        soak.FRAME.pack_into(buf, 4096 + i % soak.RING * soak.FRAME.size, *fields)
    tail = soak.audit_tail(bytes(buf))
    assert (tail["first"], tail["frames"], tail["misses"]) == (3, 4096, 0)
    with pytest.raises(ValueError, match="length"):
        soak.audit_tail(bytes(buf[:-1]))
    for index, value, problem in [
        (0, 1, "nonmonotonic"),
        (18, 0, "nonmonotonic"),
        (13, 81, "invalid decision"),
        (19, 0x7FF8000000000000, "motor"),
        (7, start, "source"),
        (16, 1, "action"),
    ]:
        bad = buf.copy()
        struct.pack_into("<Q", bad, 4096 + 8 * index, value)
        with pytest.raises(ValueError, match=problem):
            soak.audit_tail(bytes(bad))


def test_no_truncated_meter_stream(tmp_path):
    f = tmp_path / "meter"
    f.write_bytes(soak.SAMPLE.pack(1, 2, 3))
    assert list(soak.samples(f)) == [Reading(1, 2, 3)]
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError, match="truncated"):
        list(soak.samples(f))


def test_real_diagnostic_cannot_qualify(tmp_path, capsys):
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) < 2:
        pytest.skip("two allowed logical CPUs required")
    path = tmp_path / "short"
    n = 200
    rc = soak.main(
        [
            "--diagnostic",
            str(n),
            "--core",
            str(cores[0]),
            "--background",
            str(cores[-1]),
            "--output",
            str(path),
        ]
    )
    assert rc == 0, capsys.readouterr()
    r = json.loads((path / "receipt.json").read_bytes())
    assert r["status"] == "DIAGNOSTIC_ONLY" and not r["qualified"] and not r["tenfold_claim"]
    assert r["hashes"]["tail.bin"] == digest(path / "tail.bin")
    s = json.loads((path / "stats.json").read_bytes())
    t = soak.audit_tail((path / "tail.bin").read_bytes())
    assert t["completed"] == n and s["feedback"] == n - 1 and t["misses"] == s["deadline_misses"]
    for profile in (1, 2):
        with pytest.raises(ValueError, match="length"):
            soak.qualify(s, t, n, profile)
    for field, value in (
        ("late_in_core", n),
        ("feedback", n),
        ("start_ns", 0),
        ("failure", 1),
        ("consumer_peak", -1),
    ):
        with pytest.raises(ValueError):
            soak.qualify({**s, field: value}, t, n, 0)
    bad = [*s["latency_us"]]
    bad[0], bad[1] = -1, bad[1] + bad[0] + 1
    with pytest.raises(ValueError, match="histogram"):
        soak.qualify({**s, "latency_us": bad}, t, n, 0)


@pytest.mark.parametrize(("n", "kind"), [(86400000, 1), (28800000, 2)])
def test_long_window_requires_full_coverage_even_with_exact_counts(n, kind):
    t = dict(start_ns=1, finish_ns=n * soak.PERIOD, completed=n, reason="OK", misses=0)
    fields = dict(
        start_ns=t["start_ns"],
        finish_ns=t["finish_ns"],
        completed=n,
        feedback=n - 1,
        awake=5,
        rest=2,
        calm=n - 7,
        failure=0,
        consumer_peak=64,
        deadline_misses=0,
        replayed=1,
        aborted=0,
        over_wall=0,
        expired_at_return=0,
        faults=0,
        worst_tick=n - 1,
        max_latency_ns=8001,
        worst_compute_ns=6000,
        worst_dispatch_ns=2001,
        max_core_ns=6000,
        max_dispatch_ns=2001,
        dispatch_late=0,
        late_in_core=0,
        s2_ns=n * soak.PERIOD - 1,
        s2_start_ns=t["start_ns"],
        s2_end_ns=t["finish_ns"],
        core_us=[0] * 6 + [n] + [0] * 1994,
        latency_us=[0] * 8 + [n] + [0] * 1992,
    )
    soak.qualify(fields, t, n, kind)
    for k in ("aborted", "expired_at_return", "faults", "over_wall"):
        with pytest.raises(ValueError, match="real-time"):
            soak.qualify({**fields, k: 1}, t, n, kind)
    with pytest.raises(ValueError, match="tail violations"):
        soak.qualify(fields, {**t, "misses": 1}, n, kind)
    if kind == 2:
        with pytest.raises(ValueError, match="S2"):
            soak.qualify({**fields, "s2_ns": 10}, t, n, kind)
