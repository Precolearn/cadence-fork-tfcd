from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tfcd import hardware, linux, software
from tfcd.artifacts import BIN, DATA
from tfcd.energy import Interval, Limits, Reading, increment, integrate, ratio
from tfcd.trace import Trace, counters, distribution, load_evidence, worker_budget


def test_raw_load_requires_full_brackets_and_debits_all_possible_drain():
    m = dict(
        epoch=20,
        end=1000,
        bg_start=21,
        bg_end=1001,
        bg_cpu=993,
        bg_raw_start=11,
        bg_raw_end=1011,
        raw_before=1,
        raw_inner_end=1001,
        raw_after=1002,
    )
    r = load_evidence(m)
    assert r["load_qualified"] and not r["adjusted_clock"]["cpu_clocks_consistent"]
    assert r["in_window_cpu_lower_ns"] == 983 and r["window_upper_ns"] == 1001
    assert not load_evidence({**m, "bg_cpu": 1001})["load_qualified"]
    assert not load_evidence({**m, "raw_after": 1201})["load_qualified"]
    assert not load_evidence({**m, "bg_raw_end": 1201})["load_qualified"]
    with pytest.raises(ValueError, match="brackets"):
        load_evidence({**m, "bg_start": 8})
    del m["raw_before"]
    with pytest.raises(ValueError, match="incomplete"):
        load_evidence(m)


def test_load_clocks_and_drain():
    assert worker_budget(100, 1100, 100, 1100, 900)["load_qualified"]
    assert not worker_budget(100, 1100, 100, 1100, 899)["load_qualified"]
    inconsistent = worker_budget(100, 1100, 100, 1100, 1001)
    assert not inconsistent["cpu_clocks_consistent"] and not inconsistent["load_qualified"]
    assert inconsistent["cpu_fraction"] > 1 and inconsistent["in_window_fraction_lower"] == 0
    assert not worker_budget(100, 1100, 100, 2200, 1950)["load_qualified"]
    assert not worker_budget(100, 1100, 350, 1100, 750)["load_qualified"]
    assert worker_budget(100, 1100, 90, 1200, 1010)["in_window_cpu_lower_ns"] == 900
    assert not worker_budget(100, 1100, 1200, 1700, 500)["load_qualified"]
    with pytest.raises(ValueError, match="interval"):
        worker_budget(100, 1100, 500, 500, 10)


@given(st.integers(0, 999999), st.integers(0, 99990))
def test_modulo_single_wrap(initial, energy):
    a = Reading(100, 101, initial)
    b = Reading(1_000_100, 1_000_101, (initial + energy) % 10**6)
    assert increment(a, b, 10**6, Limits(100, 0, 1)) == (energy, initial + energy >= 10**6)


def test_impossible_wrap_reset_stuck_lag():
    limits = Limits(100, 0, 1)
    with pytest.raises(ValueError, match="multiple wraps"):
        increment(Reading(1, 1, 10), Reading(10_000_001, 10_000_001, 100), 10**6, limits)
    with pytest.raises(ValueError, match="reset"):
        increment(Reading(1, 1, 1000), Reading(100_001, 100_001, 0), 10**6, limits)
    with pytest.raises(ValueError, match="nonmonotonic"):
        increment(Reading(1, 12, 0), Reading(12, 15, 0), 10**6, limits)
    observed = [Reading(1000 * k, 1000 * k + 10, 202) for k in range(1, 10)]
    with pytest.raises(ValueError, match="positive energy"):
        integrate(observed, 10**6, 1200, 8000, limits)
    with pytest.raises(ValueError, match="boundaries"):
        integrate(observed, 10**6, 1200, 8000, Limits(100, 8500, 1))
    with pytest.raises(ValueError, match="range"):
        increment(Reading(1, 1, 0), Reading(2, 2, 10**6), 10**6, limits)


def test_physical_interval_straddles_known_truth_and_uses_worst_pair():
    samples = [Reading(1000 * i, 1000 * i + 5, (900 + i * 90) % 1000) for i in range(1, 40)]
    bound = integrate(samples, 1000, 2050, 37200, Limits(100, 10, 1))
    assert bound.wraps == 4 and bound.lower_uj <= 3163.5 <= bound.upper_uj
    calm = Interval(9, 11, 0, 100, (0, 99), (2, 97))
    full = Interval(110, 120, 0, 100, (0, 99), (2, 97))
    tilted = Interval(109, 121, 0, 100, (0, 99), (2, 97))
    assert ratio([calm], [full]) == (10.0, True)
    assert not ratio([calm, calm], [full, tilted])[1]
    with pytest.raises(ValueError):
        ratio([], [])


def test_cpu_meter_irq_and_schedule_protections(tmp_path, monkeypatch):
    assert linux.ids("2,4-5,7") == {2, 4, 5, 7}
    for bad in ("3-1", "-2", "1:2", "100000", "3,,5"):
        with pytest.raises(ValueError):
            linux.ids(bad)
    fake = tmp_path / "energy1_input"
    fake.write_text("16")
    with pytest.raises(ValueError):
        linux.meter(0, fake, 2**32)
    raw = "  CPU1 CPU3\n31:  0  42  example\nERR: 0\nNMI: 3 2\n"
    monkeypatch.setattr(linux, "_read", lambda path: raw)
    assert linux._interrupts("table", 3) == {"31": 42, "NMI": 2}
    with pytest.raises(ValueError):
        linux._interrupts("table", 0)
    old = linux.Activity({"idle": 2}, {"1": 10}, {"TIMER": 8})
    new = linux.Activity({"idle": 8}, {"1": 17}, {"TIMER": 11})
    assert new.since(old)["irq_counts"] == {"1": 7}
    assert new.since(old)["softirq_counts"] == {"TIMER": 3}
    with pytest.raises(ValueError):
        old.since(new)
    for args in (
        (0, 3, 3, 0, 3),
        (77, 20, 19, 0, 20),
        (77, 19, 19, 1, 19),
        (77, 19, 19, 0, 22),
        (2**64, 20, 20, 0, 20),
    ):
        with pytest.raises(ValueError):
            hardware._pmu(*args)
    assert hardware._pmu(700, 1000, 1000, 0, 1001)["value"] == 700
    with pytest.raises(ValueError):
        hardware.Run(10**6, 10**6, 2 * 10**6, 80, Limits())


def test_blocked_cannot_spawn_or_overwrite(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("measurement must not start")

    monkeypatch.setattr(hardware, "_run", forbidden)
    for mode in ("--preflight", "--run"):
        dest = tmp_path / mode.lstrip("-")
        assert hardware.main([mode, "--output", str(dest), "--core", "65537"]) == 2
        file = dest / "certificate.json"
        original = file.read_bytes()
        doc = json.loads(original)
        assert doc["G3b"] is False and doc["status"] == "BLOCKED"
        assert doc["blockers"] and doc["conservative_ratio"] is None
        assert doc["deadline_passed"] is None and doc["energy_passed"] is None
        assert hardware.main(["--run", "--output", str(dest)]) == 2
        assert file.read_bytes() == original
    dest = tmp_path / "software"
    assert software.main(["--output", str(dest), "--core", "0", "--background", "0"]) == 2
    assert json.loads((dest / "certificate.json").read_bytes())["G3a"] is False


def test_ties_and_duplicate_counters(tmp_path):
    assert distribution(np.arange(1, 1001))["p999"] == 999
    (tmp_path / "measured.tsv").write_text("n\t2\nn\t3\n")
    with pytest.raises(ValueError):
        counters(tmp_path)


@pytest.mark.parametrize("worker", [0, 1])
def test_native_replay_detects_trace_corruption(tmp_path, worker):
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) < 2:
        pytest.skip("needs two schedulable Linux CPUs")
    cfg = [str(DATA / "models.bin"), str(DATA / "inputs.bin"), "20", "680"]
    run = [
        str(BIN / "tfcd-probe"),
        *cfg,
        str(cores[-2]),
        str(cores[-1]),
        str(worker),
        str(worker),
        "0",
        "50000",
        "8000000",
        "0",
    ]
    subprocess.run(run, cwd=tmp_path, check=True, timeout=30)
    t = Trace.read(tmp_path)
    assert t.summary()["count"] == 13600
    with pytest.raises(ValueError, match="full founder"):
        software.qualify(t, {})
    replay = [str(BIN / "tfcd-replay"), *cfg, "8000000", str(worker)]
    result = subprocess.run(replay, cwd=tmp_path, check=True, timeout=60, capture_output=True)
    assert json.loads(result.stdout)["mismatches"] == 0
    if worker:
        row = np.flatnonzero(t.frames[:, 5])[0]
        t.frames[row, 8] ^= 1
    else:
        t.frames[5, 16] ^= 1
    t.frames.tofile(tmp_path / "frames.bin")
    with pytest.raises(ValueError):
        Trace.read(tmp_path)
    bad = subprocess.run(replay, cwd=tmp_path, timeout=60, capture_output=True)
    assert bad.returncode != 0 and b"mismatch" in bad.stderr
    Path(tmp_path / "frames.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="size"):
        Trace.read(tmp_path)


def test_withdrawal_classification(tmp_path):
    cfg = hardware.Run(10**6, 10**6, 8 * 10**6, 80, Limits())
    failed = np.zeros((2, 21), "<i8")
    failed[1, :5] = [1_100_000, 2_200_000, 2_205_000, 5_000, 9_700]
    failed[1, 17] = 1
    failed.tofile(tmp_path / "partial.bin")
    (tmp_path / "native.log").write_text("withdrawn at 1 wait_ns=213 heap=0 locks=0\n")
    hardware._diagnose_partial(tmp_path, cfg)
    doc = json.loads((tmp_path / "withdrawal.json").read_bytes())
    assert doc["late_before_entry"] and doc["deadline_missed"] and doc["local"]
    assert doc["native_diagnostic"]["wait_ns"] == 213 and doc["core_ns"] == 5000
    assert doc["core_cpu_ns"] == 4700 and doc["snapshot_age_at_return_ns"] is None


@pytest.mark.parametrize(
    ("lower", "saving", "tenfold"),
    [(99, False, False), (100, False, False), (101, True, False), (999, True, False), (1000, True, True)],
)
def test_deadline_independent_of_tenfold(lower, saving, tenfold):
    from tfcd.energy import Interval

    def bound(a, b):
        return Interval(a, b, 0, 4, (0, 3), (1, 2))

    windows = {False: [bound(72, 100), bound(71, 80)], True: [bound(lower, 2001), bound(1500, 1900)]}
    result = hardware._verdict(hardware.Run(10**6, 10**6, 8000000, 90, Limits()), windows)
    assert result["G3b"] and result["deadline_passed"]
    assert result["energy_passed"] == tenfold and not result["tenfold_claim"]
    assert result["positive_saving"] == saving
    assert not hardware._verdict(hardware.Run(10**6, 10**6, 8000000, 80, Limits()), windows)["G3b"]
