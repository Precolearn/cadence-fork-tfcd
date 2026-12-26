"""A bounded 4,096-record tail can falsify, never certify, the full run."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from recheck import check_soak
from trial_receipts import check_resources, check_soak_host, check_tail

from tfcd import soak
from tfcd.artifacts import digest


def counterexample(n=100, *, age=1, seal=7999):
    # No clock, controller or disk in this fixture. Only the retained frames are constructed.
    start = 10**9
    end = start + n * soak.PERIOD
    buf = bytearray(soak.SIZE)
    soak.HEAD.pack_into(buf, 0, start, n, end, 0)
    for i in range(max(0, n - soak.RING), n):
        due = start + i * soak.PERIOD
        source = i - age
        item = [
            due,
            due,
            due + 8001,
            0,
            0,
            max(0, source + 1),
            max(0, source),
            start + source * soak.PERIOD if source >= 0 else 0,
            0,
            0,
            0,
            0,
            18,
            5,
            0,
            0,
            0,
            int(source < 0),
            due + seal,
            0,
            0,
        ]
        soak.FRAME.pack_into(buf, 4096 + i % soak.RING * soak.FRAME.size, *item)
    stats = dict(
        start_ns=start,
        finish_ns=end,
        completed=n,
        feedback=n - 1,
        failure=0,
        awake=0,
        calm=n,
        rest=0,
        consumer_peak=64,
        deadline_misses=0,
        replayed=1,
        aborted=0,
        over_wall=0,
        expired_at_return=n - age if age == 8 else 0,
        faults=0,
        worst_tick=0,
        max_latency_ns=8001,
        worst_compute_ns=8001,
        worst_dispatch_ns=0,
        max_micro_ns=1,
        max_core_ns=8001,
        max_dispatch_ns=0,
        dispatch_late=0,
        late_in_core=0,
        core_us=[0] * 8 + [n] + [0] * 1992,
        latency_us=[0] * 8 + [n] + [0] * 1992,
        fallback=age,
    )
    return buf, stats


def edit(buf, tick, **updates):
    pos = 4096 + tick % soak.RING * soak.FRAME.size
    row = list(soak.FRAME.unpack_from(buf, pos))
    index = dict(entered=1, issued=2, safe=17, seal=18, mode=11)
    for name, offset in updates.items():
        j = index[name]
        row[j] = offset + (row[0] if j in (1, 2, 18) else 0)
    soak.FRAME.pack_into(buf, pos, *row)


def prior_checks(buf, stats):
    t = soak.audit_tail(buf)
    soak.qualify(stats, t, stats["completed"], 0)
    return t


def test_seal_and_return_are_distinct_observations():
    buf, stats = counterexample(age=8, seal=0)
    t = prior_checks(buf, stats)
    check_tail(buf, t, stats)
    assert stats["expired_at_return"] == 92
    with pytest.raises(RuntimeError, match="expired_at_return"):
        check_tail(buf, t, dict(stats, expired_at_return=0))
    # A nanosecond later, the actor already had to fall back at seal.
    edit(buf, 99, seal=1)
    assert t == prior_checks(buf, stats)
    with pytest.raises(RuntimeError, match="expired snapshot at seal"):
        check_tail(buf, t, stats)


@pytest.mark.parametrize("length", [100, soak.RING, soak.RING + 103, 86_400_000])
def test_wrap_uses_absolute_ticks_and_first_maximum(length):
    buf, stats = counterexample(length)
    t = soak.audit_tail(buf)
    check_tail(buf, t, stats)
    with pytest.raises(RuntimeError, match="earlier worst tick"):
        check_tail(buf, t, dict(stats, worst_tick=length - 1))
    edit(buf, length - 1, safe=2)
    assert soak.audit_tail(buf) == t
    with pytest.raises(RuntimeError, match="detached frame"):
        check_tail(buf, t, stats)


@pytest.mark.parametrize(
    "change,expect",
    [
        ("issued", "measured maximum"),
        ("dispatch", "dispatch maximum"),
        ("maximum", "dispatch maximum"),
        ("latency_bin", "latency_us histogram"),
        ("core_bin", "core_us histogram"),
        ("mode", "inconsistent calm"),
        ("stale_count", "inconsistent expired_at_return"),
        ("local", "inconsistent fallback"),
        ("worker", "worker maximum"),
        ("aborted", "worker maximum"),
        ("worst", "wrong worst tick"),
    ],
)
def test_aggregate_cannot_hide_a_retained_counterexample(change, expect):
    buf, stats = counterexample()
    if change == "issued":
        edit(buf, 70, issued=900_002)
    elif change == "dispatch":
        edit(buf, 70, entered=1)
    elif change == "maximum":
        stats["max_dispatch_ns"] = 1_000_010
    elif change == "latency_bin":
        edit(buf, 70, issued=7000, seal=6999)
    elif change == "core_bin":
        stats["max_dispatch_ns"] = 1200
        edit(buf, 70, entered=1200)
    elif change == "mode":
        edit(buf, 70, mode=1)
    elif change == "stale_count":
        stats["expired_at_return"] = 1
    elif change == "local":
        edit(buf, 70, safe=1)
    elif change == "worker":
        stats["max_micro_ns"] = 2_000_000
    elif change == "aborted":
        stats["aborted"] = 1
    elif change == "worst":
        stats.update(max_dispatch_ns=1, worst_dispatch_ns=1, worst_compute_ns=8000)
    t = prior_checks(buf, stats)
    with pytest.raises(RuntimeError, match=expect):
        check_tail(buf, t, stats)


def write_diagnostic(path, buf, stats, **updates):
    (path / "stats.json").write_text(json.dumps(stats))
    (path / "tail.bin").write_bytes(buf)
    r = dict(
        schema="soak.v1",
        period_ns=soak.PERIOD,
        tail_capacity=soak.RING,
        profile="diagnostic",
        status="DIAGNOSTIC_ONLY",
        qualified=False,
        physical_authority=False,
        exit_code=0,
        requested=stats["completed"],
        tail=soak.audit_tail(buf),
        metrics={k: v for k, v in stats.items() if not k.endswith("_us")},
        hashes={k: digest(path / k) for k in ("tail.bin", "stats.json")},
    )
    r.update(updates)
    (path / "receipt.json").write_text(json.dumps(r))


def test_recheck_crosschecks_even_after_rehashing(tmp_path):
    buf, stats = counterexample()
    write_diagnostic(tmp_path, buf, stats)
    assert check_soak(tmp_path) == dict(profile="diagnostic", events=100, misses=0)
    edit(buf, 70, issued=900_002)
    write_diagnostic(tmp_path, buf, stats)
    with pytest.raises(RuntimeError, match="measured maximum"):
        check_soak(tmp_path)


@pytest.mark.parametrize(
    "update",
    [
        {"period_ns": 1},
        {"exit_code": False},
        {"qualified": 0},
        {"schema": "trial"},
        {"physical_authority": True},
        {"tail_capacity": 8192},
        {"requested": 100.0},
    ],
)
def test_identity_and_authority_are_checked(tmp_path, update):
    write_diagnostic(tmp_path, *counterexample(), **update)
    with pytest.raises(ValueError):
        check_soak(tmp_path)


def host_fields():
    return dict(
        host=dict(
            preempt_rt=True,
            virtualization=[],
            idle_poll=False,
            platform="x86_64",
            schedstats="1",
            perf_errno=0,
            foreground=2,
            background=4,
            housekeeping=0,
            allowed=[0, 2, 4],
            isolated=[2, 3, 4, 5],
            siblings=[3, 5],
        ),
        interrupts={str(i): dict(ticks=dict(system=0, nice=0, user=0, steal=0)) for i in range(2, 6)},
    )


@pytest.mark.parametrize(
    "change",
    [
        {"virtualization": ["hypervisor"]},
        {"idle_poll": True},
        {"preempt_rt": False},
        {"schedstats": 0},
        {"perf_errno": False},
        {"isolated": [2, 4]},
        {"allowed": [0, 2]},
        {"siblings": [3, 4]},
        {"foreground": 4},
        {"housekeeping": 2},
        {"background": True},
        {"allowed": [0, 2, 4, 4]},
    ],
)
def test_recorded_run_cannot_contradict_its_own_preflight(change):
    fields = host_fields()
    check_soak_host(fields)
    fields["host"].update(change)
    with pytest.raises(RuntimeError):
        check_soak_host(fields)


def test_sibling_ticks_and_partial_activity_cannot_be_accepted():
    fields = host_fields()
    activity = fields["interrupts"]
    activity["2"]["ticks"]["user"] = 9
    check_soak_host(fields)
    activity["2"]["ticks"]["steal"] = 1
    with pytest.raises(RuntimeError, match="stolen"):
        check_soak_host(fields)
    activity["2"]["ticks"]["steal"] = 0
    activity["5"]["ticks"]["user"] = 1
    with pytest.raises(RuntimeError, match="SMT activity"):
        check_soak_host(fields)
    del activity["5"]
    with pytest.raises(RuntimeError, match="missing CPU activity"):
        check_soak_host(fields)


def resource_check(rows, profile=1, samples=None):
    receipt = dict(
        initial_memory_bytes=[500, 400], samples=len(rows) if samples is None else samples, requested=3000
    )
    stats = dict(start_ns=1_000_000_000, finish_ns=4_000_000_000)
    check_resources(map(json.dumps, rows), receipt, stats, profile)


def test_monitor_respects_the_acquisition_clock():
    points = [[700_000_000, 0, 500, 400], [1_700_000_000, 700, 490, 400], [2_700_000_000, 1700, 480, 400]]
    resource_check(points)
    # The initial observation takes its timestamp before the read of the shared epoch.
    resource_check([[1, 0, 500, 400], *points[1:]])
    with pytest.raises(RuntimeError, match="sampling"):
        resource_check(points, samples=4)
    thermal = [[*row, -1000, 100, 120] for row in points]
    resource_check(thermal, profile=2)
    thermal[-1][-1] = 0
    with pytest.raises(RuntimeError, match="thermal"):
        resource_check(thermal, profile=2)


@pytest.mark.parametrize(
    "index,column,value",
    [
        (1, 0, 700_000_001),
        (1, 0, 1_699_999_999),
        (0, 0, 1_000_000_000),
        (2, 0, 4_000_000_001),
        (2, 1, 699),
        (2, 1, 3001),
        (2, 1, False),
        (0, 2, 499),
        (1, 2, 501),
        (2, 3, 401),
    ],
)
def test_resource_rows_need_real_temporal_coverage(index, column, value):
    points = [[700_000_000, 0, 500, 400], [1_700_000_000, 700, 490, 400], [2_700_000_000, 1700, 480, 400]]
    points[index][column] = value
    with pytest.raises(RuntimeError):
        resource_check(points)
