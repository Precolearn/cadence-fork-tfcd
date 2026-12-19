"""Synthetic ledgers for the five-way panel. No policy training or physical metering."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import panel06

    return panel06


def test_three_complete_rotations_and_disjoint_seeds(study):
    assert study.SEEDS == tuple(range(42, 57))
    assert study.ARMS == ("raw", "selective", "guarded", "adaptive", "lm")
    schedule = list(study.order(study.SEEDS))
    for rotation in range(3):
        block = schedule[rotation * 25 : (rotation + 1) * 25]
        for pos in range(5):
            assert {arm for _, arm in block[pos::5]} == set(study.ARMS)
    assert study.group([0, 1, 2]) == "pilot"
    assert study.group([21, 32]) == "diagnostic"
    for invalid in ([], [True], [0, 21], [21, 42], [3], [42, 42]):
        with pytest.raises(ValueError, match="seeds"):
            list(study.order(invalid))
    with pytest.raises(ValueError, match="incomplete"):
        study.panel([], [42])
    assert {name for name, _ in study.sources()} == {
        name for name, _ in study.panel05.sources()
    } | {f"benchmarks/tcfd/{name}.py" for name in ("adaptive", "panel06", "audit05", "goal06")}


def scripted(study, arm, seed, offset):
    def point(t):
        zone = "intel-rapl:0/package-0"
        return dict(
            monotonic_ns=t, energy_uj={zone: t * 1_000_000}, max_energy_range_uj={zone: 10**12}
        )

    episodes = []
    for i, (phase, batch) in enumerate(study.duel.stream(seed, False), 1):
        n = 96 + int(phase != "direct")
        t = offset + 2 * i
        work = dict(proposals=n + 1, executions=n, outcomes=n)
        if arm != "lm":
            work.update(routine=n + 1, sweeps=100, routine_sweeps=100, graph_sweep_edges=41600)
        if arm in ("selective", "guarded", "adaptive") and i in (8, 12, 16):
            work["changes"] = 2
        ep = dict(
            start=point(t),
            stop=point(t + 1),
            cpu_ns=96_000_000,
            phase=phase,
            before=dict(history=False, synapses=416),
            decision=None,
            work=work,
            actions="".join(str(target) for _, _, target in batch),
            probe=dict(choices=[0, 1], hits=2),
            events=[],
            alarm_steps=[],
        )
        if i in (3, 19):
            ep["windows"] = [0, 1] * 8
        episodes.append(ep)
    return dict(seed=seed, arm=arm, episodes=episodes, final={})


def test_costs_and_two_audit_paths(study, monkeypatch):
    from benchmarks.tcfd import adaptive

    calls = []

    def check(row):
        calls.append(row["arm"])
        if row["episodes"][0]["events"]:
            raise ValueError("adaptive event")

    monkeypatch.setattr(adaptive, "audit", check)
    runs = [scripted(study, arm, 42, i * 40) for i, arm in enumerate(study.ARMS)]
    stats = study.panel(runs, [42], require_energy=True)["adaptive"]
    assert calls == ["adaptive"]
    assert stats["clean"]["retention"] == stats["windows"]["retention"] == 1
    assert stats["successes"] == 19 * 96
    assert stats["cpu_ms_per_success"] == 1
    assert stats["joules_per_success"] == 1 / 96
    assert stats["sustained"]["capped_mean"] == 32
    assert all(stats[key] == 0 for key in study.GUARD_WORK)
    runs[3]["episodes"][0]["events"].append({})
    with pytest.raises(ValueError, match="adaptive event"):
        study.panel(runs, [42])
    runs[3]["episodes"][0]["events"].clear()
    runs[2]["episodes"][0]["work"]["graph_sweep_edges"] += 1
    with pytest.raises(ValueError, match="sweep ledger"):
        study.panel(runs, [42])


def test_receipt_checks_coverage_and_replays_arithmetic(study, monkeypatch, tmp_path):
    calls = []

    def fake(arm, seed, **kwargs):
        calls.append((seed, arm))
        return scripted(study, arm, seed, len(calls) * 40)

    monkeypatch.setattr(study, "trial", fake)
    monkeypatch.setattr(study.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(study.life.provenance, "environment", lambda: {})
    path = tmp_path / "panel.json"
    study.run(path, [21, 32])
    assert calls == [(study.WARMUP, a) for a in study.ARMS] + list(study.order([21, 32]))
    study.verify(path, [21, 32], require_energy=True)
    with pytest.raises(ValueError, match="protocol"):
        study.verify(path, study.SEEDS)
    with pytest.raises(ValueError, match="fresh"):
        study.run(path, [21])

    body = study.cd.Receipt.read(path).body
    body["summary"]["adaptive"]["checks"] += 1
    study.cd.Receipt.build(study.KIND, body, study.sources()).write(path)
    with pytest.raises(ValueError, match="metrics"):
        study.verify(path)
    body["runs"][3]["episodes"][0]["start"]["energy_uj"] = None
    study.cd.Receipt.build(study.KIND, body, study.sources()).write(path)
    with pytest.raises(ValueError, match="incomplete energy"):
        study.verify(path, require_energy=True)


def test_require_energy_stops_before_warmup(study, tmp_path, monkeypatch):
    monkeypatch.setattr(study, "trial", lambda *args: pytest.fail("unexpected training"))
    monkeypatch.setattr(study.meter, "sample", lambda: {})
    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    path = tmp_path / "run.json"
    with pytest.raises(RuntimeError, match="RAPL"):
        study.run(path, [21], require_energy=True)
    assert not path.exists()
