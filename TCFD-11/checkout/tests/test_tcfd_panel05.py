"""Reconstruct a matched panel with scripted actions and synthetic package readings."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import panel05

    return panel05


def scripted(study, seed, arm, offset):
    def point(t):
        zone = "intel-rapl:0/package-0"
        return dict(
            monotonic_ns=t,
            energy_uj={zone: t * 1_000_000},
            max_energy_range_uj={zone: 10**12},
        )

    episodes = []
    for i, (phase, batch) in enumerate(study.duel.stream(seed, False), start=1):
        n = 96 + int(phase != "direct")
        work = dict(proposals=n + 1, executions=n, outcomes=n, losses=0)
        t = offset + 2 * i
        ep = dict(
            start=point(t),
            stop=point(t + 1),
            cpu_ns=96_000_000,
            phase=phase,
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


def test_counterbalanced_order_and_distinct_seeds(study):
    assert study.SEEDS == tuple(range(30, 42))
    assert study.ARMS == ("raw", "selective", "guarded", "lm")
    order = list(study.order(study.SEEDS))
    for i in range(4):
        assert {arm for _, arm in order[i::4]} == set(study.ARMS)
    for seeds in ([], [21, 21], [-2], [True]):
        with pytest.raises(ValueError, match="seeds"):
            list(study.order(seeds))
    with pytest.raises(ValueError, match="incomplete"):
        study.panel([], [21])


def test_recompute_guard_accounting_and_reject_partial_readings(study):
    runs = [scripted(study, 21, a, i * 40) for i, a in enumerate(study.ARMS)]
    guarded = runs[2]["episodes"]
    stats = study.panel(runs, [21], require_energy=True)["guarded"]
    assert stats["clean"]["retention"] == stats["windows"]["retention"] == 1
    assert stats["successes"] == 19 * 96
    assert stats["cpu_ms_per_success"] == 1
    assert stats["joules_per_success"] == 1 / 96
    assert stats["sustained"]["capped_mean"] == 32
    assert stats["recovery"]["capped_mean"] == 16
    assert all(stats[k] == 0 for k in study.GUARD_WORK)
    guarded[0]["start"]["energy_uj"] = None
    assert study.panel(runs, [21])["guarded"]["package_joules"] is None
    with pytest.raises(ValueError, match="incomplete energy"):
        study.panel(runs, [21], require_energy=True)
    guarded[0]["work"]["rollbacks"] = -1
    with pytest.raises(ValueError, match="guard"):
        study.panel(runs, [21])


def test_receipt_replays_metrics_and_keeps_diagnostic_separate(study, monkeypatch, tmp_path):
    # No real training or hardware sampling. Return the same synthetic workload for every arm.
    calls = []

    def fake(arm, seed, **kwargs):
        calls.append((seed, arm))
        return scripted(study, seed, arm, len(calls) * 40)

    monkeypatch.setattr(study, "trial", fake)
    monkeypatch.setattr(study.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(study.life.provenance, "environment", lambda: {})
    path = tmp_path / "panel.json"
    study.run(path, [21])
    assert calls == list(study.order([study.WARMUP])) + list(study.order([21]))
    study.verify(path, [21], require_energy=True)
    with pytest.raises(ValueError, match="protocol"):
        study.verify(path, study.SEEDS)
    with pytest.raises(ValueError, match="fresh"):
        study.run(path, [21])

    body = study.cd.Receipt.read(path).body
    body["summary"]["guarded"]["checks"] += 1
    study.cd.Receipt.build(study.KIND, body, study.sources()).write(path)
    with pytest.raises(ValueError, match="metrics"):
        study.verify(path)
    body["runs"][0]["episodes"][2]["probe"]["choices"] = [1, 1]
    study.cd.Receipt.build(study.KIND, body, study.sources()).write(path)
    with pytest.raises(ValueError, match="probe"):
        study.verify(path)


def test_require_energy_stops_before_warmup(study, tmp_path, monkeypatch):
    monkeypatch.setattr(study, "trial", lambda *args: pytest.fail("trial started"))
    monkeypatch.setattr(study.meter, "sample", lambda: {})
    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    path = tmp_path / "run.json"
    with pytest.raises(RuntimeError, match="RAPL"):
        study.run(path, [21], require_energy=True)
    assert not path.exists()


def test_guard_verdict_probes_and_duplicate_attempts(study):
    row = scripted(study, 21, "guarded", 0)
    ep = row["episodes"][7]
    # Two observations have confirmed cue 2's new polarity. Cue 3 still has its old one.
    event = dict(
        step=4,
        cue=2,
        observed=1,
        predicted=0,
        proposed=True,
        verdict="commit",
        probes=[2, 3, 0, 1],
        labels=[1, 1, 0, 1],
        before=[False, True, True, True],
        after=[True, True, True, True],
    )
    ep["events"].append(event)
    ep["work"].update(reviews=1, proposals_guarded=1, checks=8, commits=1)
    study._guard_work(row)
    event["after"][3] = False
    with pytest.raises(ValueError, match="verdict"):
        study._guard_work(row)
    event["verdict"] = "old_lost"
    ep["work"].update(commits=0, rollbacks=1)
    study._guard_work(row)
    ep["work"]["checks"] = 7
    with pytest.raises(ValueError, match="guard work"):
        study._guard_work(row)
    ep["work"]["checks"] = 8
    ep["events"].append(event)
    ep["work"]["reviews"] = 2
    with pytest.raises(ValueError, match="duplicate"):
        study._guard_work(row)


def test_alarm_replay_counts_neutral_cue_and_carries_across_episode(study):
    row = scripted(study, 21, "guarded", 0)
    prior, ep = row["episodes"][2:4]
    flip = str.maketrans("01", "10")
    prior["actions"] = prior["actions"][:-2] + prior["actions"][-2:].translate(flip)
    ep["actions"] = ep["actions"][0].translate(flip) + ep["actions"][1:]
    ep["alarm_steps"] = [2]  # first scored trial follows the initial cue
    ep["work"]["alarms"] = 1
    study._guard_work(row)
    ep["alarm_steps"] = [1]
    with pytest.raises(ValueError, match="alarm"):
        study._guard_work(row)
