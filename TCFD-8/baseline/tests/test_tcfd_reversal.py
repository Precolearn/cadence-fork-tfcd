"""Reversal metrics include slow recoveries, unidentified skills and full energy costs."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import reversal

    return reversal


def test_recovery_crosses_training_boundaries_and_requires_two_windows(study):
    curve = [False] * 96 + [True] * 32
    assert study.recovery(curve) == 110
    assert study.recovery(curve, sustained=True) == 126
    assert study.recovery([True] * 16 + [False] * 20, sustained=True) is None
    assert study.recovery([True] * 15) is None
    assert study.recovery([False] * 384) is None


def test_retention_does_not_substitute_a_newly_acquired_item(study):
    assert study.retention([0, 0], [1, 1]) == dict(learned=1, retained=0, final_hits=1, total=2)
    with pytest.raises(ValueError, match="invalid probe"):
        study.retention([0, 1], [0])


def test_counterbalanced_rotation_and_missing_arm(study):
    order = list(study.order([18, 19, 20, 21]))
    for i in range(4):
        assert {arm for _, arm in order[i::4]} == set(study.ARMS)
    with pytest.raises(ValueError, match="incomplete"):
        study.panel([], [18])


def make_row(study, wins):
    zone = "amd-rapl:0/package-0"

    def point(i):
        return dict(
            monotonic_ns=i, energy_uj={zone: i * 1_000_000}, max_energy_range_uj={zone: 100_000_000}
        )

    episodes = []
    for i, (phase, batch) in enumerate(study.duel.stream(18, False)):
        n = 96 + int(phase != "direct")
        episodes.append(
            dict(
                start=point(2 * i),
                stop=point(2 * i + 1),
                phase=phase,
                actions="".join(str(y if j < wins else 1 - y) for j, (_, _, y) in enumerate(batch)),
                work=dict(proposals=n + 1, executions=n, outcomes=n, losses=96 - wins),
                cpu_ns=1_000_000,
                probe={"choices": [1, 0]},
                windows=[0, 1] * 8,
            )
        )
    return dict(seed=18, episodes=episodes)


def test_every_episode_is_charged_and_failures_are_censored(study):
    row = make_row(study, 1)
    info = study.summarize([row])
    assert info["joules_per_success"] == 1 and info["successes"] == 19
    assert info["cpu_ms_per_success"] == 1
    assert info["recovery"] == dict(by96=0, unresolved=3, capped_mean=384, capped_median=384)
    assert info["windows"]["retention"] == 1 and info["clean"]["retention"] is None
    row["episodes"][-1]["stop"]["energy_uj"] = None
    assert study.summarize([row])["joules_per_success"] is None
    assert study.summarize([make_row(study, 0)])["joules_per_success"] is None
    row["episodes"][0]["work"]["outcomes"] += 1
    with pytest.raises(ValueError, match="unbalanced"):
        study.score(row)


def test_no_meter_means_no_strict_run(study, monkeypatch, tmp_path):
    monkeypatch.setattr(study.meter, "sample", lambda: {})
    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="RAPL"):
        study.run(tmp_path / "absent.json", [5], require_energy=True)
    assert not list(tmp_path.iterdir())
