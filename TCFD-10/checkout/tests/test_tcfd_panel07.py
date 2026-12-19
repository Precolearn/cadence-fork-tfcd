"""The six-way panel replays delayed outcomes separately from ordinary review events."""

from pathlib import Path

import pytest
from test_tcfd_panel06 import scripted


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import panel07

    return panel07


def test_two_balanced_rotations_with_no_seed_reuse(study):
    assert study.ARMS == ("raw", "selective", "guarded", "adaptive", "consolidated", "lm")
    assert study.SEEDS == tuple(range(57, 69))
    schedule = list(study.order(study.SEEDS))
    assert len(schedule) == len(set(schedule)) == 72
    for start in (0, 36):
        block = schedule[start : start + 36]
        for i in range(6):
            assert {arm for _, arm in block[i::6]} == set(study.ARMS)
    assert study.group([21, 32]) == "diagnostic"
    for bad in ([], [True], [57, 57], [21, 57], [56], [69], [0]):
        with pytest.raises(ValueError, match="seeds"):
            list(study.order(bad))
    with pytest.raises(ValueError, match="incomplete"):
        study.panel([], [57])
    assert {key for key, _ in study.sources()} == {key for key, _ in study.panel06.sources()} | {
        f"benchmarks/tcfd/{name}.py" for name in ("goal07", "consolidated", "panel07")
    }


@pytest.fixture
def synthetic(study, monkeypatch):
    """Use the 06 no-growth script and a synthetic delay marker to isolate dispatch."""
    from benchmarks.tcfd import consolidated

    def audit(row):
        assert row["arm"] == "consolidated"
        if any(ep["delayed"] != [i] for i, ep in enumerate(row["episodes"])):
            raise ValueError("unexpected delay marker")

    def summarize(rows):
        assert all(r["arm"] == "consolidated" for r in rows)
        return dict(count=sum(len(e["delayed"]) for r in rows for e in r["episodes"]))

    def make(arm, seed, index):
        row = scripted(study, arm, seed, index * 40)
        if arm == "consolidated":
            for i, ep in enumerate(row["episodes"]):
                ep["delayed"] = [i]
        return row

    monkeypatch.setattr(consolidated, "audit", audit)
    monkeypatch.setattr(consolidated, "summarize", summarize)
    return make


def test_each_branch_checks_its_own_ledger(study, synthetic):
    runs = [synthetic(arm, 57, i) for i, arm in enumerate(study.ARMS)]
    result = study.panel(runs, [57], require_energy=True)
    assert [a for a, value in result.items() if "delayed" in value] == ["consolidated"]
    stats = result["consolidated"]
    assert stats["delayed"] == {"count": 19}
    assert stats["successes"] == 1824
    assert stats["cpu_ms_per_success"] == 1
    assert stats["joules_per_success"] == 1 / 96
    assert all(stats[k] == 0 for k in study.GUARD_WORK)

    runs[4]["episodes"][0]["delayed"].clear()
    with pytest.raises(ValueError, match="delay marker"):
        study.panel(runs, [57])
    runs[4]["episodes"][0]["delayed"] = [0]
    runs[3]["episodes"][1]["alarm_steps"] = [1]
    with pytest.raises(ValueError, match="adaptive"):
        study.panel(runs, [57])


def test_replay_rejects_tampered_delay_summary(study, synthetic, monkeypatch, tmp_path):
    calls = []

    def fake(arm, seed, **kwargs):
        calls.append((seed, arm))
        return synthetic(arm, seed, len(calls))

    monkeypatch.setattr(study, "trial", fake)
    monkeypatch.setattr(study.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(study.life.provenance, "environment", lambda: {})
    path = tmp_path / "diagnostic.json"
    study.run(path, [21, 32])
    assert calls == [(study.WARMUP, arm) for arm in study.ARMS] + list(study.order([21, 32]))
    study.verify(path, [21, 32], require_energy=True)
    with pytest.raises(ValueError, match="protocol"):
        study.verify(path, study.SEEDS)
    body = study.cd.Receipt.read(path).body
    assert body["summary"]["consolidated"]["delayed"]["count"] == 38
    body["summary"]["consolidated"]["delayed"]["count"] = 0
    study.cd.Receipt.build(study.KIND, body, study.sources()).write(path)
    with pytest.raises(ValueError, match="metrics"):
        study.verify(path)


def test_missing_meter_stops_before_warmup(study, monkeypatch, tmp_path):
    monkeypatch.setattr(study.meter, "sample", lambda: {})
    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    monkeypatch.setattr(study, "trial", lambda *args: pytest.fail("unexpected training"))
    path = tmp_path / "panel.json"
    with pytest.raises(RuntimeError, match="RAPL"):
        study.run(path, require_energy=True)
    assert not path.exists()
