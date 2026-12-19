"""Test wall pacing with fake clocks only. Temporary test logs are not study results."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


class Clock:
    now = 1_000_000
    offset = 0
    interrupt_at = None
    waits = 0

    def monotonic(self):
        return self.now

    def time(self):
        return self.now + self.offset

    def sleep(self, duration):
        self.waits += 1
        self.now += duration
        if self.waits == self.interrupt_at:
            raise InterruptedError


@pytest.fixture
def tracker(monkeypatch):
    pytest.importorskip("fcntl")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module("benchmarks.tcfd.tracker")

    def acquire(seed):
        agent = SimpleNamespace(lm=SimpleNamespace(_choose=lambda window: window[-2] % 2))
        return {
            f"{arm}_{view}": module.drift.Frozen(agent, view)
            for arm in module.ARMS
            for view in module.VIEWS
        }

    monkeypatch.setattr(module, "acquire", acquire)
    monkeypatch.setattr(module, "time", Clock())
    monkeypatch.setattr(module.drift, "HORIZONS", (2, 4, 6))
    return module


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_acquisition_ends_after_the_second_switch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = importlib.import_module("benchmarks.tcfd.tracker")
    selective = importlib.import_module("benchmarks.tcfd.selective")

    class Agent:
        def __init__(self, *args, **kwargs):
            self.paid = []

        def cycle(self, batch):
            self.paid.append(batch[0][2])

    monkeypatch.setattr(module.drift.duel, "Participant", Agent)
    monkeypatch.setattr(selective, "Selective", Agent)
    policies = module.acquire(18)
    stream = module.drift.duel.stream(18, False)
    expected = [next(stream) for _ in range(15)]
    assert [phase for phase, _ in expected[6::4]] == ["context", "reversal", "context"]
    assert len({id(p.agent) for p in policies.values()}) == 9
    for policy in policies.values():
        assert policy.agent.paid == [batch[0][2] for _, batch in expected]


def test_wall_requires_both_clocks_and_a_complete_prefix(tracker, tmp_path):
    log = tmp_path / "wall.jsonl"
    status = tracker.record(log)
    assert status["complete"] and status["active_complete"]
    assert status["strict_horizons"] == status["active_horizons"] == [2, 4, 6]
    assert status["strict_metrics"] == status["metrics"]
    assert status["wall_elapsed_s"] == status["active_elapsed_s"] == 360
    assert not status["simulated_horizons"] and not status["gaps"]
    assert status["seed"] == 18 and len(status["metrics"]) == 9
    assert status["training_episodes"] == read(log)[0]["training_episodes"] == 15
    assert tracker.time.waits == 6
    with pytest.raises(FileExistsError):
        tracker.record(log)
    with pytest.raises(ValueError, match="unfinished"):
        tracker.record(log, resume=True)
    rows = read(log)
    for change in (
        dict(minute=5),
        dict(utc_s=tracker.time.now + 6),
        dict(elapsed_s=366),
        dict(origin="owner"),
        dict(choices={}),
        dict(frames={}),
        dict(token=False),
    ):
        write(log, rows[:-1] + [dict(rows[-1], **change)])
        with pytest.raises(ValueError):
            tracker.status(log)


def test_restart_excludes_downtime_and_never_claims_later_strict_horizons(tracker, tmp_path):
    log = tmp_path / "split.jsonl"
    tracker.time.interrupt_at = 4
    with pytest.raises(InterruptedError):
        tracker.record(log)
    before = log.read_bytes()
    partial = tracker.status(log)
    assert partial["minutes"] == 3 and partial["strict_horizons"] == [2]
    tracker.time.now += 600
    with pytest.raises(ValueError, match="seed"):
        tracker.record(log, resume=True, seed=19)
    assert log.read_bytes() == before
    resumed = tracker.record(log, resume=True)
    assert log.read_bytes().startswith(before)
    assert resumed["gaps"] == [dict(after=3, from_utc_s=1_000_180, gap_s=660)]
    assert resumed["active_complete"] and not resumed["complete"]
    assert resumed["strict_horizons"] == [2] and resumed["active_horizons"] == [2, 4, 6]
    assert resumed["strict_metrics"] == partial["metrics"]
    assert resumed["wall_elapsed_s"] == 1020 and resumed["active_elapsed_s"] == 360
    assert tracker.time.waits == 7
    assert resumed["metrics"] == tracker.record(tmp_path / "clean.jsonl")["metrics"]


def test_no_parallel_writer_or_divergent_replay(tracker, tmp_path):
    import fcntl

    log = tmp_path / "locked.jsonl"
    tracker.time.interrupt_at = 2
    with pytest.raises(InterruptedError):
        tracker.record(log)
    with log.open() as owner:
        fcntl.flock(owner.fileno(), fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            tracker.record(log, resume=True)
        assert tracker.status(log)["minutes"] == 1
    rows = read(log)
    rows[-1]["choices"]["selective_repeat"] ^= 1
    write(log, rows)
    with pytest.raises(ValueError, match="replay mismatch"):
        tracker.record(log, resume=True)
    assert read(log) == rows


def test_missed_deadline_does_not_fabricate_a_sample(tracker, tmp_path):
    log = tmp_path / "late.jsonl"

    def jump(duration):
        tracker.time.now += duration + 30

    tracker.time.sleep = jump
    with pytest.raises(ValueError, match="deadline"):
        tracker.record(log)
    assert tracker.status(log)["minutes"] == 0


def test_unpaced_records_are_separate(tracker, tmp_path):
    log = tmp_path / "sim.jsonl"
    status = tracker.record(log, simulate=True)
    assert tracker.time.waits == 0
    assert status["simulated_complete"] and status["simulated_horizons"] == [2, 4, 6]
    assert not status["strict_horizons"] and not status["active_horizons"]
    assert not status["complete"] and not status["active_complete"]
    assert status["wall_elapsed_s"] is status["active_elapsed_s"] is None
    with pytest.raises(ValueError, match="unfinished"):
        tracker.record(log, resume=True)
    rows = read(log)
    rows[0]["clock"] = "wall"
    write(log, rows)
    with pytest.raises(ValueError):
        tracker.status(log)


def test_legacy_log_is_read_only(tracker, tmp_path):
    log = tmp_path / "legacy.jsonl"
    tracker.record(log, seed=12)
    rows = read(log)[2:6]
    for row in rows:
        row["seed"] = 12
        for key in ("choices", "frames"):
            row[key] = {
                name: n
                for name, n in row[key].items()
                if not name.startswith("selective_") and not name.endswith("_repeat")
            }
    write(log, rows)
    status = tracker.status(log)
    assert status["legacy"] and status["strict_horizons"] == [2, 4]
    assert status["training_episodes"] == 7
    assert not status["complete"] and status["seed"] == 12
    with pytest.raises(ValueError, match="unfinished"):
        tracker.record(log, resume=True)
    assert read(log) == rows
