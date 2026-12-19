"""Delayed evidence, scoped consolidation and replay checks for TCFD 07."""

import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import cadence as cd


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import consolidated

    return consolidated


LABELS = [1, 0, 0, 1]


def repair(edges):
    return dict(cue=2, labels=LABELS, repaired=[1, *LABELS], edges=edges)


def test_positive_witness_and_two_passes_before_slowing(module):
    book, work = module.Book(), Counter()
    book.tick(repair([4]), None, work)
    # A loss for the complementary action confirms the mapping but is not a win.
    book.paid((2, 0), -1)
    for lag in range(1, 65):
        if lag == 5:
            book.paid((2, 1), 1)
        answers = [1, 0, 1, 1] if lag == 16 else LABELS
        seen = book.tick(None, lambda _, a=answers: a, work)
        if lag == 4:
            assert seen[0]["intact"] and not seen[0]["protected"]
        if lag == 16:
            assert not seen[0]["intact"] and not seen[0]["protected"]
        assert bool(book.protected) == (lag == 64)
    assert book.protected == {2: [4]} and not book.pending
    assert work == Counter(delayed_tests=4, consolidations=1)


@pytest.mark.parametrize("release", ["contradiction", "replacement", "miss"])
def test_only_current_target_can_keep_or_release_protection(module, release):
    book, work = module.Book(), Counter()
    book.tick(repair([1, 4]), None, work)
    book.paid((2, 1), 1)
    checks = []
    for lag in range(1, 65):
        if lag == 17:
            if release == "contradiction":
                book.paid((2, 1), -1)
                book.paid((2, 1), 1)  # no resurrection of the invalidated ticket
                assert book.prepare(work) == []
            elif release == "replacement":
                book.tick(repair([]), None, work)
                assert not book.protected
                continue
        # A lost old control blocks admission but does not revoke existing target protection.
        answers = [1, 0, 1, 1] if lag == 16 else LABELS
        if lag == 64 and release == "miss":
            answers = [0, 0, 0, 1]
        checks.extend(book.tick(None, lambda _, a=answers: a, work))
        if lag in (4, 16):
            assert book.prepare(work) == [1, 4]
    first = [row for row in checks if row["start"] == 1]
    assert [row["lag"] for row in first] == [1, 4, 16, 64]
    assert not first[2]["intact"] and first[2]["protected"]
    assert first[-1]["current"] == (release == "miss")
    assert first[-1]["survived"] == (release != "miss")
    assert not first[-1]["protected"] and not book.protected
    assert work["consolidations"] == 1


def test_overlap_keeps_old_denominators_but_never_applies_stale_edges(module):
    book, work = module.Book(), Counter(commits=3)
    delayed = []
    for step in range(1, 66):
        event = {1: repair([1]), 4: repair([2]), 65: repair([3])}.get(step)
        # Old +16 fails while the newer ticket is protected.
        answers = [0, 0, 0, 1] if step == 17 else LABELS
        checks = book.tick(event, lambda _, a=answers: a, work)
        delayed.extend(checks)
        if event:
            book.paid((2, 1), 1)
        if step == 5:
            assert [(r["start"], r["lag"], r["current"]) for r in checks] == [
                (1, 4, False),
                (4, 1, True),
            ]
            assert not book.protected
        if step == 17:
            assert not checks[0]["retained"] and book.protected == {2: [2]}
    assert not book.protected
    summary = module.summarize([dict(episodes=[dict(work=work, delayed=delayed)])])
    assert work["delayed_tests"] == 7
    for lag in ("1", "4", "16", "64"):
        assert summary[lag]["tested"] + summary[lag]["censored"] == 3
    assert summary["16"]["retention"] == 0.5
    assert summary["64"]["tested"] == 1 and summary["64"]["retention"] == 1
    assert summary["64"]["survived"] == summary["64"]["current"] == 0
    empty = module.summarize([dict(episodes=[dict(work={"commits": 1}, delayed=[])])])
    assert all(r["retention"] is None and r["censored"] == 1 for r in empty.values())


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("refused", [False, True])
def test_rate_restored_on_both_learners_even_after_adoption(module, monkeypatch, custom, refused):
    agent = module.Consolidated(0)
    agent.book.protected = {2: [2, 4], 3: [5]}
    source = agent.brain.learner
    initial = np.linspace(0.1, 1.0, len(source.plastic_synapses)) if custom else None
    source.synapse_rate = initial
    expected = initial.copy() if custom else np.ones(len(source.plastic_synapses))
    expected[[2, 4, 5]] *= 0.25

    def adopt(self, *_):
        np.testing.assert_array_equal(source.synapse_rate, expected)
        self.brain = copy.deepcopy(self.brain)
        if refused:
            raise RuntimeError("injected refusal")
        return 1

    monkeypatch.setattr(module.adaptive.Adaptive, "_propose", adopt)
    if refused:
        with pytest.raises(RuntimeError, match="injected refusal"):
            agent._propose(2, None, None, False)
    else:
        assert agent._propose(2, None, None, False) == 1
    assert agent.brain.learner is not source
    assert source.synapse_rate is agent.brain.learner.synapse_rate is initial
    assert agent.work["slowed_calls"] == 1 and agent.work["slowed_edges"] == 3


def test_true_delta_ranking_cross_episode_checks_and_sweep_charges(module, monkeypatch):
    agent = module.Consolidated(0)
    agent.brain = agent.brain.grow(**module.life.RECALL)
    direct = [(None, 0, 0), (None, 1, 1)] * 2
    agent.cycle(direct + [(2, 4, 0), (3, 4, 1)] * 2)
    correct = agent._correct
    strongest = []

    def capture(cue, *args):
        before = agent.brain.brain.efficacy.copy()
        action = correct(cue, *args)
        if agent.commit:
            delta = np.abs(agent.brain.brain.efficacy - before)
            candidates = np.flatnonzero(delta > 0)
            graph = agent.brain.connectome
            assert np.all(graph.pre[candidates] == graph.populations["history"][cue])
            assert np.isin(graph.post[candidates], graph.populations["association"]).all()
            strongest.extend(sorted(candidates, key=lambda i: (-delta[i], i))[:4])
        return action

    monkeypatch.setattr(agent, "_correct", capture)
    changed = agent.cycle([(2, 4, 1), (3, 4, 0)] * 6)
    assert changed["work"]["commits"] == 1 and changed["delayed"] == []
    assert len(strongest) == 4 and changed["events"][-1]["edges"] == strongest
    assert agent.book.clock == 20 and not agent.book.protected
    steps = []
    with cd.record_settlements(lambda r: steps.append(r.steps)):
        continued = agent.cycle(direct)
    assert [(r["start"], r["at"]) for r in continued["delayed"]] == [(20, 21), (20, 24)]
    assert agent.book.protected == {3: strongest}
    work = continued["work"]
    assert work["delayed_tests"] == 2 and work["consolidations"] == 1
    assert work["slowed_calls"] == 1 and work["slowed_edges"] == 4
    assert work["delayed_sweeps"] == work["private_sweeps"] > 0
    assert work["graph_sweep_edges"] == continued["before"]["synapses"] * sum(steps)


def fixture_row(module, monkeypatch):
    # The last scored action of episode three commits. Its first two follow-ups
    # cross the episode boundary. Only the final terminal proposal gets slowed.
    batches = [
        ("direct", [(None, 0, 0), (None, 1, 1)] * 2),
        ("context", [(2, 4, 0), (3, 4, 1)] * 2),
        ("reversal", [(2, 4, 1), (3, 4, 0)] * 2 + [(2, 4, 1)]),
        ("reversal", [(3, 4, 0)] * 4),
    ]
    monkeypatch.setattr(module.duel, "stream", lambda *_: iter(batches))
    episodes = []
    for i, actions in enumerate(("0101", "0101", "00001", "0000")):
        synapses = 704 if i >= 2 else 416
        count = len(actions) + 1 + int(i > 0)
        events, delayed = [], []
        private = (0, 1, 10, 16)[i]
        work = dict(
            sweeps=count,
            aroused_sweeps=count,
            aroused=count,
            proposals=count,
            private_sweeps=private,
        )
        if i == 2:
            events.append(
                dict(
                    **repair([5, 6, 7, 8]),
                    step=6,
                    observed=1,
                    predicted=0,
                    proposed=True,
                    errors=2,
                    limit=2,
                    locked=False,
                    caution=0,
                    normal=[0, 1, 0, 0, 1],
                    verdict="commit",
                    changed_edges=8,
                    accepted=True,
                    qualified=False,
                )
            )
            work.update(
                reviews=1,
                changes=2,
                proposals_guarded=1,
                commits=1,
                checks=10,
                accepted=1,
                lessons=1,
                edges_written=8,
                discarded_sweeps=4,
                lesson_sweeps=4,
            )
        if i == 3:
            events = [
                dict(step=s, cue=3, observed=0, predicted=0, proposed=False) for s in range(2, 6)
            ]
            delayed = [
                dict(
                    start=13,
                    at=13 + lag,
                    lag=lag,
                    cue=2,
                    labels=LABELS,
                    answers=list(LABELS),
                    retained=True,
                    survived=True,
                    current=True,
                    intact=True,
                    protected=lag == 4,
                )
                for lag in (1, 4)
            ]
            work.update(
                reviews=4,
                delayed_tests=2,
                delayed_sweeps=12,
                consolidations=1,
                slowed_calls=1,
                slowed_edges=4,
            )
        work["graph_sweep_edges"] = (count + private + work.get("lesson_sweeps", 0)) * synapses
        episodes.append(
            dict(
                before=dict(history=i >= 2, synapses=synapses),
                actions=actions,
                events=events,
                work=work,
                delayed=delayed,
                decision=dict(grow=True) if i == 1 else None,
                alarm_steps=[],
            )
        )
    return dict(seed=0, episodes=episodes)


@pytest.mark.parametrize(
    ("part", "field", "value"),
    [
        ("ticket", "edges", [1, 1, 2, 3]),
        ("ticket", "edges", [0, 1, 2, 704]),
        ("ticket", "edges", [1, 2, 3]),
        ("probe", "at", 16),
        ("probe", "lag", 16),
        ("probe", "protected", False),
        ("probe", "answers", [0, 0, 0, 1]),
        ("probe", "answers", [1, 0, 0, True]),
        ("probe", "current", False),
        ("work", "delayed_sweeps", 11),
        ("work", "delayed_sweeps", 17),
        ("work", "delayed_tests", 1),
        ("work", "slowed_calls", 2),
        ("work", "slowed_edges", 3),
        ("work", "consolidations", 0),
        ("episode", "delayed", []),
    ],
)
def test_audit_rejects_tampering(module, monkeypatch, part, field, value):
    row = fixture_row(module, monkeypatch)
    module.audit(row)
    commit, final = row["episodes"][-2:]
    target = dict(
        ticket=commit["events"][0], probe=final["delayed"][-1], work=final["work"], episode=final
    )[part]
    target[field] = value
    with pytest.raises(ValueError):
        module.audit(row)
