"""Independent replay of TCFD 05 review times and branch accounting, without training."""

from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import audit05

    batches = [
        ("context", [(2, 4, 0), (3, 4, 1)] * 2),
        ("reversal", [(2, 4, 1)] * 3),
        ("reversal", [(2, 4, 1)] * 5),
    ]
    monkeypatch.setattr(audit05.duel, "stream", lambda *_: iter(batches))
    return audit05.audit


def panel(arm="guarded"):
    episodes = []
    for i, (n, steps) in enumerate([(4, []), (3, [4]), (5, [2, 3, 4])]):
        events = [dict(step=step, cue=2, observed=1, predicted=1, proposed=False) for step in steps]
        work = dict(
            reviews=len(events),
            changes=int(i == 1),
            proposals=n + 2,
            aroused=n + 2,
            sweeps=24,
            aroused_sweeps=24,
            learning_sweeps=25,
            wait_sweeps=11,
            private_sweeps=12,
        )
        if events:
            events[0].update(
                predicted=0, proposed=True, changed_edges=12, accepted=True, qualified=False
            )
            if i == 1 and arm == "guarded":
                events[0].update(verdict="old_lost")
                work.update(rollbacks=1, discarded_lessons=1, discarded_sweeps=5)
            else:
                work.update(lessons=1, edges_written=12, accepted=1, lesson_sweeps=3)
                if arm == "guarded":
                    events[0].update(verdict="commit")
                    work.update(commits=1, discarded_sweeps=4)
        synapses = 704 if i else 416
        work["graph_sweep_edges"] = synapses * (72 + work.get("lesson_sweeps", 0))
        episodes.append(
            dict(
                before=dict(history=bool(i), synapses=synapses),
                decision=None if i else dict(grow=True),
                work=work,
                events=events,
            )
        )
    return dict(runs=[dict(arm=arm, seed=77, episodes=episodes)], review_limit=4)


@pytest.mark.parametrize("arm", ["guarded", "selective"])
@pytest.mark.parametrize("change", ["omit", "extra", "premature"])
def test_review_budget_spans_episodes_even_with_consistent_counts(audit, arm, change):
    body = panel(arm)
    audit(body)
    _, start, end = body["runs"][0]["episodes"]
    if change == "premature":
        start["events"][0]["step"] = 3
    elif change == "omit":
        end["events"].pop()
    else:
        end["events"].append(dict(end["events"][-1], step=5))
    end["work"]["reviews"] = len(end["events"])
    with pytest.raises(ValueError, match="review schedule"):
        audit(body)


@pytest.mark.parametrize(
    ("index", "field", "value"),
    [
        (1, "discarded_lessons", 0),
        (1, "discarded_sweeps", 13),
        (1, "discarded_updates", 2),
        (1, "lessons", 1),
        (2, "accepted", 0),
        (2, "qualified_lessons", 1),
        (2, "edges_written", 13),
        (2, "lesson_sweeps", 0),
        (2, "graph_sweep_edges", 704 * (75 + 4)),  # charged discarded sweeps twice
        (2, "wait_sweeps", -1),
    ],
)
def test_reject_unbalanced_work(audit, index, field, value):
    body = panel()
    body["runs"][0]["episodes"][index]["work"][field] = value
    with pytest.raises(ValueError, match="guarded seed 77 episode"):
        audit(body)
