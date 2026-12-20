"""Additional TCFD 05 receipt checks. Replay review eligibility and reconcile work.

Run after panel05.verify. These checks use the recorded predictions and sweep
counts. Reproducing the model's individual numerical solves requires a rerun.
"""

import argparse
from collections import Counter
from pathlib import Path

from benchmarks.tcfd import duel

SWEEPS = ("sweeps", "learning_sweeps", "wait_sweeps", "private_sweeps", "lesson_sweeps")


def _reviews(seed, limit, episodes):
    """Reconstruct pre-choice reviews independently of the agent's evidence class."""
    last, trusted, confirmed, left = {}, {}, {}, Counter()
    for ep, (phase, batch) in zip(episodes, duel.stream(seed, False), strict=True):
        expected = []
        changes = 0
        # The opening cue is an unscored action, at proposal 1.
        for step, (cue, _, paid) in enumerate(batch, 1 + int(phase != "direct")):
            if cue is None:
                continue
            if ep["before"]["history"] and left[cue] and confirmed[cue]:
                expected.append((step, cue, trusted[cue]))
                left[cue] -= 1
            # Only now use this trial's result. A binary signed payoff and the
            # chosen action uniquely identify the paid action in this world.
            confirmed[cue] = last.get(cue) == paid
            last[cue] = paid
            if confirmed[cue] and trusted.get(cue) != paid:
                if cue in trusted:
                    changes += 1
                    left[cue] = limit
                trusted[cue] = paid
        yield expected, changes


def _lessons(arm, events, work):
    totals = Counter(lessons=0, edges_written=0, accepted=0, qualified_lessons=0)
    discarded = 0
    for event in events:
        proposed = event["predicted"] != event["observed"]
        if event["predicted"] not in (0, 1) or event["proposed"] is not proposed:
            raise ValueError("inconsistent proposal")
        decision = event.get("verdict") if arm == "guarded" else "commit"
        attempt = proposed and decision not in ("locked", "incomplete_evidence")
        if not attempt:
            if any(k in event for k in ("accepted", "qualified", "changed_edges")):
                raise ValueError("lesson recorded without an attempt")
            continue
        n = event["changed_edges"]
        if (
            type(n) is not int
            or not 0 <= n <= 16
            or any(type(event[k]) is not bool for k in ("accepted", "qualified"))
        ):
            raise ValueError("invalid local lesson")
        if decision != "commit":
            discarded += 1
            continue
        totals.update(
            lessons=1,
            edges_written=n,
            accepted=event["accepted"],
            qualified_lessons=event["qualified"],
        )
    if any(work[k] != v for k, v in totals.items()):
        raise ValueError("inconsistent committed lesson totals")
    if arm == "guarded" and (
        work["commits"] != totals["lessons"] or work["rollbacks"] != discarded
    ):
        raise ValueError("inconsistent branch totals")
    if work["discarded_lessons"] != discarded:
        raise ValueError("inconsistent discarded lessons")


def _sweeps(ep, work):
    forks = work["commits"] + work["rollbacks"]
    if (
        work["sweeps"] != work["routine_sweeps"] + work["aroused_sweeps"]
        or work["proposals"] != work["routine"] + work["aroused"]
        or bool(work["lesson_sweeps"]) != bool(work["lessons"])
        or bool(work["discarded_sweeps"]) != bool(forks)
        or work["discarded_updates"] > forks
        or work["discarded_sweeps"] > work["private_sweeps"]
        or bool(work["private_sweeps"] - work["discarded_sweeps"])
        != bool(work["reviews"] or ep["decision"])
        or work["graph_sweep_edges"] != ep["before"]["synapses"] * sum(work[k] for k in SWEEPS)
    ):
        raise ValueError("inconsistent sweep ledger")


def audit(body):
    """Raise ValueError on missing, extra or mistimed reviews and unbalanced work."""
    for row in body["runs"]:
        arm = row["arm"]
        episodes = row["episodes"]
        schedule = _reviews(row["seed"], body["review_limit"], episodes)
        history = False
        for i, ep in enumerate(episodes, 1):
            try:
                work = Counter(ep["work"])
                if any(
                    type(v) is not int or v < 0
                    for k, v in work.items()
                    if k not in ("surprise", "want")
                ):
                    raise ValueError("invalid work count")
                events = ep.get("events", [])
                expected, changes = next(schedule) if arm in ("selective", "guarded") else ([], 0)
                if (
                    [(e["step"], e["cue"], e["observed"]) for e in events] != expected
                    or work["reviews"] != len(expected)
                    or work["changes"] != changes
                ):
                    raise ValueError("inconsistent review schedule")
                _lessons(arm, events, work)
                if arm == "lm":
                    if any(work[k] for k in (*SWEEPS, "graph_sweep_edges", "discarded_sweeps")):
                        raise ValueError("unexpected graph work")
                    continue
                if ep["before"]["history"] is not history or ep["before"]["synapses"] != (
                    704 if history else 416
                ):
                    raise ValueError("inconsistent growth history")
                history |= (ep["decision"] or {}).get("grow", False)
                _sweeps(ep, work)
            except (KeyError, TypeError, ValueError, StopIteration) as exc:
                raise ValueError(f"{arm} seed {row['seed']} episode {i}: {exc}") from exc


if __name__ == "__main__":
    from benchmarks.tcfd import panel05

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        panel05.verify(path)
        audit(panel05.cd.Receipt.read(path).body)
        print(path, "review schedule, lesson totals and sweep ledger agree")
