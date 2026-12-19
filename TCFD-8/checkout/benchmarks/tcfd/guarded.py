"""TCFD 05. Validate a proposed local lesson against the normal reward-only step."""

import copy
from collections import Counter

from benchmarks.tcfd import duel, selective

life = duel.life
STRIKES = 3
REOPEN = 2


class Monitor:
    """Use only resolved real decisions. An alarm holds lessons until two real wins."""

    def __init__(self):
        self.losses = 0
        self.wins = 0
        self.locked = False

    def observe(self, reward):
        if reward is None or reward == 0:
            return False
        if reward not in (-1, 1):
            raise ValueError("expected a signed binary outcome")
        self.losses = self.losses + 1 if reward < 0 else 0
        self.wins = self.wins + 1 if reward > 0 else 0
        if self.wins >= REOPEN:
            self.locked = False
        if self.losses == STRIKES:
            self.locked = True
            return True
        return False


def verdict(before, after):
    """Index zero is the queried cue. Preserve every correct control individually."""
    if not after[0]:
        return "target_wrong"
    if before[0]:
        return "already_correct"
    if before[1] and not after[1]:
        return "opposite_lost"
    if any(a and not b for a, b in zip(before[2:], after[2:], strict=True)):
        return "old_lost"
    return "commit"


class Guarded(selective.Selective):
    """Fork at an 04 proposal, adopt exactly one complete pending state and action."""

    def __init__(self, seed):
        super().__init__(seed)
        self.variant = "guarded"
        self.monitor = Monitor()
        self.direct = {k: selective.Evidence() for k in (0, 1)}
        self.last_direct = None
        self.alerts = []

    def _propose(self, token, reward, owner, terminal):
        if self.last_direct is not None:
            key, choice = self.last_direct
            self.direct[key].observe(choice, reward)
        if self.monitor.observe(reward):
            self.work["alarms"] += 1
            self.alerts.append(self.work["executions"])
        action = super()._propose(token, reward, owner, terminal)
        self.last_direct = (token, action) if token in self.direct and not terminal else None
        return action

    def _fork(self):
        branch = copy.copy(self)
        branch.brain = copy.deepcopy(self.brain)
        branch.work = Counter()
        branch.events = [dict(self.events[-1])]
        return branch

    def _probe(self, brain, cues, labels):
        # Reset only a disposable clone. Each imagine call starts at that boundary.
        test = copy.deepcopy(brain)
        test.reset()
        correct = []
        for cue, label in zip(cues, labels, strict=True):
            frames = [cue, life.QUERY] if cue in self.evidence else [cue]
            motor = life.simulate(test, frames, self.work)[-1]
            correct.append(int(motor.argmax()) == label)
            self.work["checks"] += 1
        return correct

    def _correct(self, cue, paid, reward, owner):
        self.work["proposals_guarded"] += 1
        event = self.events[-1]
        other = 5 - cue
        cues = (cue, other, 0, 1)
        evidence = (self.evidence[cue], self.evidence[other], self.direct[0], self.direct[1])
        if self.monitor.locked or any(
            e.count != 2 or e.label is None or e.label != e.candidate for e in evidence
        ):
            self.work["vetoes"] += 1
            event["verdict"] = "locked" if self.monitor.locked else "incomplete_evidence"
            return duel.Participant._propose(self, life.QUERY, reward, owner, False)
        labels = tuple(e.label for e in evidence)
        plain, candidate = self._fork(), self._fork()
        first = duel.Participant._propose(plain, life.QUERY, reward, owner, False)
        second = selective.Selective._correct(candidate, cue, paid, reward, owner)
        before = self._probe(plain.brain, cues, labels)
        after = self._probe(candidate.brain, cues, labels)
        decision = verdict(before, after)
        event.update(candidate.events[-1])
        event.update(verdict=decision, probes=cues, labels=labels, before=before, after=after)
        if decision == "commit":
            winner, discard, choice = candidate, plain, second
            self.work["commits"] += 1
        else:
            winner, discard, choice = plain, candidate, first
            self.work["rollbacks"] += 1
        # No speculative action is executed. Count both paths including the rejected one.
        self.work.update(winner.work)
        extra = sum(discard.work[k] for k in ("sweeps", "learning_sweeps", "lesson_sweeps"))
        self.work["private_sweeps"] += extra
        self.work["discarded_sweeps"] += extra
        self.work["discarded_updates"] += discard.work["updates"]
        self.work["discarded_lessons"] += discard.work["lessons"]
        self.brain = winner.brain
        return choice

    def cycle(self, batch):
        self.alerts = []
        row = super().cycle(batch)
        row["alarm_steps"] = self.alerts
        return row
