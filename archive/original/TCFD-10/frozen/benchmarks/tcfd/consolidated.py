"""TCFD 07. Retest a witnessed repair and slow only its strongest surviving changes."""

from collections import Counter

import numpy as np

from benchmarks.tcfd import adaptive, duel, selective

life = duel.life
DELAYS = (1, 4, 16, 64)
RATE = 0.25
WIDTH = 4


class Book:
    """One clock per life. Outstanding tests outlive a replacement or release."""

    def __init__(self):
        self.clock = 0
        self.pending = []
        self.protected = {}
        self.latest = {}

    def paid(self, previous, reward):
        if previous is None:
            return
        cue, choice = previous
        ticket = self.latest.get(cue)
        if ticket is None:
            return
        label = choice if reward == 1 else 1 - choice
        if label != ticket["labels"][0]:
            ticket["valid"] = False
            self.protected.pop(cue, None)
        elif reward == 1:
            ticket["witnessed"] = True

    def prepare(self, work):
        indices = [i for group in self.protected.values() for i in group]
        if indices:
            work["slowed_calls"] += 1
            work["slowed_edges"] += len(indices)
        return indices

    def tick(self, event, probe, work):
        self.clock += 1
        if event is not None:
            cue = event["cue"]
            self.protected.pop(cue, None)
            ticket = dict(
                start=self.clock,
                cue=cue,
                labels=event["labels"],
                edges=event["edges"],
                baseline=event["repaired"][1:],
                valid=True,
                witnessed=False,
                previous=False,
                survived=True,
            )
            self.pending.append(ticket)
            self.latest[cue] = ticket
        checks = []
        for ticket in self.pending:
            lag = self.clock - ticket["start"]
            if lag not in DELAYS:
                continue
            cue = ticket["cue"]
            answers = probe(cue)
            labels = ticket["labels"]
            passed = answers[0] == labels[0]
            prior = ticket["baseline"]
            intact = all(p != b or p == a for p, b, a in zip(prior, labels, answers, strict=True))
            ticket["survived"] &= passed
            current = ticket is self.latest[cue] and ticket["valid"]
            if current:
                if not passed:
                    self.protected.pop(cue, None)
                elif (
                    ticket["previous"]
                    and ticket["witnessed"]
                    and intact
                    and cue not in self.protected
                    and ticket["edges"]
                ):
                    self.protected[cue] = ticket["edges"]
                    work["consolidations"] += 1
            ticket["previous"] = passed
            work["delayed_tests"] += 1
            checks.append(
                dict(
                    start=ticket["start"],
                    at=self.clock,
                    lag=lag,
                    cue=cue,
                    labels=labels,
                    answers=answers,
                    retained=passed,
                    intact=intact,
                    survived=ticket["survived"],
                    current=current,
                    protected=current and cue in self.protected,
                )
            )
        self.pending = [t for t in self.pending if self.clock - t["start"] < DELAYS[-1]]
        return checks


class Consolidated(adaptive.Adaptive):
    def __init__(self, seed):
        super().__init__(seed)
        self.variant = "consolidated"
        self.book = Book()
        self.delayed = []
        self.commit = None

    def _correct(self, cue, paid, reward, owner):
        before = self.brain.brain.efficacy.copy()
        action = super()._correct(cue, paid, reward, owner)
        event = self.events[-1]
        if event["verdict"] == "commit":
            delta = np.abs(self.brain.brain.efficacy - before)
            indices = np.flatnonzero(selective.local_mask(self.brain, cue) & (delta > 0))
            order = np.argsort(-delta[indices], kind="stable")
            event["edges"] = indices[order[:WIDTH]].tolist()
            self.commit = event
        return action

    def _propose(self, token, reward, owner, terminal):
        self.book.paid(self.previous, reward)
        self.commit = None
        indices = self.book.prepare(self.work)
        if not indices:
            return super()._propose(token, reward, owner, terminal)
        source = self.brain.learner
        rate = source.synapse_rate
        scaled = np.ones(source.plastic_synapses.shape) if rate is None else rate.copy()
        scaled[indices] *= RATE
        source.synapse_rate = scaled
        try:
            return super()._propose(token, reward, owner, terminal)
        finally:
            # A reviewed decision can adopt a fork. Restore its ordinary rate too.
            source.synapse_rate = rate
            self.brain.learner.synapse_rate = rate

    def _probe_delay(self, cue):
        frames = (cue, life.QUERY, 5 - cue, life.QUERY, 0, 1)
        prior = self.work["private_sweeps"]
        motors = life.simulate(self.brain, frames, self.work)
        self.work["delayed_sweeps"] += self.work["private_sweeps"] - prior
        return [int(motors[i].argmax()) for i in (1, 3, 4, 5)]

    def execute(self, action, target):
        reward = super().execute(action, target)
        if target is not None:
            # The issued action is now real. Its own reward remains pending.
            self.delayed.extend(self.book.tick(self.commit, self._probe_delay, self.work))
        return reward

    def cycle(self, batch):
        self.delayed = []
        row = super().cycle(batch)
        row["delayed"] = self.delayed
        return row


def audit(row):
    """Replay the ledger independently of future outcomes, then validate 06 accounting."""
    book = Book()
    original = []
    for ep, (phase, batch) in zip(row["episodes"], duel.stream(row["seed"], False), strict=True):
        work = Counter(ep["work"])
        totals = Counter()
        commits = {e["step"]: e for e in ep["events"] if e.get("verdict") == "commit"}
        for event in commits.values():
            edges = event["edges"]
            if (
                len(set(edges)) != len(edges)
                or len(edges) != min(WIDTH, event["changed_edges"])
                or any(type(k) is not int or not 0 <= k < ep["before"]["synapses"] for k in edges)
            ):
                raise ValueError("invalid consolidation footprint")
        delayed = ep["delayed"]
        probes = iter(delayed)

        def probe(_cue, stream=probes):
            item = next(stream, None)
            if (
                item is None
                or len(item["answers"]) != 4
                or any(type(a) is not int or a not in (0, 1) for a in item["answers"])
            ):
                raise ValueError("invalid delayed test")
            return item["answers"]

        if phase != "direct":
            book.prepare(totals)  # opening, unscored cue action
        expected = []
        for step, (trial, act) in enumerate(
            zip(batch, ep["actions"], strict=True), 1 + int(phase != "direct")
        ):
            book.prepare(totals)
            expected.extend(book.tick(commits.get(step), probe, totals))
            cue, _, target = trial
            if cue is not None:
                book.paid((cue, int(act)), 1 if int(act) == target else -1)
        book.prepare(totals)  # unexecuted end proposal
        if expected != delayed or any(
            totals[k] != work[k]
            for k in ("delayed_tests", "consolidations", "slowed_calls", "slowed_edges")
        ):
            raise ValueError("inconsistent delayed acceptance or protection")
        sweeps = work["delayed_sweeps"]
        if (
            type(sweeps) is not int
            or sweeps < 0
            or bool(sweeps) != bool(delayed)
            or sweeps > work["private_sweeps"]
            or sweeps < 6 * len(delayed)
        ):
            raise ValueError("invalid delayed work")
        # 06 accounts only for immediate reviews, not the extra follow-up probes.
        work["private_sweeps"] -= sweeps
        work["graph_sweep_edges"] -= sweeps * ep["before"]["synapses"]
        original.append(dict(ep, work=dict(work)))
    adaptive.audit(dict(row, episodes=original))


def summarize(rows):
    episodes = [e for r in rows for e in r["episodes"]]
    commits = sum(ep["work"].get("commits", 0) for ep in episodes)
    out = {}
    for lag in DELAYS:
        records = [t for ep in episodes for t in ep["delayed"] if t["lag"] == lag]
        values = {
            k: sum(t[k] for t in records)
            for k in ("retained", "intact", "survived", "current", "protected")
        }
        out[str(lag)] = dict(
            **values,
            tested=len(records),
            censored=commits - len(records),
            retention=values["retained"] / len(records) if records else None,
        )
    return out
