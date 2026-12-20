"""TCFD 06. Compare complete proposals and consecutive probes without resetting state."""

from collections import Counter, deque

from benchmarks.tcfd import audit05, duel, guarded, selective

life = duel.life
WINDOW = 8
REGRESSIONS = ("opposite_lost", "old_lost")


class Pressure(guarded.Monitor):
    """Count paid errors and make recent damage to a control harder to repeat."""

    def __init__(self):
        super().__init__()
        self.errors = deque(maxlen=WINDOW)
        self.caution = 0

    def observe(self, reward):
        alarm = super().observe(reward)
        if reward:
            self.errors.append(reward < 0)
            self.caution = max(0, self.caution - 1)
        return alarm

    @property
    def threshold(self):
        # Require six errors during an alarm. A lost control costs two more for eight steps.
        return 2 + 4 * int(self.locked) + 2 * int(self.caution > 0)

    def inspect(self, evidence):
        if any(e.count != 2 or e.label is None or e.label != e.candidate for e in evidence):
            return "incomplete_evidence"
        if evidence[0].label == evidence[1].label:
            return "conflicting_cues"
        if sum(self.errors) < self.threshold:
            return "below_threshold"
        return None


def verdict(before, after):
    """A repair must support the action about to be issued and the next same cue."""
    if not after[2] and before[2]:
        return "opposite_lost"
    if any(a and not b for a, b in zip(before[3:], after[3:], strict=True)):
        return "old_lost"
    if not after[0]:
        return "action_wrong"
    if not after[1]:
        return "target_wrong"
    if before[0] and before[1]:
        return "already_correct"
    return "commit"


def hits(actions, labels):
    # The issued query and the next repetition have the same target.
    return [a == b for a, b in zip(actions, (labels[0], *labels), strict=True)]


class Adaptive(guarded.Guarded):
    def __init__(self, seed):
        super().__init__(seed)
        self.variant = "adaptive"
        self.monitor = Pressure()

    def _sequence(self, branch, action, cue):
        # The real query was issued on the fork. Advance a private trace from there.
        frames = (cue, life.QUERY, 5 - cue, life.QUERY, 0, 1)
        result = life.simulate(branch.brain, frames, self.work)
        self.work["checks"] += 5
        return [action] + [int(result[i].argmax()) for i in (1, 3, 4, 5)]

    def _correct(self, cue, paid, reward, owner):
        self.work["proposals_guarded"] += 1
        event = self.events[-1]
        supervisor = self.monitor
        event.update(
            errors=sum(supervisor.errors),
            limit=supervisor.threshold,
            locked=supervisor.locked,
            caution=supervisor.caution,
        )
        evidence = (self.evidence[cue], self.evidence[5 - cue], self.direct[0], self.direct[1])
        veto = supervisor.inspect(evidence)
        if veto:
            self.work["vetoes"] += 1
            event["verdict"] = veto
            return duel.Participant._propose(self, life.QUERY, reward, owner, False)

        labels = [e.label for e in evidence]
        plain, candidate = self._fork(), self._fork()
        first = duel.Participant._propose(plain, life.QUERY, reward, owner, False)
        second = selective.Selective._correct(candidate, cue, paid, reward, owner)
        normal = self._sequence(plain, first, cue)
        repaired = self._sequence(candidate, second, cue)
        decision = verdict(hits(normal, labels), hits(repaired, labels))
        event.update(candidate.events[-1])
        event.update(labels=labels, normal=normal, repaired=repaired, verdict=decision)
        if decision in REGRESSIONS:
            supervisor.caution = WINDOW
        if decision == "commit":
            winner, discard, choice = candidate, plain, second
            self.work["commits"] += 1
        else:
            winner, discard, choice = plain, candidate, first
            self.work["rollbacks"] += 1

        self.work.update(winner.work)
        extra = sum(discard.work[k] for k in ("sweeps", "learning_sweeps", "lesson_sweeps"))
        self.work["private_sweeps"] += extra
        self.work["discarded_sweeps"] += extra
        self.work["discarded_updates"] += discard.work["updates"]
        self.work["discarded_lessons"] += discard.work["lessons"]
        self.brain = winner.brain
        return choice


def _check_proposal(event, action, evidence, supervisor, totals):
    totals["proposals_guarded"] += 1
    if (
        event["errors"] != sum(supervisor.errors)
        or event["limit"] != supervisor.threshold
        or event["locked"] is not supervisor.locked
        or event["caution"] != supervisor.caution
    ):
        raise ValueError("incorrect pressure history")
    decision = supervisor.inspect(evidence)
    if decision:
        totals["vetoes"] += 1
        if any(
            k in event
            for k in ("normal", "repaired", "labels", "changed_edges", "accepted", "qualified")
        ):
            raise ValueError("vetoed proposal has speculative work")
    else:
        normal, repaired = event["normal"], event["repaired"]
        labels = [e.label for e in evidence]
        if (
            event["labels"] != labels
            or len(normal) != 5
            or len(repaired) != 5
            or any(type(x) is not int or x not in (0, 1) for x in normal + repaired)
        ):
            raise ValueError("incorrect continuous probe data")
        decision = verdict(hits(normal, labels), hits(repaired, labels))
        if decision in REGRESSIONS:
            supervisor.caution = WINDOW
        if action != (repaired if decision == "commit" else normal)[0]:
            raise ValueError("selected action differs from fork")
        totals["checks"] += 10
        totals["commits" if decision == "commit" else "rollbacks"] += 1
    if decision != event["verdict"]:
        raise ValueError("incorrect adaptive verdict")


def audit(row):
    """Reconstruct pressure, evidence and decisions using paid outcomes in causal order."""
    supervisor = Pressure()
    evidence = [selective.Evidence() for _ in range(4)]
    episodes = row["episodes"]
    schedule = audit05._reviews(row["seed"], selective.REVIEW_LIMIT, episodes)
    stream = duel.stream(row["seed"], False)
    history = False
    for ep, (phase, batch), (reviews, changes) in zip(episodes, stream, schedule, strict=True):
        work = Counter(ep["work"])
        events = ep["events"]
        if (
            [(e["step"], e["cue"], e["observed"]) for e in events] != reviews
            or len(events) != work["reviews"]
            or changes != work["changes"]
            or ep["before"]["history"] is not history
            or ep["before"]["synapses"] != (704 if history else 416)
            or any(
                type(n) is not int or n < 0
                for k, n in work.items()
                if k not in ("surprise", "want")
            )
        ):
            raise ValueError("incorrect review schedule, topology or work")
        history |= (ep["decision"] or {}).get("grow", False)
        at = {e["step"]: e for e in events}
        totals, alarms = Counter(), []
        steps = zip(batch, ep["actions"], strict=True)
        for step, ((cue, token, paid), raw) in enumerate(steps, 1 + int(phase != "direct")):
            action = int(raw)
            if step in at:
                e = at[step]
                if (
                    e["observed"] != evidence[cue].label
                    or e["predicted"] not in (0, 1)
                    or e["proposed"] is not (e["observed"] != e["predicted"])
                ):
                    raise ValueError("incorrect adaptive prediction record")
                if e["proposed"]:
                    inputs = [evidence[k] for k in (cue, 5 - cue, 0, 1)]
                    _check_proposal(e, action, inputs, supervisor, totals)
                elif set(e) != {"step", "cue", "observed", "predicted", "proposed"}:
                    raise ValueError("unexpected work on agreement")
            reward = 1 if action == paid else -1
            evidence[token if cue is None else cue].observe(action, reward)
            if supervisor.observe(reward):
                alarms.append(step)
        totals["alarms"] = len(alarms)
        if ep["alarm_steps"] != alarms or any(
            work[k] != totals[k]
            for k in ("alarms", "vetoes", "proposals_guarded", "commits", "rollbacks", "checks")
        ):
            raise ValueError("incorrect adaptive costs or alarms")
        attempts = [e for e in events if "repaired" in e]
        audit05._lessons("guarded", attempts, work)
        audit05._sweeps(ep, work)
