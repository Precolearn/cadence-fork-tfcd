"""Bounded change detection and private review for a two-action reward stream."""

import numpy as np

from benchmarks.tcfd import duel

life = duel.life
GAIN = 32.0
REVIEW_LIMIT = 4


class Evidence:
    """A trusted polarity changes only after a repeated, paid contradiction."""

    def __init__(self):
        self.label = None
        self.candidate = None
        self.count = 0
        self.remaining = 0

    def observe(self, action, reward):
        if action not in (0, 1) or reward not in (-1, 1):
            raise ValueError("requires a resolved binary outcome")
        value = action if reward > 0 else 1 - action
        self.count = min(2, self.count + 1) if value == self.candidate else 1
        self.candidate = value
        if self.count == 2 and self.label != value:
            changed = self.label is not None
            self.label = value
            self.remaining = REVIEW_LIMIT if changed else 0
            return changed
        return False


def local_mask(brain, cue):
    c = brain.connectome
    port = c.populations["history"][cue]
    mask = (c.pre == port) & np.isin(c.post, c.populations["association"])
    if not mask.any() or (brain.learner.reverse[mask] >= 0).any():
        raise RuntimeError("expected one-way history projections")
    return mask


class Selective(duel.Participant):
    """Retain one brain. Reconsider only previously established cue mappings."""

    def __init__(self, seed, repair=True):
        super().__init__("raw", seed)
        self.variant = "selective" if repair else "readonly"
        self.repair = repair
        self.evidence = {cue: Evidence() for cue in (2, 3)}
        self.cue = None
        self.previous = None
        self.events = []

    def sense(self, token):
        super().sense(token)
        self.cue = token

    def _propose(self, token, reward, owner, terminal):
        if self.previous is not None:
            cue, choice = self.previous
            if self.evidence[cue].observe(choice, reward):
                self.work["changes"] += 1
        cue = self.cue if token == life.QUERY else None
        self.cue = token if token in self.evidence else None
        state = self.evidence.get(cue)
        teach = False
        if (
            state is not None
            and state.remaining
            and state.count == 2
            and self.brain.history is not None
            and not terminal
        ):
            self.work["reviews"] += 1
            state.remaining -= 1
            motor = life.simulate(self.brain, [token], self.work)[0]
            predicted = int(motor.argmax())
            teach = self.repair and predicted != state.label
            self.events.append(
                dict(
                    cue=cue,
                    observed=state.label,
                    predicted=predicted,
                    proposed=teach,
                    step=self.work["proposals"] + 1,
                )
            )
        if teach:
            action = self._correct(cue, state.label, reward, owner)
        else:
            action = super()._propose(token, reward, owner, terminal)
        self.previous = None if state is None else (cue, action)
        return action

    def _correct(self, cue, paid, reward, owner):
        brain = self.brain
        learner = brain.learner
        mask = local_mask(brain, cue)
        weights = brain.brain.efficacy.copy()
        biases = brain.brain.bias.copy()
        synapses, neurons = learner.plastic_synapses.copy(), learner.plastic_neurons.copy()
        # The mask and rate apply to BOTH the pending reward and the local
        # demonstration in this live call. The critic and address learning
        # keep their normal rules. Never alter an efficacy to force an answer.
        rate = learner.synapse_rate
        try:
            learner.synapse_rate = np.full(mask.shape, GAIN) if rate is None else rate * GAIN
            learner.plastic_synapses &= mask
            learner.plastic_neurons[:] = False
            action = brain.live(
                life.ROWS[life.QUERY],
                reward=[reward],
                done=[False],
                decision_id=owner,
                lesson=(np.eye(2)[[paid]], 1.0),
            )
        finally:
            learner.synapse_rate = rate
            learner.plastic_synapses[:] = synapses
            learner.plastic_neurons[:] = neurons
        changed = brain.brain.efficacy != weights
        if np.any(changed & ~mask) or np.any(brain.brain.bias != biases):
            raise RuntimeError("graph update escaped the cue projection")
        self.work["lessons"] += 1
        self.work["edges_written"] += int(changed.sum())
        report, state = brain.last_learning, brain.last_arousal
        self.events[-1].update(
            changed_edges=int(changed.sum()),
            accepted=bool(report["demonstration_accepted"]),
            qualified=bool(report["demonstration_qualified"]),
        )
        self.work["accepted"] += int(report["demonstration_accepted"])
        self.work["qualified_lessons"] += int(report["demonstration_qualified"])
        self.work["lesson_sweeps"] += int(report["demonstration_total_steps"])
        self.work[state["mode"]] += 1
        self.work[state["mode"] + "_sweeps"] += state["sweeps"]
        self.work["updates"] += int(state["learned"])
        for name in ("sweeps", "learning_sweeps", "surprise", "want"):
            self.work[name] += state[name]
        return int(action[0])

    def cycle(self, batch):
        self.events = []
        row = super().cycle(batch)
        self.work["graph_sweep_edges"] += self.work["lesson_sweeps"] * row["before"]["synapses"]
        row["work"] = dict(self.work)
        row["events"] = self.events
        return row
