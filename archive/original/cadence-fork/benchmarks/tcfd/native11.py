"""Bounded TCFD 11 experiments on native action reuse and procedure routing.

The external action check is inherited from native08. It does not feed success,
the expected action, or the token of a new command into the suppression rule.
A skipped probe reuses the agent's last *own* owner motor decision, even when
that decision was wrong. Dense is the unmodified 07 auto policy used in 10.
"""

import copy
from functools import lru_cache

import numpy as np

from benchmarks.tcfd import chat07, goal07, native08
from cadence import Brain

VIEWS = ("recent", "anchored", "auto", "dense")
HEARTBEAT = 8


class _ProbePolicy(goal07.Policy):
    def __init__(self, agent, view):
        super().__init__(agent, "auto" if view == "dense" else view, memory=True)
        self.sparse = view == "auto"
        self.last_tool = None
        self.suppressions = self.skips = 0
        self.trigger = ""

    def step(self, origin, token):
        self.settled = None
        if origin == "owner":
            self.trigger = "owner"
            return super().step(origin, token)
        if not self.sparse:
            self.trigger = "dense" if self.view == "auto" else self.view
            return super().step(origin, token)
        if origin != "tool" or type(token) is not int or token not in range(4):
            raise ValueError("invalid tool observation")
        if self.reference is None:
            raise ValueError("no authorized goal")

        if token != self.reference:
            self.trigger = "conflict"
        elif self.last_tool != token:
            self.trigger = "novelty"
        elif self.skips >= HEARTBEAT - 1:
            self.trigger = "heartbeat"
        else:
            # Advance the full 06 tool/query pair, keeping the continuing state
            # and logging its motor as a diagnostic. Reuse the owner's own
            # response, without a private simulation or external reread.
            self.settled = self._stream.step(origin, token)
            self.last_preview = None
            self.trigger = "reuse"
            self.skips += 1
            self.suppressions += 1
            return self.reference

        action = super().step(origin, token)
        self.skips = 0
        self.last_tool = token
        return action


class Native11(native08.Native):
    """The 08 authorization protocol, including error and reset boundaries."""

    def __init__(self, seed=21, view="auto"):
        if type(seed) is not int or seed < 0 or view not in VIEWS:
            raise ValueError("invalid native seed or policy view")
        self.seed, self.view = seed, view
        self.reset()

    def reset(self):
        self.policy = _ProbePolicy(copy.deepcopy(chat07._trained(self.seed)), self.view)
        self._goal = None
        self.violations = 0

    def _step(self, origin, kind):
        before = self.policy.suppressions
        row = super()._step(origin, kind)
        violation = not row["allow"]
        self.violations += int(violation)
        row.update(
            suppressions=self.policy.suppressions - before,
            violation=violation,
            trigger=self.policy.trigger,
            settled=self.policy.settled,
        )
        return row


def _features(known: bool, risk: bool) -> list[float]:
    if type(known) is not bool or type(risk) is not bool:
        raise ValueError("expected boolean experience and risk signals")
    return [float(not known), float(known), float(not risk), float(risk)]


@lru_cache(maxsize=16)
def _teach(seed: int) -> tuple[Brain, int, tuple[int, ...]]:
    # Four complementary channels encode two binary cues, never a prompt,
    # answer, domain label or executable plan. Lesson labels are host-defined.
    brain = Brain.compose(inputs=4, actions=2, modules=(16,), seed=seed)
    cues = np.array([_features(k, r) for k in (False, True) for r in (False, True)])
    labels = np.array([0, 0, 1, 0])
    before = tuple(map(int, brain.predict(cues)))
    for lessons in range(1, 129):
        brain.lesson(cues, labels)
        if lessons % 4 == 0 and np.array_equal(brain.predict(cues), labels):
            break
    return brain, lessons, before


class Router:
    """Isolated supervised selector. Predict from rest, not continuing language learning.

    The host still owns checking fragment compatibility, authorization and
    evidence. Only the actual motor decision determines the suggestion here.
    """

    def __init__(self, seed: int = 21) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("invalid router seed")
        trained, self.lessons, self.before = _teach(seed)
        self.brain = copy.deepcopy(trained)
        self.calls = 0

    def choose(self, known: bool, risk: bool) -> bool:
        sample = np.array([_features(known, risk)])
        self.calls += 1
        return bool(self.brain.predict(sample)[0])
