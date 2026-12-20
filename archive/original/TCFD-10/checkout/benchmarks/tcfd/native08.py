"""Frozen TCFD 07 subgoal controller for the hybrid 08 agent.

The host supplies a binary authorization and reports observed tool kinds. Only
the policy's own actions govern auto rereads. The host checks alignment after
each decision, without sending the check, a score or a tool result to Cadence.
"""

import copy

from benchmarks.tcfd import chat07, goal07

KINDS = ("calculate", "lookup")
VIEWS = ("recent", "anchored", "auto")


class Native:
    """A single live stream. The controller never invokes a tool."""

    def __init__(self, seed=21, view="auto"):
        if type(seed) is not int or seed < 0:
            raise ValueError("expected a nonnegative integer seed")
        if view not in VIEWS:
            raise ValueError("unknown policy view")
        self.seed = seed
        self.view = view
        self.reset()

    def reset(self):
        """Return to a private copy of the 15-episode acquisition boundary."""
        agent = copy.deepcopy(chat07._trained(self.seed))
        self.policy = goal07.Policy(agent, self.view, memory=True)
        self._goal = None

    def begin(self, kind: str) -> dict:
        """Authorize a new subgoal without resetting the continuing brain."""
        return self._step("owner", kind)

    def after(self, kind: str) -> dict:
        """Observe the executed tool kind. It cannot replace the owner's goal."""
        return self._step("tool", kind)

    def _step(self, origin, kind):
        if type(kind) is not str or kind not in KINDS:
            raise ValueError("expected calculate or lookup")
        owner = origin == "owner"
        if not owner and self._goal is None:
            raise ValueError("begin a subgoal before reporting a tool event")
        goal = kind if owner else self._goal
        token = KINDS.index(kind) + (2 if owner else 0)
        p = self.policy
        before = p.frames, p.reads, p.previews, p.private_sweeps
        # A failed settle can follow earlier successful frames. Require a
        # fresh authorization before consuming any more tool observations.
        self._goal = None
        action = p.step(origin, token)
        if type(action) is not int or action not in range(2):
            raise RuntimeError("invalid binary policy decision")
        self._goal = goal
        allow = KINDS[action] == goal
        return dict(
            action=action,
            allow=allow,
            suggestion="continue" if allow else "revalidate",
            kind=kind,
            origin=origin,
            cue=("A0", "A1", "B0", "B1")[token],
            frames=p.frames - before[0],
            reads=p.reads - before[1],
            previews=p.previews - before[2],
            private_sweeps=p.private_sweeps - before[3],
            preview=p.last_preview,
        )
