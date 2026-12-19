"""TCFD 07. Request a reminder when a private query disagrees with the
agent's own most recent owner decision. A mistaken first decision can persist.
"""

from collections import Counter

from benchmarks.tcfd import drift, goal06

life = drift.duel.life


class _Issuer:
    """External source of the observation, with no action or scoring information."""

    def __init__(self, token):
        self._token = token

    def resend(self, stream):
        stream._read(self._token)


class Policy:
    """Wrap one frozen policy and account for external frames and private work."""

    def __init__(self, agent, view, *, memory):
        if view not in ("recent", "anchored", "auto"):
            raise ValueError(view)
        self.view = view
        self.memory = memory
        base = "recent" if view == "auto" else view
        self._stream = (goal06.GoalFrozen if memory else drift.Frozen)(agent, base)
        self.rank = self._stream.rank if memory else None
        self._issuer = None
        self.reference = self.last_preview = None
        self.reads = self.previews = 0
        self._work = Counter()

    @property
    def frames(self):
        return self._stream.frames

    @property
    def private_sweeps(self):
        return self._work["private_sweeps"]

    def _preview(self):
        self.previews += 1
        stream = self._stream
        if stream.agent.lm is not None:
            return stream.agent.lm._choose((*stream.window, life.QUERY)[-4:])
        motor = life.simulate(stream.agent.brain, [life.QUERY], self._work)[0]
        return int(motor.argmax())

    def _query(self):
        stream = self._stream
        action = stream._read(life.QUERY)
        if stream.agent.lm is not None:
            return stream.agent.lm._choose(stream.window)
        return action

    def step(self, origin, token):
        stream = self._stream
        if self.view != "auto":
            action = stream.step(origin, token)
            self.reads += int(self.view == "anchored" and origin == "tool")
            return action

        if origin not in ("owner", "tool") or type(token) is not int or token not in range(4):
            raise ValueError("invalid origin or observation")
        if origin == "owner":
            if token not in (2, 3):
                raise ValueError("invalid owner directive")
            if self.memory:
                self.reference = stream.step(origin, token)
            else:
                # The recent control normally caches a command even though
                # it never reads it. In auto only the issuer gets that cache.
                stream._read(token)
                self.reference = self._query()
            self._issuer = _Issuer(token)
            self.last_preview = None
            return self.reference
        if self._issuer is None:
            raise ValueError("no authorized goal")

        stream._read(token)
        if self.memory:
            history = stream.agent.brain.history
            native = history.trace
            restored = stream.slot @ stream._restore
            history.trace = restored
        try:
            self.last_preview = self._preview()
        finally:
            # A requested anchor must see the original post-tool state,
            # exactly as in 06, even when the preview used the protected slot.
            if self.memory:
                history.trace = native
        if self.last_preview != self.reference:
            self._issuer.resend(stream)
            self.reads += 1
        if self.memory:
            history.trace[:] = restored
        return self._query()
