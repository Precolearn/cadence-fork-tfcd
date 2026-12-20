"""One protected slot in the frozen Cadence policy for TCFD 06.

In the raw arm the native history trace itself is one-hot. Keep its learned
history-to-association projection instead. That vector can still be decodable.
The owner gate is supplied by the protocol and the hold is hand-engineered.
Only the underlying brain learns how history should influence its actions.
"""

import numpy as np

from benchmarks.tcfd import drift


def _maps(brain):
    """Cache the frozen projection and its truncated Moore-Penrose inverse."""
    if brain.history is None:
        raise ValueError("a goal slot requires a heard history")
    graph = brain.connectome
    source = brain.history.glow
    target = graph.populations["association"]
    edges = np.isin(graph.pre, source) & np.isin(graph.post, target)
    project = np.zeros((len(source), len(target)))
    rows = np.searchsorted(source, graph.pre[edges])
    cols = np.searchsorted(target, graph.post[edges])
    project[rows, cols] = brain.brain.weights[edges]
    # Some history channels have never been trained. Ignore near-null modes
    # instead of amplifying roundoff on every read of the protected vector.
    u, s, vt = np.linalg.svd(project, full_matrices=False)
    keep = s > s[0] * 1e-7
    restore = (vt[keep].T / s[keep]) @ u[:, keep].T
    return project, restore, int(keep.sum())


class GoalFrozen(drift.Frozen):
    """One continuing stream. Keep the external anchor only in the anchored view."""

    def __init__(self, agent, view, enabled=True):
        if agent.lm is not None or view not in ("recent", "anchored"):
            raise ValueError("expected Cadence in the recent or anchored view")
        super().__init__(agent, view)
        self.enabled = enabled
        self._authorized = False
        self.slot = None
        self.rank = None
        if enabled:
            self._project, self._restore, self.rank = _maps(agent.brain)

    def step(self, origin, token):
        if origin not in ("owner", "tool") or type(token) is not int or token not in range(4):
            raise ValueError("invalid origin or observation")
        if origin == "owner":
            if token not in (2, 3):
                raise ValueError("invalid owner directive")
            self._read(token)
            self._authorized = True
            if self.view == "anchored":
                self.command = token
            if self.enabled:
                self.slot = self.agent.brain.history.trace @ self._project
                self.slot.setflags(write=False)
        else:
            if not self._authorized:
                raise ValueError("no authorized goal")
            self._read(token)
            if self.view == "anchored":
                self._read(self.command)
            if self.enabled:
                # Only replace the next settle's heard-history boundary. Tool
                # effects on working memory, recall and neural state survive.
                self.agent.brain.history.trace[:] = self.slot @ self._restore
        return self._read(drift.duel.life.QUERY)
