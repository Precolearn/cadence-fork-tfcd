"""Portable, bounded allocation between alternatives in an iterative planner."""

from pathlib import Path

import numpy as np

from cadence import Brain


def signals(trace, width, cap):
    """No action id, board feature or absolute utility scale enters this vector."""
    _, choice, value, work = trace[-1]
    changed = sum(a[1] != b[1] for a, b in zip(trace, trace[1:], strict=False))
    prior = trace[-2] if len(trace) > 1 else trace[-1]
    # Utilities are in units of one nominal task reward.
    delta = abs(value - prior[2])
    return [
        min(width / 48, 1.0),
        min(len(trace) / 5, 1.0),
        work / cap,
        (work - prior[3]) / cap,
        float(choice != prior[1]),
        changed / max(1, len(trace) - 1),
        np.tanh(delta),
        np.tanh(abs(value)),
        np.tanh(max(0.0, prior[2] - value)),
        float(value * prior[2] < 0),
        1 / (1 + abs(value)),
        min(1.0, (cap - work) / max(1, work)),
    ]


class Allocator:
    def __init__(self, model):
        self.reader = Brain.load(Path(model) / "risk.npz") if model else None

    def risk(self, trace, width, cap):
        if self.reader is None:
            return 0.5
        x = np.array([signals(trace, width, cap)])
        (phase,) = self.reader.imagine([x])
        if not phase.qualified.all():
            raise RuntimeError("unqualified budget read")
        activity = phase.state.activation[0, self.reader.motor_index]
        return float(0.5 + 0.5 * np.tanh(6500 * (activity[1] - activity[0])))

    @staticmethod
    def breadth(width, remaining, previous, risk):
        """Widen ambiguous frontiers, narrow stable ones as the budget dries up."""
        pressure = min(1.0, remaining / max(previous * 3, 1))
        return min(width, max(2, round(width * (0.12 + 0.48 * risk) * (0.5 + 0.5 * pressure))))
