"""Optional four-key simulator host. No actions are sent to a device."""

from __future__ import annotations

import argparse
import json
import sys
from typing import TextIO

import numpy as np
from numpy.typing import NDArray

from tfcd.intervention import Interventions, Request, Tier

Vector = NDArray[np.float64]


def sample(value: object) -> Vector:
    x = np.asarray(value, dtype=np.float64)
    if x.shape != (24,) or not np.isfinite(x).all() or np.max(np.abs(x)) > 128:
        raise ValueError("expected 24 finite values of magnitude at most 128")
    return x


class Transitions:
    """A small action-conditioned memory of recent sensor outcomes for a shadow task."""

    def __init__(self) -> None:
        self.before = np.empty((4, 192, 24))
        self.after = np.empty_like(self.before)
        self.counts = [0] * 4

    def insert(self, previous: Vector, key: int, current: Vector) -> None:
        if not 0 <= key < 4:
            raise ValueError("simulation key")
        index = self.counts[key] % 192
        self.before[key, index] = sample(previous)
        self.after[key, index] = sample(current)
        self.counts[key] += 1

    def forecast(self, previous: Vector, key: int) -> Vector:
        if not 0 <= key < 4:
            raise ValueError("simulation key")
        x = sample(previous)
        n = self.counts[key]
        # Inspect newest first so that a change of rule can replace old evidence.
        pos = (n - 1 - np.arange(min(n, 192))) % 192
        valid = np.max(np.abs(self.before[key, pos] - x), axis=1) < 0.021
        if np.any(valid):
            return sample(self.after[key, pos[np.argmax(valid)]]).copy()
        return x.copy()


class Shadow:
    """A new host per independent simulator. Work is synchronous here and never drives the policy."""

    def __init__(self) -> None:
        self.memory = Transitions()
        self.last: tuple[Vector, int] | None = None
        self.history = [False] * 96
        self.index = 0
        self.probes = 0
        self.sustained = 0

    def observe(self, x: Vector, request: Request) -> bool:
        key = request.simulation_key
        if not 0 <= key < 4 or not isinstance(request.tier, Tier):
            raise ValueError("unknown key or permission")
        x = sample(x)
        probe = request.tier == Tier.MICRO
        active = request.tier == Tier.CONFIRMED
        if active and not (request.evidence and np.isfinite(request.progress) and request.progress > 0):
            raise ValueError("insufficient intervention evidence")
        if sum(self.history) - int(self.history[self.index]) + int(probe) > 2:
            raise ValueError("probe quota")
        self.history[self.index] = probe
        self.index = (self.index + 1) % 96
        written = self.last is not None and (probe or active)
        if self.last is not None and written:
            self.memory.insert(*self.last, x)
            self.probes += int(probe)
            self.sustained += int(active)
        self.last = (x.copy(), key)
        return written


class Partition(Shadow):
    def __init__(self) -> None:
        super().__init__()
        self.previous = Transitions()
        self.changes = 0
        self._certified = False

    def observe(self, x: Vector, request: Request) -> bool:
        if self._certified and not request.evidence:
            self.previous, self.memory = self.memory, self.previous
            for k in range(4):
                self.memory.counts[k] = 0
            self.changes += 1
        self._certified = request.evidence
        return super().observe(x, request)


def stream(source: TextIO, output: TextIO, seed: int, spent: int, isolate: bool = False) -> None:
    gate = Interventions(seed, spent=spent)
    host = Partition() if isolate else Shadow()
    for line in source:
        if len(line) > 8192:
            raise ValueError("one short sample per line")
        x = sample(json.loads(line))
        event = gate.observe(x)
        updated = host.observe(x, event)
        print(
            json.dumps(
                {
                    "physical_authority": False,
                    "bank_switches": host.changes if isinstance(host, Partition) else 0,
                    "simulation_key": event.simulation_key,
                    "tier": event.tier.name,
                    "spent_pairs": event.authorized_pair_count,
                    "updated": updated,
                    "micro_writes": host.probes,
                    "sustained_writes": host.sustained,
                }
            ),
            file=output,
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--spent-pairs", type=int, default=0)
    parser.add_argument("--isolate", action="store_true", help="set aside old transitions on revocation")
    args = parser.parse_args()
    stream(sys.stdin, sys.stdout, args.seed, args.spent_pairs, args.isolate)
