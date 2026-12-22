"""End-to-end SIGKILL and guest reset injection. Only writes to new disposable images."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from learning_eval import advance, founders
from power import PHASES, disposable

from tfcd.artifacts import fixture
from tfcd.continuity import PaidWindow
from tfcd.intervention import Tier
from tfcd.session import AuditSession


def demand(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(path, result):
    with path.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")


def exercise(kernel):
    models, x, y = fixture()
    live = AuditSession(models[0])
    states = {}
    frames = []
    correct = []
    reward = None
    for t, v in enumerate(x[0]):
        c = advance(live, v, reward, t, 2)
        reward = bool(c.action == y[0, t])
        correct.append(reward)
        frames.append(c.raw)
        if 100 <= t + 1 <= 300:
            states[t + 1] = live.checkpoint()
    cuts = [
        (method, phase) for method, n in (("kill", 8), ("reset", 2)) for phase in PHASES for _ in range(n)
    ]
    random.Random(200219).shuffle(cuts)
    events = []
    with disposable(kernel) as vm:
        vm.commit(100, states[100], 128)
        high = vm.current.reserved
        for i, (method, stage) in enumerate(cuts):
            t = 101 + 2 * i
            event = vm.commit(t, states[t], 128, method=method, phase=stage)
            r = vm.current
            demand(r.reserved >= high and r.data == states[r.tick], "ordinal rollback or dirty commit")
            a = AuditSession.restore(models[0], r.data)
            demand(a.next_tick == r.tick, "clock mismatch")
            hits = 0
            for j in range(r.tick, r.tick + 100):
                feedback = bool(a.last_action == y[0, j - 1])
                c = advance(a, x[0, j], feedback, j, 2)
                demand(c.raw == frames[j], "different decision after reset")
                hits += int(c.action == y[0, j])
            # Explicitly commit a new paid batch, never re-use any reservation lost to a reset.
            vm.commit(t + 1, states[t + 1], 128)
            window = PaidWindow(r.reserved, vm.current.reserved)
            for j in range(95):
                req = window.observe(np.eye(24)[j % 8])
                demand(req.tier != Tier.MICRO, "startup quota leakage")
            high = vm.current.reserved
            event.update(
                correct100=hits, suppressed=window.suppressed, spent=window.last, new_ceiling=high
            )
            events.append(event)
            print(i + 1, method, stage, r.tick, r.reserved, hits, flush=True)
        summary = dict(
            qemu=vm.version,
            kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),
            methods={"SIGKILL": 40, "QMP_system_reset": 10},
            verified=len(events),
            store="virtio ext4 cache=none, host-owned disposable raw image",
            machine_power_cut=False,
            wrong_frames=sum(a["correct100"] for a in events)
            != sum(sum(correct[e["tick"] : e["tick"] + 100]) for e in events),
            warm_hits=sum(e["correct100"] for e in events),
            warm_n=100 * len(events),
            micro_suppressed=sum(e["suppressed"] for e in events),
            events=events,
        )
    control = founders(models, x, y)
    restart = founders(models, x, y, restart=True)
    demand(control == restart, "founder regression")
    summary["founders_restart"] = restart
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, exercise(args.kernel))
