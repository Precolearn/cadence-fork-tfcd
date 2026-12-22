"""300k completed transitions on one logical clock with durable, audited batch boundaries."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from power import disposable

from tfcd.artifacts import fixture
from tfcd.consolidation import Archive
from tfcd.journal import MAX_RECORD
from tfcd.session import AuditSession


def case(x, y, t):
    j = t % 680
    # Repeated false-positive observations, three out of ten steps during each burst.
    injected = 3000 <= t % 10000 < 3500 and t % 10 < 3
    if injected:
        return np.array([1.2, 0.22, 0.21, 0.0]), 1, True
    return x[j], int(y[j]), False


def long_run(kernel, *, storage=disposable):
    m, x, y = (v[0] for v in fixture())
    agent = AuditSession(m, guarded=True)
    bank = Archive(16, 4)
    transactions = []
    hits = 0
    peak = 0
    spoofed = 0
    attacked = 0
    replay = 0
    prev, target, fake = case(x, y, 0)
    old = agent.observe(prev, None, release_ns=1, entered_ns=1, stamp_ns=11)
    last_action = old.action
    demand(agent.update() is None, "unexpected feedback")
    with storage(kernel) as vm:
        for block in range(1, 101):
            start = (block - 1) * 3000
            h = hashlib.sha256()
            count = 0
            for t in range(start + 1, start + 3001):
                ok = last_action == target
                count += int(ok)
                spoofed += int(fake and not ok)
                attacked += int(fake)
                sample, goal, inject = case(x, y, t)
                ns = t * 1000000 + 1
                c = agent.observe(sample, ok or fake, release_ns=ns, entered_ns=ns, stamp_ns=ns + 10)
                peak = max(peak, agent.pending)
                demand(not c.detached and agent.pending == 1, "event loss")
                budget = 2 if c.mode == 2 else 0
                update = agent.update(replay=budget)
                replay += budget
                demand(update is not None and agent.pending == 0, "undrained")
                source, serial, _, _, _, accepted = struct.unpack_from("<6Q", update)
                demand(source == t - 1 and serial == t, "source mismatch")
                h.update(update)
                if accepted:
                    bank.insert(2 * c.context + last_action, prev)
                prev, target, fake = sample, goal, inject
                last_action = c.action
            hits += count
            body = agent.checkpoint()
            payload = struct.pack("<I", len(body)) + body + bank.pack() + h.digest()
            method = "sync" if block % 10 else ("reset" if block in (30, 80) else "kill")
            info = vm.commit(
                t + 1,
                payload,
                128 if block % 10 == 0 else 0,
                method=method,
                phase="none" if method == "sync" else "directory_sync",
            )
            info.update(
                first_serial=start + 1,
                last_serial=t,
                update_sha256=h.hexdigest(),
                bytes=len(vm.current.encode()),
                correct=count,
            )
            transactions.append(info)
            if block % 10 == 0:
                # Dispose both live learners. Only the read-back wire image supplies recovery.
                raw = vm.current.data
                n = struct.unpack_from("<I", raw)[0]
                del agent, bank
                agent = AuditSession.restore(m, raw[4 : 4 + n])
                bank = Archive.unpack(raw[4 + n : -32])
                demand(agent.next_tick == t + 1 and raw[-32:] == h.digest(), "wrong generation")
                demand(
                    agent.last_action == last_action and vm.current.tick == agent.next_tick, "wrong clock"
                )
                last_action = agent.last_action
                # Only the last simulated observation is replayed by the external environment.
                prev, target, fake = case(x, y, t)
                print(t, method, hits, flush=True)
        enabled, accepted, withheld = agent.write_filter
        demand(enabled and int(bank.data["count"].sum()) == accepted, "archive and teacher diverged")
        daily = [sum(item["correct"] for item in transactions[j : j + 10]) for j in range(0, 100, 10)]
        return dict(
            qemu=vm.version,
            events=300000,
            correct=hits,
            accuracy=hits / 300000,
            founder=200,
            period_ns=1000000,
            virtual_days=30,
            transitions_per_day=10000,
            full_days_real_time=False,
            cut_after_commit={"SIGKILL": 8, "system_reset": 2},
            repeated_outliers=attacked,
            false_positive_rewards=spoofed,
            peak_pending=peak,
            withheld=withheld,
            accepted=accepted,
            replay_budget=replay,
            correct_per_30000=daily,
            record_cap=MAX_RECORD,
            temporary_plus_state_cap=2 * MAX_RECORD,
            archive_bytes=bank.nbytes,
            checkpoint_bytes=len(body),
            snapshots_per_transaction=3000,
            transactions=transactions,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = long_run(args.kernel)
    save(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "transactions"}))
