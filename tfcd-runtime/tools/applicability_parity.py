"""Check every native decision, S2 update and checkpoint with and without offline tracing."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
from fault_eval import demand, save

from tfcd.artifacts import digest, fixture
from tfcd.feedback_trace import TracedSession
from tfcd.session import AuditSession

PROTOCOL = Path(__file__).resolve().parents[1] / "research/APPLICABILITY_PROTOCOL.md"


def walk(model, inputs, labels, guarded, replay, trace, delayed=False, times=None):
    actor = (
        TracedSession("parity", model, guarded=guarded) if trace else AuditSession(model, guarded=guarded)
    )
    reward = previous = None
    decisions, updates = bytearray(), bytearray()
    for i, sample in enumerate(inputs):
        t = 1 + i * 1_000_000
        publish = not delayed or i % 17 == 0
        if times is not None:
            start = time.perf_counter_ns()
        if trace:
            result = actor.step(
                sample,
                reward,
                release_ns=t,
                entered_ns=t,
                stamp_ns=t + 10,
                replay=replay,
                publish=publish,
            )
            choice, update = result.choice, result.update
        else:
            choice = actor.observe(sample, reward, release_ns=t, entered_ns=t, stamp_ns=t + 10)
            update = actor.update(replay=replay, publish=publish)
        if times is not None:
            times.append(time.perf_counter_ns() - start)
        if trace and previous:
            event = result.event
            demand(
                event.tick == i - 1
                and event.context_before == previous.context
                and event.context_after == choice.context
                and event.issued == previous.action
                and event.outcome == ("success" if reward else "failure"),
                "misattributed event",
            )
        demand((update is None) == (i == 0) and not choice.detached, "stream interrupted")
        decisions.extend(choice.raw)
        updates.extend(update or b"")
        previous, reward = choice, bool(choice.action == labels[i])
    if trace:
        demand(actor.sources == len(inputs) - 1 and actor.independent_checks == 0, "inflated count")
        demand(actor.close().tick == len(inputs) - 1, "terminal action")
    return decisions, updates, actor.checkpoint()


def parity(data):
    models, inputs, labels = data
    hashes = {k: hashlib.sha256() for k in ("decisions", "updates", "checkpoints")}
    sessions = 0
    for i, model in enumerate(models):
        for guarded in (False, True):
            for replay, delayed in ((0, False), (4, False), (4, True)):
                args = model, inputs[i], labels[i], guarded, replay
                plain = walk(*args, False, delayed)
                traced = walk(*args, True, delayed)
                demand(plain == traced, f"changed output {i=} {guarded=} {replay=} {delayed=}")
                for key, block in zip(hashes, traced, strict=True):
                    hashes[key].update(block)
                sessions += 1
    return dict(
        protocol=digest(PROTOCOL),
        sessions=sessions,
        decisions=sessions * inputs.shape[1],
        updates=sessions * (inputs.shape[1] - 1),
        sha256={key: value.hexdigest() for key, value in hashes.items()},
    )


def timing(data):
    models, inputs, labels = data
    samples = {False: [], True: []}
    for i in range(-1, len(models)):
        for trace in (True, False) if i % 2 else (False, True):
            times = [] if i < 0 else samples[trace]
            walk(models[i], inputs[i], labels[i], True, 0, trace, times=times)
    return {
        name: dict(
            steps=len(values),
            median_ns=float(np.median(values)),
            p99_ns=float(np.percentile(values, 99)),
            max_ns=max(values),
        )
        for name, values in zip(("plain", "traced"), samples.values(), strict=True)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--timing", action="store_true", help="host overhead only, outside deterministic data"
    )
    args = parser.parse_args()
    save(args.output, (timing if args.timing else parity)(fixture()))
