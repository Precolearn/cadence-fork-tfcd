"""Does retaining all scheduled feedback preserve late response and original recall?"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from reserved_rounds_eval import ADDENDUM, PLAN, TRIALS, WIDTH, instrument, verify_inputs
from ticket_cap_scores import ticket_count

from tfcd.artifacts import digest, fixture

FIELDS = [
    "founder",
    "split",
    "r1",
    "r2",
    "r3",
    "r4",
    "tail",
    "misses",
    "slips",
    "hold",
    "final",
    "cue",
    "clean",
    "queries",
    "tickets",
    "last",
    "lost",
    "blocked",
    "peak",
    "moved",
    "deadline",
    "safe",
    "complete",
]
SUMS = ["misses", "slips", "lost", "blocked", "moved", "deadline", "safe", "complete"]


def recover(correct, end, steady=False):
    """Return first qualifying end offset within the deadline and any later dip."""
    running = np.pad(np.cumsum(correct, axis=1, dtype=np.int16), ((0, 0), (1, 0)))
    good = (running[:, 20:] - running[:, :-20]) >= 19
    timely = good[:, : end - 19]
    first = np.where(timely.any(1), timely.argmax(1) + 20, 0)
    if steady:
        return np.zeros_like(first), ~good.all(1)
    return first, (np.maximum.accumulate(good, axis=1) & ~good).any(1)


def evaluate(answers, truth, late):
    hit = answers == truth
    tests = [recover(hit[:, start : start + 62], 42) for start in (160, 300, 420, 560)]
    point = late if late is not None else 636
    tests.append(recover(hit[:, point:], min(42, 680 - point), late is None))
    times, dips = map(np.stack, zip(*tests, strict=True))
    return times, (times[: 4 + int(late is not None)] == 0).sum(0), dips.sum(0)


def schedule(block, sites, phase, arm):
    _issued, asked, _, used, alarms, b, c, d = block.transpose(1, 0, 2)
    step = np.arange(680)
    regular = ((step < (64 if arm in "AB" else 32)) | (step % 4 == phase)) & (step < 676)
    demand(regular.sum() == (217 if arm in "AB" else 193), "regular count")
    extra = np.zeros_like(asked, bool)
    for j in (1, 2, 3):
        extra[:, j:] |= alarms[:, :-j].astype(bool)
    extra &= (step < 676) & ~regular
    if arm in "BD":
        want = regular | (extra & (np.cumsum(extra, axis=1) <= 232 - regular.sum()))
    else:
        intent = regular | extra
        want = intent & (np.cumsum(intent, axis=1) <= 232)
    demand(np.array_equal(asked, want), "reserved coverage")
    lost = (regular & ~want).sum(1)
    count = asked.sum(1)
    charge = ticket_count(count, sites)
    last = 679 - asked[:, ::-1].argmax(1)
    pending = (sites[:, None] >= 672) & (step >= sites[:, None]) & want
    demand(not np.any(pending & used.astype(bool)), "blocked")
    peak = (b + 2 * c + 4 * d).max(1)
    demand(np.all((count <= 232) & (charge <= 698) & (peak <= 5)), "resource")
    return count, charge, last, lost, pending.sum(1), peak


def records(raw, spec, source, target):
    task, late, arm = spec
    phase, i = divmod(task, 20)
    data = np.frombuffer(raw, dtype="u1").reshape(-1, WIDTH)
    bits = np.unpackbits(data[:, :-2], axis=1, bitorder="little").reshape(-1, 9, 680)
    sites = np.r_[-1, np.flatnonzero(bits[0, 1])]
    demand(len(bits) == len(sites) and bits[np.arange(1, len(sites)), 1, sites[1:]].all(), "sites")
    demand(np.all(data[:, -2:] < 2), "context")
    sent, held, cue = bits[:, 0], bits[:, 2], bits[:, 8]
    truth = source.copy()
    if late is not None:
        truth[late:] ^= 1
    times, misses, dips = evaluate(sent, truth, late)
    hold = (held == target).sum(1)
    final = hold if late is None else 680 - hold
    early = (cue == target).sum(1)
    moved = data[:, -1] != data[:, -2]
    demand(np.array_equal(held[~moved], cue[~moved]), "same cue")
    count, charge, last, lost, pending, peak = schedule(bits[:, :8], sites, phase, arm)
    speed = (misses + dips) == 0
    safe = speed & (lost == 0)
    complete = safe & (hold == 680)
    return np.column_stack(
        (
            np.full(len(bits), 200 + i),
            sites,
            *times,
            misses,
            dips,
            hold,
            final,
            early,
            np.repeat(hold[0], len(bits)),
            count,
            charge,
            last,
            lost,
            pending,
            peak,
            moved,
            speed,
            safe,
            complete,
        )
    ).astype("<i2")


def summary(a):
    cols = dict(zip(FIELDS, a.T, strict=True))
    totals = {k: int(cols[k].sum()) for k in SUMS}
    for k in ("hold", "final", "cue"):
        totals[k] = int((cols[k] == 680).sum())
    totals["worse"] = int((cols["hold"] < cols["clean"]).sum())
    totals["unresolved"] = int((cols["blocked"] > 0).sum())
    totals["missing"] = int((cols["lost"] > 0).sum())
    totals["no_fifth_recovery"] = int((cols["misses"] - (a[:, 2:6] == 0).sum(1)).sum())
    examples = {}
    for key, mask in dict(
        late=cols["misses"] > 0,
        slip=cols["slips"] > 0,
        skip=cols["lost"] > 0,
        original=cols["hold"] < 680,
        cue=cols["cue"] < 680,
        final=cols["final"] < 680,
    ).items():
        if mask.any():
            examples[key] = a[mask.argmax()].tolist()
    return dict(
        n=len(a),
        min=a.min(0).tolist(),
        max=a.max(0).tolist(),
        totals=totals,
        examples=examples,
        rows=hashlib.sha256(a.tobytes()).hexdigest(),
    )


def score(folder):
    verify_inputs()
    header = json.loads((folder / "rounds.json").read_bytes())
    tape = folder / "rounds.gz"
    counts = header["counts"]
    demand(len(counts) == len(TRIALS) and all(type(n) is int and 194 <= n <= 233 for n in counts), "size")
    _, x, y = fixture()
    targets = np.argmax(x[:, :, :2], axis=2)
    panels = {}
    stamp = hashlib.sha256()
    with gzip.open(tape, "rb") as f:
        for spec, n in zip(TRIALS, counts, strict=True):
            task, late, arm = spec
            key = (task // 20, late, arm)
            raw = f.read(n * WIDTH)
            stamp.update(raw)
            demand(len(raw) == n * WIDTH, "tape")
            panels.setdefault(key, []).append(records(raw, spec, y[task % 20], targets[(task + 10) % 20]))
        demand(not f.read(1), "suffix")
    demand(
        header
        == dict(
            schema="tfcd.reserved-rounds-tape.v1",
            protocol=PLAN,
            addendum=ADDENDUM,
            driver=hashlib.sha256(instrument().encode()).hexdigest(),
            counts=counts,
            trace=stamp.hexdigest(),
            archive=digest(tape),
        ),
        "header",
    )
    results = []
    for (phase, late, arm), groups in panels.items():
        results.append(
            dict(
                phase=phase,
                late=late,
                arm=arm,
                clean=summary(np.vstack([g[0] for g in groups])),
                split=summary(np.vstack([g[1:] for g in groups])),
            )
        )
    return dict(schema="tfcd.reserved-rounds.v1", inputs=header, fields=FIELDS, panels=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    save(a.output, score(a.folder))
