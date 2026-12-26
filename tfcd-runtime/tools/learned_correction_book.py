"""Deliver only the issued outcome, with both per-person and stream-wide reserves."""

import argparse
import gzip
import hashlib
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from learned_correction_eval import PLAN, read

from tfcd.artifacts import digest

LOCK = "1d761414329571f817235d1438caa1863a3c33447e4f49b02b0e538b51411c97"
ARMS = "KLFMRBUG"
HORIZONS = (1, 5, 20, 42, 100)
RECORD = [
    "t",
    "person",
    "k",
    "advice",
    "cell",
    "prior_changes",
    "settled",
    "pending",
    "available",
    "own",
    "open",
    "same",
    "success",
    "numerator",
    "denominator",
    "reason",
    "action",
]
CAUSES = ("same", "spent", "stream", "person", "hold", "borrow")
LIMIT = 32


def probability(history, prior, cell, arm):
    if arm == "F":
        examples = []
    elif arm == "M" and history:
        examples = [history[j - 1][1] for j, (state, _) in enumerate(history) if state == cell]
    else:
        examples = [v for c, v in history if c == cell]
    w, n = prior[cell]
    correct = sum(examples)
    count = len(examples)
    return count, correct, 4 * (w + 1) + correct * (n + 2), (4 + count) * (n + 2)


class Book:
    def __init__(self, arm, prior):
        self.arm = arm
        self.prior = prior
        self.spent = 0
        self.credit = [0] * 31
        self.open = [0] * 31
        self.queue = deque()
        self.history = []

    def mature(self, t, responses):
        while self.queue and self.queue[0][0] + 4 < t:
            when, p, cell, sent, did = self.queue.popleft()
            # Binary success on this issued action uniquely identifies its class.
            ok = responses(when, sent)
            if did:
                for i in (0, p):
                    self.open[i] -= 1
                    self.credit[i] += 1 if ok else -1
            if did or self.arm == "B":
                self.history.append((cell, int(ok if did else not ok)))

    def preview(self, event):
        t, p, coin, k, other, cell = event
        n, w, a, b = probability(self.history, self.prior, cell, self.arm)
        intent = coin if self.arm == "R" else self.arm != "K" and 2 * a > b
        if other == k:
            code = 0
        elif self.spent >= LIMIT:
            code = 1
        elif self.open[0] > self.credit[0]:
            code = 2
        elif self.open[p] > self.credit[p]:
            code = 3
        else:
            code = 4 + int(intent)
        return [
            t,
            p,
            k,
            other,
            cell,
            self.spent,
            self.credit[0],
            self.open[0],
            self.credit[0] - self.open[0],
            self.credit[p],
            self.open[p],
            n,
            w,
            a,
            b,
            code,
            other if code == 5 else k,
        ]

    def issue(self, decision):
        t, p, k, other, cell = decision[:5]
        sent = decision[-1]
        did = sent != k
        if did:
            for i in (0, p):
                demand(self.open[i] <= self.credit[i], "unfunded")
                self.open[i] += 1
            self.spent += 1
            demand(self.spent <= LIMIT and sent == other, "change")
        if other != k:
            self.queue.append((t, p, cell, sent, did))


def fork(book, here, events, responses, decision):
    # Keep forecasts, unsettled work and clocks fixed. Change only the current action.
    scores = []
    for action in decision[2:4]:
        state = deepcopy(book)
        moves = []
        for pos in range(here, len(events)):
            t = events[pos][0]
            if t - decision[0] >= 100:
                break
            state.mature(t, responses)
            d = state.preview(events[pos])
            if pos == here:
                demand(d == decision and d[-2] >= 4, "fork state")
                d[-1] = action
            state.issue(d)
            if d[-1] != d[2]:
                moves.append((t, d[-1]))
        # This is a read-only evaluation after choices have been made, not input to state.
        outcomes = [(t, 1 if responses(t, x) else -1) for t, x in moves]
        scores.append([sum(v for t, v in outcomes if t < decision[0] + h) for h in HORIZONS])
    return [b - a for a, b in zip(*scores, strict=True)]


def clock(tape, priors, arm):
    col = {"U": 1, "G": 2}.get(arm, 0)
    state = Book(arm, priors[col])
    events = [
        (t, r[0], r[2], r[3], r[4 + col], r[7 + col]) for t, r in enumerate(tape) if t >= 64 and r[1]
    ]
    demand(len(events) == 184, "paid slot count")

    def reply(t, sent):
        demand(tape[t][-1] in (0, 1), "unpaid label")
        return sent == tape[t][-1]

    rows = []
    forks = []
    for j, e in enumerate(events):
        state.mature(e[0], reply)
        d = state.preview(e)
        rows.append(d)
        if arm == "L" and d[-2] >= 4 and d[11]:
            swap = [probability(state.history, priors[0], e[-1], rule)[2:] for rule in "LFM"]
            last = next(x for c, x in reversed(state.history) if c == e[-1])
            forks.append(
                [j, last, *[v for pair in swap for v in pair], *fork(state, j, events, reply, d)]
            )
        state.issue(d)
    state.mature(680, reply)
    demand(not state.queue and not any(state.open) and min(state.credit) >= -1, "unsettled")
    return rows, forks


def run(folder, prior, out):
    demand(digest(prior) == LOCK, "sealed estimate")
    data, counts, tape = read(folder, prior)
    out.mkdir()
    source = out / "decisions.gz"
    stamp = hashlib.sha256()
    lengths = []
    with source.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        for i, one in enumerate(data, 1):
            facts = one.tolist()
            for arm in ARMS:
                rows, branches = clock(facts, counts, arm)
                raw = np.asarray(rows, "<i4").tobytes() + np.asarray(branches, "<i4").tobytes()
                if arm == "L":
                    lengths.append(len(branches))
                stamp.update(raw)
                z.write(raw)
            if i % 64 == 0:
                print(i, sum(lengths), flush=True)
    save(
        out / "decisions.json",
        dict(
            schema="tfcd.learned-correction-decisions.v1",
            protocol=PLAN,
            tape=tape,
            fields=RECORD,
            reasons=list(CAUSES),
            arms=ARMS,
            horizons=list(HORIZONS),
            lengths=lengths,
            archive=digest(source),
            trace=stamp.hexdigest(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "prior", "out"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
