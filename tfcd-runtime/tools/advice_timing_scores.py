"""Separate eligibility, transfer time and subsequent advice on the fixed rotation panel."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from balanced_origin_scores import controller
from cohort_alarm_scores import population
from fault_eval import demand, save
from issue_replay import issue
from issued_history_scores import Visible, direction, library
from live_context_eval import ROOT
from rotating_source_draw import BASE, panel, sample, seating

from tfcd.artifacts import digest, fixture

PLAN = "285baccb6dc110dad52a880fb835e9a1a5607982cac88fb8874ca06b9328b7b9"
PARENT = "e7f38c612fffce1a5a0d71b6f8ba9a6832d129ddb31168cdd62e9bfec27558e9"
TOTALS = (
    "net",
    "entry",
    "time2",
    "offer2",
    "interaction",
    "p",
    "g",
    "pp",
    "pg",
    "gp",
    "gg",
    "paid_pg",
    "paid_gp",
    "moved_pg",
    "moved_gp",
)
BOOK = ("only_p", "only_g", "after", "cut_p", "cut_g")
COUNTS = ("none", "last", "unchanged", "offset", "up", "down", "live", "wins", "losses", "stopped")
FLAGS = ("neither", "p_only", "g_only", "both")
FIELDS = (*TOTALS, *BOOK, *(s + "_" + c for s in "pg" for c in COUNTS))


class Capture(Visible):
    """Log the direction-adjusted proposal without changing the actual debit or response."""

    def __init__(self):
        super().__init__()
        self.before = []

    def select(self, t, person, a, h, proposed):
        z = super().select(t, person, a, h, proposed)
        if t >= 60:
            d = direction(sum(v for _, v in self.local[person]), sum(self.log))
            raw = (a ^ int(d > 0)) if self.ready and d else h
            demand(z == (raw if self.book[person] >= 0 else h), "shadow")
            self.before.append(raw)
        return z


def crossing(h, r, q):
    cash = gap = 0
    for i, (base, left, right) in enumerate(zip(h, r, q, strict=True)):
        cash += left - base
        gap += left - right
        if cash < 0:
            return None
        if gap < 0:
            return i + 1
    return None


def schedule(h, r, take, advice):
    total = 0
    steps = []
    active = []
    for i, (local, a, b) in enumerate(zip(h, r, advice, strict=True)):
        switch = take is not None and i >= take
        live = total >= 0
        choice = (b if switch else a) if live else local
        total += choice - local
        demand(total >= -1, "total floor")
        steps.append(choice)
        active.append(int(live and switch))
    return steps, active


def usage(h, r, take, stream, live):
    win = loss = 0
    for a, b, v in zip(stream, r, live, strict=True):
        win += int(v and a > b)
        loss += int(v and a < b)
    net = sum(stream) - sum(r)
    k = (
        0
        if take is None
        else 1
        if take == len(r)
        else 2
        if stream == r
        else 3 + (0 if not net else 1 if net > 0 else 2)
    )
    return [int(t == k) for t in range(6)] + [sum(live), win, loss, int(sum(stream) < sum(h))]


def decompose(h, r, left, right):
    """All inputs are correctness bits, in the order seen by just this receiver."""
    enabled = []
    switches = []
    totals = []
    counts = []
    for ready, paid, raw, issued in (left, right):
        take = crossing(h, r, paid) if ready else None
        actual, live = schedule(h, r, take, raw)
        demand(
            actual == issued
            and all(not flag or u == v for flag, u, v in zip(live, raw, paid, strict=True)),
            "diagonal",
        )
        enabled.append(ready)
        switches.append(take)
        totals.append(sum(issued) - sum(r))
        counts.extend(usage(h, r, take, issued, live))
    p, g = totals
    diff = p - g
    if not all(enabled):
        demand((enabled[0] or not p) and (enabled[1] or not g), "ineligible")
        return [diff, diff, 0, 0, 0, p, g, *([0] * 13), *counts]
    ap, ag = switches
    _, pp, x, yp = left
    _, gg, z, yg = right
    pg = schedule(h, r, ap, z)[0]
    gp = schedule(h, r, ag, x)[0]
    old_pg = schedule(h, r, ap, gg)[0]
    old_gp = schedule(h, r, ag, pp)[0]

    def gain(seq):
        return sum(seq) - sum(r)

    def moved(a, b):
        return sum(int(s != t) for s, t in zip(a, b, strict=True))

    a, b = gain(pg), gain(gp)
    time = (p - b) + (a - g)
    offer = (p - a) + (b - g)
    interaction = p - b - a + g
    ledger = [0] * 5
    for i, (base, u, v, aa, bb) in enumerate(zip(r, x, z, yp, yg, strict=True)):
        first = ap is not None and i >= ap
        second = ag is not None and i >= ag
        ledger[0] += (u - base) * int(first and not second)
        ledger[1] += (base - v) * int(second and not first)
        ledger[2] += (u - v) * int(first and second)
        ledger[3] += aa - (u if first else base)
        ledger[4] += (v if second else base) - bb
    demand(sum(ledger) == diff and time + offer == 2 * diff, "charge")
    return [
        diff,
        0,
        time,
        offer,
        interaction,
        p,
        g,
        p,
        a,
        b,
        g,
        gain(old_pg),
        gain(old_gp),
        moved(pg, old_pg),
        moved(gp, old_gp),
        *ledger,
        *counts,
    ]


def record(lib, model, data, packet, seed, world, original):
    ix, held, cuts = packet
    x, y, who = [v[ix] for v in data]
    flip = (np.searchsorted(cuts, np.arange(680), side="right") % 2 == 1) & (world == "all")
    y = (y ^ flip).tolist()
    keys = who.tolist()

    def rewards(seq):
        return [int(a == b) for a, b in zip(seq, y[84:], strict=True)]

    result = {}
    for name in "UDE":
        u, v, q = [z[held[name]] for z in data]
        sides = []
        common = None
        for k in ["RP", "G"]:
            path = controller(k, x, keys, u, v, q, seed)
            path.q.visible = Capture()
            issued, _, local = issue(lib, model, x, y, path, hashlib.sha256())
            h, r = rewards(local[84:]), rewards(path.ref[84:])
            if common is not None:
                demand(common == (h, r), "baselines")
            common = (h, r)
            enabled = path.enabled
            s = rewards(issued[84:])
            ref = original["arms"][name + "/" + k]
            demand(
                int(enabled) == ref[-1] and sum(s) - sum(r) == ref[0] and sum(r) == original["scores"][2],
                "original",
            )
            sides.append((enabled, rewards(path.alt[84:]), rewards(path.q.visible.before), s))
        index = int(sides[0][0]) + 2 * int(sides[1][0])
        labels = [h, r, *sides[0][1:], *sides[1][1:]]
        sig = hashlib.sha256(np.array(labels, dtype=np.uint8).tobytes()).hexdigest()
        scores = []
        for p in np.unique(who[84:]):
            ids = np.flatnonzero(who[84:] == p)
            sub = [[vals[t] for t in ids] for vals in labels]
            a = decompose(sub[0], sub[1], (sides[0][0], *sub[2:5]), (sides[1][0], *sub[5:8]))
            demand(len(a) == len(FIELDS), "columns")
            scores.append(a)
        result[name] = dict(eligible=index, trace=sig, totals=np.sum(scores, axis=0).tolist())
    return result


def rollup(rows):
    def group(seq):
        split = np.zeros((4, 1 + len(FIELDS)), int)
        for row in seq:
            split[row["eligible"]] += np.r_[1, row["totals"]]
        return dict(strata=split.tolist(), totals=split[:, 1:].sum(0).tolist())

    arms = {key: group([v[key] for v in rows]) for key in "UDE"}
    donors = [v[key] for v in rows for key in "DE"]
    actual = group(donors)
    parts = [group(donors[j : j + 180])["totals"] for j in range(0, 540, 180)]
    demand(np.sum(parts, axis=0).tolist() == actual["totals"], "sum")
    negative = [FIELDS[j] for j in (1, 2, 3) if max(v[j] for v in parts) < 0]
    return dict(arms=arms, combined=actual, batches=parts, negative=negative)


def score(har):
    parent = ROOT / "research/evidence/rotating-source.json"
    demand(
        digest(ROOT / "research/ADVICE_TIMING_PROTOCOL.md") == PLAN and digest(parent) == PARENT, "design"
    )
    old = json.loads(parent.read_bytes())
    demand(digest(har) == old["har"], "input")
    raw = population(har)
    roles = panel(seating(raw[0][-1], raw[1][-1]))[0]
    data = [np.concatenate(pair) for pair in zip(*raw, strict=True)]
    models = fixture()[0]
    cases = {}
    summary = {}
    with TemporaryDirectory() as root:
        lib = library(Path(root))
        for w in ("fixed", "all"):
            rows = []
            for i, allocation in enumerate(roles):
                prior = old["cells"][f"{w}/{i}"]["rows"]
                for k, r in enumerate(prior):
                    j = 9 * i + k
                    packet = sample(data, allocation, i, k)
                    rows.append(record(lib, models[j % 20], data, packet, BASE + j, w, r))
                print(w, i, flush=True)
            cases[w] = rows
            summary[w] = rollup(rows)
            demand(summary[w]["combined"]["totals"][0] == old["summary"][w]["total"][1], "alignment")
    return dict(
        schema="tfcd.advice-timing.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        flags=list(FLAGS),
        fields=list(FIELDS),
        cases=cases,
        summary=summary,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    save(opt.output, score(opt.har))
