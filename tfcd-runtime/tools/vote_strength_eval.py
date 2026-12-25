"""Reachable monotone score bounds on native versus fallback disagreements."""

import argparse
import hashlib
import json
import struct
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import hard_eval as hard
import numpy as np
from capacity_build import compile_variant
from capacity_eval import pack
from context_lock_build import ROOT
from context_lock_eval import run_knn
from fault_eval import demand
from learning_eval import SWITCHES, advance

from tfcd.artifacts import digest, fixture, write
from tfcd.session import AuditSession

PLAN = "9bbb5f3cd715aef3aab9121f6bbcf8f6e5f50c99617dc40e1ef00043cb78e0be"
PARENT = "8dd1c7da584658512982bab02bddc33d958cca958760cdeeea453ceedfd82e39"


def threshold(records):
    """Best strict threshold on a-h, moving every tied group together."""
    values = Counter()
    h_only = 0
    for a, h, _, win in records:
        values[a - h] += 1 if win else -1
        h_only += not win
    best = count = h_only
    for key in sorted(values, reverse=True):
        count += values[key]
        best = max(best, count)
    return best


def monotone(records):
    """DP over a strength, retaining only the previous frontier in h."""
    levels = {h: i for i, h in enumerate(sorted({r[1] for r in records}), 1)}
    best = np.zeros(len(levels) + 1, dtype=np.int32)
    gain = np.zeros_like(best)
    baseline = 0
    for _, block in groupby(sorted(records), key=lambda x: x[0]):
        gain.fill(0)
        for _, h, _, win in block:
            baseline += not win
            gain[levels[h]] += 1 if win else -1
        np.maximum.accumulate(best, out=best)
        np.cumsum(gain, out=gain)
        best += gain
    return baseline + int(best.max())


def summarize(stats, records):
    common = stats["both"]
    cuts = defaultdict(list)
    for item in records:
        cuts[item[2]].append(item)
    oracle = stats["n"] - stats["neither"]
    gap = common + threshold(records)
    joint = common + monotone(records)
    grouped = common + sum(monotone(rows) for rows in cuts.values())
    demand(
        max(stats["A"], stats["H"], stats["strong"]) <= gap <= joint <= grouped <= oracle,
        "upper envelope",
    )
    demand(
        stats["three"] <= grouped and stats["strong"] - stats["H"] == 2 * stats["won"] - stats["moved"],
        "regret identity",
    )
    demand(oracle == common + len(records) and stats["A"] + stats["H"] == oracle + common, "partition")
    return {
        **{
            k: int(stats[k])
            for k in (
                "n",
                "both",
                "neither",
                "A",
                "H",
                "knn48",
                "knn64",
                "strong",
                "three",
                "won",
                "moved",
                "ties",
            )
        },
        "threshold": gap,
        "monotone": joint,
        "conditioned": grouped,
        "oracle": oracle,
    }


def local_margin(x, y):
    # Reconstruct the 24 physical slots before each observation, in slot order.
    units = x / np.linalg.norm(x, axis=1)[:, None]
    t = np.arange(len(x))[:, None]
    ix = t - 1 - ((t - 1 - np.arange(24)) % 24)
    sim = (units[ix] * units[:, None, :]).sum(axis=2)
    sim[ix < 0] = 0
    chosen = np.argsort(-sim, kind="stable", axis=1)[:, :3]
    votes = (np.maximum(sim - 0.7, 0) / 0.3) * (2 * y[ix] - 1)
    return np.take_along_axis(votes, chosen, axis=1).sum(axis=1)


def read_decisions(path, model, x, y, margins, refs, sealed=None):
    entries = []
    session = AuditSession(model, library=path, guarded=True)
    prior = None
    trace = hashlib.sha256(x.astype("<f8").tobytes())
    delta = []
    for t, point in enumerate(x):
        c = advance(session, point, prior, t, 0)
        a = c.action
        h = struct.unpack_from("<Q", c.raw, 80)[0]
        demand(c.local == (t < 2) and (not c.local or a == h), "fallback")
        demand(h == int(margins[t] > 0), "local action")
        if sealed is not None:
            demand(
                a == int(sealed["action"][t])
                and h == int(sealed["local"][t])
                and c.context == int(sealed["context"][t]),
                "original replay",
            )
        s = round(abs(float(c.margin)) * 1_000_000)
        r = round(abs(float(margins[t])) * 1_000_000)
        net = sum(delta[-3:])
        y0 = int(y[t])
        k48, k64 = int(refs[0][t]), int(refs[1][t])
        trace.update(struct.pack("<7B2Ib", y0, a, h, c.context, c.local, k48, k64, s, r, net))
        entries.append((y0, a, h, k48, k64, s, r, net))
        prior = a == y0
        if c.local:
            delta.clear()
        else:
            delta.append(int(prior) - int(h == y0))
    return trace.hexdigest(), entries, session, prior


def trial(path, model, x, y, margins, refs, sealed, reverse, accum):
    stamp, entries, _, _ = read_decisions(path, model, x, y, margins, refs, sealed)
    for t, (y0, a, h, k48, k64, s, r, net) in enumerate(entries[60:], 60):
        prior = a == y0
        for phase in ("all", "onset"):
            if phase == "onset" and not (reverse and any(b <= t < b + 20 for b in SWITCHES)):
                continue
            stats, records = accum[phase]
            stats.update(
                n=1,
                A=prior,
                H=h == y0,
                knn48=k48 == y0,
                knn64=k64 == y0,
                both=(a == h == y0),
                neither=(a == h != y0),
                strong=(a if s > r else h) == y0,
                three=(a if net > 0 else h) == y0,
                moved=(a != h and s > r),
                won=(a != h and s > r and prior),
                ties=(a != h and s == r),
            )
            if a != h:
                records.append((s, r, net, prior))
    return stamp


def evaluate(har, ledger, out):
    parent = ROOT / "research/evidence/native-choice.json"
    source = ROOT / "research/evidence/capacity.json"
    demand(
        digest(ROOT / "research/VOTE_STRENGTH_PROTOCOL.md") == PLAN and digest(parent) == PARENT, "plan"
    )
    link = json.loads(parent.read_bytes())
    demand(digest(source) == link["parent"] and digest(ledger) == link["ledger"], "capacity")
    base = json.loads(source.read_bytes())
    tr, a, people, te, b, rest = hard.load_har(har)
    demand(len(people) == 21 and len(rest) == 9, "subjects")
    banks = dict(real=hard.real_bank(tr, a, te, b))
    models, raw, original = fixture()
    out.mkdir(exist_ok=False)
    libs = {v: compile_variant(out, v) for v in ("native", "dual64")}
    for v in libs:
        demand(
            {k: digest(out / v / "src" / (k + ".rs")) for k in ("control", "actor")} == base["source"][v],
            "variant",
        )
    totals = defaultdict(lambda: {"all": (Counter(), []), "onset": (Counter(), [])})
    hashes = defaultdict(list)
    with ledger.open() as f:
        for line in f:
            row = json.loads(line)
            task, world, i = row["track"], row["world"], row["index"]
            if task not in ("real", "repeat"):
                continue
            x, y, q, z = pack(task, world, i, banks, raw, original)
            reverse = world == "reversing"
            hold = z ^ np.array([hard.rule_at(t, reverse) for t in range(680)])
            for group, inputs, truth in (("train", x, y), ("test", q, hold)):
                margins = local_margin(inputs, truth)
                refs = [run_knn(inputs, truth, inputs[:0], n)["action"] for n in (48, 64)]
                if group == "train":
                    demand(
                        all(
                            ref == row["paths"]["knn" + n]["action"]
                            for ref, n in zip(refs, ("48", "64"), strict=True)
                        ),
                        "knn replay",
                    )
                for variant, path in libs.items():
                    key = "/".join((variant, group, task, world))
                    sealed = row["paths"][variant] if group == "train" else None
                    demand(i == len(hashes[key]), "order")
                    hashes[key].append(
                        trial(path, models[i], inputs, truth, margins, refs, sealed, reverse, totals[key])
                    )
            if i == 19:
                print("Replayed native margins", task, world, flush=True)
    demand(len(hashes) == 16 and all(len(v) == 20 for v in hashes.values()), "grid")
    cells = {}
    for k, phases in totals.items():
        cells[k] = {p: summarize(*v) for p, v in phases.items() if v[0]["n"]}
        demand(cells[k]["all"]["n"] == 12400, "score size")
    return dict(
        schema="tfcd.vote-strength.v1",
        protocol=PLAN,
        parent=PARENT,
        ledger=link["ledger"],
        har=digest(har),
        streams=320,
        ticks=217600,
        groups=cells,
        traces=dict(hashes),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("har", "ledger", "out"):
        cli.add_argument(item, type=Path)
    args = cli.parse_args()
    result = evaluate(args.har, args.ledger, args.out)
    write(args.out / "vote-strength.json", result)
    print("Measured", result["streams"], "trajectories")
