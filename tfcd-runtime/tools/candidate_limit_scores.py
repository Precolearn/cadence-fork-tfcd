"""Test a finite candidate error limit as a substitute for a current outcome witness."""

import argparse
import hashlib
import struct
from collections import Counter
from itertools import accumulate
from pathlib import Path

from fault_eval import demand, save
from frozen_forecasts import FAMILIES, FIRST, PARENT, ROOT, faults, inputs, propose, records

from tfcd.artifacts import digest

PLAN = "0065d8d949d2d5d3f40ebe53ea619738026bc030db0ebe8f26bdb330fefd1066"
RADII = (0, 1, 2, 4, 8, 12, 16, 20, 24, 32)
PLAIN = ("local", "default", "knn48", "wait20", "once16", "rolling")
EXTRA = ("unbounded", "batch", "personal", "leaders")


def covers_two(n, d, a, b):
    """All completions close to at least one of two forecasts d bits apart."""
    return max(a, b) >= n or a + b >= 2 * n - d - 1


def margin(settled, pending, support, remaining):
    # Each future error may change a potential gain to a loss on a pending proposal.
    return settled - pending + 2 * max(0, support - remaining)


def permit(bank, choices, alternatives, known, radius):
    seen = False
    for bits, w in zip(alternatives, known, strict=True):
        if w <= radius:
            seen = True
            if margin(bank, choices.bit_count(), (choices & bits).bit_count(), radius - w) < 0:
                return False
    return seen


def decisions(y, options, ref, cap):
    default, local = options[:2]
    misses = faults(y, options)
    best = list(map(min, misses))
    length = len(y)
    all_r = {**{str(x): x for x in RADII}, "unbounded": length, "batch": cap, "personal": best[-1]}
    for key, answers in zip(
        PLAIN[:5],
        (local, default, ref, options[propose(misses[20])], options[propose(misses[16])]),
        strict=True,
    ):
        yield key, answers[FIRST:], -1
    proposed = tuple(options[propose(misses[t - 4])][t] for t in range(FIRST, length))
    yield "rolling", proposed, -1
    # Each bit addresses one of at most five unresolved decisions including the current one.
    offers = []
    state = [0] * len(options)
    for t in range(FIRST, length):
        state = [((m << 1) & 31) | (v[t] != local[t]) for v, m in zip(options, state, strict=True)]
        offers.append(state)
    for name, r in [*all_r.items(), ("leaders", None)]:
        bank = 0
        choice = 0
        actions = []
        for t, answer in enumerate(proposed, FIRST):
            if t >= FIRST + 5 and choice & 16:
                bank += 1 if y[t - 5] != local[t - 5] else -1
            choice = (choice << 1) & 31
            if answer != local[t] and (r is None or best[t - 4] <= r):
                actual = best[t - 4] if r is None else r
                if permit(bank, choice | 1, offers[t - FIRST], misses[t - 4], actual):
                    choice |= 1
            actions.append(local[t] ^ (choice & 1))
        veto = (
            next((max(FIRST, j + 4) for j, errors in enumerate(best) if errors > r), -1)
            if r is not None
            else -1
        )
        yield name, tuple(actions), veto


def relative(hits, base):
    delta = list(accumulate(a - b for a, b in zip(hits, base, strict=True)))
    return min(0, min(delta)), delta[-1], next((j for j, x in enumerate(delta, FIRST) if x < 0), -1)


def summarize(y, actions, options, veto):
    default, local = options[:2]
    gain, orig, hit = (
        [int(a == b) for a, b in zip(y[FIRST:], v, strict=True)]
        for v in (local[FIRST:], default[FIRST:], actions)
    )
    low, end, first = relative(hit, gain)
    lower, final, _ = relative(hit, orig)
    differing = [t for t, z in enumerate(actions, FIRST) if z != local[t]]
    return dict(
        score=sum(hit),
        borrow=len(differing),
        switched=int(bool(differing)),
        ahead=int(end > 0),
        behind=int(end < 0),
        debt=int(low < 0),
        default_debt=int(lower < 0),
        default_loss=int(final < 0),
        early=int(veto == FIRST),
        later=int(FIRST < veto < len(y)),
        after=int(veto >= len(y)),
        caught_late=int(first >= 0 and veto > first),
    ), [differing[0] if differing else -1, first, veto, low, lower]


def batch(rows, model, maximum, previous):
    fields = (*PLAIN, *map(str, RADII), *EXTRA)
    stats = {s: Counter() for s in fields}
    peaks = {s: [0, 0] for s in fields}
    evidence = {s: hashlib.sha256() for s in fields}
    hist = Counter()
    n = 0
    for place, who, y, choices, ref in records(rows, model):
        r = min(faults(y, choices)[-1])
        hist[str(r)] += 1
        n += len(y) - FIRST
        for tag, actions, veto in decisions(y, choices, ref, maximum):
            val, where = summarize(y, actions, choices, veto)
            if tag not in PLAIN and tag != "leaders":
                demand(
                    (where[3] >= 0 or (where[3] >= -5 and val["caught_late"]))
                    and (
                        veto < 0
                        or all(a == choices[1][j] for j, a in enumerate(actions, FIRST) if j >= veto)
                    ),
                    "prefix safeguard",
                )
            stats[tag].update(val)
            old = peaks[tag]
            peaks[tag] = [min(old[i], where[3 + i]) for i in range(2)]
            evidence[tag].update(struct.pack("<8h", place, who, len(y), *where) + bytes(actions))
    for tag in fields:
        stats[tag].update(low=peaks[tag][0], default_low=peaks[tag][1])
    demand(n == previous["tail"]["size"] == 10000 and sum(hist.values()) == 180, "size")
    demand(
        stats["local"]["score"] == previous["tail"]["recent24"]
        and stats["knn48"]["score"] == previous["tail"]["knn48"]
        and stats["default"]["score"] == previous["tail"]["settled"]
        and stats["wait20"]["score"] == previous["choices"]["plus_clean"]
        and stats["wait20"]["default_loss"] == previous["choices"]["plus_hurt"],
        "reference",
    )
    return dict(
        size=n,
        radii=dict(hist),
        policies={k: dict(**stats[k], trace=evidence[k].hexdigest()) for k in fields},
    )


def score(folder):
    demand(digest(ROOT / "research/CANDIDATE_LIMIT_PROTOCOL.md") == PLAN, "protocol")
    parent, data = inputs(folder)
    caps = {}
    result = {}
    for family in FAMILIES:
        cap = max(
            min(faults(y, c)[-1]) for group in data.values() for _, _, y, c, _ in records(group, family)
        )
        caps[family] = cap
        result[family] = {}
        for label, group in data.items():
            block = batch(group, family, cap, parent["cells"][label][family]["totals"])
            result[family][label] = block
            print(label, family, cap, block["policies"]["leaders"]["debt"], flush=True)
    return dict(
        schema="tfcd.candidate-limit.v1",
        protocol=PLAN,
        parent=PARENT,
        ledger=parent["inputs"]["ledger"],
        caps=caps,
        limits=list(RADII),
        cells=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder))
