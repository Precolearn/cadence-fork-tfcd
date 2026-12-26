"""Audit the rotation decomposition by augmented fits and first-passage masks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_anchor_return import shifts
from check_balanced_origin import reconstruct, relabel
from check_cascade_order import first_hit, passages
from check_cohort_alarm import read
from check_context_lock import ROOT, check, votes
from check_reference_size import budget, proposal
from check_rotating_source import ORIGIN, layout

from tfcd.artifacts import digest

BASE = [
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
    "only_p",
    "only_g",
    "after",
    "cut_p",
    "cut_g",
]
ACT = ["none", "last", "unchanged", "offset", "up", "down", "live", "wins", "losses", "stopped"]
COLUMNS = BASE + [s + "_" + name for s in "pg" for name in ACT]


def advisory(x, y, h, who, inputs, labels):
    design = np.c_[inputs, np.ones(48)]
    augmented = np.r_[np.eye(5)[:4], design]
    beta = np.linalg.lstsq(augmented, np.r_[np.zeros(4), labels], rcond=None)[0]
    pred = (np.c_[x[48:], np.ones(632)] @ beta >= 0.5).astype(int)
    ready, _, marks, _ = shifts(pred, y[48:], 8)
    raw = proposal(pred, y[48:], h[48:], who[48:], marks) if ready else h[84:]
    diff, _ = budget(raw, y[84:], who[84:], h[84:], pred[36:], ready)
    return bool(ready), h[84:] ^ np.abs(diff), raw


def join(h, r, p, q, allowed):
    n = len(h)
    cut = first_hit(r - p)
    eligible = allowed and cut < n and cut < first_hit(r - h)
    if not eligible:
        cut = n
    paid = np.arange(n) > cut
    before = np.where(paid, q, r)
    locked = np.arange(n) > first_hit(before - h)
    return np.where(locked, h, before), paid, locked, cut


def person(matrix, flags):
    h, r, p, x, path_p, g, z, d = matrix
    n = len(h)
    info = []
    for offer, raw, issued, flag in ((p, x, path_p, flags[0]), (g, z, d, flags[1])):
        a, post, lock, cut = join(h, r, offer, raw, flag)
        check(np.array_equal(a, issued) and np.min(np.cumsum(a - h)) >= -1, "trace")
        live = post & ~lock
        check(np.array_equal(offer[live], raw[live]), "inner account")
        diff = issued - r
        info.extend(
            [
                int(cut == n),
                int(cut == n - 1),
                int(cut < n - 1 and not np.any(diff)),
                int(np.any(diff) and sum(diff) == 0),
                int(diff.sum() > 0),
                int(diff.sum() < 0),
                int(live.sum()),
                int((diff[live] > 0).sum()),
                int((diff[live] < 0).sum()),
                int((a - h).sum() == -1),
            ]
        )
    first, second = int((path_p - r).sum()), int((d - r).sum())
    delta = first - second
    if not all(flags):
        return [delta, delta, 0, 0, 0, first, second, *([0] * 13), *info]
    pp, early, _, _ = join(h, r, p, x, True)
    gg, late, _, _ = join(h, r, g, z, True)
    pg = join(h, r, p, z, True)[0]
    gp = join(h, r, g, x, True)[0]
    paid_pg = join(h, r, p, g, True)[0]
    paid_gp = join(h, r, g, p, True)[0]
    terms = [
        (x - r)[early & ~late].sum(),
        (r - z)[late & ~early].sum(),
        (x - z)[late & early].sum(),
        (pp - x)[early].sum(),
        (z - gg)[late].sum(),
    ]
    time = (pp + pg - gg - gp).sum()
    quality = (pp + gp - gg - pg).sum()
    values = [
        delta,
        0,
        time,
        quality,
        (pp + gg - gp - pg).sum(),
        first,
        second,
        *[(a - r).sum() for a in [pp, pg, gp, gg, paid_pg, paid_gp]],
        np.count_nonzero(paid_pg != pg),
        np.count_nonzero(paid_gp != gp),
        *terms,
        *info,
    ]
    check(time + quality == 2 * delta and sum(terms) == delta, "components")
    return list(map(int, values))


def compare(arrays, packet, seed, inverted):
    indices, offers, cuts = packet
    x, y, p = [a[indices] for a in arrays]
    if inverted:
        y[cuts[0] : cuts[1]] ^= 1
        y[cuts[2] : cuts[3]] ^= 1
    (_, _), (local, _) = votes(x, y, x[:0], lengths=(48,))
    h = np.array(list(map(int, local)))
    use, r, _ = advisory(x, y, h, p, x[:48], y[:48])
    who = p[84:]
    truth = y[84:]
    record = {}
    for key in "UDE":
        u, v, q = [z[offers[key]] for z in arrays]
        steps = [h[84:], r]
        flags = []
        for target in [v, relabel(v, q, seed)["G"]]:
            ready, a, raw = advisory(x, y, h, p, np.r_[x[:24], u], np.r_[y[:24], target])
            flag = use and ready
            flags.append(flag)
            issue = passages(who, h[84:], r, a, truth)[0] if flag else r
            steps.extend([a, raw, issue])
        matrix = (np.stack(steps) == truth).astype(int)
        signature = hashlib.sha256(matrix.astype(np.uint8).tobytes()).hexdigest()
        values = [person(matrix[:, who == label], flags) for label in np.unique(who)]
        record[key] = dict(
            eligible=flags[0] + 2 * flags[1],
            trace=signature,
            totals=list(map(sum, zip(*values, strict=True))),
        )
    return record


def totals(rows):
    def add(units):
        return np.sum([a["totals"] for a in units], axis=0).tolist() if units else [0] * len(COLUMNS)

    def group(items):
        strata = []
        for flag in range(4):
            units = [u for u in items if u["eligible"] == flag]
            strata.append([len(units), *add(units)])
        return dict(strata=strata, totals=add(items))

    arms = {k: group([a[k] for a in rows]) for k in "UDE"}
    by_block = [[a[k] for k in "DE" for a in rows[j : j + 90]] for j in range(0, 270, 90)]
    combined = group([v for block in by_block for v in block])
    batches = list(map(add, by_block))
    negative = [k for i, k in enumerate(COLUMNS) if 1 <= i <= 3 and all(t[i] < 0 for t in batches)]
    return dict(arms=arms, combined=combined, batches=batches, negative=negative)


def verify(har, expected):
    raw = read(har)
    assignments = layout(raw)[1]
    arrays = tuple(np.concatenate(parts) for parts in zip(*raw, strict=True))
    cases = {"fixed": [], "all": []}
    for i, row in enumerate(assignments):
        packets = reconstruct((arrays, arrays), i, row[:3], ORIGIN)
        for j, draw in enumerate(packets):
            index = i * 9 + j
            for world, rows in cases.items():
                out = compare(arrays, draw, ORIGIN + index, world == "all")
                check(out == expected["cases"][world][index], world + " " + str(index))
                rows.append(out)
        print(i, flush=True)
    summary = {w: totals(z) for w, z in cases.items()}
    check(
        expected
        == dict(
            schema="tfcd.advice-timing.v1",
            protocol=digest(ROOT / "research/ADVICE_TIMING_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/rotating-source.json"),
            har=digest(har),
            flags=["neither", "p_only", "g_only", "both"],
            fields=COLUMNS,
            cases=cases,
            summary=summary,
        ),
        "summary",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    opt = p.parse_args()
    verify(opt.har, json.loads(opt.report.read_bytes()))
    print("Verified 1,620 action pairs, 14,580 personal decompositions and all eligibility strata.")
