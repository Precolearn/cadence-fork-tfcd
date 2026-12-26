"""Reconstruct ordered transfers by first passages and verify the native sealed replay."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_anchor_return import shifts
from check_cohort_alarm import packet, read
from check_context_lock import ROOT, check, votes
from check_equal_origin import aggregate, metrics, refit, safe
from check_issued_history import alternate, replay
from check_reference_size import budget, proposal

from tfcd.artifacts import digest, fixture

ORDER = dict(PR="P", RP="P", LR="L", DR="D", GR="G", WR="W", MR="M", FR="P", FG="G")
FOLLOW = ("LR", "DR", "GR", "WR", "MR", "RP", "P")
TEST = [2027012501, 2027012601, 2027012701]


def first_hit(signs):
    crosses = np.flatnonzero(np.cumsum(signs) < 0)
    return int(crosses[0]) if len(crosses) else len(signs)


def subtract(a, b, y):
    return (a == y).astype(int) - (b == y).astype(int)


def passages(person, h, front, back, y):
    issued = h.copy()
    out = Counter(
        dict.fromkeys(("first", "first_loss", "trials", "unique", "handed", "after", "stopped"), 0)
    )
    for key in np.unique(person):
        where = np.flatnonzero(person == key)
        a, b, c, z = front[where], back[where], h[where], y[where]
        t = np.arange(len(where))
        hand = first_hit(subtract(a, b, z))
        play = np.where(t <= hand, a, b)
        stop = first_hit(subtract(play, c, z))
        issued[where] = np.where(t <= stop, play, c)
        trials = np.flatnonzero((a != b) & (t <= hand) & (t <= stop))
        out["trials"] += len(trials)
        out["unique"] += int((a[trials] != c[trials]).sum())
        if len(trials):
            out["first"] += 1
            out["first_loss"] += int(a[trials[0]] != z[trials[0]])
        out["after"] += int(((t > hand) & (t <= stop) & (a != b)).sum())
        out["handed"] += int(hand < len(where) and hand <= stop)
        out["stopped"] += int(stop < len(where))
    return issued, out


def ahead(x, y, donor, seed, side):
    u, v = donor[0][:24], donor[1][:24]
    g = np.random.default_rng([seed, side, 111]).permutation(v)

    def wins(extra, label):
        inputs = np.vstack([x[:24], extra])
        fit = np.vstack((np.c_[inputs, np.ones(len(inputs))], np.eye(5)[:4]))
        beta = np.linalg.lstsq(fit, np.r_[y[:24], label, np.zeros(4)], rcond=None)[0]
        return int(((np.c_[x[24:48], np.ones(24)] @ beta >= 0.5) == y[24:48]).sum())

    own = wins(x[:0], y[:0])
    return {"P": wins(u, v) - own, "G": wins(u, g) - own}


def cell(lib, models, draws, side, world, start):
    mark = hashlib.sha256()
    rows = {"R": [], "P": []}
    stats = {key: Counter() for key in ORDER}
    results = {key: {"home": [], "receiver": []} for key in ORDER}
    gaps = {k: [] for k in FOLLOW}
    other = {k: [] for k in ("FG", "PR")}
    home = near = 0
    for i, (m, (cuts, both)) in enumerate(zip(models, draws, strict=True)):
        x, base, who, order = both[side]
        n = {"fixed": 0, "all": len(order), "minor": len(order) // 2, "one": 1}[world]
        changed = np.isin(who, order[:n])
        flipped = changed & (np.searchsorted(cuts, np.arange(680), side="right") % 2 == 1)
        y = base ^ flipped
        refs, _ = refit(both[side], both[1 - side], start + i, side)
        (neighbor, _), (local, _) = votes(x, y, x[:0], lengths=(48,))
        h, k = (np.array(list(z), dtype=int) for z in (local, neighbor))
        old, _ = replay(lib, m, x, y, h, None, hashlib.sha256())
        home += int((h[84:] == y[84:]).sum())
        near += int((k[84:] == y[84:]).sum())
        section = (who[84:], changed[84:], flipped[84:], cuts[0])
        live = {}
        reference = {}
        edge = ahead(x, y, both[1 - side], start + i, side)
        warm = {}
        for key, a in refs.items():
            live[key], warm[key], edges, _ = shifts(a, y[48:], 8)
            offer = proposal(a, y[48:], h[48:], who[48:], edges)
            paid, _ = budget(offer, y[84:], who[84:], h[84:], a[36:], live[key])
            reference[key] = h[84:] ^ np.abs(paid)
            if key in rows:
                rows[key].append(metrics(paid, *section))
        play = {"P": reference["P"]}
        r = reference["R"]
        truth = y[84:]
        for mode, kind in ORDER.items():
            q = reference[kind]
            both_pass = bool(live["R"] and live[kind])
            good = not mode.startswith("F") or (edge[kind] >= 2 and warm[kind] >= warm["R"] + 2)
            enter = both_pass and good
            a, b = (r, q) if mode == "RP" else (q, r)
            if enter:
                act, entry = passages(who[84:], h[84:], a, b, truth)
            else:
                act = r.copy()
                entry = Counter(
                    dict.fromkeys(
                        ("first", "first_loss", "trials", "unique", "handed", "after", "stopped"), 0
                    )
                )
            plan = np.r_[old[60:84, 4].astype(int), act]
            new, _ = replay(lib, m, x, y, h, plan, mark)
            check(np.array_equal(old[:84], new[:84]) and np.array_equal(new[60:, 4], plan), "issued")
            mark.update(r.astype(np.uint8).tobytes() + q.astype(np.uint8).tobytes())
            play[mode] = act
            local_result = metrics(subtract(act, h[84:], truth), *section)
            check(local_result[5] <= 1, "H floor")
            diff = metrics(subtract(act, r, truth), *section)
            results[mode]["home"].append(local_result)
            results[mode]["receiver"].append(diff)
            entry.update(
                dict(both=int(both_pass), filter=int(good), entered=int(enter), below=int(diff[5] > 1))
            )
            stats[mode].update(entry)
        for winner, table in (("PR", gaps), ("FR", other)):
            for key, values in table.items():
                values.append(metrics(subtract(play[winner], play[key], truth), *section))

    def better(group):
        a = aggregate(group)
        return dict(**a, better=safe(a, 1))

    groups = {}
    for key in ORDER:
        b, a = (aggregate(v) for v in results[key].values())
        ok = safe(b, max(0, near - home)) and safe(a, 1) and stats[key]["unique"] > 0
        groups[key] = dict(home=b, receiver=a, counts=stats[key], passed=ok)
    versus = {k: better(v) for k, v in gaps.items()}
    strong = groups["PR"]["passed"] and all(versus[k]["better"] for k in FOLLOW[:5])
    return dict(
        home=home,
        knn=near,
        baseline={k: aggregate(v) for k, v in rows.items()},
        methods=groups,
        versus=versus,
        filtered={k: better(v) for k, v in other.items()},
        strong=strong,
        trace=mark.hexdigest(),
    )


def verify(har, report):
    pools = read(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = alternate(Path(folder))
        for start in [2027011601, 2027011701, 2027011801, *TEST]:
            draws = [packet(pools, start + i) for i in range(20)]
            for side, name in enumerate(["train", "test"]):
                for w in ("fixed", "all", "one", "minor"):
                    key = f"{start}/{name}/{w}"
                    row = cell(lib, models, draws, side, w, start)
                    for k, v in row.items():
                        check(v == report["cells"][key][k], key + "/" + k)
                    cells[key] = row
                    print(key, flush=True)
    check(
        report
        == dict(
            schema="tfcd.cascade-order.v1",
            test=TEST,
            protocol=digest(ROOT / "research/CASCADE_ORDER_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/dual-floor.json"),
            har=digest(har),
            cells=cells,
        ),
        "report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    verify(args.har, json.loads(args.result.read_bytes()))
    print("Verified first crossings, held-out filters, native receipts and nine ordered decisions.")
