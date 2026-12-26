"""Verify dual protection by enumerating both possible receipts before every deviation."""

import argparse
import hashlib
import json
from collections import Counter
from functools import cache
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

MODES = "STGB"


def future(e, d, cap, margin):
    """An adversary can spend at most one point of R's lead per future disagreement."""
    return d >= -1 and d + max(-1, e - cap) >= -margin


def outcomes(h, r, p, y):
    return int(r == y) - int(h == y), int(p == y) - int(r == y)


def may(mode, e, d, h, r, p, remaining, ready):
    cap = 0 if mode == "G" or (mode == "S" and not ready) else remaining
    margin = 2 if mode == "B" else 1
    for y in (0, 1):
        u, v = outcomes(h, r, p, y)
        if not future(e + u, d + v, cap, margin):
            return False
    return True


@cache
def game(e, d, b, left, margin):
    """All legal R and P choices given their own balances, then the selector, then truth."""
    if d < -1 or d + e < -margin:
        return False
    if not left:
        return True
    for r in range(1 + int(e >= 0)):
        for p in range(1 + int(b >= 0)):

            def survives(z, r=r, p=p):
                for y in (0, 1):
                    u, v = outcomes(0, r, z, y)
                    benefit = int(p == y) - int(y == 0)
                    if not game(e + u, d + v, b + benefit, left - 1, margin):
                        return False
                return True

            if not any(survives(z) for z in {p, r}):
                return False
    return True


def contrast(mode, h, r, p, y, ids, ready):
    choice = r.copy()
    stats = Counter(
        dict.fromkeys(
            (
                "disabled",
                "spent",
                "active",
                "early",
                "shared",
                "later",
                "stuck",
                "enabled_gain",
                "disabled_gain",
                "shared_gain",
                "unsafe_h",
                "unsafe_r",
            ),
            0,
        )
    )
    win = (r == y).astype(int) - (h == y).astype(int)
    for who in np.unique(ids):
        ix = np.flatnonzero(ids == who)
        balances = np.r_[0, win[ix].cumsum()]
        d = 0
        for j, t in enumerate(ix):
            e = int(balances[j])
            if r[t] != p[t] and may(mode, e, d, h[t], r[t], p[t], 595 - int(t), ready):
                choice[t] = p[t]
            if mode == "G" and not may("G", e, d, h[t], r[t], choice[t], 0, ready):
                stats["stuck"] += 1
            d += int(choice[t] == y[t]) - int(r[t] == y[t])
        changed = ix[choice[ix] != r[ix]]
        if changed.size:
            first = int(changed[0])
            opening = int(win[ix[ix < first]].sum())
            bucket = "disabled" if not ready else ("active" if opening >= 0 else "spent")
            stats[bucket] += 1
            if first + 20 < 596:
                stats["early"] += 1
                if choice[first] != h[first]:
                    stats["shared"] += 1
                    subsequent = ix[ix > first]
                    stats["later"] += int(np.any(r[subsequent] != h[subsequent]))
    diff = (choice == y).astype(int) - (r == y).astype(int)
    stats["enabled_gain" if ready else "disabled_gain"] = int(diff.sum())
    stats["shared_gain"] = int(diff[choice != h].sum())
    return choice, stats


def cell(lib, models, draws, side, world, start):
    mark = hashlib.sha256()
    rows = {k: [] for k in ("R", "P", "PR")}
    stats = {key: Counter() for key in MODES}
    results = {key: {"home": [], "ref": []} for key in MODES}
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
        for key in ("R", "P"):
            a = refs[key]
            live[key], _, edges, _ = shifts(a, y[48:], 8)
            offer = proposal(a, y[48:], h[48:], who[48:], edges)
            paid, _ = budget(offer, y[84:], who[84:], h[84:], a[36:], live[key])
            reference[key] = h[84:] ^ np.abs(paid)
            rows[key].append(metrics(paid, *section))
        r, p = reference.values()
        rows["PR"].append(metrics((p == y[84:]).astype(int) - (r == y[84:]).astype(int), *section))
        for mode in MODES:
            act, entry = contrast(mode, h[84:], r, p, y[84:], who[84:], live["R"])
            plan = np.r_[old[60:84, 4].astype(int), act]
            new, _ = replay(lib, m, x, y, h, plan, mark)
            check(np.array_equal(old[:84], new[:84]) and np.array_equal(new[60:, 4], plan), "issued")
            mark.update(r.astype(np.uint8).tobytes() + p.astype(np.uint8).tobytes())
            for name, other, bad in (("home", h[84:], "unsafe_h"), ("ref", r, "unsafe_r")):
                item = metrics((act == y[84:]).astype(int) - (other == y[84:]).astype(int), *section)
                entry[bad] = int(item[5] > 1)
                results[mode][name].append(item)
            stats[mode].update(entry)
    groups = {}
    for key in MODES:
        a, b = (aggregate(v) for v in results[key].values())
        if key != "G":
            check(a["floor"] <= 1 + int(key == "B") and b["floor"] <= 1, "prefix")
        ok = safe(a, max(0, near - home)) and safe(b, 1) and stats[key]["later"] > 0
        groups[key] = dict(
            home=a, ref=b, entry=stats[key], passed=ok and max(a["floor"], b["floor"]) <= 1
        )
    return dict(
        home=home,
        knn=near,
        compare={k: aggregate(v) for k, v in rows.items()},
        methods=groups,
        trace=mark.hexdigest(),
    )


def verify(har, report):
    for m in (1, 2):
        for e in range(-1, 5):
            for d in range(-2, 4):
                for b in range(-1, 3):
                    for left in range(9):
                        check(game(e, d, b, left, m) == future(e, d, left, m), "future game")
    pools = read(har)
    models, _, _ = fixture()
    cells = {}
    with TemporaryDirectory() as folder:
        lib = alternate(Path(folder))
        for start in [2027010901, 2027011001, 2027011101, 2027011601, 2027011701, 2027011801]:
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
            schema="tfcd.dual-floor.v1",
            protocol=digest(ROOT / "research/DUAL_FLOOR_PROTOCOL.md"),
            parent=digest(ROOT / "research/evidence/equal-origin.json"),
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
    print(
        "Verified 2592 finite game roots, both baselines, actual decisions, receipts and terminal states."
    )
