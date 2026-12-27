"""Necessary recovery conditions for H24 when weights change but labels do not."""

import json

import numpy as np
from check_drift import ROOT
from check_validity import require
from core_ablation_ceiling import CUTS, labels_for_all_actions, mandatory, nearest, request, units

from tfcd.artifacts import digest, fixture

CORE = "78ff1d45caa7358a1bdd82e20fa7e965e78644ff572cb0e55612e8e277a51420"
CLOCK = "cec62c34845528a078fdbe8788f860e5be66391df748c4b602233bf600de01d3"
BOOK = ROOT / "research/evidence"
FIELDS = ("given", "three", "ring")


def locked(name, identity):
    source = BOOK / (name + ".json")
    require(digest(source) == identity, "changed reference " + name)
    return json.loads(source.read_bytes())


def report(errors):
    """A pair closer than 20 in offsets 22..61 belongs to a required window."""
    require(errors == sorted(set(errors)) and all(0 <= t < 62 for t in errors), "offsets")
    counts = [sum(s <= j < s + 20 for j in errors) for s in range(43)]
    region = [t for t in errors if t >= 22]
    keep = int(bool(region)) + int(bool(region) and region[-1] - region[0] >= 20)
    need = len(region) - keep
    bad = next((s for s in range(22, 43) if counts[s] > 1), None)
    require((bad is None) == (need == 0), "packing")
    return dict(
        offsets=errors,
        first_possible=min(counts[:23]) <= 1,
        required_blocked=bad is not None,
        repairs=need,
        witness=[] if bad is None else [bad, *[j for j in errors if bad <= j < bad + 20][:2]],
    )


def pool(u, paid, t):
    positions = np.flatnonzero(paid[: t - 4])[-24:]
    z = u[positions] * u[t]
    same = z[:, 0] + z[:, 1] + z[:, 2] + z[:, 3] > 0.7
    return positions[same].tolist()


def summarize(rows, key):
    blocks = [r[key] for r in rows]
    return dict(
        errors_42=sum(t < 42 for b in blocks for t in b["offsets"]),
        errors_62=sum(len(b["offsets"]) for b in blocks),
        early=sum(b["first_possible"] for b in blocks),
        sustained_limit=sum(not b["required_blocked"] for b in blocks),
        repairs=sum(b["repairs"] for b in blocks),
        by_cut=[sum(not r[key]["required_blocked"] for r in rows if r["cut"] == s) for s in CUTS],
    )


def score():
    original = locked("core-ablation-formal", CORE)["window_bound"]["rows"]
    old = locked("clock-transfer", CLOCK)["blind"]
    _, xs, ys = fixture()
    rows = []
    first = {}
    nonempty = 0
    for i in range(20):
        x, y = xs[i], ys[i]
        paid = request(i)
        forced = mandatory(paid)
        u = units(x)
        ids, w = nearest(x, np.flatnonzero(paid), 4, 24)
        actions = labels_for_all_actions(y, ids, w)
        require(np.all(actions == actions[:, :1]), "action-dependent result")
        wrong = forced & (actions[:, 0] != y)
        for s, ref in zip(CUTS, original[i]["offsets"], strict=True):
            given = np.flatnonzero(wrong[s : s + 62]).tolist()
            require(given == ref, "unmatched prior errors")
            three = []
            ring = []
            for t in range(s, s + 62):
                if not forced[t]:
                    continue
                selected = ids[t, w[t] > 0].tolist()
                eligible = pool(u, paid, t)
                require(
                    set(selected).issubset(eligible) and len(selected) == min(3, len(eligible)),
                    "selection",
                )
                if not selected:
                    continue  # no vote is granted full credit
                nonempty += 1
                for group, record in ((selected, three), (eligible, ring)):
                    if all(y[j] != y[t] for j in group):
                        require(bool(wrong[t]), "unanimous yet correct")
                        record.append(t - s)
            require(set(ring) <= set(three) <= set(given), "failure sets")
            doc = dict(i=i, cut=s, given=report(given), three=report(three), ring=report(ring))
            rows.append(doc)
            for k in FIELDS[1:]:
                if k in first or not doc[k]["witness"]:
                    continue
                start, a, b = doc[k]["witness"]
                events = []
                for t in (s + a, s + b):
                    top = ids[t, w[t] > 0].tolist()
                    members = pool(u, paid, t)
                    events.append(
                        dict(
                            t=t,
                            truth=int(y[t]),
                            selected=top,
                            labels=y[top].tolist(),
                            relevant=[n for n in members if y[n] == y[t]],
                            eligible=members,
                        )
                    )
                first[k] = dict(i=i, cut=s, start=s + start, events=events)
    total = {k: summarize(rows, k) for k in FIELDS}
    require(len(rows) == 80 and total["given"]["repairs"] == old["required"][-1], "baseline")
    require(total["given"]["errors_42"] == sum(old["when"]), "early baseline")
    return dict(
        schema="tfcd.read-support.1",
        core=CORE,
        clock=CLOCK,
        totals=total,
        nonempty=nonempty,
        first=first,
        rows=rows,
    )
