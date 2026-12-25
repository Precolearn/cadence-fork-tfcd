"""Predict failure on fixed, unlabeled directions, then choose only between C and H."""

from collections import Counter

import numpy as np
from fault_eval import demand

PLAN = "25dc12481c38a83f2d7352135f4c21f5bea8626e0402fd261226510634bcb441"
SEED = 25122583
DIRECTIONS = np.vstack([np.eye(4), np.random.default_rng(45).normal(size=(64, 4))])


def split(x, warm, directions):
    scales = x[:warm].std(axis=0)
    values = (x - x[:warm].mean(axis=0)) / np.where(scales > 0, scales, 1)
    height = values @ directions.T
    side = height >= np.median(height[:warm], axis=0)
    return np.column_stack([np.zeros(len(x), bool), np.ones(len(x), bool), side, ~side])


def choose(x, warm, reported, reference, votes, shared, local, forced, fallback, *, axes_only=False):
    """The hypothesis scores for tick t depend on reports through t-1."""
    demand(5 <= warm < len(x) and x.shape == (len(reported), 4) and np.isfinite(x).all(), "features")
    demand(all(bit in (0, 1) for bit in reported[:warm]), "warm labels")
    enough = 5 <= sum(reported[:warm]) <= warm - 5
    directions = DIRECTIONS[:4] if axes_only else DIRECTIONS
    patterns = split(x, warm, directions)
    count = 2 * len(directions)
    prior = np.array([0.5, 0.25] + [0.25 / count] * count)
    mass = prior.copy()
    result = {k: [] for k in ("pick", "confident", "veto", "reverse")}
    for t, (proposed, z, p, n, c, h, block, g) in enumerate(
        zip(patterns, reported, reference, votes, shared, local, forced, fallback, strict=True)
    ):
        demand(
            z in (None, 0, 1) and all(v in (0, 1) for v in (p, c, h, block, g)) and 0 <= n <= 5,
            "decision",
        )
        q = float(mass[proposed].sum())
        eligible = t >= warm and enough and not block
        reverse = q > 0.5
        minority = min(n, 5 - n)
        high = eligible and minority == 0 and max(q, 1 - q) > 0.8
        proposal = p ^ int(reverse) if high else g
        chosen = c if eligible and proposal == c else h
        veto = chosen != h and reverse and c == p
        result["pick"].append(h if veto else chosen)
        result["confident"].append(int(high))
        result["veto"].append(int(veto))
        result["reverse"].append(int(eligible and reverse))
        if not eligible or z is None:
            mass = prior.copy()
            continue
        e = 0.06 + 0.12 * minority
        mass *= np.where(proposed == (p != z), 1 - e, e)
        mass = 0.97 * mass / mass.sum() + 0.03 * prior
    return result


def decide(x, w, z, trace):
    args = (
        x,
        w,
        z,
        trace["history"],
        trace["route"]["votes"],
        trace["candidate"],
        trace["local"],
        trace["forced"],
        trace["scoped"]["action"],
    )
    result = choose(*args)
    result["axes"] = choose(*args, axes_only=True)["pick"]
    return result


def score(r, cell):
    w = r["warm"]
    a, b = r["cuts"]
    start = r["changes"][0] if r["changes"] else w
    d = r["projection"]
    pred = dict(
        pick=d["pick"],
        axes=d["axes"],
        local=r["local"],
        prior=r["scoped"]["action"],
        candidate=r["candidate"],
        regional=r["region"]["pick"],
        native=r["native"],
        knn48=r["knn48"],
    )
    truth = np.asarray(r["truth"])

    def totals(i):
        return dict(
            n=len(truth) - i, **{k: int((np.asarray(v[i:]) == truth[i:]).sum()) for k, v in pred.items()}
        )

    cell.setdefault("all", Counter()).update(totals(w))
    cell.setdefault("people", {}).setdefault(str(r["person"]), Counter()).update(totals(start))
    c, h = np.asarray(r["candidate"][w:]), np.asarray(r["local"][w:])
    use = np.asarray(d["pick"][w:]) != h
    alert = r["warning"]
    metrics = cell.setdefault("events", Counter())
    metrics.update(
        streams=1,
        uses=int(use.sum()),
        wins=int((use & (c == truth[w:])).sum()),
        both=int(((c == h) & (h != truth[w:])).sum()),
        veto=sum(d["veto"][w:]),
        confident=sum(d["confident"][w:]),
        reverse=sum(d["reverse"][w:]),
        warning=sum(alert[w:]),
    )
    if len(r["changes"]) == 2:
        metrics.update(
            on=int(not alert[a] and any(alert[a + 1 : a + 9])),
            back=int(alert[b] and 0 in alert[b + 1 : b + 9]),
        )
    if r["arm"] == "single":
        demand(not use.any() and not any(d["confident"]), "unsupported choice")
