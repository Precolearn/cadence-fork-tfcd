"""Independently replay the projected hypotheses and re-count every scored tick."""

from collections import Counter

import numpy as np
from check_validity import require

LOCK = "25dc12481c38a83f2d7352135f4c21f5bea8626e0402fd261226510634bcb441"


def masks(points, w):
    cols = []
    for x in points.T:
        avg = np.mean(x[:w])
        sigma = np.sqrt(np.mean((x[:w] - avg) ** 2))
        cols.append((x - avg) / (sigma or 1.0))
    projected = list(cols)
    rng = np.random.default_rng(45)
    random = rng.standard_normal((64, 4))
    # Sum by coordinate, independently of the evaluator's matrix multiplication.
    extra = sum(random[:, k, None] * cols[k] for k in range(4))
    projected = np.vstack((projected, extra))
    return (projected >= np.median(projected[:, :w], axis=1)[:, None]).T.tolist()


def replay_choices(row, membership, count):
    reported = row["reported"]
    w = row["warm"]
    enough = min(reported[:w].count(0), reported[:w].count(1)) >= 5
    base = [0.5, 0.25] + [1 / (8 * count)] * (count * 2)
    scores = base.copy()
    for t, side in enumerate(membership):
        c, h = row["candidate"][t], row["local"][t]
        if t < w or not enough or row["forced"][t]:
            yield h, 0, 0, 0
            scores = base.copy()
            continue
        indicators = [False, True]
        for flipped in side[:count]:
            indicators.extend([flipped, not flipped])
        q = sum(weight for flip, weight in zip(indicators, scores, strict=True) if flip)
        m = row["route"]["votes"][t]
        old = row["history"][t]
        certain = m in (0, 5) and (q < 0.2 or q > 0.8)
        changed = q > 0.5
        use = (c != old) == changed if certain else row["scoped"]["action"][t] == c
        denied = use and c != h and changed and old == c
        yield c if use and not denied else h, int(certain), int(denied), int(changed)
        if reported[t] is None:
            scores = base.copy()
        else:
            mistake = old != reported[t]
            penalty = [6, 18, 30, 30, 18, 6][m]
            weighted = [
                s * (100 - penalty if flip == mistake else penalty)
                for s, flip in zip(scores, indicators, strict=True)
            ]
            factor = 0.97 / sum(weighted)
            scores = [u * factor + v * 0.03 for u, v in zip(weighted, base, strict=True)]


def assess(row, points, cell):
    w = row["warm"]
    q = row["projection"]
    fields = ("pick", "confident", "veto", "reverse", "axes")
    require(
        set(q) == set(fields)
        and all(
            len(a) == len(points) and all(type(z) is int and z in (0, 1) for z in a) for a in q.values()
        ),
        "projection encoding",
    )
    first = row["changes"][0] if row["changes"] else w
    membership = masks(points, w)
    tally = cell.setdefault("events", Counter())
    tally["streams"] += 1
    warning = row["warning"]
    for t, (full, ax, y) in enumerate(
        zip(
            replay_choices(row, membership, 68),
            replay_choices(row, membership, 4),
            row["truth"],
            strict=True,
        )
    ):
        require(tuple(q[k][t] for k in fields) == (*full, ax[0]), f"projection at {t}")
        if t < w:
            continue
        choice, ready, veto, reverse = full
        c, h = row["candidate"][t], row["local"][t]
        if row["arm"] == "single":
            require(choice == h == ax[0] and not ready, "cold choice")
        counts = dict(
            n=1,
            pick=choice == y,
            axes=ax[0] == y,
            local=h == y,
            prior=row["scoped"]["action"][t] == y,
            candidate=c == y,
            regional=row["region"]["pick"][t] == y,
            native=row["native"][t] == y,
            knn48=row["knn48"][t] == y,
        )
        cell.setdefault("all", Counter()).update(counts)
        if t >= first:
            cell.setdefault("people", {}).setdefault(str(row["person"]), Counter()).update(counts)
        tally.update(
            uses=choice != h,
            wins=choice != h and choice == y,
            both=c == h != y,
            confident=ready,
            veto=veto,
            reverse=reverse,
            warning=warning[t],
        )
    if len(row["changes"]) == 2:
        a, b = row["changes"]
        tally.update(
            on=warning[a] == 0 and 1 in warning[a + 1 : a + 9],
            back=warning[b] == 1 and not all(warning[b + 1 : b + 9]),
        )
