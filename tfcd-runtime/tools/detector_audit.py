"""Separate receipt oracle. Recompute each maturity and each suffix from the paid prefix."""

import hashlib
import json
import math
from fractions import Fraction
from itertools import combinations

import numpy as np
from check_validity import require

ADAPT = ("Reset", "Short", "Dual")


def canonical(v):
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def classify(x, y, j, history):
    distances = []
    for q in history:
        d = 0.0
        for a, b in zip(x[j], x[q], strict=True):
            diff = a - b
            d += diff * diff
        distances.append((d, -q))
    closest = sorted(distances)[:5]
    w = [0.0, 0.0]
    for d, minus_q in closest:
        if d == 0:
            w[y[-minus_q]] += 1.0
        elif closest[0][0] > 0:
            w[y[-minus_q]] += 1.0 / math.sqrt(d)
    return int(w[1] > w[0])


def leave_prefix(x, y, dates):
    """Literal test before training for every suffix. No shared or cached detector code."""
    errors = 0
    for k, j in enumerate(dates):
        errors += int(classify(x, y, j, dates[:k]) != y[j])
    return errors


def oracle(case):
    """Index the immutable input file with the public audit mask, never a policy output."""
    x = case.x.tolist()
    y = case.y.tolist()
    active = []
    signals = []
    capacity = []
    recent = []
    reset = 0
    predicted = []
    sensitive = 0
    for t in range(len(x)):
        before = (classify(x, y, t, active[len(active) - reset :]), classify(x, y, t, active))
        predicted.append(before)
        capacity.append(len(active))
        recent.append(reset)
        j = t - 4
        if j < 0 or j >= len(case.requested) or not case.requested[j]:
            continue
        active.append(j)
        if len(active) == 25:
            active.pop(0)
        n = len(active)
        lengths = [n] + [v for v in (n // 2, n // 4) if v >= 5]
        options = [[v, leave_prefix(x, y, active[-v:])] for v in lengths]
        chosen = min(options, key=lambda pair: (Fraction(pair[1], pair[0]), -pair[0]))[0]
        signals.append([t, j, y[j], [2 * q + y[q] for q in active], options, chosen, chosen != n])
        active = active[-chosen:]
        reset = 1 if chosen != n else min(reset + 1, chosen)
        after = (classify(x, y, t, active[-reset:]), classify(x, y, t, active))
        sensitive += int(before != after)
    return signals, capacity, recent, np.asarray(predicted, dtype="u1"), sensitive


def same_event(observed, expected, name):
    for n, (left, right) in enumerate(zip(observed, expected, strict=False)):
        if left != right or json.dumps(left) != json.dumps(right):
            raise ValueError(f"{name} first event mismatch #{n} due {right[0]}: {left} vs {right}")
    require(len(observed) == len(expected), f"{name} event count")


def exact_column(name, field, col, expected):
    bad = np.flatnonzero(col != expected)
    if len(bad):
        raise ValueError(f"{name} first {field} mismatch at tick {int(bad[0])}")


def read_trace(case, name, log, signals, visits, expected):
    events, capacity, recent, predicted, _ = expected
    key = f"{case.name} {name}"
    a, short, long, joint, mode, width, visible, other, received, label, fire = log.T
    require(log.shape == (728, 11) and log.dtype == np.uint8, "row encoding")
    require((log[:, :4] <= 1).all() and mode.max() <= 2 and fire.max() <= 1, "issued")
    require((width.astype(int) + other <= 24).all(), key + " slot limit")
    require(visible.max() <= 24 and (visible <= width).all(), key + " read limit")
    ask = np.flatnonzero(case.requested)
    due = ask + 4
    require(len(ask) == 248 and due[-1] < 680, "audit dates")
    for col, values, field in (
        (received, 1 + (case.y[ask] != a[ask]), "success"),
        (label, 1 + case.y[ask], "label"),
    ):
        target = np.zeros(len(a), dtype="u1")
        target[due] = values
        exact_column(key, field, col, target)
    # Audit that every answered ticket has its own issued action, including misses.
    require(np.array_equal(a[ask] ^ (received[due] - 1), label[due] - 1), key + " action and bit")
    adaptive = name in ADAPT
    if adaptive:
        exact_column(key, "pre-receipt forecast", short, predicted[:, int(name != "Reset")])
        same_event(signals, events, key)
    else:
        require(not signals, key + " unexpected signal")
    pulse = np.zeros(728, dtype="u1")
    if adaptive:
        pulse[due] = [s[-1] for s in events]
    exact_column(key, "trigger", fire, pulse)
    full = capacity if adaptive else np.minimum(24, np.searchsorted(due, np.arange(728)))
    exact_column(key, "detector size", width, np.asarray(full))
    exact_column(key, "active size", visible, np.asarray(recent if name == "Reset" else full))
    require(set(visits) == {"160", "300", "420", "560"}, key + " missing visit")
    for t, origins in visits.items():
        require(
            len(origins) == other[int(t)] and all(j in ask and j + 4 < int(t) for j in origins),
            key + " origins",
        )
    if name != "Dual":
        require(
            not (other.any() or mode.any() or long.any()) and np.array_equal(short, joint),
            key + " sole reader",
        )
    else:
        # Independent model-credit oracle uses only predictions frozen at issue, never replays.
        scores = log[ask, 1:4] == case.y[ask, None]
        cumulative = np.vstack([np.zeros(3, dtype=np.int64), scores.cumsum(axis=0)])
        stop = np.searchsorted(due, np.arange(728))
        totals = cumulative[stop] - cumulative[stop - width]
        exact_column(key, "prequential choice", mode, np.where(other, totals.argmax(axis=1), 0))
        require(
            (long[other == 0] == 0).all() and np.array_equal(short[other == 0], joint[other == 0]),
            key + " empty",
        )
    exact_column(key, "selected answer", a, log[np.arange(len(a)), 1 + mode])
    return int(visible.sum()) + int(width[other > 0].sum()) + 2 * int(other.sum())


def describe(case, by_arm, expected):
    events = expected[0]
    same = by_arm["Short"][:, 1]
    exact_column(case.name, "Dual short", by_arm["Dual"][:, 1], same)
    q = np.flatnonzero(case.requested)
    pairs = {}
    example = None
    for a, b in combinations(ADAPT, 2):
        left, right = by_arm[a], by_arm[b]
        dif = left[q, 0] != right[q, 0]
        status = left[q + 4, 8] != right[q + 4, 8]
        require(np.array_equal(dif, status) and np.array_equal(left[:, 9], right[:, 9]), "label stream")
        pairs[f"{a}-{b}"] = int(status.sum())
        if example is None and dif.any():
            j = int(q[np.flatnonzero(dif)[0]])
            t = j + 4
            example = dict(
                pair=[a, b],
                source=j,
                due=t,
                issued=[int(z[j, 0]) for z in (left, right)],
                success=[bool(z[t, 8] == 1) for z in (left, right)],
                label=int(left[t, 9] - 1),
            )
    sizes = [s[4][0][0] for s in events]
    return dict(
        name=case.name,
        events=canonical(events),
        triggers=[s[0] for s in events if s[-1]],
        pairs=pairs,
        example=example,
        steps=len(case.requested),
        leak_sensitive=expected[-1],
        discordant=int(
            np.any(np.stack([by_arm[n][q, 0] for n in ADAPT]) != by_arm["Short"][q, 0], axis=0).sum()
        ),
        settled=len(events),
        comparisons=sum(len(s[4]) for s in events),
        replay=sum(n for s in events for n, _ in s[4]),
        distance=sum(n * (n - 1) // 2 for n in sizes),
        reset_hidden=int((by_arm["Reset"][:680, 6] < by_arm["Short"][:680, 6]).sum()),
    )


def detector_cost(detail, name, independent, event):
    d = detail.copy()
    service = d.pop("service", None)
    cost = {k: event[k] for k in ("distance", "replay")}
    require(service == (cost if not independent and name == "H24" else None), "service charge")
    local = independent and name in ADAPT
    require(d["replay"] == (cost["replay"] if local else 0), "replay cost")
    require(d["queries"] == 248 and d["peak"] == 5, "occupancy")
    # Compare memory work after charging all detector work to the correct process.
    d.pop("replay")
    d["learn_dist"] -= cost["distance"] if local else 0
    require(
        d["learn_dist"] >= 0
        and (name == "Dual" or d["cleaned"] == d["compressed"] == d["learn_dist"] == 0),
        "work accounting",
    )
    return d
