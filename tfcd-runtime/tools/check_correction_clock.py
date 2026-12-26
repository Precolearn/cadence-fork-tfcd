"""Reconstruct the disjoint split, consulted labels and delayed choices from the HAR archive."""

import gzip
import hashlib
import json
from collections import Counter

import numpy as np
from check_cohort_alarm import read
from check_triad_route import fitted
from check_validity import ROOT, require, sha


def split(har):
    (x, y, i), held = read(har)
    ids = np.unique(i)
    fit = i <= ids[8]
    groups = [(x[fit], y[fit], i[fit]), (x[~fit], y[~fit], i[~fit]), held]
    require(
        [len(np.unique(p)) for _, _, p in groups] == [9, 12, 9]
        and len(np.unique(np.concatenate([p for _, _, p in groups]))) == 30,
        "distinct people",
    )
    return groups


def random(key, channel):
    return np.random.Generator(np.random.PCG64([key, channel, 401]))


def picked(group, key, c, n):
    a, b, p = group
    rng = random(key, c)
    ids = np.hstack([rng.choice(np.nonzero(b == v)[0], n, replace=False) for v in (0, 1)])
    use = rng.permutation(ids)
    require(len(np.unique(use)) == 2 * n, "without replacement")
    return a[use], b[use], p[use]


def rebuild(groups, training, r):
    key = (2027900101 if training else 2027920101) + r * 100
    z, b, _ = picked(groups[1], key, 1, 12)
    x, base, who = picked(groups[0 if training else 2], key, 2, 340)
    rivals = [
        fitted(z, b, x),
        fitted(x[24:48], base[24:48], x),
        fitted(z, random(key, 7).permutation(b), x),
    ]
    early = fitted(x[:24], base[:24], x)
    ordered = random(key, 6).permutation(np.unique(who))
    flip = np.zeros(680, bool)
    timing = random(key, 5)
    for t in (160, 300, 420, 560):
        flip[timing.integers(t - 20, t + 21) :] ^= True
    asks = np.zeros(680, bool)
    asks[:64] = True
    asks[r % 4 : 676 : 4] = True
    asks[random(key, 3).choice(np.where(~asks[:676])[0], size=31, replace=False)] = True
    positions = np.nonzero(asks)[0]
    near = []
    recent = []
    for t in range(680):
        seen = positions[positions + 4 < t]
        if t >= 64:
            recent.append(seen[-8:])
        if len(seen) < 5:
            continue
        valid = seen[-48:][::-1]
        diff = x[valid] - x[t]
        d = diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2 + diff[:, 3] ** 2
        near.append(valid[np.lexsort((-valid, d))[:5]])
    coin = random(key, 4).integers(0, 2, size=680)
    recent = np.array(recent)
    near = np.array(near)
    require(len(near) == 671 and max(positions) <= 675 and len(positions) == 248, "observation horizon")
    for n in (0, 9, 1, 4):
        y = base ^ (flip & np.isin(who, ordered[:n]))
        count = y[near].sum(1)
        k = np.r_[np.zeros(9, int), count > 2]
        unstable = np.isin(count[55:], [2, 3])
        high = (y[recent] != k[recent]).sum(1) > 2
        result = np.zeros((680, 11), "u1")
        result[:, [0, 1, 2, 3, 10]] = np.stack((who, asks, coin, k, np.where(asks, y, 2)), axis=1)
        for j, v in enumerate(rivals):
            misses = (y[recent] != v[recent]).sum(1) > 2
            cell = (unstable.astype(int) << 3) | ((v[64:] == early[64:]) << 2) | (high << 1) | misses
            result[64:, 4 + j] = v[64:]
            result[64:, 7 + j] = cell
        yield result


def paid(har, folder, prior):
    pools = split(har)
    counts = np.zeros((3, 16, 2), int)
    stamp = hashlib.sha256()
    for r in range(32):
        for rows in rebuild(pools, True, r):
            stamp.update(rows.tobytes())
            for line in rows[64:]:
                if not line[1]:
                    continue
                for j in range(3):
                    if line[3] == line[4 + j]:
                        continue
                    c = counts[j, line[7 + j]]
                    c[1] += 1
                    c[0] += int(line[4 + j] == line[-1])
    params = json.loads(prior.read_bytes())
    require(
        params
        == dict(
            schema="tfcd.learned-correction-prior.v1",
            protocol=sha(ROOT / "research/LEARNED_CORRECTION_PROTOCOL.md"),
            har=sha(har),
            parent=sha(ROOT / "research/evidence/triad-route.json"),
            people=[np.unique(v[2]).tolist() for v in pools],
            seeds=list(range(2027900101, 2027903301, 100)),
            counts=counts.tolist(),
            training=stamp.hexdigest(),
        ),
        "estimated cells",
    )
    path = folder / "paid.gz"
    data = []
    stamp = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for r in range(64):
            for tape in rebuild(pools, False, r):
                expected = tape.tobytes()
                require(f.read(len(expected)) == expected, "tape, observed labels and neighbours")
                stamp.update(expected)
                data.append(tape)
        require(not f.read(1), "tape suffix")
    meta = json.loads((folder / "paid.json").read_bytes())
    require(
        meta["archive"] == sha(path)
        and meta["trace"] == stamp.hexdigest()
        and meta["prior"] == sha(prior),
        "raw digest",
    )
    return data, params["counts"], meta


def estimate(prior, updates, c, arm):
    targets = [i for i, (k, _) in enumerate(updates) if k == c] if arm != "F" else []
    w = sum(updates[i - int(arm == "M")][1] for i in targets)
    s, n = prior[c]
    denominator = n + 2
    return len(targets), w, 4 + 4 * s + w * denominator, denominator * (4 + len(targets))


def record(events, prior, arm, override=None, maximum=680):
    # Each pending change already costs one. A known success returns two.
    cost = Counter()
    paid_back = Counter()
    messages = []
    history = []
    rows = []
    eligible = []
    changes = []
    for j, (t, p, k, r, c, coin, y) in enumerate(events):
        if t >= maximum:
            break
        while messages and messages[0][0] < t:
            _, owner, cell, taken, reply = messages.pop(0)
            if taken and reply:
                paid_back[0] += 2
                paid_back[owner] += 2
            if taken or arm == "B":
                history.append((cell, reply if taken else 1 - reply))
        n, w, a, b = estimate(prior, history, c, arm)
        low = paid_back[0] - cost[0]
        personal = paid_back[p] - cost[p]
        left = [owner for _, owner, _, did, _ in messages if did]
        pending = len(left)
        why = next(
            s
            for s, flag in enumerate(
                (
                    r == k,
                    cost[0] >= 32,
                    low < 0,
                    personal < 0,
                    arm == "K" or (not coin if arm == "R" else 2 * a <= b),
                    True,
                )
            )
            if flag
        )
        sent = r if why == 5 else k
        if override and j == override[0]:
            require(why in (4, 5), "ineligible forced action")
            sent = override[1]
        if arm == "L" and why >= 4 and n and override is None:
            last = next(v for key, v in reversed(history) if key == c)
            odds = [
                item for policy in ("L", "F", "M") for item in estimate(prior, history, c, policy)[2:]
            ]
            eligible.append([j, last, *odds])
        rows.append(
            [
                t,
                p,
                k,
                r,
                c,
                cost[0],
                low + pending,
                pending,
                low,
                personal + left.count(p),
                left.count(p),
                n,
                w,
                a,
                b,
                why,
                sent,
            ]
        )
        if r != k:
            hit = int(sent == y)
            require((sent if hit else 1 - sent) == y, "identifiable receipt")
            messages.append((t + 4, p, c, sent != k, hit))
            if sent != k:
                cost[0] += 1
                cost[p] += 1
                changes.append((t, 2 * hit - 1))
    return rows, eligible, changes


def replay(tape, params, arm):
    col = {"G": 2, "U": 1}.get(arm, 0)
    events = [
        (t, v[0], v[3], v[4 + col], v[7 + col], v[2], v[10])
        for t, v in enumerate(tape.tolist())
        if t >= 64 and v[1]
    ]
    prior = params[col]
    rows, selected, moves = record(events, prior, arm)
    for entry in selected:
        j = entry[0]
        t = events[j][0]
        home, away = events[j][2:4]
        baseline = record(events, prior, arm, (j, home), t + 100)[2]
        intervention = record(events, prior, arm, (j, away), t + 100)[2]
        for h in [1, 5, 20, 42, 100]:
            deltas = [
                sum(v for tick, v in values if t <= tick < t + h) for values in (baseline, intervention)
            ]
            entry.append(deltas[1] - deltas[0])
    return rows, selected, moves
