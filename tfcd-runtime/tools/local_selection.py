"""Offline-only local memories. No test labels, oracle cuts, or audit clock in the learner."""

import math
from collections import deque
from typing import NamedTuple

from check_validity import require

ARMS = ("H24", "Recent", "Fixed5", "Reset", "Short", "Dual")
ADAPT = ARMS[3:]
LIMIT = 24
K = 5


class Point(NamedTuple):
    j: int
    x: tuple
    label: int
    issued: int = -1


class Proposal(NamedTuple):
    issued: int
    short: int
    long: int
    joint: int
    mode: int


class Ticket(NamedTuple):
    j: int
    x: tuple
    answer: Proposal


class Signal(NamedTuple):
    due: int
    source: int
    label: int
    slots: tuple
    scores: tuple
    keep: int
    triggered: bool


def settle(ticket, t, failed):
    require(t == ticket.j + 4 and failed in (0, 1) and ticket.answer.issued in (0, 1), "invalid receipt")
    a = ticket.answer.issued
    return Point(ticket.j, ticket.x, a ^ failed, a)


def unit(x):
    a, b, c, d = x
    scale = 1.0 / math.sqrt(a * a + b * b + c * c + d * d)
    return (a * scale, b * scale, c * scale, d * scale)


def cosine(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


def ballot(x, bank, recent):
    q = unit(x)
    found = [(cosine(q, p.x), p) for p in bank]
    good = [(s, p) for s, p in found if s > 0.7]
    if recent:
        return max((p for _, p in good), key=lambda p: p.j).label if good else 0
    total = [0.0, 0.0]
    for s, p in sorted(good, key=lambda row: -row[0])[:3]:
        w = (s - 0.7) / 0.3
        total[p.issued] += w if p.label == p.issued else -w
    return int(total[1] > total[0])


class Geometry:
    """Count comparisons including indirect work in detection and consolidation."""

    def __init__(self):
        self.count = 0
        self.replayed = 0
        self.cleaned = 0
        self.halvings = 0
        self.state = 17

    def distance(self, x, z):
        self.count += 1
        a, b, c, d = x[0] - z[0], x[1] - z[1], x[2] - z[2], x[3] - z[3]
        return a * a + b * b + c * c + d * d

    def ranked(self, x, points):
        rows = [(self.distance(x, p.x), p) for p in points]
        return sorted(rows, key=lambda pair: (pair[0], -pair[1].j))

    def predict(self, x, points):
        return vote(self.ranked(x, points)[:K])

    def uniform(self):
        self.state = (1664525 * self.state + 1013904223) % (1 << 32)
        return self.state / (1 << 32)

    def seeds(self, points, n):
        chosen = [int(self.uniform() * len(points))]
        while len(chosen) < n:
            w = [min(self.distance(p.x, points[i].x) for i in chosen) for p in points]
            total = 0.0
            for weight in w:
                total += weight
            threshold = self.uniform() * total
            if total == 0:
                pick = next(i for i in range(len(points)) if i not in chosen)
            else:
                cumulative = 0.0
                for i, weight in enumerate(w):
                    cumulative += weight
                    if weight > 0:
                        pick = i
                    if cumulative > threshold:
                        break
            chosen.append(pick)
        return [points[i] for i in chosen]

    def compress(self, points):
        n = len(points) // 2
        if not n:
            return []
        centers = self.seeds(points, n)
        old = None
        for _ in range(10):
            owner = [min(range(n), key=lambda i, p=p: self.distance(p.x, centers[i].x)) for p in points]
            grouped = [[] for _ in centers]
            for i, p in zip(owner, points, strict=True):
                grouped[i].append(p)
            for k, cluster in enumerate(grouped):
                if cluster:
                    sums = [0.0] * 4
                    for p in cluster:
                        for col, value in enumerate(p.x):
                            sums[col] += value
                    centers[k] = Point(
                        max(p.j for p in cluster), tuple(a / len(cluster) for a in sums), cluster[0].label
                    )
            if owner == old:
                break
            old = owner
        return centers

    def fit(self, points, room):
        while len(points) > room:
            self.halvings += 1
            points = [p for bit in (0, 1) for p in self.compress([x for x in points if x.label == bit])]
        return points

    def clean(self, candidates, active, source):
        if not candidates:
            return []
        near = self.ranked(source.x, (q for q in active if q.j != source.j))[:K]
        same = [d for d, p in near if p.label == source.label]
        if not same:
            return candidates
        radius = max(same)
        # Remove positions, not values. Clustering may produce duplicate points.
        by_index = sorted(((self.distance(source.x, p.x), -p.j, i) for i, p in enumerate(candidates)))[:K]
        drop = {i for d, _, i in by_index if d <= radius and candidates[i].label != source.label}
        self.cleaned += len(drop)
        return [q for i, q in enumerate(candidates) if i not in drop]


def vote(top):
    bins = [0.0, 0.0]
    zero = bool(top and top[0][0] == 0.0)
    for d, p in top:
        if zero and d > 0:
            break
        bins[p.label] += 1.0 if zero else 1.0 / math.sqrt(d)
    return int(bins[1] > bins[0])


def windows(n):
    require(1 <= n <= LIMIT, "detector capacity")
    lengths = [n]
    while lengths[-1] // 2 >= K:
        lengths.append(lengths[-1] // 2)
    return lengths


def source_key(points):
    # Each index locates a single immutable vector in this stream's fingerprint.
    return tuple(2 * p.j + p.label for p in points)


def detect(g, points, t):
    """Replay only mature records, recomputing cold starts for each candidate."""
    lengths = windows(len(points))
    losses = [0] * len(lengths)
    best = 0
    for i, p in enumerate(points):
        previous = g.ranked(p.x, points[:i])
        for k, n in enumerate(lengths):
            start = len(points) - n
            if i < start:
                continue
            threshold = points[start].j
            nearest = [pair for pair in previous if pair[1].j >= threshold][:K]
            losses[k] += int(vote(nearest) != p.label)
            g.replayed += 1
    for k, n in enumerate(lengths):
        if losses[k] * lengths[best] < losses[best] * n:
            best = k
    return Signal(
        t,
        points[-1].j,
        points[-1].label,
        source_key(points),
        tuple(zip(lengths, losses, strict=True)),
        lengths[best],
        best != 0,
    )


def validate_signal(s, points, t):
    require(
        (s.due, s.source, s.label) == (t, t - 4, points[-1].label) and points[-1].j == s.source,
        "signal receipt",
    )
    require(s.slots == source_key(points), "signal window")
    require(
        [n for n, _ in s.scores] == windows(len(points)) and all(0 <= e <= n for n, e in s.scores),
        "candidates",
    )
    best, bad = s.scores[0]
    for n, e in s.scores[1:]:
        if e * best < bad * n:
            best, bad = n, e
    require(s.keep == best and s.triggered == (best < len(points)), "trigger")


def candidate(points, p):
    require(not points or points[-1].j < p.j, "out of order")
    return [*points, p][-LIMIT:]


class Reference:
    """Build the separately charged, fixed sequence exclusively from settled H24 tickets."""

    def __init__(self):
        self.short = []
        self.g = Geometry()

    def record(self, t, p):
        full = candidate(self.short, p)
        s = detect(self.g, full, t)
        validate_signal(s, full, t)
        self.short = full[-s.keep :]
        return s


class Memory:
    def __init__(self, kind):
        require(kind in ARMS, "unknown reader")
        self.kind = kind
        self.short = []
        self.long = []
        self.g = Geometry()
        self.visible = 0
        self.next_slot = 0
        self.credit = deque(maxlen=LIMIT)

    def answer(self, x):
        if self.kind in ("H24", "Recent"):
            self.g.count += len(self.short)
            a = ballot(x, self.short, self.kind == "Recent")
        else:
            a = self.g.predict(x, self.short[len(self.short) - self.visible :])
        if self.kind != "Dual" or not self.long:
            return Proposal(a, a, 0, a, 0)
        long = self.g.predict(x, self.long)
        joint = self.g.predict(x, self.short + self.long)
        totals = [0, 0, 0]
        for result in list(self.credit)[-len(self.short) :]:
            for k, bit in enumerate(result):
                totals[k] += bit
        mode = totals.index(max(totals))
        return Proposal((a, long, joint)[mode], a, long, joint, mode)

    def learn(self, t, ticket, failed, external=None):
        p = settle(ticket, t, failed)
        if self.kind not in ADAPT:
            require(external is None, "fixed reader received a signal")
            if self.kind == "Fixed5":
                self.short = candidate(self.short, p)
            else:
                p = p._replace(x=unit(p.x))
                if len(self.short) < LIMIT:
                    self.short.append(p)
                else:
                    self.short[self.next_slot] = p
                self.next_slot = (self.next_slot + 1) % LIMIT
            self.visible = len(self.short)
            return p.label, None
        full = candidate(self.short, p)
        s = detect(self.g, full, t) if external is None else external
        validate_signal(s, full, t)
        retained = full[-s.keep :]
        if self.kind == "Dual":
            answer = ticket.answer
            self.credit.append(
                tuple(int(x == p.label) for x in (answer.short, answer.long, answer.joint))
            )
            clean = self.g.clean
            old = clean(self.long, full, p)
            evicted = [*self.short, p][: -s.keep]
            for q in retained:
                if not evicted:
                    break
                evicted = clean(evicted, retained, q)
            self.long = self.g.fit(old + evicted, LIMIT - s.keep)
        self.short = retained
        if self.kind == "Reset":
            self.visible = 1 if s.triggered else min(s.keep, self.visible + 1)
        else:
            self.visible = s.keep
        require(0 < self.visible <= len(self.short) <= LIMIT - len(self.long), "capacity")
        return p.label, s
