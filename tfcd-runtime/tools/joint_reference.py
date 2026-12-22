"""Independent replay of query masks, fitted odds, activation, retirement and final evidence.
No calls to the joint or pair learners. All fitting uses the already masked values.
"""

from base64 import b64encode

from tfcd.trace import ensure

SITES = range(3)
PAIR = tuple(tuple(j for j in SITES if i != j) for i in SITES)
VALID = tuple(tuple(v for v in SITES if (m >> v) & 1) for m in range(8))
NONE = 16
D = 4096
ZERO = ((0, 0, 0),) * 3


def index(i, v):
    lo, hi = PAIR[i]
    return (v >> lo & 1) + 2 * (v >> hi & 1)


def supports(i, law, x):
    return x >> i & 1 == law >> index(i, x) & 1


def codes(tables):
    out = []
    for outcomes in tables:
        if len(outcomes) == 4 and all(len(e) == 2 and e[0][0] == e[1][0] for e in outcomes.values()):
            out.append(sum(e[-1][0] * (1 << k) for k, e in outcomes.items()))
        else:
            out.append(NONE)
    return tuple(out)


def rounded(a, b):
    return min(D - 1, max(1, (2 * a + b) // (2 * b)))


def context(c):
    value, ago, run = c
    return 0 if ago == 0 else value * 9 + (ago - 1) * 3 + run


def key(i, j, past, signals):
    v = (signals >> j) & 1
    x, g, _ = past[j]
    changed = g > 0 and x != v
    return (i, context(past[i]), j, v, int(changed))


class Ledger:
    def __init__(self, method):
        self.method = method
        self.step = 0
        self.seen = {}
        self.previous = ZERO
        self.tables = [{} for _ in SITES]
        self.formulas = (NONE,) * 3
        self.enabled = [0] * 3
        self.retracted = [0] * 3
        self.costs = []
        self.skipped = set()
        self.audit_at = -1
        self.singles = [0, 0, 0]
        self.last_mask = 0
        self.last_value = 0

    def fit(self, address, bit):
        n = self.seen.setdefault(address, [0, 0])
        if sum(n) == 254:
            n[0] //= 2
            n[1] //= 2
        n[bit] += 1

    def blend(self, address, base, mass):
        n0, n1 = self.seen.get(address, (0, 0))
        return rounded(n1 * D + mass * base, mass + n0 + n1)

    def prob(self, i, past):
        v, g, _ = past[i]
        p = self.blend((i,), 2048, 2) if not g else self.blend((i, -1, v), 3584 if v else 512, 8)
        return self.blend((i, context(past[i])), p, 8)

    def order(self):
        t = self.step
        if t % 12 == 0:
            self.audit_at = -1
        phase = t % 12 // 3
        ps = [self.prob(i, self.previous) for i in SITES]
        risks = tuple(min(x, D - x) for x in ps)
        ranked = [(t + i) % 3 for i in SITES]
        if t % 3 == 0:
            self.skipped.clear()
            high = max(ranked, key=risks.__getitem__)
            cost = sum(risks) - risks[high]
            old = sorted(self.costs[-16:])
            opportunity = not old or cost <= old[(len(old) - 1) // 4] or phase == 3
            self.costs = [*self.costs, cost][-16:]
            if (self.method == "fixed" and phase == 0) or (
                self.method == "adaptive" and self.audit_at < 0 and opportunity
            ):
                self.audit_at = phase
                self.singles[high] += 1
        if phase == self.audit_at:
            if t % 3 == 0:
                self.skipped.update(PAIR[high])
                return 1 << high, risks
            if t % 3 == 1:
                return 7, risks
        skip = min([i for i in ranked if i not in self.skipped], key=risks.__getitem__)
        self.skipped.add(skip)
        return 7 - (1 << skip), risks

    def constrain(self, m, v):
        worlds = [a for a in range(8) if (a & m) == v]
        surviving = worlds
        prior = self.formulas
        contradicted = []
        for i, f in enumerate(prior):
            if f == NONE:
                continue
            admissible = [x for x in worlds if supports(i, f, x)]
            if admissible:
                surviving = [x for x in surviving if x in admissible]
            else:
                contradicted.append(i)
        if not surviving:
            contradicted = [i for i in SITES if prior[i] != NONE]
            surviving = worlds
        for i in contradicted:
            self.retracted[i] += 1
            self.tables[i].clear()
        if m == 7:
            for i, bag in enumerate(self.tables):
                k = index(i, v)
                y = v >> i & 1
                if k in bag and bag[k][-1][0] != y:
                    bag.clear()
                bag[k] = [*bag.get(k, []), (y, self.step + 1)][-2:]
        if m == 7 or contradicted:
            self.formulas = codes(self.tables)
        new = 0
        for i in SITES:
            if prior[i] == NONE and self.formulas[i] != NONE:
                self.enabled[i] += 1
                new |= 1 << i
        return surviving, new, sum(1 << i for i in contradicted)

    def accept(self, row, gap):
        value, m, v, direct, answer, changed, allowed, forced, new, dropped, *tail = row
        expected, risks = self.order()
        ensure(m == expected and v == value & m and tuple(tail[3:6]) == risks, "noncausal request")
        now = VALID[m]
        missing = VALID[7 - m]
        past = ZERO if gap else self.previous
        overlap = 0 if gap else self.last_mask & m
        delta = (v ^ self.last_value) & overlap if overlap else 8
        ensure(changed == delta, "invalid shared change")
        self.last_mask = m
        self.last_value = v
        marginal = v
        scores = [(v >> i & 1) * D for i in SITES]
        for i in missing:
            before = self.prob(i, past)
            q = [self.blend(key(i, j, past, v), before, 12) for j in now]
            if len(q) == 1:
                prob = q[0]
            else:
                a = q[0] * q[1] * (D - before)
                b = (D - q[0]) * (D - q[1]) * before
                prob = rounded(a * D, a + b)
            marginal += int(prob > 2048 or (prob == 2048 and past[i][0])) << i
            scores[i] = prob
        ensure(marginal == direct and tail[6:] == scores, "marginal estimate")
        options, added, lost = self.constrain(m, v)
        certain = 0
        for i in missing:
            if all((x ^ options[0]) & (1 << i) == 0 for x in options):
                certain += 1 << i
        ensure(
            allowed == sum(1 << x for x in options)
            and forced == certain
            and new == added
            and dropped == lost
            and tuple(tail[:3]) == self.formulas,
            "wrong conditional inference",
        )
        if direct in options:
            expected = direct
        else:

            def penalty(x):
                return (
                    sum((D - scores[j] if x >> j & 1 else scores[j]) for j in missing),
                    (x ^ direct).bit_count(),
                    x,
                )

            expected = min(options, key=penalty)
        ensure(answer == expected, "inconsistent decision")
        recent = []
        for i, (bit, age, length) in enumerate(past):
            if i not in now:
                recent.append((bit, age + 1 if age else 0, length))
                continue
            y = v >> i & 1
            self.fit((i,), y)
            if age:
                self.fit((i, -1, bit), y)
            self.fit((i, context(past[i])), y)
            for j in now:
                if i != j:
                    self.fit(key(i, j, past, v), y)
            recent.append((y, 1, min(3, length + 1) if bit == y else 1))
        self.step += 1
        if not self.step % 3:
            ensure(len(self.skipped) == 3, "bad quota")
            self.skipped.clear()
        if not self.step % 12:
            ensure(self.audit_at >= 0 or self.method == "pairs", "missing triple")
            self.audit_at = -1
        self.previous = tuple(recent)

    def snapshot(self):
        counters = bytearray()
        for i in SITES:
            for addr in [(i,), (i, -1, 0), (i, -1, 1)]:
                counters.extend(self.seen.get(addr, (0, 0)))
            for c in range(19):
                counters.extend(self.seen.get((i, c), (0, 0)))
            for c in range(19):
                for j in PAIR[i]:
                    for flip in (0, 1):
                        for v in (0, 1):
                            counters.extend(self.seen.get((i, c, j, v, flip), (0, 0)))
        tables = []
        for i, d in enumerate(self.tables):
            rows = []
            for j in range(4):
                w = d.get(j)
                rows.append([w[-1][0], w[0][1], w[-1][1]] if w else None)
            tables.append([self.enabled[i], self.retracted[i], rows])
        return dict(
            schedule=[
                self.method,
                self.step,
                sum(1 << i for i in self.skipped),
                self.audit_at,
                self.costs[:],
                self.singles[:],
            ],
            recent=[list(p) for p in self.previous],
            counts=b64encode(counters).decode("ascii"),
            tables=tables,
        )
