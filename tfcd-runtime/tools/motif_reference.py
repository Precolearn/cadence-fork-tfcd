"""A slow reference storing uncompressed observations and explicit future checks."""

from collections import Counter, defaultdict

from tfcd.trace import ensure


def shape(values):
    # Relate to the first occurrence of each object in the original order.
    order = sorted(set(values), key=values.index)
    return "".join(chr(65 + order.index(v)) for v in values)


def active(checks):
    votes = checks[-8:]
    return bool(len(votes) >= 4 and votes[-1] and 4 * sum(votes) >= len(votes) * 3)


def applicable(words, prior):
    valid = [s for s in words if len(s) <= len(prior) + 1 and s[:-1] == shape(prior[1 - len(s) :])]
    return max(valid, key=len, default=None)


class Reference:
    def __init__(self, origin):
        self.live = {s[:-1]: [s, []] for s in origin}
        self.past = defaultdict(list)
        self.last = []

    def qualified(self):
        return {s for s, checks in self.live.values() if active(checks)}

    def step(self, model, event, guess, updates):
        _, y, cut = event
        if cut:
            self.last.clear()
        eligible = self.qualified()
        ensure(guess == applicable(eligible, self.last), "another eligible order")
        changes = []
        for i in range(2, min(len(self.last), 6) + 1):
            example = tuple([*self.last[-i:], y])
            key = shape(example[:-1])
            actual = shape(example)
            self.past[key].append(example)
            if key not in self.live:
                evidence = self.past[key][-16:]
                if len(evidence) < 8:
                    continue
                candidates = Counter(map(shape, evidence))
                for item, n in candidates.items():
                    if n * 4 >= len(evidence) * 3 and len({v for v in evidence if shape(v) == item}) >= 2:
                        self.live[key] = [item, []]
                        changes.append((item, "proposed", actual, 0, 0))
                continue
            item, results = self.live[key]
            results.append(item == actual)
            r = results[-8:]
            ok = sum(r)
            if r[-3:] == [False] * 3 or (len(r) >= 6 and ok < len(r) - ok):
                del self.live[key]
                self.past.pop(key)
                label = "withdrawn"
            elif item in eligible and not active(r):
                label = "suspended"
            elif item not in eligible and active(r):
                label = "enabled"
            else:
                continue
            changes.append((item, label, actual, len(r), ok))
        self.last.append(y)
        self.last = self.last[-6:]
        ensure(
            set(model.qualified()) == self.qualified() and changes == list(updates),
            "wrong hypothesis lifecycle",
        )


def hit(rec, prior, y, name):
    if not name:
        return
    slot = prior[1 - len(name) :]
    ensure(len(slot) + 1 == len(name) and name[:-1] == shape(slot), "requested wrong order")
    rec["answered"] += 1
    rec["correct"] += int(name == shape((*slot, y)))
    rec["back"] += int(y == slot[-2])
    rec["new"] += int(y not in slot)
