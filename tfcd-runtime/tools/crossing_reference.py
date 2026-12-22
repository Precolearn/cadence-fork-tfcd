"""External finite oracle. No imports from the TFCD vocabulary, parser, planner or simulator."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
from struct import Struct
from zlib import decompress

from circuit_reference import CLASSES, STATES, SUPPORT, drive

from tfcd.trace import ensure

FORMAT = Struct("<BBIB16s17s")
DECISIONS = ("ready", "identify", "impossible", "budget", "learning")
ANY = "???"
BOUNDS = tuple(map("".join, product("01?", repeat=3)))
MATCH = {
    s: frozenset(
        i for i, t in enumerate(STATES) if all(c == "?" or int(c) == v for c, v in zip(s, t, strict=True))
    )
    for s in BOUNDS
}
FOCUS = (
    ("ABA",),
    ("ABC",),
    ("ABCA",),
    ("ABCD",),
    ("ABABAB",),
    ("ABA", "ABC"),
    ("ABC", "ABA"),
    ("ABA",) * 8,
)
PANEL = tuple(sorted({tuple(s) for s in CLASSES.values()}))
FAMILIES = tuple(sorted(t for f in PANEL for i in range(1, len(f) + 1) for t in combinations(f, i)))
LABELS = "峰澗帆林丘潮嶺溪舟杉岸浪"
TEACHERS = ("base", "opaque", "switch", "empty", "nouns")
ANNOTATIONS = (
    ("兩次", "三次", "接", "之前先"),
    ("磬", "簫", "疊", "越"),
    ("三次", "兩次", "之前先", "接"),
)


def orders(prefix="A"):
    if len(prefix) >= 3:
        yield prefix
    if len(prefix) < 7:
        for j in range(ord("A"), ord(max(prefix)) + 2):
            if prefix[-1] != chr(j):
                yield from orders(prefix + chr(j))


WORDS = tuple(sorted(orders(), key=lambda s: (len(s), s)))
SHORT = tuple(w for w in WORDS if len(w) <= 5)
BLOCKS = ("one", "two", "edges", "budget")
BOUNDED = (ANY, ANY, None, 16)


def queries():
    for word in WORDS:
        yield "one", (word,), BOUNDED
    for pair in product(SHORT, repeat=2):
        yield "two", pair, BOUNDED
    for group in FOCUS:
        for avoid, start, end in product((None, 0, 1, 2), BOUNDS, BOUNDS):
            yield "edges", group, (start, end, avoid, 16)
        cost = sum(len(s) - 1 for s in group)
        yield "budget", group, (ANY, ANY, None, cost - 1)


def signature(row):
    return "".join(chr(65 + list(dict.fromkeys(row)).index(v)) for v in row)


@lru_cache(maxsize=256)
def enumerate_one(m, n):
    # Enumerate the complete input tree for a single mechanism and length.
    allowed = [i for i in range(3) if i != m // 16]
    cases = defaultdict(set)
    for start, keys in product(SUPPORT[m], product(allowed, repeat=n - 1)):
        seen = [start]
        for key in keys:
            seen.append(drive(m, STATES[seen[-1]], key))
        cases[signature(seen)].add((keys, tuple(seen)))
    return dict(cases)


def update(table, key, multiplicity, first):
    if key not in table:
        table[key] = (multiplicity, first)
    else:
        n, prior = table[key]
        table[key] = (n + multiplicity, min(prior, first))


@lru_cache(maxsize=2048)
def single(family, word, avoid):
    # Only accepting rows with the same start, commands and observations in all worlds.
    rows = set.intersection(*(enumerate_one(m, len(word)).get(word, set()) for m in family))
    table = {}
    for keys, seen in rows:
        if avoid not in keys:
            update(table, (seen[0], seen[-1]), 1, (keys, seen))
    return table


@lru_cache(maxsize=2048)
def matrix(family, words, avoid):
    table = single(family, words[0], avoid)
    for word in words[1:]:
        if not table:
            break
        result = {}
        clause = single(family, word, avoid)
        for (a, b), (u, (p, x)) in table.items():
            for (c, d), (v, (q, y)) in clause.items():
                if b == c:
                    update(result, (a, d), u * v, (p + q, x + y[1:]))
        table = result
    return table


def answer(family, words, edge):
    before, after, avoid, limit = edge
    cost = sum(len(x) - 1 for x in words)
    if cost > limit:
        return "budget", cost, 0, (), (), ()
    starts, ends = MATCH[before], MATCH[after]
    ways = 0
    options = []
    for (a, b), (k, (keys, path)) in matrix(family, words, avoid).items():
        if a in starts and b in ends:
            ways += k
            options.append((a, keys, path))
    if ways:
        _, keys, path = min(options)
        return "ready", cost, ways, family, keys, path
    some = tuple(
        m for m in family if any(a in starts and b in ends for a, b in matrix((m,), words, avoid))
    )
    return "identify" if some else "impossible", cost, 0, some, (), ()


def encode(family, case):
    decision, cost, ways, admit, keys, path = case
    mask = sum(2 ** family.index(m) for m in admit)
    ensure(len(keys) <= 16 and len(path) <= 17, "oversize route")
    return FORMAT.pack(
        DECISIONS.index(decision),
        cost,
        ways,
        mask,
        bytes(keys).ljust(16, b"\xff"),
        bytes(path).ljust(17, b"\xff"),
    )


def route_audit(payload, family):
    contents = decompress(payload)
    tally = {k: Counter() for k in BLOCKS}
    for i, ((part, words, condition), saved) in enumerate(
        zip(queries(), FORMAT.iter_unpack(contents), strict=True), 1
    ):
        expected = answer(family, words, condition)
        if FORMAT.pack(*saved) != encode(family, expected):
            raise RuntimeError((i, family, words, condition, saved, expected))
        status, _, total, *_ = expected
        t = tally[part]
        t[status] += 1
        t["cases"] += 1
        t["options"] += total
    return {k: dict(c) for k, c in tally.items()}


def group(stats):
    result = {k: Counter() for k in BLOCKS}
    for trial in stats:
        for k in BLOCKS:
            result[k].update(trial[k])
    return {k: dict(c) for k, c in result.items()}


def new_spelling(text, mode):
    if mode in ("base", "empty", "nouns"):
        return text
    for i, s in enumerate(ANNOTATIONS[0]):
        text = text.replace(s, str(i))
    for i, s in enumerate(ANNOTATIONS[TEACHERS.index(mode)]):
        text = text.replace(str(i), s)
    return text


def asks(vocab):
    for x, u in vocab.items():
        for n, end in enumerate(("", "兩次", "三次"), 1):
            yield x + end, (u,) * n
        for y, v in vocab.items():
            if y == x:
                continue
            for n, end in enumerate(("", "兩次", "三次"), 1):
                yield x + "接" + y + end, (u,) + (v,) * n
                yield x + "之前先" + y + end, (v,) * n + (u,)


def confirm(segment):
    # Derive confirmed events from successive byte comparisons, independently of Debounce.
    prior = None
    stable = None
    events = []
    for i, raw in enumerate(segment, 1):
        v = raw % 16
        if raw >= 16 or v == 8:
            prior = stable = None
        if v == 8:
            continue
        if v == prior and stable != v:
            events.append((i, v, stable is None))
            stable = v
        prior = v
    return events


def locations(events, words):
    width = 1 + sum(len(w) - 1 for w in words)
    total = nonoverlap = limit = 0
    first = last = None
    for i in range(1 + len(events) - width):
        if any(flag for _, _, flag in events[i + 1 : i + width]):
            continue
        j = i
        for w in words:
            states = [x[1] for x in events[j : j + len(w)]]
            if any((states[a] == states[b]) != (w[a] == w[b]) for a, b in combinations(range(len(w)), 2)):
                break
            j += len(w) - 1
        else:
            total += 1
            if i >= limit:
                nonoverlap += 1
                limit = i + width
            last = [events[i][0], events[j][0], [x[1] for x in events[i : j + 1]]]
            first = first or last
    return [total, nonoverlap, first, last]


def replay(rule, proposal):
    _, _, _, _, keys, path = proposal
    states = [drive(rule, STATES[path[0]])]
    if states[0] != path[0]:
        return ["start", states]
    for k, v in zip(keys, path[1:], strict=True):
        states.append(drive(rule, STATES[states[-1]], k))
        if states[-1] != v:
            return ["changed", states]
    return ["done", states]


def mark_routes(records, events, check):
    vocab = {item[0]: item[1][2] for item in records["words"]}
    ensure(
        list(vocab) == list(LABELS[: len(vocab)]) and len(set(vocab.values())) == len(vocab),
        "invalid names",
    )
    standard = dict(asks(vocab))
    ensure(len(standard) == 3 * len(vocab) + 6 * len(vocab) * (len(vocab) - 1), "invalid transfer set")
    total = Counter()
    for q, expected in standard.items():
        found = records["matches"][q]
        if check:
            for kind, cases in found.items():
                ensure(
                    locations(events[kind], expected) == cases, "historical mismatch " + kind + " " + q
                )
        key = tuple(k for k, cases in found.items() if cases[0])
        total["both" if len(key) == 2 else key[0] if key else "neither"] += 1
    summary = {"exposure": dict(total)}
    for mode in TEACHERS:
        data = records["tests"][mode]
        examples = records["teachers"][mode]
        ensure(set(data) == set(standard), "missing query")
        score = Counter()
        for base, words in standard.items():
            row = data[base]
            phrase = new_spelling(base, mode)
            ensure(
                row["text"] == phrase and phrase not in examples, "instructions visible during training"
            )
            score["sentences"] += 1
            n = "single" if len(words) == 1 else "combined"
            score[n] += 1
            if not row["decoded"]:
                score["unknown"] += 1
                continue
            inferred = tuple(row["decoded"])
            if inferred != words:
                score["different"] += 1
                continue
            score["correct"] += 1
            score["correct_" + n] += 1
            if mode == "switch" and standard[phrase] != words:
                score["reassigned"] += 1
            novel = not any(h[0] for h in records["matches"][base].values())
            score["unseen"] += int(novel)
            for name, actors in (("before", (6, 22, 38)), ("after", (38,))):
                route = row[name]
                score[name + "_" + route[0]] += 1
                if check:
                    ensure(route == wire(answer(actors, words, BOUNDED)), "different plan " + phrase)
            if row["after"][0] != "ready":
                ensure("experiment" not in row, "action without a path")
                continue
            score["tried"] += 1
            status, observed = row["experiment"]
            score["finished"] += int(status == "done")
            score["unseen_finished"] += int(status == "done" and novel)
            score["presses"] += len(observed) - 1
            score["reads"] += 3 * len(observed)
            for name, rule in (("experiment", 38), ("redirect", 6), ("reverse", 41)):
                if name != "experiment" and mode != "base":
                    continue
                result = row[name]
                if check:
                    ensure(result == replay(rule, row["after"]), "different execution " + name)
                if name != "experiment":
                    score[name + "_" + result[0]] += 1
                    score[name + "_presses"] += len(result[1]) - 1
                    score[name + "_reads"] += 3 * len(result[1])
        summary[mode] = dict(score)
    return summary


def wire(case):
    return [case[0], case[1], case[2], *map(list, case[3:])]


def sessions(traces):
    summary = {}
    for group in ("continuous", "reload"):
        counts = Counter()
        for seed in range(200, 220):
            line = traces[group + "/" + str(seed)]
            logs = line["events"]
            counts["sessions"] += 1
            counts["reopens"] += line["reloads"]
            counts["new_bytes_max"] = max(counts["new_bytes_max"], line["peak"])
            counts["policies"] += sum(o["op"] == "step" for o in logs)
            counts["commits"] += line["commits"]
            for stage in ("initial", "redirect", "reverse"):
                scores = [o for o in logs if o["stage"] == stage and o["action"] == "run"]
                if scores and scores[-1]["action"] == "run" and scores[-1]["outcome"] == "done":
                    counts[stage + "_completed"] += 1
                else:
                    counts[stage + "_unresolved"] += 1
                if stage != "initial" and scores:
                    counts[stage + "_" + scores[0]["outcome"]] += 1
                    counts[stage + "_old_presses"] += len(scores[0]["actual"]) - 1
            last = 0
            for event in logs:
                ensure(event["tick"] >= last and len(event["saved"]) == 64, "invalid memory clock")
                last = event["tick"]
                if event["action"] == "run":
                    ensure((event["keys"] and event["predicted"] and event["actual"]), "missing receipt")
                    for words in event["words"]:
                        ensure(words in WORDS, "invalid order")
                    reference = answer(tuple(event["actors"]), tuple(event["words"]), BOUNDED)
                    ensure(wire(reference)[4:] == [event["keys"], event["predicted"]], "program changed")
                    world = {"initial": 38, "redirect": 6, "reverse": 9}[event["stage"]]
                    ensure(
                        replay(world, reference) == [event["outcome"], event["actual"]],
                        "wrong measured path",
                    )
                    counts["all_press"] += len(event["actual"]) - 1
                    counts["all_read"] += 3 * len(event["actual"])
            counts["diagnostics"] += line["tests"]
            counts["diagnostic_presses"] += line["pulses"]
            counts["passive_reads"] += line["sensing"]
        summary[group] = dict(counts)
    return summary
