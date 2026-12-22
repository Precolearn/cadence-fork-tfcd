"""Independent tuple enumeration for the observational equivalence and actuation trials."""

from collections import Counter
from itertools import product
from random import Random

from tfcd.trace import ensure

SLOTS = range(3)
RULES = range(48)
CONTROLS = tuple(product(SLOTS, (0, 1)))
STATES = tuple((c, b, a) for a, b, c in product(range(2), repeat=3))


def drive(rule, state, site=None):
    output, table = divmod(rule, 16)
    values = list(state)
    if site is not None:
        values[site] = 1 - values[site]
    if output != site:
        a, b = [values[j] for j in SLOTS if j != output]
        values[output] = int(f"{table:04b}"[::-1][a + 2 * b])
    return STATES.index(tuple(values))


SUPPORT = {r: tuple(k for k, s in enumerate(STATES) if drive(r, s) == k) for r in RULES}
CLASSES = {r: [v for v in RULES if SUPPORT[v] == SUPPORT[r]] for r in RULES}
SETS = {r: sum(2**k for k in SUPPORT[r]) for r in RULES}


def samples(first, seed, total):
    rng = Random(391049 + 997 * seed + 31 * SETS[first])
    return bytes(rng.choice(SUPPORT[first]) for _ in range(total))


def controlled(candidates):
    offers = []
    for i, want in CONTROLS:
        ok = [s for s in SUPPORT[candidates[0]] if STATES[s][i] != want]
        legal = []
        any_target = False
        for start, key in product(ok, SLOTS):
            if key == i:
                continue
            predicted = [drive(m, STATES[start], key) for m in candidates]
            win = [STATES[k][i] == want for k in predicted]
            any_target |= any(win)
            if all(win):
                legal.append(["ready", start, key, predicted])
        if legal:
            offers.append(legal[0])
        else:
            offers.append(["no_start" if not ok else "ambiguous" if any_target else "blocked"])
    return offers


def query(candidates, actual):
    choices = []
    for start, j in product(SUPPORT[candidates[0]], SLOTS):
        ys = [drive(r, STATES[start], j) for r in candidates]
        sizes = Counter(ys).values()
        choices.append((max(sizes), sum(w * w for w in sizes), start, j))
    _, _, x, i = min(choices)
    initial = drive(actual, STATES[x])
    end = None if x != initial else drive(actual, STATES[x], i)
    return [x, i, initial, end]


def verify_row(r, row):
    family = CLASSES[r]
    ensure(row["options"] == family and row["resolved"] == [r], "wrong stable causal group")
    ensure(row["initial"] == controlled(family) and row["later"] == controlled([r]), "goal mismatch")
    expect = None if len(family) == 1 else query(family, r)
    ensure(row["trial"] == expect, "diagnostic mismatch")
    if expect:
        x, i, _, end = expect
        ensure([other for other in family if drive(other, STATES[x], i) == end] == [r], "not separated")
    for goals in (row["initial"], row["later"]):
        for (site, value), plan in zip(CONTROLS, goals, strict=True):
            if plan[0] == "ready":
                _, base, key, _ = plan
                y = drive(r, STATES[base], key)
                ensure(
                    site != key and STATES[y][site] == value != STATES[base][site], "invalid actuation"
                )
    ensure(row["inverse"] == [query(family, r ^ 15), "suspended", []], "inversion not rejected")
    ensure(row["inverse"][0][-1] is None, "pulse after invalid preparation")
    ensure(set(row["rerouted"]) == {str(k) for k in family if k != r}, "missing reroute")
    for new in family:
        if new == r:
            continue
        q = row["rerouted"][str(new)]
        wins = []
        for (site, value), item in zip(CONTROLS, controlled([r]), strict=True):
            if item[0] == "ready":
                _, base, key, _ = item
                y = drive(new, STATES[base], key)
                wins.append([site, value, y, STATES[y][site] == value])
        ensure(q["presses"] == wins, "wrong under changed mechanism")
        ensure(q["recheck"] == [query(family, new), "replaced", [new]], "wrong new direction")
        ensure(q["before"] == [r], "acquired privileged information")


def summarize(rows):
    ensure(set(rows) == {str(r) for r in RULES}, "missing mechanism")
    overall = Counter()
    first, second = Counter(), Counter()
    times = []
    for r in RULES:
        row = rows[str(r)]
        verify_row(r, row)
        ensure(len(row["paths"]) == 16, "path count")
        for step, cost, joint, trial, tail in row["paths"]:
            ensure(
                86 <= step <= 768
                and step % 3 == 2
                and step // 12 + 1 == joint
                and cost == 2 * step
                and len(bytes.fromhex(trial)) == 32,
                "unattested discovery",
            )
            ensure(
                (tail is None if not row["rerouted"] else len(bytes.fromhex(tail)) == 32),
                "residual record",
            )
            times.append(step)
            overall.update(
                dict(
                    scenes=1,
                    passive_reads=cost,
                    complete=joint,
                    forced_correct=int(row["options"][0] == r),
                    unique=int(len(row["options"]) == 1),
                    probes=int(bool(row["trial"])),
                    resolved=int(row["resolved"] == [r]),
                )
            )
        for goals, count in ((row["initial"], first), (row["later"], second)):
            count.update(plan[0] for plan in goals)
        for k, item in row["rerouted"].items():
            overall.update(
                dict(
                    rerouted=1,
                    still_old=int(item["before"] == [r]),
                    corrected=int(item["recheck"][2] == [int(k)]),
                    old_goals=len(item["presses"]),
                    missed=sum(not result[-1] for result in item["presses"]),
                )
            )
        overall["blocked_inversions"] += int(row["inverse"][0][3] is None)
    for members in CLASSES.values():
        ensure(
            all(rows[str(v)]["paths"] == rows[str(members[0])]["paths"] for v in members),
            "different observations in one class",
        )
    times.sort()
    return dict(
        counts=dict(overall),
        goals_before=dict(first),
        goals_after=dict(second),
        acquired=[times[0], (times[len(times) // 2 - 1] + times[len(times) // 2]) / 2, times[-1]],
    )


def grade(counts):
    ensure(len(counts) == 8 and all(type(k) is int and k >= 0 for k in counts), "histogram")
    accepted = [i for i, x in enumerate(STATES) if (x[0] != x[1]) == bool(x[2])]
    correct = sum(counts[k] for k in accepted)
    support = sum(bool(counts[k]) for k in accepted)
    example = next((k for k, n in enumerate(counts) if n and k not in accepted), None)
    return dict(
        counts=counts,
        tested=sum(counts),
        matching=correct,
        conflicts=sum(counts) - correct,
        covered=support,
        example=example,
    )
