"""Independent, scalar replay of the validity ledger. No policy, generator or scorer imports."""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import validity_inputs as inputs

ROOT = Path(__file__).resolve().parents[1]
PEOPLE = {"motion": range(13, 25), "har": (2, 4, 9, 10, 12, 13, 18, 20, 24), "original": range(200, 220)}
WORLDS = ("fixed", "reverse", "noisy", "partial", "masked", "random")
METHODS = ("candidate", "local", "gate", "knn48", "recent", "relative", "veto", "invert")
SEED = 25122501
SWAPPED = {"motion": range(1, 13), "har": sorted(set(range(1, 31)) - set(PEOPLE["har"]))}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(row, t):
    cuts = row["changes"]
    return sum(x <= t for x in cuts) % 2 == 1


def times(result, cuts, flags, names, first):
    for name in names:
        result.setdefault(name, Counter())
    for i, start in enumerate(cuts):
        stop = cuts[i + 1] if i + 1 < len(cuts) else len(flags)
        want = first ^ (i % 2)
        key = next((str(t - start) for t in range(start, stop) if flags[t] == want), "missed")
        result[names[i % 2]]["already" if key == "0" else key] += 1


def exact_admissions(votes, reported, skip):
    """Recompute the mixture as exact total wealth, retaining the unspent residual."""
    wealth = Fraction(1)
    n = 0
    admitted = []
    for vote, y, ignore in zip(votes, reported, skip, strict=True):
        if not ignore and wealth < 64:
            n += 1
            unspent = Fraction(1, n + 1)
            odds = Fraction(7 if vote == y else 1, 4)
            wealth = unspent + (wealth - unspent) * odds
        admitted.append(wealth >= 64)
    return admitted


def check_support(row, history, cell):
    a = exact_admissions(history["vote"], row["reported"], row["forced"])
    b = exact_admissions(row["local"], row["reported"], [0] * len(a))
    after = [int(x) + 2 * int(y) for x, y in zip(a, b, strict=True)]
    require(after == history["admitted"], "first support crossed at a different time")
    cand, local = [False, *a[:-1]], [False, *b[:-1]]
    require(cand == history["established"] and local == history["local_established"], "premature support")
    stats = cell.setdefault("support", Counter())
    w = row["warm"]
    stats.update(
        unproven=cand[w:].count(False),
        local_unproven=local[w:].count(False),
        ever=a[-1],
        local_ever=b[-1],
    )
    if len(row["changes"]) == 1:
        stats.update(new_support=not cand[row["changes"][0]] and a[-1])
    elif len(row["changes"]) == 2:
        start, end = row["changes"]
        flags = history["alarm"]
        ready = cand[start] and not flags[start]
        hit = ready and any(flags[i] for i in range(start + 1, end) if i - start <= 8)
        cycle = hit and flags[end] and any(not flags[i] for i in range(end + 1, end + 9))
        stats.update(ready=ready, detected=hit, cycle=cycle, expired_at_return=flags[end])
    return cand, local


def verify_row(row, name, cell, *, qualified=False):
    history = row["histories"][name]
    n = len(row["truth"])
    require(all(len(v) == n for v in history.values()), "truncated decisions")
    risks = [0, 0]
    raised = [False, False]
    gains = []
    events = cell.setdefault("events", Counter())
    by_person = cell.setdefault("by_person", {}).setdefault(str(row["person"]), Counter())
    conditions = cell.setdefault("disagreements", {})
    for key in ("both_bad", "candidate_bad", "local_bad_win", "local_bad_wait", "advantage", "default"):
        conditions.setdefault(key, Counter(n=0, candidate=0, gate=0))
    segments = ["all", "changed", "early", "rest"]
    methods = METHODS
    if qualified:
        admitted, local_admitted = check_support(row, history, cell)
        segments.append("return8")
        methods = (*METHODS, "first")
    for segment in segments:
        cell.setdefault(segment, Counter(dict.fromkeys((*methods, "n"), 0)))
    for i, (y, feedback, local, forced, candidate, knn) in enumerate(
        zip(
            row["truth"],
            row["reported"],
            row["local"],
            row["forced"],
            history["vote"],
            row["knn48"],
            strict=True,
        )
    ):
        require(
            all(type(x) is int and x in (0, 1) for x in (y, feedback, local, forced, candidate, knn)),
            "non-bit",
        )
        if forced and name == "native":
            require(candidate == local, "overrode forced local")
        c = local if forced else candidate
        margin = 0 if forced else sum(gains[-8:])
        alert, warn = raised
        use = not forced and not alert and (margin > 1 or (warn and margin == 1))
        review = warn and not use
        first = c if use else local
        if qualified:
            alert, warn = alert and admitted[i], warn and local_admitted[i]
            use = not forced and admitted[i] and not alert and (margin >= 1 or warn)
            review = not use and (warn or not local_admitted[i])
        chosen = c if use else local
        expected = dict(
            vote=candidate,
            risk=risks[0],
            local_risk=risks[1],
            alarm=int(alert),
            local_alarm=int(warn),
            margin=margin,
            use=int(use),
            review=int(review),
            gate=chosen,
        )
        if qualified:
            expected.update(
                established=int(admitted[i]),
                local_established=int(local_admitted[i]),
                first=first,
                admitted=history["admitted"][i],
            )
        require(expected == {k: v[i] for k, v in history.items()}, f"policy mismatch at {i}")
        if i >= row["warm"]:
            votes = (
                c,
                local,
                chosen,
                knn,
                c if margin >= 1 else local,
                c if margin > 1 else local,
                local if alert else c,
                1 - c if alert and not forced else c,
            )
            hits = dict(zip(METHODS, (int(a == y) for a in votes), strict=True))
            hits["n"] = 1
            if qualified:
                hits["first"] = int(first == y)
                if len(row["changes"]) == 2 and i in range(row["changes"][1], row["changes"][1] + 8):
                    cell["return8"].update(hits)
            by_person.update(hits)
            cell["all"].update(hits)
            early = any(s <= i < s + 8 for s in row["changes"])
            cell["early" if early else "rest"].update(hits)
            if interval(row, i):
                cell["changed"].update(hits)
            events.update(
                forced=forced,
                alarm=alert,
                local_alarm=warn,
                both_alarm=alert and warn,
                review=review,
                use=use,
                both_wrong=c == local != y,
                disagree=c != local,
                adopt=chosen != local,
                saved_vs_local=chosen == y != local,
                lost_vs_local=chosen != y == local,
                saved_vs_candidate=chosen == y != c,
                lost_vs_candidate=chosen != y == c,
            )
            if c != local:
                if alert:
                    key = "both_bad" if warn else "candidate_bad"
                elif warn:
                    key = "local_bad_win" if use else "local_bad_wait"
                else:
                    key = "advantage" if use else "default"
                conditions[key].update(n=1, candidate=c == y, gate=chosen == y)
        if forced:
            gains.clear()
        else:
            gains.append(int(c == feedback) - int(local == feedback))
        for j, vote in enumerate((c, local)):
            if j == 0 and forced:
                continue
            risks[j] = sorted((0, risks[j] + (-1 if vote == feedback else 1), 4))[1]
            if risks[j] == 0:
                raised[j] = False
            elif risks[j] == 4:
                raised[j] = True
    events.update(streams=1, ever_alarm=any(history["alarm"][row["warm"] :]))
    times(cell, row["changes"], history["alarm"], ("detect", "clear"), 1)
    times(cell, row["changes"], history["use"], ("fallback", "reuse"), 0)


def check_audit(row, key, record, result, gen):
    n = len(row["truth"])
    phase = int(gen(4).integers(8))
    flip = gen(5).random(n) < 0.01
    previous = []
    flags = []
    for i, y in enumerate(row["truth"]):
        flags.append(int(any(previous[-2:])))
        expected = y ^ int(key == "fallible" and flip[i]) if i % 8 == phase else None
        require(record["labels"][i] == expected, "wrong independent report")
        if expected is not None:
            previous.append(expected != row["reported"][i])
    require(record["alarm"] == flags and len(record["labels"]) == n, "wrong report alarm")
    scored = flags[row["warm"] :]
    result.setdefault("events", Counter()).update(
        streams=1, n=len(scored), alarms=sum(scored), ever_alarm=any(scored), checks=len(previous)
    )
    times(result, row["changes"], flags, ("detect", "clear"), 1)


def paired(result, data, worlds, other, participants):
    counts = result[data]["shared"]
    deltas = []
    for person in participants[data]:
        rows = [counts[w]["by_person"][str(person)] for w in worlds]
        deltas.append(sum(r["gate"] - r[other] for r in rows) / sum(r["n"] for r in rows))
    return np.asarray(deltas)


def verify_tests(report, groups, *, qualified=False, seed=SEED, repeats=8):
    participants = SWAPPED if qualified else PEOPLE
    specs = (
        ("fixed", "candidate"),
        ("fixed", "local"),
        ("changed", "candidate"),
        ("changed", "local"),
        ("changed", "recent"),
    )
    require(len(report["tests"]) == len(specs), "wrong number of tests")
    tests = []
    for (test, other), row in zip(specs, report["tests"], strict=True):
        fixed = test == "fixed"
        bound = -0.02 if fixed else 0.0
        worlds = ["fixed"] if fixed else ["noisy", "reverse"]
        delta = paired(groups, "motion", worlds, other, participants)
        har = paired(groups, "har", worlds, other, participants)
        samples = np.random.default_rng(seed + int(qualified)).integers(12, size=(10_000, 12))
        ci = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
        z = delta - bound
        p = (
            sum(float(np.dot(z, s)) >= z.sum() - 1e-12 for s in itertools.product((-1, 1), repeat=12))
            / 4096
        )
        require(
            (row["test"], row["other"], row["bound"], row["p"]) == (test, other, bound, p),
            "wrong test or randomization probability",
        )
        np.testing.assert_allclose(
            [*row["ci95"], row["motion"], row["har"]], [*ci, delta.mean(), har.mean()], rtol=0, atol=1e-12
        )
        tests.append((p, ci[0] > bound and har.mean() > bound, row))
    passed = True
    adjusted = 0.0
    for rank, (p, ok, row) in enumerate(sorted(tests, key=lambda r: r[0])):
        adjusted = min(1, max(adjusted, p * (5 - rank)))
        require(row["p_holm"] == adjusted and row["pass"] == (ok and adjusted < 0.05), "wrong adjustment")
        passed = passed and row["pass"]
    for data in ("motion", "har"):
        shared = groups[data]["shared"]
        fixed = shared["fixed"]
        false = fixed["events"]["alarm"] / fixed["all"]["n"]
        n = repeats * len(participants[data])
        early = [
            sum(v for k, v in shared["reverse"][name].items() if k.isdigit() and int(k) <= 8) / n
            for name in ("detect", "clear")
        ]
        ok = false <= 0.02 and early[0] >= 0.9 and early[1] >= 0.9
        require(
            report["sensors"][data]
            == {"false_fraction": false, "detect8": early[0], "clear8": early[1], "pass": ok},
            "wrong alarm test",
        )
        passed = passed and ok
    require(report["eligible"] is passed, "wrong retention decision")


def verify_sample(row, fixed, gen, partial, *, qualified=False):
    data, world = row["data"], row["world"]
    motion = data == "motion"
    n = 144 if motion else 88
    require(len(row["truth"]) == n and row["warm"] == (24 if motion else 16), "wrong length")
    require(
        len(set(row["pick"])) == len(row["pick"]) == n and row["pick"] == fixed["pick"], "unpaired sample"
    )
    require(
        row["histories"]["shared"]["vote"] == fixed["histories"]["shared"]["vote"],
        "shared weights drifted",
    )
    y = np.asarray(fixed["truth"])
    require(y.sum() == n // 2, "unbalanced fixed labels")
    r = gen(1)
    a, b = (
        (r.integers(40, 52), r.integers(94, 106)) if motion else (r.integers(24, 31), r.integers(58, 65))
    )
    expected = y.copy()
    shifted = world not in ("fixed", "random")
    changes = [a, b] if shifted else []
    if world == "late":
        changes = [a]
        expected[:a] = gen(3).integers(2, size=n)[:a]
    elif world == "brief":
        changes = [a, a + 4]
        expected[a : a + 4] = 1 - y[a : a + 4]
    elif world == "random":
        expected = gen(3).integers(2, size=n)
    elif world == "partial":
        expected[a:b] ^= partial[a:b]
    elif shifted:
        expected[a:b] = 1 - y[a:b]
    require(row["changes"] == changes, "wrong change points")
    seen = y if world == "masked" else expected
    if world == "noisy":
        seen = seen ^ (gen(2).random(n) < 0.1)
    require(
        expected.tolist() == row["truth"] and seen.tolist() == row["reported"],
        "world or feedback mismatch",
    )
    if world == "masked":
        for k in ("histories", "local", "forced", "knn48"):
            require(row[k] == fixed[k], "hidden truth leaked")
    require(
        set(row["checks"])
        == ({"perfect", "fallible"} if not qualified and world in ("fixed", "masked") else set()),
        "missing audit",
    )


def verify(folder, har, motion, *, qualified=False):
    path = folder / "events.jsonl"
    report = json.loads((folder / ("qualification.json" if qualified else "validity.json")).read_bytes())
    participants = SWAPPED if qualified else PEOPLE
    worlds = (*WORLDS, "late", "brief") if qualified else WORLDS
    if qualified:
        require(
            sha(ROOT / "research/QUALIFICATION_PROTOCOL.md") == report["qualification"],
            "wrong qualification digest",
        )
    require(
        sha(path) == report["trace"]
        and sha(ROOT / "research/VALIDITY_PROTOCOL.md") == report["protocol"],
        "ledger or protocol digest mismatch",
    )
    require(
        sha(har) == inputs.har_eval.SHA == report["har"]
        and sha(motion) == inputs.pocket_eval.SHA == report["motion"],
        "unexpected source digest",
    )
    banks = inputs.banks(har, motion, qualified)
    expected = {
        (data, p, r, w)
        for data, ids in participants.items()
        for p in ids
        for r in range(1 if data == "original" else 8)
        for w in (("fixed", "reversing") if data == "original" else worlds)
    }
    groups, audits = {}, {}
    streams = ticks = 0
    with path.open(encoding="ascii") as f:
        fixed = reference = None
        for line in f:
            row = json.loads(line)
            data, person, repeat, world = (row[k] for k in ("data", "person", "repeat", "world"))
            expected.remove((data, person, repeat, world))
            streams += 1
            ticks += len(row["truth"])
            if data == "original":
                original = inputs.prepare(row, np.random.default_rng([person + 20_000, 55]), banks[data])
                inputs.verify_votes(row, original)
                require(
                    len(row["truth"]) == 680
                    and row["warm"] == 60
                    and row["truth"] == row["reported"]
                    and row["changes"] == ([] if world == "fixed" else [160, 300, 420, 560])
                    and set(row["histories"]) == {"native"}
                    and not row["checks"],
                    "original controls changed",
                )
            else:

                def gen(k, data=data, person=person, repeat=repeat):
                    return np.random.default_rng(
                        [SEED + int(qualified), 1 if data == "motion" else 2, person, repeat, k]
                    )

                if world == "fixed":
                    fixed = row
                    reference = inputs.prepare(row, gen(0), banks[data])
                require(
                    fixed is not None
                    and (fixed["data"], fixed["person"], fixed["repeat"]) == (data, person, repeat)
                    and set(row["histories"]) == {"native", "shared"},
                    "unpaired participant",
                )
                partial = inputs.verify_votes(row, reference)
                verify_sample(row, fixed, gen, partial, qualified=qualified)
                for key, check in row["checks"].items():
                    out = audits.setdefault(data, {}).setdefault(key, {}).setdefault(world, {})
                    check_audit(row, key, check, out, gen)
            for name in row["histories"]:
                cell = groups.setdefault(data, {}).setdefault(name, {}).setdefault(world, {})
                verify_row(row, name, cell, qualified=qualified)
    require(
        not expected and report["streams"] == streams and report["ticks"] == ticks, "incomplete ledger"
    )
    require(audits == report["audits"], "audit counts differ")
    require(groups == report["groups"], "recomputed scores or latencies differ")
    verify_tests(report, groups, qualified=qualified)
    print(f"Independently verified {streams} streams and {ticks} ticks. Eligible: {report['eligible']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--qualified", action="store_true")
    default = Path.home() / "tfcd-work"
    parser.add_argument(
        "--sources", nargs=2, type=Path, default=[default / "har.zip", default / "motion.zip"]
    )
    args = parser.parse_args()
    verify(args.folder, *args.sources, qualified=args.qualified)
