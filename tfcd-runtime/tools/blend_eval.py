"""Score next-state probabilities before updating and recover all encoded symbols."""

import argparse
import hashlib
import json
import lzma
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import displacement_source as disp
import rhythm_eval
import scout_eval as fmt

from tfcd.artifacts import digest, write
from tfcd.blend import BASE, MODES, SHARE, TOTAL, WEIGHT, Blend, first
from tfcd.blend_code import HEADER, decode, encode
from tfcd.rhythm import Trail
from tfcd.trace import ensure

BLEND = "動態"
FLAT = "等權"
RULES = (*MODES, FLAT, BLEND)
CHECK = ("committee", "guess")
MORE = ("ideal", "self", "mutual")


def sources():
    return rhythm_eval.sources() | {
        k: digest(rhythm_eval.ROOT / k)
        for k in (
            "tools/blend_eval.py",
            "tools/displacement_source.py",
            "src/tfcd/blend.py",
            "src/tfcd/blend_code.py",
            "research/BLEND_PROTOCOL.md",
        )
    }


def histories(sequence):
    history = []
    for value, start in sequence[-160:]:
        if start or not history:
            history.append([])
        history[-1].append(value)
    return history


def allocate(weights, target, lower):
    support = [i for i, v in enumerate(weights) if v]
    exact = [Fraction((target - lower * len(support)) * n, sum(weights)) for n in weights]
    values = [math.floor(n) + lower * int(k in support) for k, n in enumerate(exact)]
    priority = sorted(support, key=lambda i: (math.floor(exact[i]) - exact[i], i))
    for k in priority[: target - sum(values)]:
        values[k] += 1
    return tuple(values)


def direct(seq):
    # Recount every eligible window, independent of incremental eviction and key indexing.
    parts = histories(seq)
    suffix = parts[-1]
    x = suffix[-1]
    transitions = [p for seg in parts for p in pairwise(seg)]
    triples = [seq[i - 2 : i + 1] for seq in parts for i in range(2, len(seq))]
    paths = []
    if len(suffix) >= 4:
        current = suffix[-4:]
        for seg in parts:
            for j in range(4, len(seg)):
                past = seg[j - 4 : j]
                if all(
                    (p == q) == (a == b)
                    for p, a in zip(past, current, strict=True)
                    for q, b in zip(past, current, strict=True)
                ):
                    paths.append((dict(zip(past, current, strict=True)), seg[j]))
    proposals = [[0] * 8 for _ in MODES]
    for y in range(8):
        if y == x:
            continue
        priors = [1, 1, 1, 1, 1, 1, 1, Fraction(1)]
        priors[1] += 2 * sum(b == y for a, b in transitions)
        priors[2] += 2 * transitions.count((x, y))
        priors[3] += 2 * sum(a ^ b == x ^ y for a, b in transitions)
        for mask in (1, 2, 4):
            priors[4] *= 1 + 2 * sum(
                (a & mask) == (x & mask) and (b & mask) == (y & mask) for a, b in transitions
            )
        if len(suffix) >= 2:
            back = y == suffix[-2]
            priors[5] = (1 + 2 * sum((a == c) == back for a, b, c in triples)) * (6 if back else 1)
            priors[6] += 2 * triples.count([*suffix[-2:], y])
        for names, value in paths:
            if value in names:
                priors[7] += 2 * int(names[value] == y)
            elif y not in names.values():
                priors[7] += Fraction(2, 8 - len(names))
        for idx, n in enumerate(priors):
            proposals[idx][y] = n
    return tuple(allocate(row, 65536, 1) for row in proposals)


def reference(seq, before, after, y):
    votes = direct(seq)
    ensure(before.votes == votes, "difference in predictive counts")
    probabilities = [Fraction(w * v[y], 1 << 40) for w, v in zip(before.weights, votes, strict=True)]
    total = sum(probabilities)
    posterior = [Fraction(127, 128) * a / total + Fraction(1, 1024) for a in probabilities]
    ensure(allocate(posterior, 1 << 24, 0) == after.weights, "unreproducible weights")
    ensure(Blend.read(after.pack()).predict() == after.predict(), "restart changed probability")


def metrics(seq, *, verify=False):
    memory = Blend()
    old = Trail()
    prior = None
    curve = hashlib.sha256()
    score = Counter()
    loss = {rule: [] for rule in RULES}
    buckets = [[0, 0, 0] for _ in range(10)]
    last = None
    for i, (y, start) in enumerate(seq):
        if start:
            old = old.interrupt()
        pred = memory.push(y, start=start)
        if start:
            ensure(pred is None, "transition across break")
            score["starts"] += 1
        else:
            ensure(prior is not None and last is not None and pred == last, "retrospective prediction")
            pos = score["n"]
            score["n"] += 1
            if verify and pos % 17 == 0:
                reference(seq[:i], pred, memory, y)
            ensure(
                sum(pred.mass) == TOTAL
                and sum(pred.weights) == WEIGHT
                and not pred.mass[seq[i - 1][0]]
                and sum(n > 0 for n in pred.mass) == 7,
                "incomplete probability",
            )
            for key in CHECK:
                guess = getattr(prior, key)
                score[key] += int(guess == y)
                score[key + "_silent"] += int(guess is None)
            for method, vote, w, new in zip(MODES, pred.votes, pred.weights, memory.weights, strict=True):
                ensure(
                    sum(vote) == BASE
                    and vote[y] > 0
                    and min(vote) >= 0
                    and (SHARE - 1) * w * vote[y] * WEIGHT <= SHARE * new * pred.mass[y]
                    and new >= WEIGHT // (8 * SHARE),
                    "share bound failed",
                )
                loss[method].append(-math.log2(vote[y] / BASE))
                score[method] += int(first(vote) == y)
            mixture = tuple(sum(t) for t in zip(*pred.votes, strict=True))
            loss[FLAT].append(-math.log2(mixture[y] / (BASE * len(MODES))))
            score[FLAT] += int(first(mixture) == y)
            score[BLEND] += int(pred.likely == y)
            loss[BLEND].append(-math.log2(pred.mass[y] / TOTAL))
            p = max(pred.mass)
            slot = min(9, p * 10 // TOTAL)
            buckets[slot][0] += 1
            buckets[slot][1] += p
            buckets[slot][2] += int(pred.likely == y)
            for threshold in (6, 8):
                if p * 10 >= TOTAL * threshold:
                    score[f"called{threshold}"] += 1
                    score[f"wrong{threshold}"] += int(pred.likely != y)
        old = old.step(y).step(y)
        last = memory.predict()
        prior = old.forecast()
        curve.update(fmt.dump([y, start, last, prior.committee, prior.guess]) + b"\n")
    bits = {k: math.fsum(v) for k, v in loss.items()}
    ensure(
        bits[BLEND] - min(bits[m] for m in MODES)
        <= 3 + max(score["n"] - 1, 0) * math.log2(128 / 127) + 1e-9,
        "cumulative loss",
    )
    score["events"] = len(seq)
    packed = {}
    for fixed in (False, True):
        blob = encode(seq, fixed=fixed)
        n, length = HEADER.unpack_from(blob)
        ensure(n == len(seq) and decode(blob, fixed=fixed) == tuple(seq), "decoding failed")
        prefix = "plain" if fixed else "coded"
        packed[prefix] = blob.hex()
        score[prefix + "_bits"] = length
        score[prefix + "_bytes"] = len(blob)
    return dict(
        score=score, bits=bits, calibration=buckets, trace=curve.hexdigest(), last=list(memory.weights)
    ), packed


def synthesize(parts):
    score = Counter()
    buckets = [[0, 0, 0] for _ in range(10)]
    for r in parts:
        score.update(r["score"])
        for i, values in enumerate(r["calibration"]):
            for j, v in enumerate(values):
                buckets[i][j] += v
    return dict(
        score=score, bits={m: math.fsum(r["bits"][m] for r in parts) for m in RULES}, calibration=buckets
    )


def streams(origin, rd):
    if not rd:
        with lzma.open(origin / "sequence.xz") as f:
            for line in f:
                name, row, records = json.loads(line)
                events = list(rhythm_eval.events(rhythm_eval.sequence(row, name)))
                ensure(events == [q[0] for q in records], "changed activity series")
                yield name, str(row[0]), [(v, begin) for _, _, v, begin in events]
        return
    with lzma.open(origin / "decisions.xz") as f:
        for line in f:
            file, _, archive, _ = json.loads(line)
            person, kind, _ = disp.identity(file)
            if person <= 4:
                continue
            page = disp.decode(archive)
            for layout in disp.SITES:
                signals = [
                    None if bad else sum(1 << b for b, v in enumerate(x[::10]) if v >= 128)
                    for x, bad in zip(page.codes[layout], page.problems[layout], strict=True)
                ]
                yield (
                    layout + "-" + kind,
                    file,
                    [(v, begin) for _, _, v, begin in rhythm_eval.events(signals)],
                )


def aggregate(result, rd):
    groups = {}
    for group, entries in result.items():
        people = defaultdict(list)
        for name, r in entries.items():
            person = str(disp.identity(name)[0]) if rd else name
            people[person].append(r)
        groups[group] = dict(
            total=synthesize(list(entries.values())),
            files=entries,
            people={k: synthesize(v) for k, v in people.items()},
        )
    return groups


def trial(origin, rd, *, out=None, stream=None, verify=False):
    result = defaultdict(dict)
    for group, name, seq in streams(origin, rd):
        ensure(name not in result[group], "duplicate file")
        stats, packed = metrics(seq, verify=verify)
        result[group][name] = stats
        line = fmt.dump([group, name, packed]) + b"\n"
        if out:
            out.write(line)
        if stream:
            ensure(line == next(stream), "compressed memory changed")
    if stream:
        ensure(next(stream, None) is None, "extra rows")
    return aggregate(result, rd)


def validate(stats):
    a = Counter(stats["score"])
    n = a["n"]
    bins = stats["calibration"]
    ensure(
        a["starts"] + n == a["events"]
        and sum(b[0] for b in bins) == n
        and sum(b[2] for b in bins) == a[BLEND]
        and all(0 <= a[k] <= n for k in (*RULES, *CHECK))
        and 0 <= a["called8"] <= a["called6"] <= n
        and 0 <= a["wrong8"] <= a["wrong6"] <= a["called6"]
        and a["wrong8"] <= a["called8"],
        "invalid event counts",
    )
    for i, (count, mass, right) in enumerate(bins):
        ensure(
            0 <= right <= count
            and 0 <= mass <= TOTAL * count
            and count * TOTAL * i <= 10 * mass <= count * TOTAL * (i + 1),
            "invalid reliability group",
        )
    ensure(
        a["plain_bits"] == a["events"] * 3
        and a["coded_bits"] <= a["events"] * 6
        and a["coded_bits"] >= 3 * a["starts"] + n
        and all(math.isfinite(b) and 0 <= b <= 16 * n for b in stats["bits"].values()),
        "coding length",
    )


def audit(doc, reference, folder=None, origin=None, *, replay=False):
    rd = doc["displacement"]
    groups = doc["groups"]
    ensure(
        doc["schema"] == "tfcd.blend.eval.v1"
        and doc["sources"] == sources()
        and doc["input"] == reference["raw"],
        "wrong upstream data",
    )
    expected = {a + "-" + b for a in disp.SITES for b in MORE} if rd else set(rhythm_eval.GROUPS)
    ensure(set(groups) == expected and type(rd) is bool, "wrong groups")
    for key, v in groups.items():
        if rd:
            kind = key.split("-")[1]
            tasks = {
                f for f, d in reference["inventory"].items() if d["person"] >= 5 and d["kind"] == kind
            }
        else:
            tasks = {str(i) for i in rhythm_eval.trialparts(key)}
            ensure(
                v["total"]["score"]["n"] == reference["groups"][key]["total"]["targets"],
                "different number of transitions",
            )
        ensure(set(v["files"]) == tasks and aggregate({key: v["files"]}, rd)[key] == v, "missing data")
        for row in [*v["files"].values(), *v["people"].values(), v["total"]]:
            validate(row)
    if folder:
        p = folder / "codes.xz"
        ensure(fmt.read(folder / "report.json") == doc and digest(p) == doc["raw"], "changed record")
        ensure(
            digest(origin / ("decisions.xz" if rd else "sequence.xz")) == doc["input"], "changed stimuli"
        )
        if replay:
            with lzma.open(p) as stream:
                ensure(trial(origin, rd, stream=stream, verify=True) == groups, "changed forecast")


def run(origin, out, rd, verify):
    before = sources()
    reference = fmt.read(origin / "report.json")
    upstream = digest(origin / ("decisions.xz" if rd else "sequence.xz"))
    ensure(upstream == reference["raw"], "wrong input")
    out.mkdir(mode=0o700)
    with lzma.open(out / "codes.xz", "xb", preset=1) as sink:
        groups = trial(origin, rd, out=sink, verify=verify)
    ensure(before == sources(), "changed source")
    doc = dict(
        schema="tfcd.blend.eval.v1",
        displacement=rd,
        sources=before,
        input=upstream,
        raw=digest(out / "codes.xz"),
        groups=groups,
    )
    write(out / "report.json", doc)
    audit(fmt.read(out / "report.json"), reference, out, origin)
    for k, v in groups.items():
        r = v["total"]
        s = Counter(r["score"])
        n = s["n"]
        print(
            k,
            n,
            [s[m] for m in (*RULES, *CHECK)],
            [round(r["bits"][m] / max(n, 1), 5) for m in RULES],
            [s[m] for m in ("called6", "wrong6", "called8", "wrong8", "plain_bytes", "coded_bytes")],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("origin", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--displacement", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.origin, args.out, args.displacement, args.verify)
