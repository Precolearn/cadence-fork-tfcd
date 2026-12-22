"""Test transfer of equality statistics across three motion and electricity sensors."""

import argparse
import hashlib
import itertools
import json
import lzma
import math
import random
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import analogy_reference as ref
import household_source as raw

from tfcd.analogy import MASS, TOTAL, WEIGHT, Analogy, adjust, mix
from tfcd.artifacts import digest, write
from tfcd.blend import first
from tfcd.intervals import changes, movements, together
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("original", "local", "loan", "protected", "shuffled", "protected_shuffle")
PRE = (32, 256, 1024)
DENOM = (TOTAL, TOTAL, TOTAL, MASS, TOTAL, MASS)
INPUTS = ("electric.bin", "years.bin", "decisions.xz")


def sources():
    return {
        k: digest(ROOT / k)
        for k in (
            "src/tfcd/data/motion.bin",
            "src/tfcd/motion_data.py",
            "src/tfcd/rhythm.py",
            "src/tfcd/movement.py",
            "src/tfcd/patterns.py",
            "src/tfcd/blend.py",
            "src/tfcd/analogy.py",
            "src/tfcd/intervals.py",
            "tools/household_source.py",
            "tools/analogy_eval.py",
            "tools/analogy_reference.py",
            "research/ANALOGY_PROTOCOL.md",
        )
    }


def teachers():
    people = movements()
    rng = random.Random(913059)
    shuffled = []
    for coded in people:
        values = list(coded)
        rng.shuffle(values)
        shuffled.append(bytes(values))
    return list(changes(together(people))), list(changes(together(shuffled)))


def compact(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False, sort_keys=True).encode() + b"\n"


def info(events, bank):
    return dict(
        events=len(events),
        starts=sum(first for _, _, first in events),
        entries=len(bank.rows),
        data=hashlib.sha256(compact(events)).hexdigest(),
        counts=bank.pack(),
    )


class Scores:
    def __init__(self):
        self.wins = Counter({k: 0 for k in NAMES})
        self.loss = {k: [] for k in NAMES}
        self.first_weight = None
        self.low = WEIGHT
        self.high = 0
        self.last = None
        self.alt = None

    def add(self, options, y, weight, after, other):
        if self.first_weight is None:
            self.first_weight = weight
        self.low = min(self.low, after)
        self.high = max(self.high, after)
        self.last = after
        self.alt = other
        for key, p, d in zip(NAMES, options, DENOM, strict=True):
            self.wins[key] += int(first(p) == y)
            self.loss[key].append(-math.log2(p[y] / d))

    def finish(self):
        return dict(
            n=len(self.loss["local"]),
            correct=self.wins,
            loss={k: math.fsum(v) for k, v in self.loss.items()},
            initial=self.first_weight,
            minimum=self.low,
            maximum=self.high,
            final=self.last,
            control=self.alt,
        )


def explain(analog, mixed, weight):
    guess = analog.predict()
    other = analog.local.forecast(guess.original, guess.tail, mixed)
    return guess, (
        guess.original,
        guess.local,
        guess.loan,
        guess.mass,
        other,
        mix(weight, guess.local, other),
    )


def measure(codes, years, origin, shuffled, *, save=None, read=None, verify=False, replay=None):
    real = ref.direct(origin)
    mixed = ref.direct(shuffled)
    learner = Analogy(real)
    shuffled_gate = WEIGHT // 2
    scores = defaultdict(Scores)
    previous = None
    alternate = ref.Other(origin, shuffled) if verify else None
    observed = 0
    n = 0
    sha = hashlib.sha256()
    for i, event in enumerate(changes(codes)):
        if replay is not None:
            ensure(replay[i] == event, "different confirmed event")
        at, y, start = event
        observed += 1
        sha.update(compact(event))
        if start:
            previous = None
        if previous is None:
            ensure(start, "missing prior prediction")
            result = [event]
        else:
            pred, options = previous
            g = pred.gate
            h = shuffled_gate
            for p, size in zip(options, DENOM, strict=True):
                ensure(
                    sum(p) == size and p[pred.tail[-1]] == 0 and sum(m > 0 for m in p) == 7,
                    "unsupported prediction",
                )
            if alternate:
                alternate.check(learner, options, g, h, n)
            _, c, t, guard, alt, altguard = options
            after = pred.updated(y)
            shuffled_gate = adjust(h, c[y], alt[y])
            ref.check_gate(g, c[y], t[y], guard[y], after)
            ref.check_gate(h, c[y], alt[y], altguard[y], shuffled_gate)
            n += 1
            groups = ["all", str(years[at - 1] + 2000)]
            groups.extend("first_" + str(k) for k in PRE if n <= k)
            for group in groups:
                scores[group].add(options, y, g, after, shuffled_gate)
            result = [event, g, h, options, after, shuffled_gate]
        if save is not None:
            save.write(compact(result))
        if read is not None:
            ensure(next(read, None) == compact(result), "altered or missing forecast")
        prior = learner.push(y, start=start)
        ensure(prior is (None if start else pred), "prediction issued after observation")
        if not start:
            ensure(learner.gate == after, "changed gate")
        if alternate:
            alternate.push(y, start)
        previous = explain(learner, mixed, shuffled_gate)
    if read is not None:
        ensure(next(read, None) is None, "extra decisions")
    if replay is not None:
        ensure(observed == len(replay), "missing confirmations")
    expected = sum(i < 10 or i % 257 == 0 for i in range(n))
    if alternate:
        ensure(alternate.checked == expected, "missing reference scores")
    return dict(
        source=info(origin, real),
        shuffled=info(shuffled, mixed),
        checks=expected,
        events=observed,
        starts=observed - n,
        sequence=sha.hexdigest(),
        last=learner.pack(),
        statistics={k: v.finish() for k, v in scores.items()},
    )


def audit(doc, folder=None, *, replay=False):
    ensure(
        doc["schema"] == "tfcd.analogy.eval.v1"
        and doc["source"] == raw.SOURCE
        and doc["sources"] == sources(),
        "different evidence",
    )
    source, shuffle = teachers()
    expected = dict(renamings=40320, windows=0)
    tail = 0
    for _, _, first_state in source:
        tail = 1 if first_state else tail + 1
        expected["windows"] += max(0, min(7, tail) - 2)
    ensure(doc["invariance"] == expected, "changed source permutations")
    result = doc["result"]
    quality = doc["quality"]
    rows = result["statistics"]
    overall = rows["all"]
    n = overall["n"]
    ensure(
        result["source"] == info(source, ref.direct(source))
        and result["shuffled"] == info(shuffle, ref.direct(shuffle)),
        "wrong origin",
    )
    ensure(
        quality["rows"] == 2075259 == sum(quality["distribution"].values())
        and quality["missing"] == quality["distribution"].get("8", 0)
        and n + result["starts"] == result["events"] <= quality["rows"] // 2
        and n > 0
        and result["checks"] == sum(j < 10 or j % 257 == 0 for j in range(n)),
        "invalid counts",
    )
    ensure(set(rows) == {*quality["years"], "all", *("first_" + str(k) for k in PRE)}, "report groups")
    ensure(set(doc["files"]) == set(INPUTS), "missing raw file")
    Analogy.read(result["last"])
    for k, v in rows.items():
        m = v["n"]
        ensure(0 < m <= n and set(v["loss"]) == set(v["correct"]) == set(NAMES), "missing scores")
        ensure(all(type(i) is int and 0 <= i <= m for i in v["correct"].values()), "impossible accuracy")
        ensure(
            all(0 < x <= 40 * m + 0.0001 and math.isfinite(x) for x in v["loss"].values()),
            "log score range",
        )
        ensure(
            0 < v["minimum"] <= v["final"] <= v["maximum"] < WEIGHT
            and 0 < v["initial"] < WEIGHT
            and 0 < v["control"] < WEIGHT,
            "bad weight",
        )
        if k.startswith("first_"):
            ensure(m == min(n, int(k.split("_")[1])), "wrong prefix")
        if k == "all" or k.startswith("first_"):
            ensure(v["initial"] == WEIGHT // 2, "informed prior")
            for choice, branch in (("protected", "loan"), ("protected_shuffle", "shuffled")):
                gap = v["loss"][choice] - min(v["loss"][branch], v["loss"]["local"])
                ensure(gap <= 1 + (m - 1) * math.log2(WEIGHT / (WEIGHT - 2)) + 1e-9, "excess log loss")
    annual = [rows[t] for t in sorted(quality["years"])]
    ensure(
        sum(v["n"] for v in annual) == n
        and annual[0]["initial"] == WEIGHT // 2
        and all(x["final"] == y["initial"] for x, y in itertools.pairwise(annual))
        and annual[-1]["final"] == overall["final"] == result["last"]["gate"],
        "wrong annual continuity",
    )
    for item in NAMES:
        ensure(
            sum(v["correct"][item] for v in annual) == overall["correct"][item]
            and abs(math.fsum(v["loss"][item] for v in annual) - overall["loss"][item]) < 1e-8,
            "wrong annual decomposition",
        )
    if folder:
        ensure(
            all(digest(folder / k) == v for k, v in doc["files"].items())
            and json.loads((folder / "report.json").read_bytes()) == doc,
            "wrong observation files",
        )
        if replay:
            codes, years = (zlib.decompress((folder / k).read_bytes()) for k in INPUTS[:2])
            ensure(
                hashlib.sha256(codes).hexdigest() == quality["mask"]
                and hashlib.sha256(years).hexdigest() == quality["calendar"]
                and len(codes) == len(years) == quality["rows"],
                "changed samples",
            )
            ensure(
                Counter(str(x % 16) for x in codes) == quality["distribution"]
                and sum(x >= 16 for x in codes) == quality["jumps"],
                "wrong tape",
            )
            with lzma.open(folder / "decisions.xz", "rb") as f:
                ensure(
                    result == measure(codes, years, source, shuffle, read=f, verify=True),
                    "changed probabilities",
                )


def run(data, folder, verify):
    before = sources()
    folder.mkdir(mode=0o700)
    origin, shuffled = teachers()
    invariant = ref.check_permutations(origin)
    print("permutations", invariant, flush=True)
    codes, years, quality, replay = raw.source(data, verify=verify)
    print("input", quality, flush=True)
    for key, body in zip(INPUTS[:2], (codes, years), strict=True):
        with (folder / key).open("xb") as fd:
            fd.write(zlib.compress(body, 9))
    with lzma.open(folder / "decisions.xz", "xb", preset=1) as f:
        result = measure(codes, years, origin, shuffled, save=f, verify=verify, replay=replay)
    doc = dict(
        schema="tfcd.analogy.eval.v1",
        source=raw.SOURCE,
        sources=before,
        quality=quality,
        invariance=invariant,
        result=result,
        files={k: digest(folder / k) for k in INPUTS},
    )
    ensure(before == sources() and digest(data) == raw.SOURCE, "source changed")
    write(folder / "report.json", doc)
    audit(doc, folder)
    print(NAMES)
    for key, s in result["statistics"].items():
        print(
            key,
            s["n"],
            [round(s["loss"][k] / s["n"], 7) for k in NAMES],
            [s["correct"][k] for k in NAMES],
            round(s["final"] / WEIGHT, 8),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.source, args.folder, args.verify)
