"""An ablation of analogy, preserving original forecasts and selectively skipping extra work."""

import argparse
import hashlib
import json
import lzma
import math
import zlib
from collections import Counter
from pathlib import Path

import analogy_eval
import analogy_reference as ref
import city_source
import household_source

from tfcd.analogy import MASS, TOTAL, WEIGHT, Analogy, mix
from tfcd.artifacts import digest, write
from tfcd.blend import first
from tfcd.intervals import changes
from tfcd.rest import DEN, Rest
from tfcd.trace import ensure

METHODS = ("original", "local", "loan", "inner", "full", "rest")
UNITS = (TOTAL, TOTAL, TOTAL, MASS, DEN, DEN)
TRIALS = ("motion_city", "house_city", "motion_house")


def sources():
    return analogy_eval.sources() | {
        k: digest(analogy_eval.ROOT / k)
        for k in (
            "src/tfcd/rest.py",
            "src/tfcd/data/electric.bin",
            "tools/city_source.py",
            "tools/rest_eval.py",
            "research/REST_PROTOCOL.md",
        )
    }


def inputs(city, home):
    body = ref.direct(analogy_eval.teachers()[0])
    power = ref.direct(changes(home))
    return (("motion_city", city, body), ("house_city", city, power), ("motion_house", home, body))


class Ledger:
    def __init__(self):
        self.log = {k: [] for k in METHODS}
        self.wins = Counter({k: 0 for k in METHODS})
        self.actions = Counter(awake=0, skipped=0, retire=0, alarm=0, expiry=0, unsure=0, twice=0)
        self.gates = []

    def add(self, forecasts, y, old, now):
        for row, k, d in zip(forecasts, METHODS, UNITS, strict=True):
            ensure(
                sum(row) == d and row[y] > 0 and sum(i > 0 for i in row) == 7 and row[old.tail[-1]] == 0,
                "score support",
            )
            self.wins[k] += int(first(row) == y)
            self.log[k].append(-math.log2(row[y] / d))
        a = self.actions
        a["awake" if old.using else "skipped"] += 1
        a["retire"] += int(old.using and now.left > 0)
        a["expiry"] += int(old.left == 1)
        if old.left > 1 and not now.left:
            a["alarm"] += 1
            a["unsure" if old.original[y] * 32 < TOTAL else "twice"] += 1
        self.gates.append(now.outer)

    def stats(self):
        return dict(
            n=len(self.gates),
            actions=dict(self.actions),
            correct=dict(self.wins),
            loss={k: math.fsum(v) for k, v in self.log.items()},
            final=self.gates[-1],
            lowest=min(self.gates),
            highest=max(self.gates),
        )


def check(p, model, y):
    if p.using:
        ref.check_gate(p.inner, p.cold[y], p.assisted[y], p.proposal[y], model.inner)
        ref.check_gate(p.outer, p.original[y] * WEIGHT, p.proposal[y], p.mass[y], model.outer)
        ensure(
            model.left == (15 if model.economy and model.outer * 64 <= WEIGHT else 0) and not model.wrong,
            "wrong rest start",
        )
    else:
        ensure(
            p.proposal is None
            and p.cold is None
            and p.assisted is None
            and p.mass == tuple(v * WEIGHT * WEIGHT for v in p.original)
            and (p.inner, p.outer) == (model.inner, model.outer),
            "unexpected work",
        )


def measure(name, tape, prior, *, record=None, stream=None, verify=False):
    slow = Rest(prior, economy=False)
    fast = Rest(prior)
    old = Analogy(prior) if verify else None
    oracle = None
    scores = Ledger()
    short = Ledger()
    spent = switched = reopened = starts = 0
    signature = hashlib.sha256()
    a = b = None
    for event in changes(tape):
        _, y, fresh = event
        signature.update(analogy_eval.compact(event))
        if fresh:
            ensure(slow.push(y, start=True) is fast.push(y, start=True) is None, "unpaid boundary")
            if old:
                ensure(old.push(y, start=True) is None, "unexpected answer")
            starts += 1
            row = [event]
        else:
            ensure(
                a is not None and b is not None and a.original == b.original and a.using,
                "missing prediction",
            )
            views = (a.original, a.cold, a.assisted, a.proposal, a.mass, b.mass)
            row = [event, a.inner, a.outer, b.inner, b.outer, b.left, fast.wrong, views]
            # Append immutable predictions and the outcome before invoking any learner update.
            if record is not None:
                record.write(analogy_eval.compact(row))
            if stream is not None:
                ensure(next(stream, None) == analogy_eval.compact(row), "wrong forecast")
            if old:
                r = old.push(y)
                ensure(
                    r is oracle and (r.original, r.local, r.loan, r.mass) == views[:4],
                    "different inner model",
                )
            missed = fast.wrong
            ensure(slow.push(y) is a and fast.push(y) is b, "answer seen before predicting")
            check(a, slow, y)
            check(b, fast, y)
            if b.using:
                ensure(
                    (b.cold, b.assisted) == (a.cold, a.assisted)
                    and b.proposal == mix(b.inner, a.cold, a.assisted),
                    "local evidence drift",
                )
            else:
                wrong = first(b.original) != y
                alarm = (missed and wrong) or b.original[y] * 32 < TOTAL
                ensure(
                    fast.left == (0 if alarm else b.left - 1) and fast.wrong == bool(wrong and fast.left),
                    "wrong early wake",
                )
            scores.add(views, y, b, fast)
            if spent < 256:
                short.add(views, y, b, fast)
            spent += 1
            change = b.using == bool(fast.left)
            switched += int(change)
            if change or spent % 257 == 0:
                reopened += 1
                if verify:
                    ensure(
                        slow.local.rows == fast.local.rows and slow.memory.pack() == fast.memory.pack(),
                        "sleep discarded evidence",
                    )
                    restored = Rest.read(fast.pack())
                    ensure(restored.predict() == fast.predict(), "changed score on reopening")
                    fast = restored
        if fresh:
            if record is not None:
                record.write(analogy_eval.compact(row))
            if stream is not None:
                ensure(next(stream, None) == analogy_eval.compact(row), "wrong starting state")
        a, b = slow.predict(), fast.predict()
        if old:
            oracle = old.predict()
    ensure(
        slow.memory.pack() == fast.memory.pack() and slow.local.rows == fast.local.rows,
        "divergent evidence",
    )
    for m in (slow, fast):
        ensure(Rest.read(m.pack()).predict() == m.predict(), "reopen at end")
    return dict(
        name=name,
        first=short.stats(),
        total=scores.stats(),
        count=spent + starts,
        starts=starts,
        switches=switched,
        reopened=reopened,
        sequence=signature.hexdigest(),
        tape=hashlib.sha256(tape).hexdigest(),
        last=fast.pack(),
        full=slow.pack(),
    )


def validate(run):
    n = run["n"]
    a = Counter(run["actions"])
    ensure(
        n == a["awake"] + a["skipped"]
        and n > 0
        and a["awake"] > 0
        and a["alarm"] == a["unsure"] + a["twice"]
        and a["retire"] - a["alarm"] - a["expiry"] in (0, 1)
        and all(type(i) is int and 0 <= i <= n for i in a.values()),
        "incorrect rest accounting",
    )
    ensure(
        set(run["correct"]) == set(run["loss"]) == set(METHODS)
        and all(0 <= i <= n for i in run["correct"].values())
        and all(math.isfinite(v) and 0 <= v <= 40 * n for v in run["loss"].values())
        and 0 < run["lowest"] <= run["final"] <= run["highest"] < WEIGHT,
        "wrong totals",
    )
    for key, n0 in (("full", n), ("rest", a["awake"])):
        base = run["loss"]["original"]
        if key == "full":
            base = min(base, run["loss"]["inner"])
        ensure(
            run["loss"][key] - base <= 1 + (n0 - 1) * math.log2(WEIGHT / (WEIGHT - 2)) + 1e-9,
            "broken bound",
        )


def audit(doc, house, folder=None, *, replay=False):
    r = doc["result"]
    ensure(
        doc["schema"] == "tfcd.rest.eval.v1"
        and doc["sources"] == sources()
        and doc["city"] == city_source.SHA
        and doc["house"] == household_source.SOURCE
        and doc["electric"]
        == house["files"]["electric.bin"]
        == digest(analogy_eval.ROOT / "src/tfcd/data/electric.bin")
        and set(doc["files"]) == {"city.bin", "decisions.xz"}
        and set(r) == set(TRIALS),
        "different source",
    )
    stats = doc["quality"]
    ensure(
        stats["rows"] == sum(stats["distribution"].values()) > 0
        and 0 <= stats["invalid"] <= stats["distribution"]["8"]
        and 0 <= stats["gaps"] < stats["rows"],
        "corrupt city data",
    )
    for key, entry in r.items():
        for block in ("first", "total"):
            validate(entry[block])
        out = entry["total"]
        total = out["n"]
        a = out["actions"]
        fast = Rest.read(entry["last"])
        slow = Rest.read(entry["full"])
        ensure(
            entry["name"] == key
            and fast.economy
            and not slow.economy
            and entry["count"] == total + entry["starts"]
            and entry["first"]["n"] == min(total, 256)
            and out["final"] == fast.outer
            and slow.local.rows == fast.local.rows
            and fast.memory.pack() == slow.memory.pack()
            and entry["switches"] == a["retire"] + a["expiry"] + a["alarm"]
            and entry["switches"] <= entry["reopened"] <= entry["switches"] + total // 257,
            "inconsistent switching",
        )
    for k, field in zip(("first", "total"), ("first_256", "all"), strict=True):
        before = house["result"]["statistics"][field]
        after = r["motion_house"][k]
        for x, y in zip(METHODS[:4], analogy_eval.NAMES[:4], strict=True):
            ensure(
                after["correct"][x] == before["correct"][y] and after["loss"][x] == before["loss"][y],
                "original baseline changed",
            )
    ensure(
        r["motion_house"]["sequence"] == house["result"]["sequence"]
        and r["motion_city"]["sequence"] == r["house_city"]["sequence"],
        "changed chronology",
    )
    if folder:
        ensure(
            doc == json.loads((folder / "report.json").read_bytes())
            and all(digest(folder / k) == v for k, v in doc["files"].items()),
            "raw archive changed",
        )
        if replay:
            tape = zlib.decompress((folder / "city.bin").read_bytes())
            original = zlib.decompress((analogy_eval.ROOT / "src/tfcd/data/electric.bin").read_bytes())
            ensure(Counter(map(str, tape)) == stats["distribution"], "different city series")
            with lzma.open(folder / "decisions.xz", "rb") as f:
                for k, data, src in inputs(tape, original):
                    ensure(measure(k, data, src, stream=f, verify=True) == r[k], "different switching")
                ensure(next(f, None) is None, "trailing events")


def run(city, house, out, verify):
    before = sources()
    out.mkdir(mode=0o700)
    tape, stats, replay = city_source.load(city)
    ensure(list(changes(tape)) == replay, "different city changes")
    home, _, _, _ = household_source.source(house, verify=False)
    path = analogy_eval.ROOT / "src/tfcd/data/electric.bin"
    ensure(zlib.decompress(path.read_bytes()) == home, "different home data")
    print(stats, flush=True)
    (out / "city.bin").write_bytes(zlib.compress(tape, 9))
    tests = {}
    with lzma.open(out / "decisions.xz", "xb", preset=1) as f:
        for key, data, source in inputs(tape, home):
            outcome = measure(key, data, source, record=f, verify=verify)
            tests[key] = outcome
            for label in ("first", "total"):
                s = outcome[label]
                print(
                    key,
                    label,
                    s["n"],
                    [round(s["loss"][k] / s["n"], 7) for k in METHODS],
                    [s["correct"][k] for k in METHODS],
                    s["actions"],
                    flush=True,
                )
    doc = dict(
        schema="tfcd.rest.eval.v1",
        sources=before,
        city=city_source.SHA,
        house=household_source.SOURCE,
        electric=digest(path),
        quality=stats,
        result=tests,
        files={k: digest(out / k) for k in ("decisions.xz", "city.bin")},
    )
    write(out / "report.json", doc)
    audit(doc, json.loads((analogy_eval.ROOT / "research/evidence/analogy-1.json").read_bytes()), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("city", type=Path)
    p.add_argument("house", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.city, a.house, a.folder, a.verify)
