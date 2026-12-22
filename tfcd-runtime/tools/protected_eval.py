"""Counterfactual batch revisions from the same restored parent. No held-out selection."""

import argparse
import base64
import hashlib
import itertools
import json
from pathlib import Path

import dormant_eval as sensor
import lineage_eval as history
import numpy as np
import wrist_clock_eval as timed

from tfcd.artifacts import digest
from tfcd.dormant import PROFILES, groups
from tfcd.journal import initialize, journal
from tfcd.lineage import Lineage, publish
from tfcd.protected import Evaluation, Response
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/PROTECTED_PROTOCOL.md"
MODES = ("raw", "projected", "guarded")


def corruptions(k):
    yield "natural"
    yield "rotate"
    yield "random"
    yield "partial"
    for a, b in itertools.combinations(range(k), 2):
        yield f"{a}-{b}"


def alter(y, kind, k, seed):
    y = y.astype(np.int64)
    if kind == "natural":
        return y
    if kind == "rotate":
        return (y + 1) % k
    if kind in ("partial", "random"):
        rng = np.random.default_rng(seed)
        other = rng.integers(0, k, len(y))
        return other if kind == "random" else np.where(rng.integers(0, 4, len(y)) == 0, other, y)
    a, b = map(int, kind.split("-"))
    return np.where(y == a, b, np.where(y == b, a, y))


def seed(name, index, role):
    return 255167 + PROFILES.index(name) * 100 + index * 10 + role


def plan(root, name, cohorts):
    directory = root / name
    directory.mkdir(mode=0o700)
    path = directory / "journal"
    initialize(path)
    stages = []
    trials = []
    for index, (practice, review) in enumerate(cohorts):
        with journal(path, min_generation=index) as owner:
            if index == 0:
                publish(owner, name, practice, review)
                trials.append({})
            else:
                previous = Lineage.load(owner.current, name)
                work = Evaluation(previous, practice, review)
                stage, normal = work.transition()
                options = {}
                for scenario in corruptions(groups(name)):
                    if scenario == "natural":
                        decision = normal
                    else:
                        inputs = [
                            alter(batch.labels, scenario, groups(name), seed(name, index, j))
                            for j, batch in enumerate((practice, review))
                        ]
                        decision = work.decide(*inputs)
                    options[scenario] = decision
                trials.append(options)
                owner.publish(stage.clock, stage.pack())
        with journal(path, min_generation=index + 1) as owner:
            restored = Lineage.load(owner.current, name)
            payload = restored.pack()
            ensure(payload == owner.current.data, "changed after restart")
            if index:
                ensure(payload == stage.pack(), "recovery mismatch")
                if normal.best():
                    reverted = restored.rollback()
                    ensure(reverted.current.encode() == stages[-1].current.encode(), "revert mismatch")
                else:
                    ensure(
                        restored.current.encode() == stages[-1].current.encode(), "rejected data leaked"
                    )
            (directory / f"{index}.mem").write_bytes(payload)
            stages.append(restored)
        print("frozen", name, index, len(trials[-1]), len(payload), flush=True)
    return stages, trials


def report(stages, trials, test):
    x, y, _ = test
    rows = []
    for index, (state, study) in enumerate(zip(stages, trials, strict=True)):
        model = state.current.model
        record = state.pack()
        row = dict(
            receipt=hashlib.sha256(record).hexdigest(),
            size=len(record),
            model=history.signature(model),
            final=sensor.assess(model, x, y),
            cases={},
        )
        if index:
            observation = Response.observe(stages[index - 1].current.model, x)
            for scenario, result in study.items():
                outcomes = {}
                for mode in MODES:
                    version = result.best(mode)
                    if version is not None:
                        key = ("r" if mode == "raw" else "p") + str(version.quarter)
                        if key not in outcomes:
                            pred = observation.predict(version.weights)
                            outcomes[key] = dict(
                                correct=int((pred == y).sum()), outputs=sensor.codes(pred)
                            )
                row["cases"][scenario] = dict(decision=result.summary(), outcomes=outcomes)
        rows.append(row)
    return rows


def summarize(rows):
    summary = {}
    for i, row in enumerate(rows[1:], 1):
        prior = rows[i - 1]["final"]["hits"]
        for scenario, case in row["cases"].items():
            group = "pairs" if "-" in scenario else scenario
            by = summary.setdefault(
                group, dict(n=0, aligned=0, policies={name: [0, 0, 0] for name in MODES})
            )
            by["n"] += 1
            by["aligned"] += int(case["decision"]["aligned"])
            for mode, q in case["decision"]["choices"].items():
                if q:
                    key = ("r" if mode == "raw" else "p") + str(q)
                    hits = case["outcomes"][key]["correct"]
                    idx = 0 if hits > prior else 1 if hits == prior else 2
                    by["policies"][mode][idx] += 1
    return summary


def recheck_decision(doc, k):
    def table(key):
        m = np.array(doc[key])
        ensure(
            m.shape == (k, k) and m.dtype.kind in "iu" and m.min() >= 0 and m.sum(1).min() > 0,
            "confusion shape",
        )
        return m

    a, b = table("forward"), table("backward")
    pop, past = a.sum(1).tolist(), b.sum(1).tolist()
    ensure(
        doc["strategy"] == "protected"
        and a.diagonal().tolist() == doc["before"]
        and pop == doc["population"]
        and past == doc["review"],
        "different evaluation groups",
    )

    def conflict(m, i, j):
        return (
            (int(m[i, j]) - int(m[i, i])) / int(m[i].sum())
            + (int(m[j, i]) - int(m[j, j])) / int(m[j].sum())
        ) > 0.400000000001

    aligns = all(m.trace() * k > m.sum() for m in (a, b)) and not any(
        conflict(a, i, j) and conflict(b, i, j) for i, j in itertools.combinations(range(k), 2)
    )
    ensure(bool(aligns) == doc["aligned"], "different naming guard")

    def validate(h, s):
        ensure(
            len(h) == k and all(type(u) is int and 0 <= u <= n for u, n in zip(h, s, strict=True)),
            "inconsistent counts",
        )

    valid = {}
    validate(doc["prior"], past)
    for mode in ("raw", "projected"):
        best = (0, 0)
        ensure(len(doc[mode]) == 4, "wrong grid")
        for j, entry in enumerate(doc[mode], 1):
            q, hits, old, lost, missed, approved = entry
            validate(hits, pop)
            validate(old, past)
            ensure(
                q == j
                and type(lost) is int
                and 0 <= lost <= 11 * k
                and type(missed) is int
                and sum(max(0, u - v) for u, v in zip(doc["prior"], old, strict=True))
                <= missed
                <= sum(doc["prior"]),
                "changed retention",
            )
            fresh = (sum(hits) - sum(doc["before"])) * 200 >= sum(pop)
            retains = sum(old) >= sum(doc["prior"])
            for x, y, n in zip(hits, doc["before"], pop, strict=True):
                fresh &= (y - x) * 20 <= n
            for x, y, n in zip(old, doc["prior"], past, strict=True):
                retains &= (y - x) * 20 <= n
            allow = fresh and retains and (mode == "raw" or lost + missed == 0)
            ensure(allow == approved, "incorrect threshold")
            if allow and sum(hits) > best[0]:
                best = (sum(hits), q)
        valid[mode] = best[1]
    valid["guarded"] = valid["projected"] if aligns else 0
    ensure(doc["choices"] == valid and doc["accepted"] == bool(valid["guarded"]), "wrong selection")


def audit(doc, prior, watch, root=None):
    ensure(
        doc["schema"] == "tfcd.protected.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["sources"] == prior["sources"]
        and doc["physical_authority"] is False,
        "incompatible guarded revision",
    )
    ensure(set(doc["profiles"]) == set(PROFILES), "missing sensor")
    for profile, case in doc["profiles"].items():
        reference = watch["lineage"] if profile == "watch-time" else prior["profiles"][profile]
        k = groups(profile)
        y = np.frombuffer(base64.b64decode(reference["labels"], validate=True), dtype=np.uint8).astype(
            np.int64
        )
        rows = case["rows"]
        ensure(
            len(rows) == len(reference["regular"])
            and rows[0]["final"] == reference["regular"][0]["accepted"]
            and rows[0]["model"] == reference["regular"][0]["model"]
            and not rows[0]["cases"],
            "different first batch",
        )
        parent = None
        for i, row in enumerate(rows):
            final = row["final"]
            guesses = sensor.read_codes(final["predictions"], len(y), k)
            ensure(
                final["hits"] == int((guesses == y).sum())
                and sensor.matrix(y, guesses, k).tolist() == final["confusion"],
                "wrong test counts",
            )
            ensure(
                row["size"] <= 262144
                and all(len(bytes.fromhex(row[key])) == 32 for key in ("model", "receipt")),
                "journal budget",
            )
            if i:
                cases = row["cases"]
                ensure(set(cases) == set(corruptions(k)), "incomplete faults")
                normal = cases["natural"]["decision"]
                ensure(
                    normal["population"] == reference["regular"][i]["review"]["support"],
                    "new review groups",
                )
                for code, item in cases.items():
                    dec = item["decision"]
                    recheck_decision(dec, k)
                    ensure(
                        dec["prior"] == normal["prior"]
                        and dec["review"] == normal["review"]
                        and sum(dec["population"]) == sum(normal["population"]),
                        "different parents",
                    )
                    if code not in ("random", "partial"):
                        matrix = np.asarray(normal["forward"])
                        perm = alter(np.arange(k), code, k, 0)
                        ensure(dec["forward"] == matrix[np.argsort(perm)].tolist(), "wrong fault")
                    keys = {("r" if m == "raw" else "p") + str(q) for m, q in dec["choices"].items() if q}
                    ensure(set(item["outcomes"]) == keys, "missing promoted forecast")
                    for score in item["outcomes"].values():
                        v = sensor.read_codes(score["outputs"], len(y), k)
                        ensure(int((v == y).sum()) == score["correct"], "wrong assessment")
                if normal["accepted"]:
                    key = "p" + str(normal["choices"]["guarded"])
                    ensure(
                        cases["natural"]["outcomes"][key]["outputs"] == final["predictions"],
                        "different promoted forecast",
                    )
                else:
                    ensure(
                        row["model"] == rows[i - 1]["model"] and final == rows[i - 1]["final"],
                        "rejected change reached live circuit",
                    )
            if root:
                raw = (root / profile / f"{i}.mem").read_bytes()
                value = Lineage.restore(raw, profile)
                ensure(
                    digest(root / profile / f"{i}.mem") == row["receipt"]
                    and len(raw) == row["size"]
                    and value.clock == i + 1
                    and history.signature(value.current.model) == row["model"],
                    "changed revision",
                )
                if parent is not None:
                    if normal["accepted"]:
                        ensure(
                            value.rollback().current.encode() == parent.current.encode(), "missing revert"
                        )
                        for field in ("mean", "scale", "routes", "columns", "slots"):
                            ensure(
                                np.array_equal(
                                    getattr(parent.current.model, field),
                                    getattr(value.current.model, field),
                                ),
                                "nonlinear circuit changed",
                            )
                    else:
                        ensure(
                            value.current.encode() == parent.current.encode(),
                            "rejected memory contaminated",
                        )
                parent = value
        ensure(case["counts"] == summarize(rows), "revision totals")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--prior", type=Path, default=PROTOCOL.parent / "evidence/lineage.json")
    p.add_argument("--timed", type=Path, default=PROTOCOL.parent / "evidence/wrist-clock.json")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    prior, watch = (json.loads(f.read_bytes()) for f in (args.prior, args.timed))
    args.output.mkdir(mode=0o700)
    doc = dict(
        schema="tfcd.protected.v1",
        physical_authority=False,
        protocol=digest(PROTOCOL),
        sources=prior["sources"],
        profiles={},
    )
    jobs = {}
    for name in PROFILES:
        if name == "watch-time":
            parts, _ = timed.data(args.data / "wisdm-uci.zip")
            batches = timed.cohort_data(parts)
            test = parts[-1][0], parts[-1][3], None
        else:
            batches, test = history.split(args.data, name)
        states, decisions = plan(args.output, name, batches)
        jobs[name] = states, decisions, test
    for name, job in jobs.items():
        rows = report(*job)
        stats = summarize(rows)
        doc["profiles"][name] = dict(rows=rows, counts=stats)
        print(name, [row["final"]["hits"] for row in rows], stats["natural"], stats["pairs"], flush=True)
    audit(doc, prior, watch, args.output)
    with (args.output / "protected.json").open("x", encoding="utf-8") as f:
        print(json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)
