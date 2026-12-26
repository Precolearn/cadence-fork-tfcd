"""Use the sealed state and a second controller build to audit all quiet-history controls."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import sources
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_expiry import Host
from check_impulse_limit import FIELDS, MATCH, compare, inspect, nearest64, verify_trajectory
from check_live_proposal import comparators, dataset
from check_surprise import previous_state
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import native

FAMILIES = list("ANVBMU")
TEST = [2027012801, 2027012901, 2027013001, 2027013101]
FULL = ["correct", "switch", "only_slow", "vote_change", "lower_fast", "vs_A", "answers", "contexts"]


def unobserved(folder, name):
    src, ctrl = sources("dual64")
    # Rebuild by editing the two expressions from the feedback function.
    contrast = "(self.slow - (3.0/65.0)*self.fast)"
    predicate = {"A": "self.slow < 0.03", "N": "self.slow < 0.03", "U": "self.slow < 0.1068"}.get(
        name, contrast + " < 0.03"
    )
    low = {"B": predicate, "U": predicate, "M": contrast + " >= 0.03"}.get(name)
    cut = "1.1" if low is None else f"(if {low} {{1.01}} else {{1.1}})"
    gate = "self.fast >= " + cut if name == "N" else "self.slow < 0.03 || self.fast >= " + cut
    start, body = src.split("let limit = if self.slow < 0.03", 1)
    keep, finish = body.split("if wrong && (self.slow < 0.03 || self.fast >= 1.1)", 1)
    actor = start + "let limit = if " + predicate + keep + "if wrong && (" + gate + ")" + finish
    return build(folder / name, actor, ctrl)


def conditions(key, score, f, s):
    b = s - (3 / 65) * f
    if key in ("A", "N"):
        weak = s < 0.03
    elif key == "U":
        weak = s < 0.1068
    else:
        weak = b < 0.03
    threshold = (
        (1.01 if weak else 1.1) if key in ("U", "B") else (1.01 if key == "M" and not weak else 1.1)
    )
    bad = score > (0.2 if weak else 1.0)
    slow = key != "N" and s < 0.03
    reference = score > (0.2 if s < 0.03 else 1.0)
    return [
        bad and (f >= threshold or slow),
        bad and slow and f < threshold,
        bad != reference,
        bad and not slow and threshold <= f < 1.1,
    ]


def series(module, key, m, x, y, h, trace):
    v = Host(module, m, x, y)
    previous = None
    states = []
    decisions = []
    values = []
    for t in range(681):
        trace.update(v.next(t, previous, "timely"))
        states.append(v.frame[5])
        if t < 680:
            previous = v.frame[11]
            check(h[t] == v.frame[10], "home")
            decisions.append(previous)
            if t:
                votes, f, s = previous_state(v.state(), "dual64", x[t], t, previous)
                diff = votes[previous] * (1 if previous != y[t] else -1)
                values.append(conditions(key, diff, f, s))
            else:
                values.append([False] * 4)
    trace.update(hashlib.sha256(v.state()).digest())
    check(np.array_equal(np.diff(states) != 0, np.asarray(values)[:, 0]), "wire switch")
    return np.asarray(decisions), np.asarray(states), np.sum(values, axis=0).tolist()


def verify_immediate(har, libraries, report):
    samples = read(har)[0]
    models, raw, _ = fixture()
    libs = {name: native(lib) for name, lib in libraries.items()}
    output = {}
    for start in [20200, 2027012201, 2027012301, 2027012401, *TEST]:
        for world in ("fixed", "reversing"):
            rows = []
            stamp = hashlib.sha256()
            name = f"{start}/{world}"
            for i, m in enumerate(models):
                x, y, _ = dataset(samples, raw, i, start, "real", world)
                h, k = comparators(x, y)
                k64 = nearest64(x, y)
                row = [k, int((k64 == y[60:]).sum()), int((h[60:] == y[60:]).sum())]
                streams = {}
                for key, lib in libs.items():
                    act, ctx, stats = series(lib, key, m, x, y, h, stamp)
                    correct = int((act[60:] == y[60:]).sum())
                    streams[key] = (act, ctx, correct)
                    z, c, b = streams["A"]
                    row.append(
                        [correct, *stats, correct - b, int((act != z).sum()), int((ctx != c).sum())]
                    )
                check(row == report[name]["rows"][i], name + str(i))
                rows.append(row)
            methods = {
                k: list(map(sum, zip(*(r[j + 3][:8] for r in rows), strict=True)))
                for j, k in enumerate(FAMILIES)
            }
            output[name] = dict(
                rows=rows,
                trace=stamp.hexdigest(),
                baselines=list(map(sum, zip(*(r[:3] for r in rows), strict=True))),
                methods=methods,
            )
            check(output[name] == report[name], name)
            print(name, flush=True)
    return output


def decision(full, panels):
    rows = {}
    for k in FAMILIES:
        counts = [0, 0]
        for name, v in full.items():
            slot = int(int(name.split("/")[0]) in TEST)
            counts[slot] += int(v["methods"][k][0] >= v["baselines"][0])
        ok = sum(int(v["passed"]) for name, v in panels.items() if name.startswith(k + "/"))
        rows[k] = [*counts, ok, counts == [8, 8] and ok == 4]
    contrast = {}
    for k in ("M", "V"):
        diffs = [sum(r[6][0] - r[FAMILIES.index(k) + 3][0] for r in p["rows"]) for p in full.values()]
        valid = True
        for phase in range(4):
            c, d = [panels[f"{arm}/{phase}"] for arm in ("B", k)]
            if any(c[key] < d[key] for key in ["robust", "sustained"]):
                valid = False

            def worst(r):
                return r["clean"][4] - r["loss"]

            if any(worst(a) < worst(b) for a, b in zip(c["rows"], d["rows"], strict=True)):
                valid = False
        contrast[k] = [min(diffs), max(diffs), valid]
    claim = rows["B"][-1] and all(ok and a >= 0 and b > 0 for a, b, ok in contrast.values())
    return dict(panels=rows, versus=contrast, claim=claim)


def verify(har, folder, result, workers):
    check(1 <= workers <= 8, "workers")
    tape = json.loads((folder / "history.json").read_bytes())
    models, x, y = fixture()
    trace = hashlib.sha256()
    panels = {}
    paired = {}
    previous = {}
    sizes = {}
    count = 0
    with TemporaryDirectory() as out:
        libs = {key: unobserved(Path(out), key) for key in FAMILIES}
        full = verify_immediate(har, libs, result["full"])
        with (
            gzip.open(folder / "history.gz", "rb") as stream,
            ProcessPoolExecutor(max_workers=workers) as pool,
        ):
            for key in FAMILIES:
                for phase in range(4):
                    label = f"{key}/{phase}"
                    sizes[label] = []
                    rows = []
                    comparisons = []
                    jobs = []
                    for i in range(20):
                        first = stream.read(850)
                        n = np.unpackbits(np.frombuffer(first[85:170], "u1")).sum()
                        raw = first + stream.read(850 * int(n))
                        sizes[label].append(int(n))
                        trace.update(raw)
                        hold = x[(i + 10) % 20]
                        target = (hold[:, 1] > hold[:, 0]).astype(int)
                        row, group, tests = inspect(raw, i, phase, y[i], target)
                        check(row == result["delayed"][label]["rows"][i], label + str(i))
                        rows.append(row)
                        for block, bad in tests:
                            jobs.append(
                                pool.submit(
                                    verify_trajectory,
                                    ("dual64", libs[key], models[i], x[i], hold, block, bad),
                                )
                            )
                        if key == "A":
                            previous[phase, i] = group
                        else:
                            comparisons.append(compare(previous[phase, i], group))
                    count += sum(j.result() for j in jobs)
                    if comparisons:
                        paired[label] = list(map(sum, zip(*comparisons, strict=True)))
                    totals = {}
                    for k in ("fault", "clean"):
                        totals[k] = list(map(sum, zip(*(r[k] for r in rows), strict=True)))
                    for k in ("robust", "sustained", "slowest", "never", "loss", "failed"):
                        func = max if k in ("slowest", "loss") else sum
                        totals[k] = func(r[k] for r in rows)
                    panels[label] = dict(
                        **totals,
                        passed=all(r["sustained"] == 4 and r["loss"] == 0 for r in rows),
                        rows=rows,
                    )
                    check(panels[label] == result["delayed"][label], label)
                    print(label, count, flush=True)
            check(not stream.read(1) and len(previous) == 80 and count == 960, "completion")
    protocol = digest(ROOT / "research/QUIET_HISTORY_PROTOCOL.md")
    parent = digest(ROOT / "research/evidence/impulse-limit.json")
    check(
        tape
        == dict(
            schema="tfcd.quiet-tape.v1",
            protocol=protocol,
            parent=parent,
            driver=digest(ROOT / "tools/impulse_limit.c"),
            trace=trace.hexdigest(),
            archive=digest(folder / "history.gz"),
            counts=sizes,
        ),
        "tape",
    )
    gates = decision(full, panels)
    check(
        result
        == dict(
            schema="tfcd.quiet-history.v1",
            protocol=protocol,
            parent=parent,
            har=digest(har),
            tape=tape,
            fields=FIELDS[:8] + ["probe_A_" + k for k in FIELDS[8:]],
            fresh=TEST,
            direct=FULL,
            pairs=MATCH,
            order=FAMILIES,
            delayed=panels,
            matched=paired,
            full=full,
            gates=gates,
        ),
        "report",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.har, opt.folder, json.loads(opt.report.read_bytes()), opt.workers)
    print(
        "Verified sealed checkpoint controls, adaptive schedules and 960 independent delayed API replays."
    )
