"""Regenerate the traces through split C calls, then verify every edge and factorial sum."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import build, sources
from check_capacity import recover
from check_context_lock import ROOT, bank, check, sample, validate
from check_expiry import Host

from tfcd.artifacts import digest, fixture
from tfcd.session import native

DRAW = {"real": 20000, "margin": 20000, "repeat": 25122508, "fresh1": 25122678, "fresh2": 25122679}
MASKS = ("base", "R", "D", "RD", "F", "RF", "DF", "RDF", "gap", "scale", "still")
SLOTS = {"24": 8, "64": 3}
SIZES = {s + "-" + m: n for s, n in SLOTS.items() for m in MASKS}
CONTROL = {"24-base": "native", "64-base": "original64", "knn48": "knn48", "knn64": "knn64"}


def reconstruct(width, rule):
    actor, control = sources(CONTROL[width + "-base"])
    if rule == "base":
        return actor, control
    start = actor.index("            if best <= 0.2 &&")
    end = actor.index("            self.context = pick;", start) + len("            self.context = pick;")
    guard = {
        "R": "reward",
        "D": "(!reward && 0.5 * (self.last_votes[a] - self.last_votes[1 - a]) <= 0.2)",
        "F": "(self.count == " + str(SLOTS[width]) + " && best <= 0.2)",
        "gap": "!reward && self.last_votes[a] - self.last_votes[1 - a] <= 0.2",
        "scale": "!reward && self.last_votes[a] <= 0.4",
        "still": "true",
    }
    condition = guard[rule] if rule in guard else " || ".join(guard[c] for c in rule)
    body = "\n".join("    " + line for line in actor[start:end].splitlines())
    return actor[:start] + "            if !(" + condition + ") {\n" + body + "\n            }" + actor[
        end:
    ], control


def replay(lib, model, inputs, y, logged, restore):
    x, q = inputs
    host = Host(lib, model, x, y)
    replica = None
    last = None
    for t in range(681):
        if restore and t == 128:
            replica = Host(lib, model, x, y, state=host.state())
        tick = 1 + t * 1000000
        result = 2 if t == 0 else int(last == host.y[t - 1])
        data = []
        for instance in (host, replica) if replica else (host,):
            ch, ac, te = instance.addr
            packed = instance.model.ctypes.data
            address = instance.x.ctypes.data + 32 * (t % 680)
            f = instance.frame
            check(
                lib.tfcd_begin(ch, ac, packed, address, t, 1 << 63, tick, tick, result, 8000000, 1, f)
                == 0,
                "begin",
            )
            check(lib.tfcd_seal(ac, tick + 10, 8000000, 1, f) == 0, "seal")
            ok = lib.tfcd_microstep(ch, te, packed, 1, 1 << 63, 0, instance.record)
            check(ok == int(t > 0), "feedback")
            if ok:
                check(lib.tfcd_submit(ch, te, 1) == 0, "submit")
            data.append(bytes(f) + bytes(instance.record))
        if replica:
            check(data[0] == data[1], "restored records")
        f = host.frame
        if t < 680:
            check(
                all(
                    f[idx] == int(logged[field][t])
                    for idx, field in [(5, "context"), (10, "local"), (11, "action"), (12, "safe")]
                ),
                "split call",
            )
        last = f[11]
    before = host.state()
    if replica:
        check(replica.state() == before, "restart state")
    check(host.frame[5] == logged["final"], "last context")
    arr = np.ascontiguousarray(q, dtype="<f8")
    observed = "".join(
        str(
            lib.tfcd_recall(host.addr[1], host.model.ctypes.data, arr.ctypes.data + 32 * i, host.frame[5])
        )
        for i in range(680)
    )
    check(observed == logged["hold"] and before == host.state(), "holdout")


def edge(old, new, truth, cause, slots):
    check(len(old["context"]) == len(new["context"]) == len(truth), "trace lengths")
    for t, (left, right) in enumerate(zip(old["context"], new["context"], strict=True)):
        if left == right:
            check(old["action"][t] == new["action"][t], "decision before divergence")
            continue
        check(t > 0 and old["context"][t - 1] == right, "moved despite veto")
        if cause == "F":
            check(max(map(int, new["context"][:t])) == slots - 1, "slots")
        if cause == "R":
            check(old["action"][t - 1] == truth[t - 1], "success")
        if cause in ("D", "scale", "gap"):
            check(old["action"][t - 1] != truth[t - 1], "failure")
        return t
    return -1


def factorial(table, size):
    prefix = size + "-"
    credit = {}
    for j, key in enumerate("RDF"):
        deltas = []
        for a in range(8):
            b = a | (1 << j)
            if a != b:
                deltas.append(table[prefix + MASKS[b]][0] - table[prefix + MASKS[a]][0])
        w, x, y, z = deltas
        credit[key] = [min(deltas), max(deltas), 2 * (w + z) + x + y]
    check(
        sum(v[2] for v in credit.values()) == 6 * (table[prefix + "RDF"][0] - table[prefix + "base"][0]),
        "sum",
    )
    return credit


def verify_row(row, samples, saved, libs, model, delays):
    tag = row["track"] + "/" + row["world"]
    i = row["index"]
    counts = validate(row, samples, {}, capacities=SIZES)
    traces = row["paths"]
    if tag in saved["cells"]:
        old = saved["cells"][tag]["scores"][i]
        for arm, past in CONTROL.items():
            check(
                all(counts[arm][k] == old[past][k] for k in counts[arm] if k != "f1"), "baseline scores"
            )
    y = row["truth"]
    result = {}
    for name, c in counts.items():
        v = traces[name]
        wins = 0
        if name in SIZES:
            replay(libs[name], model, (samples[0][0], samples[1][0]), y, v, i == 0)
            moves = [t for t in range(679) if v["context"][t] != v["context"][t + 1]]
            wins = sum(v["action"][t] == y[t] for t in moves)
            if name.endswith("-still"):
                check(not moves and v["final"] == 0, "switch")
            if "R" in name:
                check(wins == 0, "success veto")
        if row["track"] == "founders":
            for a, b in ((160, 300), (300, 420), (420, 560), (560, 680)):
                delays[name].append(recover(v["action"][a:b], y[a:b]))
        result[name] = [
            c["correct"],
            c["first20"],
            c["rest"],
            c["holdout"],
            wins,
            c.get("switches", 0) - wins,
        ]
    changes = {}
    for width, slots in SLOTS.items():
        for m in MASKS[1:]:
            b = width + "-" + m
            for key in (m,) if m in ("gap", "scale", "still") else m:
                a = width + "-" + (m.replace(key, "") or "base")
                changes[a + ">" + b] = edge(traces[a], traces[b], y, key, slots)
        factorial(result, width)
    return result, changes


def verify(har, folder, report):
    proof = json.loads(report.read_bytes())
    prior = ROOT / "research/evidence/capacity.json"
    saved = json.loads(prior.read_bytes())
    plan = digest(ROOT / "research/SWITCH_CAUSE_PROTOCOL.md")
    check(
        digest(har) == saved["har"] and proof["protocol"] == plan and proof["prior"] == digest(prior),
        "sources",
    )
    metadata = json.loads((folder / "variants.json").read_bytes())
    trace = folder / "switches.gz"
    pool = bank(har)
    models, raw, _ = fixture()
    delays = {k: [] for k in (*SIZES, "knn48", "knn64")}
    cells = {}
    with TemporaryDirectory() as tmp, gzip.open(trace, "rt") as stream:
        libs = {}
        stamps = {}
        for name in SIZES:
            here = Path(tmp) / name
            libs[name] = native(build(here, *reconstruct(*name.split("-"))))
            stamps[name] = {k: digest(here / "src" / (k + ".rs")) for k in ("actor", "control")}
        check(
            metadata
            == dict(
                protocol=plan,
                prior=digest(prior),
                source=stamps,
                ledger=digest(trace),
                har=saved["har"],
                draws={k: v for k, v in DRAW.items() if k.startswith("fresh")},
            ),
            "trace",
        )
        for task in ("real", "repeat", "fresh1", "fresh2", "margin", "founders"):
            for w in ("reversing", "fixed"):
                if task == "founders" and w == "fixed":
                    continue
                tag = task + "/" + w
                print(tag, flush=True)
                series = []
                moves = {}
                for i in range(20):
                    r = json.loads(next(stream))
                    check((r["track"], r["world"], r["index"]) == (task, w, i), "coverage")
                    if task == "founders":
                        pairs = [
                            (z, (z[:, 1] > z[:, 0]).astype(int)) for z in (raw[i], raw[(i + 10) % 20])
                        ]
                    else:
                        pairs = sample(pool, raw, i, task != "margin", draw=DRAW[task])
                    scores, logs = verify_row(r, pairs, saved, libs, models[i], delays)
                    series.append(scores)
                    for name, t in logs.items():
                        moves.setdefault(name, []).append(t)
                totals = {a: np.sum([trial[a] for trial in series], axis=0).tolist() for a in delays}
                cells[tag] = dict(
                    rows=series,
                    moves=moves,
                    totals=totals,
                    contributions={s: factorial(totals, s) for s in SLOTS},
                )
        check(stream.read() == "", "tail")
    tests = {}
    passed = []
    for name in SIZES:
        h = m = 0
        for key, data in cells.items():
            scores = data["totals"]
            if key.startswith("margin/"):
                m += scores[name][0] >= scores["24-base"][0]
            elif not key.startswith("founders/"):
                h += scores[name][0] >= scores["knn48"][0]
        n = cells["founders/reversing"]["totals"][name][0]
        speed = sum((d or 681) <= 42 for d in delays[name])
        tests[name] = [h, m, n, speed]
        if h + m == 10 and n * 100 >= 98 * 12400 and speed == 80:
            passed.append(name)
    check(
        proof
        == dict(
            schema="tfcd.switch-cause.v1",
            protocol=plan,
            prior=digest(prior),
            trace=metadata,
            fields=["correct", "first20", "rest", "holdout", "after_win", "after_loss"],
            cells=cells,
            times=delays,
            checks=tests,
            passed=passed,
        ),
        "recomputed values",
    )
    print("Verified 4,840 native histories, 6,600 paired edges, gates and six-order effects.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("har", "folder", "report"):
        cli.add_argument(item, type=Path)
    verify(**vars(cli.parse_args()))
