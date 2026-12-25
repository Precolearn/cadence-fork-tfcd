"""Read the archive as CSV and independently reconstruct both phone cohorts and their decisions."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import check_calibration
import check_handset
import check_locality
import check_projected_route
import check_witness_route
import numpy as np
import validity_inputs as inputs
from check_handset import SOURCE
from check_reference import history_neighbors, replay
from check_return import independent, totals
from check_scope import grade
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PLAN = "52817035707bf1fdc198316c9e00a4f3f8165246a157fd59d88f82e60e3ea7d8"
COVERAGE = dict(handset=5544, calibration=8064, locality=3696, projection=4368)
COVERAGE["witness-route"] = 10752


def decoded(content, number):
    for row in csv.reader(io.StringIO(content.decode("ascii"))):
        if not row:
            continue
        require(len(row) == 6 and int(row[0]) == number, "person")
        yield (row[1], int(row[2]), *(float(x.rstrip().rstrip(";")) for x in row[3:]))


def scan(z, device):
    seen = {}
    pair = {}
    windows = []
    p = []
    y = []
    retain = []
    for person in range(1600, 1651):
        raw = z.read(f"wisdm-dataset/raw/{device}/accel/data_{person}_accel_{device}.txt")
        rows = list(decoded(raw, person))
        require(bool(rows), "recording")
        split = len(rows) // 2
        double = rows[:split] == rows[split:]
        if double:
            pair[str(person)] = dict(
                lines=len(rows), posture=sum(item[0] in ("D", "E") for item in rows[:split])
            )
        start = len(y)
        for action, run in groupby(rows, key=lambda r: r[0]):
            if action not in ("D", "E"):
                continue
            section = []
            for _, time, x0, x1, x2 in run:
                section.append((time, x0, x1, x2))
                if len(section) != 50:
                    continue
                key = tuple(section)
                keep = key not in seen
                require(keep or (double and seen[key] == (person, action)), "unexpected repeated window")
                seen[key] = (person, action)
                windows.append([[a / 9.80665, b / 9.80665, c / 9.80665] for _, a, b, c in section])
                p.append(person)
                y.append(int(action == "E"))
                retain.append(keep)
                section = []
        k = len(y) - start
        m = k // 2 if double else k
        require(k > 0 and retain[start:] == [True] * m + [False] * (k - m), "repeated boundary")
    mask = np.asarray(retain)
    quality = dict(
        repeats=pair,
        raw=len(p),
        unique=len(seen),
        across=0,
        counts=[[y.count(j) for j in (0, 1)], np.bincount(np.asarray(y)[mask]).tolist()],
    )
    return (inputs.extract(windows), np.asarray(y), np.asarray(p), mask), quality


def read_archive(archive):
    require(sha(archive) == SOURCE, "WISDM")
    with ZipFile(archive) as top, ZipFile(io.BytesIO(top.read("wisdm-dataset.zip"))) as z:
        return {k: scan(z, k) for k in ("phone", "watch")}


def banks(rows):
    x, y, p, keep = rows
    held = p >= 1630
    require(keep[held].all(), "changed test population")
    for train in (~held, ~held & keep):
        yield inputs.fit(x[train], y[train] + 3, x[held], y[held] + 3, p[held])


def handset(p, rep, x, y):
    def random(j):
        return np.random.default_rng([25122526, 3, p, rep, j])

    if rep == 32:
        ids = sorted(i for t in (0, 1) for i in np.where(y == t)[0][:44].tolist())
    else:
        rng = random(0)
        ids = [i for t in (0, 1) for i in rng.choice(np.where(y == t)[0], 44, replace=False).tolist()]
        rng.shuffle(ids)
    gen = random(1)
    a, b = int(gen.integers(21, 35)), int(gen.integers(53, 71))
    noisy = random(2).uniform(size=88) < 0.1
    for k, truth, z, cuts in independent(a, b, y[ids], noisy, inputs.geometry(x[ids], 16)[-1]):
        yield (
            "ordered" if rep == 32 else "shuffled",
            dict(data="phone", cuts=[a, b], pick=ids, world=k, changes=cuts, truth=truth, reported=z),
        )


def scenarios(study, p, rep, x, y):
    if study == "handset":
        yield from handset(p, rep, x, y)
        return
    if study == "calibration":
        for order, start, ids, k, truth, z, cuts in check_calibration.samples(y, p, rep):
            yield (
                order + "/" + start,
                dict(
                    data="phone",
                    order=order,
                    start=start,
                    pick=ids,
                    world=k,
                    changes=cuts,
                    truth=truth.tolist(),
                    reported=z.tolist(),
                ),
            )
        return
    seed = {"projection": 25122583, "locality": 25122560, "witness-route": 25122540}[study]
    for arm, ids, a, b, bad in check_witness_route.draws(5, p, rep, y, seed=seed):
        points = x[ids]
        mask = inputs.geometry(points, 16)[-1]
        if study == "witness-route":
            worlds = independent(a, b, y[ids], bad, mask)
        elif arm in ("single", "survey"):
            worlds = check_locality.contexts(
                a, b, y[ids], bad, points, 16, mask, [seed, 5, p, rep], projection=study == "projection"
            )
        else:
            continue
        for k, truth, z, cuts in worlds:
            yield (
                "5/" + arm,
                dict(
                    data=5, arm=arm, pick=ids, cuts=[a, b], world=k, changes=cuts, truth=truth, reported=z
                ),
            )
            if arm == "single" and study != "witness-route":
                break


def crosscheck(name, row, fixed, model, points, cell):
    features = inputs.geometry(points, 16)
    inputs.verify_votes(row, features)
    replay(row, history_neighbors(points, 16), {})
    grade(row, cell if name in ("handset", "calibration") else {}, fixed)
    if name == "calibration":
        check_calibration.check(model, points, row, cell)
        return
    totals(row, model, points, cell if name == "handset" else {})
    if name == "handset":
        check_handset.extra(row, cell)
        return
    check_witness_route.audit(
        row, check_witness_route.neighbors(points, 16), cell if name == "witness-route" else {}
    )
    if name in ("locality", "projection"):
        check_locality.assess(row, points, cell if name == "locality" else {})
    if name == "projection":
        check_projected_route.assess(row, points, cell)


def track(name, r):
    pick = (
        r["scoped"]["action"]
        if name in ("calibration", "handset")
        else r[{"witness-route": "route", "locality": "region", "projection": "projection"}[name]]["pick"]
    )
    return list(
        zip(
            r["truth"],
            r["reported"],
            pick,
            r["local"],
            r["candidate"],
            r["scoped"]["flag"],
            r["native"],
            strict=True,
        )
    )


def accumulate(name, a, b, counts):
    require(a["pick"] == b["pick"] and len(a["pick"]) == len(set(a["pick"])) == 88, "same sample")
    stable = all(a[k] == b[k] for k in ("truth", "reported"))
    counts[0] += 1
    counts[20] += int(stable)
    for i, (left, right) in enumerate(zip(track(name, a), track(name, b), strict=True)):
        if i < 16:
            continue
        for j, values in enumerate((left, right)):
            y, _, choice, h, c, alarm, native = values
            require(all(v in (0, 1) for v in values), "nonbinary choice")
            counts[1 + j * 6] += int(choice == y)
            counts[2 + j * 6] += int(h == y)
            counts[3 + j * 6] += int(c == y)
            counts[4 + j * 6] += alarm
            counts[5 + j * 6] += int(choice != h)
            counts[6 + j * 6] += int(native == y)
            counts[21 + j] += int(stable and choice == y)
        for j, (old, new) in enumerate(zip(left, right, strict=True)):
            counts[13 + j] += int(old != new)


def screen(name, groups, result):
    if name == "handset":
        check_handset.decisions(result, groups["shuffled"])
    elif name == "calibration":
        check = {}
        for k in ("personal", "limited"):
            passed = {}
            for order in ("ordered", "shuffled"):
                part = groups[order + "/both"]
                fixed = part["fixed"][k]["steps"]
                rev = part["reverse"][k]
                passed[order] = 50 * fixed <= 24192 and min(rev["early"], rev["clear"]) >= 303
            check[k] = dict(orders=passed, passed=all(passed.values()))
        require(check == result, "warmup diagnostics")
    elif name == "witness-route":
        require(groups.keys() == result.keys(), "route arms")
        for key, cells in groups.items():
            check_witness_route.check_summary(cells, result[key])
    else:
        require(
            result
            == {"5/survey": check_locality.screen(groups["5/survey"], projection=name == "projection")},
            "regional screens",
        )


def verify_study(name, both, models, folder, records, report):
    path = ROOT / "research/evidence" / (name + ".json")
    old = json.loads(path.read_bytes())
    require(sha(path) == records["prior"], "historical record")
    copies = [hashlib.sha256(), hashlib.sha256()]
    groups = [{}, {}]
    histories = {}
    pairs = 0
    with gzip.open(folder / (name + ".jsonl.gz")) as f:
        for p in range(1630, 1651):
            model = models[(p - 1630) % 20]
            for rep in range(33 if name == "handset" else 16):
                fixed = {}
                expected = [scenarios(name, p, rep, *batch[p][:2]) for batch in both]
                for left, right in zip(*expected, strict=True):
                    group = left[0]
                    regime = left[1]["world"]
                    require((group, regime) == (right[0], right[1]["world"]), "paired worlds")
                    rows = []
                    for j, (_, spec) in enumerate((left, right)):
                        raw = next(f)
                        copies[j].update(raw)
                        row = json.loads(raw)
                        x, _, pred = both[j][p]
                        spec.update(person=p, repeat=rep, warm=16, vote=pred[spec["pick"]].tolist())
                        require(all(row[k] == v for k, v in spec.items()), "phone data or schedule")
                        if regime == "fixed":
                            fixed[j] = row
                        cell = groups[j].setdefault(group, {}).setdefault(regime, {})
                        crosscheck(name, row, fixed[j], model, x[row["pick"]], cell)
                        rows.append(row)
                    counts = histories.setdefault(group, {}).setdefault(regime, [0] * 23)
                    accumulate(name, *rows, counts)
                    pairs += 1
            print("Checked", name, p, pairs, flush=True)
        require(not f.read() and records["pairs"] == pairs == COVERAGE[name], "coverage")
    require(
        records["whole"] == copies[0].hexdigest() and records["once"] == copies[1].hexdigest(),
        "paired digests",
    )
    if name in ("handset", "calibration"):
        require(records["whole"] == old["trace"], "historical ledger")
    require(
        groups[0]
        == {
            k: v
            for k, v in old["groups"].items()
            if name in ("handset", "calibration") or k.startswith("5/")
        },
        "historical statistics",
    )
    require(report["groups"] == histories, "choice deltas")
    screen(name, groups[0], report["whole"])
    screen(name, groups[1], report["once"])


def verify(archive, folder):
    require(sha(ROOT / "research/WINDOW_IDENTITY_PROTOCOL.md") == PLAN, "study plan")
    trace = json.loads((folder / "trace.json").read_bytes())
    report = json.loads((folder / "window-identity.json").read_bytes())
    require(
        report
        == dict(schema="tfcd.window-identity.v1", trace=trace, protocol=PLAN, studies=report["studies"])
        and report["studies"].keys() == COVERAGE.keys() == trace["streams"].keys(),
        "manifest",
    )
    groups = read_archive(archive)
    both = list(banks(groups["phone"][0]))
    changed = sum(int((both[0][p][2] != both[1][p][2]).sum()) for p in range(1630, 1651))
    require(
        trace
        == dict(
            protocol=PLAN,
            source=SOURCE,
            quality={k: v[1] for k, v in groups.items()},
            vote_changes=changed,
            streams=trace["streams"],
        ),
        "archive audit",
    )
    models = fixture()[0]
    for name, info in trace["streams"].items():
        verify_study(name, both, models, folder, info, report["studies"][name])
    print("Verified all source rows, draws, native decisions, paired outcomes and screens.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("folder", type=Path)
    verify(**vars(parser.parse_args()))
