"""Rebuild the raw histories in C. Enumerate every corrupted time with integer prefix sums."""

import argparse
import gzip
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_context_shift import native
from check_uncued import balanced, training
from check_validity import ROOT, require, sha
from check_window_identity import read_archive

from tfcd.artifacts import fixture

PLAN = "2902d8d7d114a7a96b2bae607dc9d66638fbe441cb4c52482549fff5b0115723"
PARENT = "dc5223bd4b3b304dcee913f22d89bb2ecd75fbc4244f03779421be3927390f68"
IDENTITY = "e582c991fcf294c75677c2eec66138a55d079dbad44106667eead75b220b9308"
TAGS = ("shared", "first48", "last48", "context")
CASES = ("fixed", "fault", "change")
NEVER = 120
FIRST = (1 << 32) - 1
ALL = (1 << 120) - 1


@lru_cache(maxsize=4096)
def scan(bad):
    """Each possible start j contributes 2**(prefix[t] - prefix[j])."""
    scaled = net = 0
    low = NEVER
    for end in range(33, 120):
        scaled += 1 << (87 - net)
        net += 1 if (bad >> (end - 1)) & 1 else -1
        if end < 40:
            continue
        unit = 1 << (87 - net)
        pending = 119 - end
        if low == NEVER and scaled >= (1740 - pending) * unit:
            low = end
        if scaled >= (6960 - pending) * unit:
            return end, low
    return NEVER, low


def when(mistakes, invert):
    losses = [mask ^ invert for mask in mistakes]
    chosen = max(losses, key=lambda v: abs((v & FIRST).bit_count() - 16))
    missed = (chosen & FIRST).bit_count()
    if 15 <= missed <= 17:
        return 0, (NEVER, NEVER)
    sign = 1 if missed < 16 else -1
    return sign, scan((chosen if sign == 1 else ALL ^ chosen) & ~FIRST)


def brute(matrix, expected, cut):
    require(
        matrix.shape[0] == len(expected) == 120 and matrix.ndim == 2 and matrix.shape[1] > 0, "predictors"
    )
    masks = [
        int.from_bytes(np.packbits(v != expected, bitorder="little").tobytes(), "little")
        for v in matrix.T
    ]
    sign, stable = when(masks, 0)
    flip = ALL ^ ((1 << cut) - 1)
    alert = when(masks, flip)[1]
    fixed = [stable]
    change = [alert]
    for k in range(120):
        fixed.append(when(masks, 1 << k)[1])
        change.append(when(masks, (1 << k) ^ flip)[1])
    single = fixed[cut + 1]
    law = [cut, sign]
    for j in (0, 1):
        law.extend(
            (
                stable[j],
                single[j],
                alert[j],
                min(x[j] for x in fixed),
                min(x[j] for x in change),
                max(x[j] for x in change),
            )
        )
    return law


def counts(table):
    result = dict(n=80, unresolved=sum(r[1] == 0 for r in table))
    require(len(table) == 80, "panel")
    for mode, n in (("plain", 8), ("protected", 2)):
        trials = []
        for row in table:
            k = row[0]
            a, b, c, d, e, f = row[n : n + 6]
            good = k < e <= f <= k + 42
            trials.append(
                (
                    a != 120,
                    b != 120,
                    k < c <= k + 42,
                    d != 120,
                    good,
                    e <= k,
                    f > k + 42,
                    f - k if good else 0,
                )
            )
        a, b, c, d, e, f, g = tuple(sum(v) for v in list(zip(*trials, strict=True))[:7])
        worst = max(t[-1] for t in trials)
        result[mode] = dict(
            fixed=a,
            fault=b,
            timely=c,
            possible_false=d,
            always_timely=e,
            early=f,
            late=g,
            max_delay=worst or None,
            passed=d <= 4 and e >= 76,
        )
    return result


def route(shared, expected, log, clocks):
    k, mode = clocks[:2]
    answer = []
    for w in range(3):
        horizon = clocks[2 + w]
        total = [0] * 11
        for t, (c, y) in enumerate(zip(shared, expected, strict=True)):
            truth = int(y) ^ int(w == 2 and t >= k)
            h, a = log[w, t].tolist()
            start = c if mode > 0 and t >= 32 else h
            end = start if t < horizon else h
            picked = c if t >= horizon and mode < 0 else end
            for index, p in enumerate((h, c, a, start, end, picked)):
                total[index] += int(p == truth)
            if picked != h:
                total[6 + int(h == truth)] += 1
            if k < t <= k + 20:
                total[9] += int(h == truth)
                total[10] += int(picked == truth)
        total[8] = int(total[7] > total[6])
        answer.append(total)
    return answer


def report(start, history):
    tables = {v: [] for v in TAGS}
    serial = bytearray()
    scores = {}
    for initial, tag in enumerate(("A", "B")):
        columns = {key: bytearray() for key in TAGS}
        sums = np.zeros((3, 11), dtype=int)
        for k, first, y, models, log in history:
            base = y ^ initial
            raw = []
            for method, view in zip(TAGS, models, strict=True):
                rec = brute(view, base, k)
                columns[method].extend([k, rec[1] + 1, *rec[2:]])
                if initial == 0:
                    tables[method].append(rec)
                else:
                    previous = tables[method][first]
                    require(rec == [k, -previous[1], *previous[2:]], "asymmetry")
                raw.append(rec)
            sums += route(models[0][:, 0].tolist(), base, log[initial], raw[0])
        for method in TAGS:
            serial.extend(columns[method])
        scores[tag] = {}
        for lab, stats in zip(CASES, sums.tolist(), strict=True):
            scores[tag][lab] = dict(
                totals=stats, passed=not stats[8] and (lab != "change" or stats[6] > stats[7])
            )
    return dict(
        groups=[start, start + 3],
        alarms={k: counts(v) for k, v in tables.items()},
        routes=scores,
        receipts=hashlib.sha256(serial).hexdigest(),
        shared=tables["shared"],
    )


def sources(har, wisdm):
    a, b = training(har)
    yield "har", 22, 4, a, b
    sets = read_archive(wisdm)
    for name, first in (("phone", 38), ("watch", 46)):
        (features, labels, person, unique), _ = sets[name]
        older = (person <= 1629) & unique
        reserve = person >= 1630
        require(set(person[reserve]) == set(range(1630, 1651)) and unique[reserve].all(), "recipients")
        center = features[older].mean(0)
        scale = features[older].std(0)
        points = (features - center) / scale
        yield name, first, 2, (points[older], labels[older]), (points[reserve], labels[reserve])


def predictor(train):
    x, z = train
    design = np.column_stack((x, np.ones(len(x))))
    ridge = np.eye(5)[:4]
    return np.linalg.lstsq(np.vstack((design, ridge)), np.append(z, np.zeros(4)), rcond=None)[0]


def neighbor(x, y, q):
    distance = ((q[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1)
    ranked = np.lexsort((np.tile(-np.arange(48), (len(q), 1)), distance), axis=1)
    return (y[ranked[:, :5]].sum(1) > 2).astype("u1")


def example(source, test, model, g, i, coeff):
    seed = 20000 * (g - 1) + 200 + i
    x, y = balanced(source, seed, 55)
    q, z = balanced(test, seed, 56)
    y = y[:420].copy()
    y[160:300] = 1 - y[160:300]
    x = x[:420].copy()
    # uncued.c rotates the last 120 rows itself. Only the frozen neighbor needs them rotated here.
    q = q[:120]
    z = z[:120].astype("u1")
    k = int(np.random.default_rng((25122761, g, i)).integers(40, 78))
    shared = (np.column_stack((q, np.ones(len(q)))) @ coeff > 0.5).astype("u1")
    head = neighbor(x[:48], y[:48], q)
    tail = neighbor(np.roll(x[-48:], 2, axis=1), y[-48:], q)
    data = (
        model.astype("<f8").tobytes()
        + x.astype("<f8").tobytes()
        + y.astype("u1").tobytes()
        + q.astype("<f8").tobytes()
    )
    return k, data, z, shared, head, tail


def tools(folder):
    builds = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    for arm in ("native", "dual64"):
        lib = compile_variant(folder, arm)
        for stem in ("actor", "control"):
            require(sha(folder / arm / "src" / (stem + ".rs")) == builds[arm][stem], "build")
        program = folder / ("check-" + arm)
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-std=c11",
                "-fno-fast-math",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                ROOT / "native",
                ROOT / "tools/uncued.c",
                lib,
                "-Wl,-rpath," + str(lib.parent),
                "-o",
                program,
            ],
            check=True,
        )
        yield arm, program


def rebuild(name, start, count, source, test, programs, folder):
    founders, _, _ = fixture()
    coeff = predictor(source)
    wire = hashlib.sha256()
    fingerprint = hashlib.sha256()
    summary = {}
    with gzip.open(folder / (name + ".bin.gz")) as saved:
        for arm, program in programs:
            summary[arm] = []
            for first in range(start, start + 4 * count, 4):
                batch = []
                for g in range(first, first + 4):
                    for i, model in enumerate(founders):
                        k, x, y, c, h, t = example(source, test, model, g, i, coeff)
                        bank, live = native(program, x, y.tobytes(), k, wire)
                        row = bytes((g, i, k)) + b"".join(v.tobytes() for v in (y, c, h, t)) + bank + live
                        require(len(row) == 2883 and saved.read(2883) == row, "different trajectory")
                        fingerprint.update(row)
                        predictions = np.frombuffer(bank, "u1").reshape(120, 8)
                        forecasts = predictions[:, (predictions <= 1).all(0)]
                        views = [c[:, None], h[:, None], t[:, None], forecasts]
                        log = np.frombuffer(live, "u1").reshape(2, 3, 120, 2)
                        batch.append((k, len(batch), y, views, log))
                summary[arm].append(report(first, batch))
                print("Replayed", name, arm, first, flush=True)
        require(not saved.read(1), "trailing records")
    return dict(paths=count * 960, wire=wire.hexdigest(), records=fingerprint.hexdigest()), summary


def verify(har, wisdm, folder):
    base = ROOT / "research"
    require(
        sha(base / "FROZEN_ALARM_PROTOCOL.md") == PLAN
        and sha(base / "evidence/rank-repeat.json") == PARENT
        and sha(base / "evidence/window-identity.json") == IDENTITY,
        "prior",
    )
    selection = dict(protocol=PLAN, har=sha(har), wisdm=sha(wisdm), prior=PARENT, identity=IDENTITY)
    require(json.loads((folder / "selection.json").read_bytes()) == selection, "selection")
    panels = {}
    blocks = {}
    passed = {}
    with TemporaryDirectory() as tmp:
        programs = list(tools(Path(tmp)))
        for name, start, count, source, test in sources(har, wisdm):
            blocks[name], panels[name] = rebuild(name, start, count, source, test, programs, folder)
            passed[name] = all(
                row["alarms"]["shared"]["protected"]["passed"]
                for arm in panels[name].values()
                for row in arm
            )
    action = all(
        record["passed"]
        for devices in panels.values()
        for arm in devices.values()
        for row in arm
        for routes in row["routes"].values()
        for record in routes.values()
    )
    trace = dict(selection=selection, blocks=blocks)
    require(trace == json.loads((folder / "trace.json").read_bytes()), "source history")
    expected = dict(
        schema="tfcd.frozen-alarm.v1",
        protocol=PLAN,
        trace=trace,
        panels=panels,
        passed=dict(har=passed["har"], devices=passed["phone"] and passed["watch"], actions=action),
    )
    require(json.loads((folder / "frozen-alarm.json").read_bytes()) == expected, "independent counts")
    print("Rebuilt 7,680 paths and checked all single corrupted receipts including calibration.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "folder"):
        parser.add_argument(key, type=Path)
    verify(**vars(parser.parse_args()))
