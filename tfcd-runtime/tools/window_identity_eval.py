"""Pair five archived phone protocols before and after counting a duplicated recording only once."""

import argparse
import gzip
import hashlib
import io
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import calibration_eval as calibration
import handset_eval as phone
import hard_eval
import locality_eval
import numpy as np
import witness_route_eval
from fault_eval import demand
from return_eval import observe, worlds
from validity_eval import ROOT
from wrist_data import SHA, TYPE

from tfcd.artifacts import digest, fixture, write

PLAN = "52817035707bf1fdc198316c9e00a4f3f8165246a157fd59d88f82e60e3ea7d8"
STUDIES = ("handset", "calibration", "witness-route", "locality", "projection")
DEVICES = ("phone", "watch")


def repeated(records):
    n = len(records)
    return n > 0 and n % 2 == 0 and np.array_equal(records[: n // 2], records[n // 2 :])


def windows(rows):
    labels = rows["code"]
    cuts = np.r_[0, 1 + np.flatnonzero(labels[1:] != labels[:-1]), len(labels)]
    for lo, hi in pairwise(cuts):
        code = labels[lo]
        if code not in (b"D", b"E"):
            continue
        for start in range(lo, hi - 49, 50):
            pack = rows[start : start + 50]
            v = pack["axis"] / 9.80665
            demand(np.all(np.abs(v) <= 16), "unexpected clipping")
            yield pack["time"].tobytes() + pack["axis"].tobytes(), v, int(code == b"E")


def device_groups(z, device):
    demand(device in DEVICES, "device")
    identity = defaultdict(list)
    doubles = {}
    collected = []
    for p in range(1600, 1651):
        blob = z.read(f"wisdm-dataset/raw/{device}/accel/data_{p}_accel_{device}.txt")
        r = np.loadtxt(io.BytesIO(blob.replace(b";", b"")), dtype=TYPE, delimiter=",", ndmin=1)
        demand(len(r) > 0 and np.all(r["person"] == p), "participant")
        double = repeated(r)
        if double:
            doubles[str(p)] = dict(lines=len(r), posture=int(np.isin(r["code"], [b"D", b"E"]).sum() // 2))
        sample_count = 0
        for key, v, label in windows(r):
            sample_count += 1
            identity[key].append((p, label))
            collected.append((v, label, p))
        if double:
            before = list(windows(r[: len(r) // 2]))
            after = list(windows(r[len(r) // 2 :]))
            demand(
                [v[0] for v in before] == [v[0] for v in after] and sample_count == len(before) * 2,
                "crossing boundary",
            )
    demand(len(collected) > 0, "no D/E")
    duplicated = sum(len(entries) - 1 for entries in identity.values())
    cross = sum(len({u for u, _ in entries}) > 1 for entries in identity.values())
    demand(not cross and all(len(set(entries)) == 1 for entries in identity.values()), "ambiguous window")
    raw, y, p = zip(*collected, strict=True)
    features = hard_eval.har_features(raw)
    y, p = np.asarray(y), np.asarray(p)
    take = np.ones(len(p), bool)
    for number in doubles:
        idx = np.flatnonzero(p == int(number))
        demand(repeated(features[idx]) and repeated(y[idx]), "incomplete repeat")
        take[idx[len(idx) // 2 :]] = False
    demand(int((~take).sum()) == duplicated and np.all(take[p >= 1630]), "residual duplicates")
    summary = dict(
        repeats=doubles,
        raw=len(p),
        unique=int(take.sum()),
        across=cross,
        counts=[np.bincount(y).tolist(), np.bincount(y[take]).tolist()],
    )
    return (features, y, p, take), summary


def parse(path):
    demand(digest(path) == SHA, "archive")
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("wisdm-dataset.zip"))) as z:
        return {d: device_groups(z, d) for d in DEVICES}


def sources(rows):
    features, y, p, keep = rows
    for chosen in (np.ones(len(y), bool), keep):
        train = (p < 1630) & chosen
        x, test, _, _ = hard_eval.zscore(features[train], features[p >= 1630])
        yield hard_eval.finite_inputs(test), y[p >= 1630], p[p >= 1630], hard_eval.ridge_fit(x, y[train])


def phone_rows(bank, models, paired):
    x, labels, people, w = bank
    for i, p in enumerate(range(1630, 1651)):
        xx, yy = x[people == p], labels[people == p]
        for rep in range(16 if paired else 33):
            model = models[i % 20]
            if paired:
                for order, start, ids, a, b, noise in calibration.draws(yy, p, rep):
                    for kind, y, z in calibration.variants(yy[ids], a, b, noise):
                        d = observe(model, xx[ids], z, w, 16)
                        d["alternative"] = [
                            h if t >= 16 and warn and c == ref else g
                            for t, (c, ref, h, warn, g) in enumerate(
                                zip(
                                    d["candidate"],
                                    d["history"],
                                    d["local"],
                                    d["warning"],
                                    d["gate"],
                                    strict=True,
                                )
                            )
                        ]
                        yield dict(
                            person=p,
                            data="phone",
                            repeat=rep,
                            warm=16,
                            order=order,
                            start=start,
                            pick=ids.tolist(),
                            world=kind,
                            changes=[] if kind == "fixed" else [a, b],
                            truth=y.tolist(),
                            reported=z.tolist(),
                            **d,
                        )
            else:
                points, truth, ids, a, b, noise = phone.draw(xx, yy, p, rep)
                for name, y, z, changes in worlds(points, truth, 16, a, b, noise):
                    d = observe(model, points, z, w, 16)
                    d["guard"] = phone.guard(d, z.tolist(), 16)
                    yield dict(
                        person=p,
                        data="phone",
                        warm=16,
                        pick=ids.tolist(),
                        repeat=rep,
                        cuts=[a, b],
                        world=name,
                        changes=changes,
                        truth=y.tolist(),
                        reported=z.tolist(),
                        **d,
                    )


def trials(name, bank, models):
    if name in ("handset", "calibration"):
        return phone_rows(bank, models, name == "calibration")
    if name == "witness-route":
        return witness_route_eval.trials(5, bank, models)
    demand(name in ("projection", "locality"), "study")
    return locality_eval.experiment(5, bank, models, projection=name == "projection")


def capture(archive, out):
    demand(digest(ROOT / "research/WINDOW_IDENTITY_PROTOCOL.md") == PLAN, "protocol")
    groups = parse(archive)
    out.mkdir(parents=True, exist_ok=False)
    models = fixture()[0]
    banks = list(sources(groups["phone"][0]))
    votes = [hard_eval.ridge_pred(w, x) for x, _, _, w in banks]
    quality = {k: v[1] for k, v in groups.items()}
    print(quality, flush=True)
    streams = {}
    for name in STUDIES:
        a, b = hashlib.sha256(), hashlib.sha256()
        count = 0
        with (
            (out / (name + ".jsonl.gz")).open("xb") as blob,
            gzip.GzipFile(filename="", mode="wb", fileobj=blob, mtime=0, compresslevel=2) as f,
        ):
            for first, second in zip(*(trials(name, s, models) for s in banks), strict=True):
                for row, h in ((first, a), (second, b)):
                    raw = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
                    f.write(raw)
                    h.update(raw)
                count += 1
                if count % 1024 == 0:
                    print(name, count, flush=True)
        pinned = ROOT / "research/evidence" / (name + ".json")
        if name in ("handset", "calibration"):
            demand(a.hexdigest() == json.loads(pinned.read_bytes())["trace"], "original trace")
        streams[name] = dict(pairs=count, whole=a.hexdigest(), once=b.hexdigest(), prior=digest(pinned))
        print("Completed", name, count, flush=True)
    write(
        out / "trace.json",
        dict(
            protocol=PLAN,
            source=SHA,
            quality=quality,
            vote_changes=int(np.count_nonzero(votes[0] != votes[1])),
            streams=streams,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    capture(**vars(p.parse_args()))
