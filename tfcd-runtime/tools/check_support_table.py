"""Independent bounded walk and exhaustive reconstruction of the sealed table scores."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from check_context_lock import ROOT, check
from check_disagreement_route import SPANS
from check_support_replay import NEW, ORIGINAL, PLAN, SEAL

from tfcd.artifacts import digest

REFERENCE = ROOT / "research/evidence/zero-point.json"
REPORT = [0, 136, 143, 175, 204, 207, 255]
NAMES = [
    "net_K",
    "min_K",
    "first_K",
    "negative_K",
    "changed",
    "idle",
    "exhausted",
    "low",
    "net_H",
    "min_H",
    "first_H",
    "negative_H",
]


def events(x):
    a, k, w, h, y = np.moveaxis(x, 1, 0)
    diff = a != k
    value = np.where(a == y, 1, -1).astype("i1") * diff
    direction = np.zeros(len(a), bool)
    state = np.full(len(a), -1, "i1")
    active = np.empty_like(diff)
    for t, v in enumerate(value.T):
        active[:, t] = direction & diff[:, t]
        state = np.clip(state + v, -1, 1)
        direction = np.where(state == 0, direction, state > 0)
    tag = (a == w).astype("u1") + 2 * (a == h)
    return active, tag, value


def walk(x):
    offered, tag, value = events(x)
    n = offered.sum(1)
    where = np.nonzero(offered)
    cols = offered.cumsum(1, dtype="i2")[where] - 1
    tape = np.zeros((len(x), int(n.max()), 2), "i1")
    tape[where[0], cols, 0] = tag[where]
    tape[where[0], cols, 1] = value[where]
    codes = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1, bitorder="little").T.astype(bool)
    result = np.zeros((len(x), 256, 2), "<i2")
    delta = result[:, :, 0]
    used = result[:, :, 1]
    for t in range(tape.shape[1]):
        i = np.flatnonzero(n > t)
        v = tape[i, t, 1, None]
        cat = tape[i, t, 0]
        b = delta[i]
        take = np.where(b > 0, codes[cat], (b == 0) & codes[cat + 4])
        delta[i] = b + take * v
        used[i] += take
        check(delta[i].min() >= -1, "prefix loss")
    return result


def rebuild(raw):
    parts = []
    other = []
    for k in range(0, len(raw), 17000 * 32):
        x = np.unpackbits(np.frombuffer(raw[k : k + 17000 * 32], "u1"), bitorder="little").reshape(
            -1, 5, 680
        )[:, :, 60:]
        parts.append(walk(x))
        other.append((x[:, 1] != x[:, 4]).sum(1) - (x[:, 3] != x[:, 4]).sum(1))
    matrix = np.concatenate(parts).reshape(-1, 20, 2, 256, 2)
    ref = np.concatenate(other).reshape(-1, 20, 2).sum(1)
    return matrix, ref


def report(starts, m, h, main):
    counts = m.sum(1)
    burned = (m[:, :, :, 0] == -1).sum(1)
    fields = []
    rows = []
    fault = None
    okay = set()
    for i in range(256):
        a, c = counts[:, i].T
        b = a - h
        dead = int(burned[:, i].sum())
        fields.append(
            [
                int(a.sum()),
                int(a.min()),
                starts[int(a.argmin())],
                int(sum(a < 0)),
                int(c.sum()),
                int(sum(c == 0)),
                dead,
                -int(dead > 0),
                int(b.sum()),
                int(b.min()),
                starts[int(b.argmin())],
                int(sum(b < 0)),
            ]
        )
        if min(a) >= 0 and min(c) > 0 and sum(a) > 0:
            okay.add(i)
        if i == main:
            for j, s in enumerate(starts):
                rows.append([s, int(a[j]), int(b[j]), int(c[j]), int(burned[j, i])])
                if fault is None and (a[j] < 0 or not c[j]):
                    fault = dict(start=s, paths=m[j, :, i].tolist())
    return (
        dict(
            totals={str(i): fields[i] for i in set([*REPORT, main])},
            groups=rows,
            first=fault,
            passed=main in okay,
            no_worse_H=fields[main][11] == 0,
            all_totals=hashlib.sha256(np.asarray(fields, "<i8").tobytes()).hexdigest(),
        ),
        okay,
        fields,
    )


def read_tapes(items, offsets, main):
    paths = hashlib.sha256()
    panels = {}
    eligible = set(range(256))
    records = []
    last = 0
    for folder, meta, bands in items:
        path = folder / "proposals.gz"
        check(
            digest(path) == meta["archive"] and meta == json.loads((folder / "groups.json").read_bytes()),
            "signature",
        )
        trace = hashlib.sha256()
        with gzip.open(path, "rb") as g:
            for name, size in bands:
                raw = g.read(size * 17000)
                check(len(raw) == size * 17000, "short tape")
                trace.update(raw)
                m, h = rebuild(raw)
                starts = offsets[last : last + size]
                last += size
                paths.update(m.tobytes())
                panels[name] = {}
                for w, condition in enumerate(["fixed", "reversing"]):
                    r, passed, vals = report(starts, m[:, :, w], h[:, w], main)
                    records.append(vals)
                    panels[name][condition] = r
                    eligible &= passed
                print(name, len(eligible), flush=True)
            check(not g.read(1) and trace.hexdigest() == meta["trace"], "coverage")
    check(last == len(offsets), "starts")
    return dict(paths=paths.hexdigest(), passing=sorted(eligible), panels=panels), np.asarray(records)


def verify(previous, extra, choice, folder, result):
    check(digest(choice) == SEAL, "locked choice")
    frozen = json.loads(choice.read_bytes())
    idx = frozen["candidate"]
    base = json.loads(REFERENCE.with_name("disagreement-route.json").read_bytes())["tape"]
    hold = json.loads(REFERENCE.read_bytes())["tape"]
    check(base["starts"] + hold["starts"] == ORIGINAL, "old draws")
    prior, values = read_tapes([(previous, base, SPANS), (extra, hold, [("held", 512)])], ORIGINAL, idx)
    valid = []
    for i in range(256):
        if values[:, i, 5].any():
            continue
        worlds = [int(values[w::2, i, 0].sum()) for w in range(2)]
        valid.append(([int(values[:, i, 1].min()), min(worlds), -int(values[:, i, 6].sum()), -i], worlds))
    metrics, nets = max(valid)
    protocol = digest(PLAN)
    check(
        frozen
        == dict(
            schema="tfcd.support-table-choice.v1",
            candidate=-metrics[-1],
            protocol=protocol,
            code=digest(ROOT / "tools/support_table.c"),
            parent=digest(REFERENCE),
            paths=61760,
            trace=prior["paths"],
            active=len(valid),
            metrics=metrics,
            worlds=nets,
            passing=sorted(-r[3] for r, _ in valid if r[0] >= 0 and r[1] > 0),
        ),
        "selection",
    )
    info = json.loads((folder / "groups.json").read_bytes())
    check(
        info["starts"] == NEW
        and info["protocol"] == protocol
        and info["choice"] == SEAL
        and info["har"] == base["har"]
        and info["driver"] == base["driver"]
        and info["schema"] == "tfcd.support-table-inputs.v1",
        "fresh scope",
    )
    fresh, table = read_tapes([(folder, info, [("train", 256), ("test", 256)])], NEW, idx)
    joint = sorted(set(prior["passing"]).intersection(fresh["passing"]))
    check(
        json.loads(result.read_bytes())
        == dict(
            schema="tfcd.support-table.v1",
            protocol=protocol,
            choice=frozen,
            seal=SEAL,
            fields=NAMES,
            group=["start", "net_K", "net_H", "changes", "exhausted"],
            tape=info,
            prior=prior,
            new=fresh,
            all_pass=joint,
            passed=idx in fresh["passing"],
            also_H=bool(table[:, idx, 9].min() >= 0),
        ),
        "replay",
    )
    print("Checked 82,240 paths by 256 tables, choice, rankings, floors and all panel totals.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("previous", "extra", "choice", "folder", "result"):
        p.add_argument(k, type=Path)
    verify(**vars(p.parse_args()))
