"""Audit the sign without using the patched runtime or its scoring functions."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import har_eval
import numpy as np
from check_context_lock import ROOT, bank, check, sample
from check_expiry import Host
from check_issued_history import alternate

from tfcd.artifacts import digest, fixture

UNIT = 1 << 53
CUT = int(0.7 * UNIT)


def unscaled(x):
    n, d = x.as_integer_ratio()
    check(UNIT % d == 0 and 0.7 <= x <= 1.001, "outside lattice")
    return n * (UNIT // d) - CUT


def old_pick(vals, choices, truth):
    columns = [0.0, 0.0]
    for i, weight in enumerate(vals):
        issued = choices >> i & 1
        columns[issued] += weight if (truth >> i & 1) == issued else -weight
    return int(columns[1] > columns[0])


def enumerate_sign(first=702, stop=1001):
    counts = {}
    for answers in (1, 6):
        cases = flips = ties = rties = target = miss_old = miss_rounded = other = 0
        sig = hashlib.sha256()
        for i in range(first, stop):
            for k in range((i - 700) // 2, 0, -1):
                values = (i / 1000, (i - k) / 1000, (700 + k) / 1000)
                a, b, c = map(unscaled, values)
                exact = (a - b - c) * (1 if answers == 1 else -1)
                weights = [(v - 0.7) / 0.3 for v in values]
                d = max(w.as_integer_ratio()[1] for w in weights)
                rounded = sum((1 if answers >> p & 1 else -1) * int(v * d) for p, v in enumerate(weights))
                bit = int(exact > 0)
                second = int(rounded > 0)
                old = [old_pick(weights, m, answers) for m in range(8)]
                sig.update(bytes((sum(y << j for j, y in enumerate(old)), 255 * bit)))
                cases += 1
                flips += len(set(old)) > 1
                ties += not exact
                rties += not rounded
                target += bit != second
                miss_old += old.count(1 - bit)
                miss_rounded += old.count(1 - second)
                other += 8 * (bit != second)
        counts[str(answers)] = dict(
            cases=cases,
            flips=flips,
            new_flips=0,
            exact_ties=ties,
            round_ties=rties,
            targets_differ=target,
            old_exact=miss_old,
            new_exact=0,
            old_round=miss_rounded,
            new_round=other,
            sha=sig.hexdigest(),
        )
    return counts


def noise(path):
    with ZipFile(path) as f, ZipFile(io.BytesIO(f.read("UCI HAR Dataset.zip"))) as z:
        tr = har_eval.load(z, "train")[0][:, :64]
    amplitude = np.sqrt((tr * tr).sum(2, keepdims=True))
    vectors = np.concatenate([tr, amplitude], axis=2)
    vectors -= vectors.mean(axis=1, keepdims=True)
    data = vectors.reshape(-1, 4)
    return data / data.std(0)


def neighbors(x):
    z = np.vstack((x, x[0]))
    scale = 1.0 / np.sqrt(sum(z[:, j] ** 2 for j in range(4)))
    z = z * scale[:, None]
    before = np.arange(681)[:, None]
    slot = np.arange(24)
    memory = before - 1 - (before - 1 - slot) % 24
    terms = z[memory] * z[:, None, :]
    similarity = np.where(memory >= 0, sum(terms[:, :, j] for j in range(4)), 0.0)
    idx = np.argsort(-similarity, axis=1, kind="stable")[:, :3]
    return memory[before, idx], similarity[before, idx]


def independent(lib, m, x, y, mode, h):
    v = Host(lib, m, x, y)
    issued = []
    memory, top = neighbors(x)
    prior = None
    for t in range(681):
        h.update(v.next(t, prior, mode))
        f = v.frame
        choices = truth = balance = 0
        weights = []
        for rank, (at, similarity) in enumerate(zip(memory[t], top[t], strict=True)):
            if similarity <= 0.7:
                break
            check(0 <= at < t and at >= t - 24, "ring")
            bit = int(y[at])
            choices |= issued[at] << rank
            truth |= bit << rank
            weights.append((float(similarity) - 0.7) / 0.3)
            balance += (2 * bit - 1) * unscaled(float(similarity))
            check(-UNIT < balance < UNIT, "partial sum")
        check(f[10] == old_pick(weights, choices, truth), "old arithmetic")
        check(f[10] == int(balance > 0), "a real trial differs, compare both continuations")
        prior = f[11]
        issued.append(prior)
    h.update(v.state())
    return sum(a == int(b) for a, b in zip(issued[60:680], y[60:], strict=True))


def verify(har, report):
    prior = ROOT / "research/evidence/hard.json"
    data = json.loads(prior.read_bytes())
    check(digest(har) == data["har_sha256"], "HAR")
    frames = bank(har)
    series = noise(har)
    models, raw, _ = fixture()
    reverse = np.array([int(160 <= t < 300 or 420 <= t < 560) for t in range(680)])
    cells = {}
    with TemporaryDirectory() as d:
        lib = alternate(Path(d))
        for typ, scale in [
            ("margin", None),
            ("real", None),
            ("noise", 1.0),
            ("noise", 0.5),
            ("noise", 0.25),
        ]:
            pairs = []
            for i in range(20):
                if scale is None:
                    pairs.append(sample(frames, raw, i, typ == "real")[0])
                else:
                    rng = np.random.default_rng([20200 + i, 53])
                    start = int(rng.integers(len(series) - 679))
                    pairs.append(
                        (raw[i] + scale * series[start : start + 680], np.argmax(raw[i, :, :2], axis=1))
                    )
            for world, flip in [("fixed", 0), ("reversing", reverse)]:
                r = data["tracks"][typ][world]
                if scale is not None:
                    r = r[str(scale)]
                for mode in ("late", "timely"):
                    h = hashlib.sha256()
                    rows = []
                    for i, (x, y) in enumerate(pairs):
                        n = independent(lib, models[i], x, y ^ flip, mode, h)
                        if mode == "timely":
                            check(n == r["rows"]["native_on"][i]["correct_60"], "published trial")
                        rows.append([n, n] + [0] * 8)
                    key = f"{typ}/{scale}/{world}/{mode}"
                    cells[key] = dict(rows=rows, sha=[h.hexdigest()] * 2)
                    print(key, flush=True)
    check(
        report
        == dict(
            schema="tfcd.local-sign.v1",
            protocol=digest(ROOT / "research/LOCAL_SIGN_PROTOCOL.md"),
            hard=digest(prior),
            pack=digest(ROOT / "tools/hard_eval.py"),
            har=digest(har),
            fields=[
                "old",
                "new",
                "home",
                "proposal",
                "context",
                "issue",
                "decision",
                "teacher",
                "end",
                "close",
            ],
            grid=enumerate_sign(),
            cells=cells,
        ),
        "sign audit",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    verify(args.har, json.loads(args.result.read_bytes()))
    print("Verified exact signs, ring order, original and reconstructed histories.")
