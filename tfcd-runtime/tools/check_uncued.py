"""Build unprompted returns independently with the native C ABI and recount each decision."""

import argparse
import gzip
import hashlib
import io
import json
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.solver import LIBRARY

RULES = "699cc6cd2d9c8c78c20260f50b7b608169ec33d6787004908e783360863a40ff"
OLD = "c810477489aca37d91ffe59267cc91da145dda7e9db41f9282850135bee369c5"
COMPARISON = "ce9d03b9f7170cfbce66ebdb5fa97c029b6ad827c30d9f64c550e4032060d725"
SOURCE = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
ORDER = [
    "replay_budget",
    "named_a",
    "named_b",
    "last_a",
    "named_agree",
    "first_a",
    "local_a",
    "use_a",
    "use_b",
    "a_correct_at_a",
    "b_correct_at_b",
    "local_delivered",
]
MODES = ("none", "replay", "consolidated")


def training(path):
    require(sha(path) == SOURCE, "HAR")
    samples = []
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as zipped:
        for split in ("train", "test"):
            prefix = "UCI HAR Dataset/" + split + "/"
            suffix = "_" + split + ".txt"
            vectors = np.dstack(
                [
                    np.loadtxt(
                        io.BytesIO(zipped.read(prefix + "Inertial Signals/total_acc_" + axis + suffix))
                    )
                    for axis in "xyz"
                ]
            )
            subjects = np.loadtxt(io.BytesIO(zipped.read(prefix + "subject" + suffix)), dtype=int)
            labels = np.loadtxt(io.BytesIO(zipped.read(prefix + "y" + suffix)), dtype=int)
            magnitude = np.sqrt(np.sum(vectors * vectors, axis=-1))
            features = np.column_stack((vectors.mean(1), magnitude.std(1)))
            samples.append((features, labels, set(subjects)))
    require(not samples[0][2] & samples[1][2], "overlapping subjects")
    train = samples[0][0]
    result = []
    for feature, labels, _ in samples:
        x = (feature - train.mean(0)) / train.std(0)
        keep = np.isin(labels, [4, 5])
        result.append((x[keep], labels[keep] - 4))
    return result


def balanced(group, founder, source):
    x, y = group
    rng = np.random.default_rng([founder + 20000, source])
    both = np.hstack([rng.choice(np.where(y == j)[0], 340, replace=False) for j in range(2)])
    rng.shuffle(both)
    return x[both], y[both]


def examples(har):
    models, stim, labels = fixture()
    tr, te = training(har)
    for corpus in ("founder", "har"):
        for i, m in enumerate(models):
            if corpus == "founder":
                early, r = stim[i, :420], labels[i, :420]
                after, truth = stim[i, -120:], labels[i, -120:]
            else:
                x, y = balanced(tr, i + 200, 55)
                z, w = balanced(te, i + 200, 56)
                early, r = x[:420], y[:420].copy()
                r[160:300] = 1 - r[160:300]
                after, truth = z[:120], w[:120]
            source = b"".join(
                (
                    m.astype("<f8").tobytes(),
                    early.astype("<f8").tobytes(),
                    bytes(r.astype("u1")),
                    after.astype("<f8").tobytes(),
                    bytes(truth.astype("u1")),
                )
            )
            yield corpus, i + 200, source, truth.tolist()


def frame(f, tick):
    packet = f.read(192)
    require(len(packet) == 192, "short frame")
    v = struct.unpack_from("<14Q", packet)
    require(
        v[13] == 1_000_000 * tick + 11
        and v[12] == int(tick < 2)
        and v[10] < 2
        and v[11] < 2
        and v[5] < 8,
        "bad decision",
    )
    if tick:
        require(int.from_bytes(packet[128:136], "little") == tick - 1, "wrong update")
    return v, packet


def read_branch(f, mode, truth):
    start = f.tell()
    contexts = []
    cost = 0
    level = 0
    for t in range(420):
        d, _ = frame(f, t)
        if mode == "replay":
            cost += 1
        if mode == "consolidated" and level == 2:
            cost += 4
        level = d[6]
        if t in (150, 290, 419):
            contexts.append(d[5])
        if t in (159, 299, 419):
            n = int.from_bytes(f.read(4), "little")
            require(48 <= n <= 65536 and n % 8 == 0, "checkpoint length")
            saved = f.read(n)
            require(len(saved) == n and int.from_bytes(saved[8:16], "little") == t + 1, "snapshot tick")
            require(int.from_bytes(saved[40:48], "little") == d[11], "snapshot action")
    a, b, _ = contexts
    score = [cost] + [0] * 11
    first = None
    for i, y in enumerate(truth):
        pa, pb, pc = f.read(3)
        d, block = frame(f, 420)
        if i == 0:
            first = block
        score[1] += pa == y
        score[2] += pb == 1 - y
        score[3] += pc == y
        score[4] += pa == pb
        score[5] += d[11] == y
        score[6] += d[10] == y
        score[7] += d[5] == a
        score[8] += d[5] == b
        score[9] += d[5] == a and d[11] == y
        score[10] += d[5] == b and d[11] != y
        score[11] += d[12] == 1
    prefixes = {}
    rolling = {}
    for world, target in enumerate((a, b)):
        for bad in (0, 1, 8, 16):
            correct = []
            span = bytearray()
            local = routed = right = delay = 0
            for i, y in enumerate(truth):
                d, block = frame(f, 420 + i)
                if i < 17:
                    span.extend(block)
                if i == 0:
                    require(block == first, "fork mismatch")
                correct.append(d[11] == (y ^ world))
                local += d[10] == (y ^ world)
                if d[5] == target:
                    routed += 1
                    right += correct[-1]
                if i >= 19 and not delay and correct[-20:].count(False) <= 1:
                    delay = i + 1
            rolling[str(world) + "/" + str(bad)] = [
                sum(correct),
                local,
                routed,
                right,
                sum(correct[:20]),
                delay,
            ]
            prefixes[world, bad] = span
    for (world, bad), data in prefixes.items():
        limit = 192 * (bad + 1)
        require(data[:limit] == prefixes[1 - world, 0][:limit], "early divergence")
    signature = hashlib.sha256(f.getbuffer()[start : f.tell()]).hexdigest()
    return dict(trace=signature, ids=contexts, scores=score, rolling=rolling)


def aggregate(seeds):
    total = [sum(column) for column in zip(*(r["scores"] for r in seeds), strict=True)]
    table = {}
    for key in seeds[0]["rolling"]:
        cols = list(zip(*(r["rolling"][key] for r in seeds), strict=True))
        recovered = [t for t in cols[5] if t]
        table[key] = dict(
            hits=sum(cols[0]),
            local_hits=sum(cols[1]),
            target_id=sum(cols[2]),
            target_hits=sum(cols[3]),
            first20=sum(cols[4]),
            by_42=sum(t <= 42 for t in recovered),
            later=sum(t > 42 for t in recovered),
            not_reached=20 - len(recovered),
            worst_reached=max(recovered, default=0),
        )
    return dict(
        same_ids=sum(r["ids"][0] == r["ids"][1] for r in seeds),
        frozen=dict(zip(ORDER, total, strict=True)),
        rolling=table,
        seeds=seeds,
    )


def check(har, archive, summary, library):
    folder = ROOT / "research"
    require(
        sha(folder / "evidence/hard.json") == COMPARISON
        and sha(folder / "evidence/memory.json") == OLD
        and sha(folder / "UNCUED_PROTOCOL.md") == RULES,
        "references",
    )
    lib = library.resolve(strict=True)
    rows = {family: {mode: [] for mode in MODES} for family in ("founder", "har")}
    signature = hashlib.sha256()
    with TemporaryDirectory() as temp, gzip.open(archive, "rb") as saved:
        binary = Path(temp) / "uncued"
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-O3",
                "-Werror",
                "-Wall",
                "-Wextra",
                "-fno-fast-math",
                "-I",
                ROOT / "native",
                ROOT / "tools/uncued.c",
                lib,
                "-Wl,-rpath," + str(lib.parent),
                "-o",
                binary,
            ],
            check=True,
        )
        for family, seed, source, labels in examples(har):
            complete = subprocess.check_output([binary], input=source)
            require(saved.read(len(complete)) == complete, f"trace mismatch {family} {seed}")
            signature.update(complete)
            stream = io.BytesIO(complete)
            for mode in MODES:
                rows[family][mode].append(read_branch(stream, mode, labels))
            require(stream.read() == b"", "unparsed native records")
            if seed % 5 == 4:
                print("Rebuilt", family, seed, flush=True)
        require(saved.read(1) == b"", "extra archive data")
    tables = {family: {k: aggregate(v) for k, v in modes.items()} for family, modes in rows.items()}
    baseline = json.loads((folder / "evidence/memory.json").read_bytes())["retention"]
    passed = True
    for k, r in tables["founder"].items():
        t = r["frozen"]
        require(
            baseline[k] == dict(correct=t["named_a"], queries=2400, replay_budget=t["replay_budget"]),
            "old controls",
        )
        if 100 * t["first_a"] < 95 * 2400:
            passed = False
    report = dict(
        schema="tfcd.uncued.v1",
        protocol=RULES,
        prior=OLD,
        hard=COMPARISON,
        har=SOURCE,
        trace=signature.hexdigest(),
        fields=ORDER,
        rolling=["hits", "local_hits", "target_id", "target_hits", "first20", "recovery_or_zero"],
        tables=tables,
        passed=passed,
    )
    require(report == json.loads(summary.read_bytes()), "different replay scores")
    print("Checked 120 histories, 14,400 independent actions and 960 continued returns.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("--library", type=Path, default=LIBRARY)
    opt = p.parse_args()
    check(opt.har, opt.archive, opt.summary, opt.library)
