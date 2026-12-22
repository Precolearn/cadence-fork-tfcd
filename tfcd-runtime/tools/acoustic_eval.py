"""Fixed few-shot, unseen speakers, open vocabulary, and equal-budget requests for labels."""

import argparse
import hashlib
import io
import json
import wave
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tfcd.acoustic import Sounds, distances, encode
from tfcd.artifacts import digest
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/ACOUSTIC_PROTOCOL.md"
SHA = "0d768862a67744adaa5aa2dc5ca04520dde6e64d6f124eccec882ad739ae655f"
PERSONS = ("george", "jackson", "lucas", "nicolas", "theo", "yweweler")
PREFIX = "free-spoken-digit-dataset-d6938f9bf1545aa66d8489fc9f1385a7abd64282/recordings/"
LABELS = tuple("abcdefghij")
POLICIES = ("plain", "warp", "strict")


def read_file(z, p, k, i):
    name = f"{PREFIX}{k}_{PERSONS[p]}_{i}.wav"
    with wave.open(io.BytesIO(z.read(name)), "rb") as f:
        ensure((f.getsampwidth(), f.getnchannels(), f.getframerate()) == (2, 1, 8000), "different audio")
        raw = f.readframes(f.getnframes())
        ensure(2 * f.getnframes() == len(raw), "incomplete recording")
    return raw


def load(path):
    ensure(digest(path) == SHA, "unrecognized audio archive")
    codes = {}
    signatures = set()
    h = hashlib.sha256()
    with ZipFile(path) as z:
        for p in range(6):
            for k in range(10):
                for i in range(50):
                    raw = read_file(z, p, k, i)
                    signatures.add(hashlib.sha256(raw).digest())
                    code = encode(np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0)
                    codes[p, k, i] = code
                    h.update(code)
    return codes, dict(
        pcm_unique=len(signatures), encoded_unique=len(set(codes.values())), sha256=h.hexdigest()
    )


def examples(codes, held=None, words=10):
    book = Sounds()
    for p in range(6):
        if p == held:
            continue
        for k in range(words):
            book = book.teach(LABELS[k], codes[p, k, 5], set(LABELS[:words]))
    data = book.pack()
    restored = Sounds.read(data, set(LABELS[:words]))
    ensure(restored == book, "template changed")
    return restored


def digest_bank(book):
    return hashlib.sha256(json.dumps(book.pack(), separators=(",", ":")).encode()).hexdigest()


def test(book, clips):
    def codes(rows, strict):
        return "".join(
            str(LABELS.index(v)) if (v := (item.word if strict else item.first)) else "." for item in rows
        )

    normal = book.classify(clips, warp=False)
    warp = book.classify(clips)
    return dict(plain=codes(normal, False), warp=codes(warp, False), strict=codes(warp, True))


def adapt(book, pool, answer, uniform, seed):
    # Precompute distances, including unlabeled examples, but only the teacher can name a new item.
    initial = book.bank
    full = initial + pool
    ids = {x: j for j, x in enumerate(full)}
    ensure(len(ids) == len(full), "overlapping support or pool")
    matrix = np.hstack([distances(pool, full[j : j + 80]) for j in range(0, len(full), 80)]).astype(float)
    rng = np.random.default_rng(seed)
    left = list(range(len(pool)))
    schedule = []
    for _ in range(20):
        if uniform:
            index = int(rng.choice(left))
        else:
            lookup = dict((v, k) for k, v in book.items)
            buckets = [[ids[z] for z, k in lookup.items() if k == w] for w in book.words]
            costs = np.stack([matrix[:, s].min(axis=1) for s in buckets], axis=1)
            nearest = np.partition(costs, 1, axis=1)[:, :2]
            contrast = nearest[:, 0] / np.maximum(1, nearest[:, 1])
            if schedule:
                distance = matrix[:, [len(initial) + i for i in schedule]].min(axis=1)
                contrast *= 0.5 + 0.5 * np.minimum(
                    1, distance / np.maximum(1, np.median(nearest[left, 0]))
                )
            index = left[int(np.argmax(contrast[left]))]
        book = book.teach(answer(index), pool[index], set(book.words))
        schedule.append(index)
        left.remove(index)
    return book, schedule


def trial(codes, p, familiar):
    book = examples(codes, p)
    unseen = examples(codes, p, 7)
    all_examples = tuple(codes[p, k, i] for k in range(10) for i in range(50))
    official = tuple(codes[p, k, i] for k in range(10) for i in range(5))
    indices = [(k, i) for k in range(10) for i in range(5, 25)]
    rng = np.random.default_rng(41180 + p)
    rng.shuffle(indices)
    inputs = tuple(codes[p, k, i] for k, i in indices)
    query = tuple(codes[p, k, i] for k in range(10) for i in range(50) if not 5 <= i < 25)
    updates = {}
    for policy in ("uniform", "active"):
        fresh, asked = adapt(
            book, inputs, lambda j: LABELS[indices[j][0]], policy == "uniform", 63297 + p
        )
        updates[policy] = dict(
            indices=[list(indices[j]) for j in asked],
            slots=[sum(word == k for word, _ in fresh.items) for k in LABELS],
            hash=digest_bank(fresh),
            codes=test(fresh, query),
        )
    return dict(
        speaker=PERSONS[p],
        initial=digest_bank(book),
        familiar=test(familiar, official),
        full=test(book, all_examples),
        subset=test(unseen, all_examples),
        updates=updates,
    )


def score(code, answers, limit=10):
    ensure(
        len(code) == len(answers) and all(v == "." or v in "0123456789"[:limit] for v in code),
        "invalid decoded tokens",
    )
    hits = sum(a == b for a, b in zip(code, answers, strict=True))
    missing = code.count(".")
    return hits, len(code) - hits - missing, missing


def evaluate(rows):
    answer = "".join(str(k) * 50 for k in range(10))
    held = "".join(str(k) * 30 for k in range(10))
    classic = "".join(str(k) * 5 for k in range(10))
    results = {}
    for key in ("familiar", "full", "subset", "unknown", "start", "uniform", "active"):
        results[key] = {}
        for method in POLICIES:
            values = []
            for item in rows:
                if key in ("uniform", "active"):
                    code = item["updates"][key]["codes"][method]
                    t = score(code, held)
                elif key == "start":
                    full = item["full"][method]
                    t = score("".join(v for i, v in enumerate(full) if not 5 <= i % 50 < 25), held)
                elif key == "unknown":
                    t = score(item["subset"][method][350:], answer[350:], 7)
                elif key == "subset":
                    t = score(item["subset"][method][:350], answer[:350], 7)
                else:
                    t = score(item[key][method], classic if key == "familiar" else answer)
                values.append(t)
            results[key][method] = np.sum(values, axis=0).tolist()
    return results


def audit(doc):
    ensure(
        doc["schema"] == "tfcd.sounds.v1"
        and doc["protocol"] == digest(PROTOCOL)
        and doc["dataset"] == SHA
        and doc["samples"]["pcm_unique"] == doc["samples"]["encoded_unique"] == 3000
        and len(bytes.fromhex(doc["samples"]["sha256"])) == 32,
        "different audio inputs",
    )
    rows = doc["rows"]
    ensure(tuple(item["speaker"] for item in rows) == PERSONS, "speaker mismatch")
    for p, item in enumerate(rows):
        for key in ("familiar", "full", "subset"):
            ensure(set(item[key]) == set(POLICIES), "missing condition")
        for name in ("uniform", "active"):
            change = item["updates"][name]
            pairs = change["indices"]
            ensure(
                len(pairs) == len(set(map(tuple, pairs))) == 20
                and all(0 <= k < 10 and 5 <= i < 25 for k, i in pairs),
                "invalid labels or test data",
            )
            ensure(
                change["slots"] == [min(8, 5 + sum(j == k for j, _ in pairs)) for k in range(10)]
                and len(bytes.fromhex(change["hash"])) == 32,
                "unexpected template count",
            )
            if name == "uniform":
                indices = [(k, i) for k in range(10) for i in range(5, 25)]
                np.random.default_rng(41180 + p).shuffle(indices)
                ref = np.random.default_rng(63297 + p)
                left = list(range(200))
                for pair in pairs:
                    used = int(ref.choice(left))
                    ensure(list(indices[used]) == pair, "random schedule")
                    left.remove(used)
    ensure(evaluate(rows) == doc["totals"], "changed speech scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data, meta = load(args.source)
    common = examples(data)
    rows = []
    for person in range(6):
        rows.append(trial(data, person, common))
        print("completed", person + 1, flush=True)
    doc = dict(
        schema="tfcd.sounds.v1",
        protocol=digest(PROTOCOL),
        dataset=SHA,
        samples=meta,
        rows=rows,
        totals=evaluate(rows),
    )
    audit(doc)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    for key, total in doc["totals"].items():
        print(key, total)
