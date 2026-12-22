"""Class-incremental active naming. Only a selected index is sent to the teacher."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from grounding_eval import LABELS, SHA, load

from tfcd.field import BATCH, CHANNELS, MAX_DISTANCE, MIN_GAP, PER_WORD, RADIUS, Lexicon, encode
from tfcd.trace import ensure

SEEDS = (200, 201, 202, 203)
MODES = ("active", "uniform", "shifted", "all")
PHASES = (6, 12, 19)
DEMO = (0, 3, 4, 11, 16, 17)


def episode(person, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, person]))
    order = rng.permutation(19)
    start = 0
    for end in PHASES:
        available = np.arange(19 * 60).reshape(19, 60)[order[start:end], :30].ravel()
        blocks = rng.permutation(available).reshape(-1, BATCH)
        random = rng.integers(BATCH, size=len(blocks))
        yield blocks, random, order, end
        start = end


def evaluate(book, observations, truth, channel):
    labels = np.asarray([LABELS.index(w) for w in book.names])
    index, d, gap = book.rank(channel, observations)
    keep = (d <= MAX_DISTANCE) & (gap >= MIN_GAP)
    hit = labels[index] == truth
    return dict(
        n=len(truth), correct=int(hit.sum()), answered=int(keep.sum()), accepted=int((keep & hit).sum())
    )


def attempt(x, person, seed, mode):
    train = x[person].reshape(-1, 3, x.shape[-1])
    book = Lexicon()
    stages = []
    questions = hashlib.sha256()
    for blocks, random, order, end in episode(person, seed):
        for indices, r in zip(blocks, random, strict=True):
            batch = train[indices]
            if mode == "all":
                choice = range(len(batch))
            elif mode == "uniform":
                choice = [int(r)]
            else:
                choice = [book.select(batch[:, 0]).index]
            for i in choice:
                # No other class identifiers, expected labels or reference predictions enter the learner.
                selected = int(indices[i])
                questions.update(selected.to_bytes(2, "little"))
                shown = batch[i].copy()
                if mode == "shifted":
                    shown[1:] = batch[(i + 1) % BATCH, 1:]
                book.teach(LABELS[selected // 60], shown)
        packed = book.pack()
        book = Lexicon.restore(packed)
        ensure(book.pack() == packed, "changed archive")

        def score(subject, ids, axis=0, book=book):
            return evaluate(
                book,
                x[subject, ids, 30:, axis].reshape(-1, x.shape[-1]),
                np.repeat(ids, 30),
                CHANNELS[axis],
            )

        stages.append(
            dict(
                available=end,
                words=len(book.names),
                lessons=book.lessons,
                slots=book.slots,
                size=len(packed),
                old=score(person, order[:6]),
                current=score(person, order[:end]),
                novel=score(person, order[end:]) if end != 19 else None,
            )
        )
    return dict(
        person=person + 1,
        seed=seed,
        mode=mode,
        stages=stages,
        questions=questions.hexdigest(),
        same={k: score(person, order, j) for j, k in enumerate(CHANNELS)},
        other={k: score((person + 1) % 8, order, j) for j, k in enumerate(CHANNELS)},
    )


def aggregate(rows):
    def counts(t):
        return {k: sum(d[k] for d in t) for k in ("n", "answered", "accepted", "correct")}

    def stage(i):
        items = [v["stages"][i] for v in rows]
        return dict(
            available=PHASES[i],
            lessons=items[0]["lessons"],
            words=sum(r["words"] for r in items),
            minimum_words=min(r["words"] for r in items),
            slots=sum(r["slots"] for r in items),
            largest_bytes=max(r["size"] for r in items),
            old=counts([r["old"] for r in items]),
            current=counts([r["current"] for r in items]),
            novel=counts([r["novel"] for r in items]) if i < 2 else None,
        )

    return dict(
        runs=len(rows),
        stages=[stage(j) for j in range(3)],
        same={k: counts([v["same"][k] for v in rows]) for k in CHANNELS},
        other={k: counts([v["other"][k] for v in rows]) for k in CHANNELS},
        by_person=[
            sum(v["same"]["torso"]["correct"] for v in rows if v["person"] == p) for p in range(1, 9)
        ],
    )


def study(x):
    rows = []
    totals = {}
    for mode in MODES:
        observations = [attempt(x, p, s, mode) for p in range(8) for s in SEEDS]
        totals[mode] = aggregate(observations)
        rows.extend(observations)
        t = totals[mode]
        print(mode, t["same"]["torso"], t["stages"][-1]["words"], flush=True)
    for r in rows:
        ensure(
            [s["lessons"] for s in r["stages"]]
            == [k * (30 if r["mode"] == "all" else 3) for k in PHASES],
            "teacher budget",
        )
    q = {(r["person"], r["seed"]): r["questions"] for r in rows if r["mode"] == "active"}
    ensure(
        all(q[r["person"], r["seed"]] == r["questions"] for r in rows if r["mode"] == "shifted"),
        "mismatched selection",
    )
    return dict(
        schema="tfcd.field.v1",
        dataset=SHA,
        protocol="FIELD_PROTOCOL.md",
        seed=list(SEEDS),
        batch=BATCH,
        per_word=PER_WORD,
        radius=RADIUS,
        distance=MAX_DISTANCE,
        gap=MIN_GAP,
        totals=totals,
        rows=rows,
    )


def demo_bytes(x):
    raw = x[0, np.array(DEMO)]
    # 6 x (30 training + 30 held-back) x 3 sites. Raw time series are not included.
    return raw.astype("<f4").tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    opts = ap.parse_args()
    opts.output.mkdir(parents=True, exist_ok=False)
    x = encode(load(opts.source)[0])
    demo = demo_bytes(x)
    (opts.output / "field.bin").write_bytes(demo)
    result = study(x)
    result["demonstration"] = hashlib.sha256(demo).hexdigest()
    with (opts.output / "field.json").open("x", encoding="utf-8") as f:
        print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
