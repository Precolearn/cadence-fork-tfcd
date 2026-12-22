"""Produce a reproducible, small offline classroom from the development cache only."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import grounded_eval as bench
import grounded_source as source
from scene_inquiry import Catalog, Teacher

from tfcd.artifacts import digest
from tfcd.trace import ensure

COURSE = "compositional_splits"
PRACTICE = 24
SEED = 301


def examples(train, dev):
    """Favour new sentences with different words and layouts. No solutions used."""
    known = {row.words for row in train}
    count = Counter()
    candidates = [(i, s) for i, s in enumerate(dev) if s.words not in known]
    random.Random(417).shuffle(candidates)
    used = set()
    selected = []
    for _ in range(PRACTICE):
        available = [(i, s) for i, s in candidates if s.words not in used]
        i, view = max(available, key=lambda pair: sum(4096 // (1 + count[t]) for t in set(pair[1].words)))
        selected.append(i)
        count.update(set(view.words))
        used.add(view.words)
    return selected


def row(i, view, actions):
    return [i, view.words, view.origin, view.facing, view.tiles, list(actions)]


def make(cache):
    folder = cache / COURSE
    index = bench.read(folder / "index.json")
    ensure(index["development"], "only the development cache may be used")
    bench.validate_cache(folder, index, False)
    pool, views = Catalog(folder).pool(SEED)
    teacher = Teacher(folder)
    lessons = [row(i, s, teacher.show(i)) for i, s in zip(pool, views, strict=True)]
    dev = list(source.sights(folder, "dev"))
    order = examples(views, dev)
    bench.validate_cache(folder, index, True)
    reference = list(source.frames(folder / "dev.gold"))
    homework = [row(i, dev[i], reference[i][1:]) for i in order]
    doc = dict(
        version=1,
        source=index["source"],
        ref=source.REF,
        seed=SEED,
        tokens=index["tokens"],
        lessons=lessons,
        practice=homework,
    )
    return (json.dumps(doc, separators=(",", ":"), sort_keys=True) + "\n").encode("ascii")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    blob = make(args.cache)
    if args.check:
        ensure(args.dest.read_bytes() == blob, "offline classroom changed")
    else:
        with args.dest.open("xb") as f:
            f.write(blob)
    print(digest(args.dest), len(blob))


if __name__ == "__main__":
    main()
