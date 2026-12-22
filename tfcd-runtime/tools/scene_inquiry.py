"""Equal-budget teaching on the two development splits only."""

import argparse
import hashlib
import random
import time
from array import array
from collections import Counter
from pathlib import Path

import grounded_eval as bench
import grounded_source as source

from tfcd.artifacts import digest, write
from tfcd.lesson_store import pack, restore
from tfcd.scene_inquiry import STRATEGIES, choose, offer
from tfcd.scene_rules import LessonBook
from tfcd.trace import ensure

SCHEMA = "tfcd.scene.inquiry.v1"
SIZES = (4, 8, 16, 32, 64, 128)
SEEDS = range(301, 313)
POOL = 384


def files():
    return {
        **bench.files(),
        **{
            p: digest(bench.ROOT / p)
            for p in (
                "research/SCENE_INQUIRY_PROTOCOL.md",
                "tools/scene_inquiry.py",
                "src/tfcd/scene_inquiry.py",
                "tests/test_scene_inquiry.py",
            )
        },
    }


class Catalog:
    """Index just the visible word IDs. Nothing about actions enters sampling."""

    def __init__(self, folder):
        self.raw = list(bench.raw_sights(folder, "train"))
        self.rows = {}
        for i, raw in enumerate(self.raw):
            for word in set(raw[4 : 4 + raw[3]]):
                if word not in self.rows:
                    self.rows[word] = array("I")
                self.rows[word].append(i)

    def pool(self, seed):
        rng = random.Random(seed)
        chosen = dict.fromkeys(rng.choice(self.rows[k]) for k in sorted(self.rows))
        ensure(len(chosen) <= POOL <= len(self.raw), "bad pool")
        while len(chosen) < POOL:
            chosen[rng.randrange(len(self.raw))] = None
        order = list(chosen)
        rng.shuffle(order)
        return order, tuple(source.unpack(self.raw[i]) for i in order)


class Teacher:
    """Read only requested traces. The lookup offsets are private to this object."""

    def __init__(self, folder):
        self.path = folder / "train.demo"
        self.index = array("Q")
        with self.path.open("rb") as f:
            while raw := f.read(2):
                ensure(len(raw) == 2, "short length")
                self.index.append(f.tell() - 2)
                f.seek(int.from_bytes(raw, "little"), 1)
            ensure(f.tell() == self.path.stat().st_size, "incomplete demonstration")
        self.asked = 0

    def show(self, i):
        with self.path.open("rb") as f:
            f.seek(self.index[i])
            size = int.from_bytes(f.read(2), "little")
            actions = f.read(size)
            ensure(len(actions) == size > 0, "missing demonstration")
        self.asked += 1
        return actions


def schedule(visible, order, teacher, mode):
    ready = time.process_time_ns()
    pool = tuple(offer(v, analyze=mode == "contrast") for v in visible)
    setup = time.process_time_ns() - ready
    used = 0
    b = LessonBook()
    seen = set()
    taught = set()
    selected = []
    rejected = {}
    snapshots = {}
    times = {}
    before = teacher.asked
    for n in range(1, SIZES[-1] + 1):
        begin = time.process_time_ns()
        proposal = choose(b, pool, seen, mode)
        used += time.process_time_ns() - begin
        i = proposal.index
        ensure(i not in seen, "repeated request")
        selected.append(order[i])
        seen.add(i)
        taught.add(visible[i].words)
        example = teacher.show(order[i])
        try:
            b.learn(visible[i], example)
        except ValueError as exc:
            rejected[str(n)] = str(exc)
        if n in SIZES:
            data = pack(b)
            b = restore(data)
            snapshots[str(n)] = (data, frozenset(taught))
            times[str(n)] = used
        ensure(teacher.asked - before == n, "different teaching budget")
    return dict(
        selected=selected, rejected=rejected, snapshots=snapshots, times=dict(prepare=setup, select=times)
    )


def evaluate(snapshot, dev):
    data, taught = snapshot
    b = restore(data)
    guide = b.compile()
    digest_out = hashlib.sha256()
    c = Counter(dict(exact=0, novel=0, novel_exact=0, cell=0, declined=0))
    for visible, truth in dev:
        reply = guide.predict(visible)
        digest_out.update(bench.response(reply))
        correct = reply.actions == truth[1:]
        new = visible.words not in taught
        c["exact"] += int(correct)
        c["novel"] += int(new)
        c["novel_exact"] += int(correct and new)
        c["cell"] += int(reply.cell == truth[0])
        c["declined"] += int(reply.actions is None)
    return dict(
        **c,
        count=len(dev),
        accepted=b.lessons,
        tokens=len(b.clues),
        size=len(data),
        model=hashlib.sha256(data).hexdigest(),
        output=digest_out.hexdigest(),
    )


def experiment(folder):
    index = bench.read(folder / "index.json")
    ensure(index["development"] is True, "use the isolated development cache")
    bench.validate_cache(folder, index, False)
    catalog = Catalog(folder)
    teacher = Teacher(folder)
    ensure(
        len(teacher.index) == len(catalog.raw) == index["groups"]["train"]["count"],
        "index length mismatch",
    )
    runs = []
    for seed in SEEDS:
        order, views = catalog.pool(seed)
        results = {m: schedule(views, order, teacher, m) for m in STRATEGIES}
        runs.append(dict(seed=seed, pool=order, methods=results))
    # The entire schedule is now fixed. Development labels cannot tune requests.
    bench.validate_cache(folder, index, True)
    dev = tuple(zip(source.sights(folder, "dev"), source.frames(folder / "dev.gold"), strict=True))
    for run in runs:
        for method in run["methods"].values():
            method["checkpoints"] = {k: evaluate(v, dev) for k, v in method.pop("snapshots").items()}
        print(
            folder.name,
            run["seed"],
            *[run["methods"][m]["checkpoints"]["32"]["exact"] for m in STRATEGIES],
            flush=True,
        )
    return dict(
        index=digest(folder / "index.json"),
        seeded=runs,
        count=len(dev),
        train=len(catalog.raw),
        requests=teacher.asked,
    )


def audit(doc, cache=None, replay=False):
    ensure(
        doc["schema"] == SCHEMA
        and doc["files"] == files()
        and doc["sizes"] == list(SIZES)
        and doc["series"].keys() == source.SOURCE.keys(),
        "incorrect classroom study",
    )
    for key, record in doc["series"].items():
        runs = record["seeded"]
        n = record["count"]
        ensure(
            [x["seed"] for x in runs] == list(SEEDS)
            and record["requests"] == len(SEEDS) * len(STRATEGIES) * SIZES[-1],
            "invalid population",
        )
        if cache:
            folder = cache / key
            ensure(digest(folder / "index.json") == record["index"], "changed development input")
            index = bench.read(folder / "index.json")
            ensure(
                index["development"]
                and n == index["groups"]["dev"]["count"]
                and record["train"] == index["groups"]["train"]["count"],
                "incorrect denominators",
            )
            if replay:
                catalog = Catalog(folder)
                teacher = Teacher(folder)
        for run in runs:
            ids = run["pool"]
            ensure(
                len(set(ids)) == len(ids) == POOL
                and min(ids) >= 0
                and max(ids) < record["train"]
                and set(run["methods"]) == set(STRATEGIES),
                "changed pool",
            )
            if cache and replay:
                order, views = catalog.pool(run["seed"])
                ensure(order == ids, "different pool draw")
            for mode, entry in run["methods"].items():
                selected = entry["selected"]
                periods = entry["times"]["select"]
                ensure(
                    len(set(selected)) == len(selected) == SIZES[-1]
                    and set(selected) <= set(ids)
                    and (mode != "shuffle" or selected == ids[: SIZES[-1]])
                    and entry["times"]["prepare"] > 0
                    and set(entry["checkpoints"]) == set(map(str, SIZES)) == periods.keys(),
                    "invalid questions",
                )
                if cache and replay:
                    new = schedule(views, order, teacher, mode)
                    ensure(
                        new["selected"] == selected and new["rejected"] == entry["rejected"],
                        "choice replay failed",
                    )
                prev = 0
                for cut in SIZES:
                    row = entry["checkpoints"][str(cut)]
                    ensure(
                        row["count"] == n
                        and 0 <= row["cell"] <= n
                        and 0 <= row["declined"] <= n
                        and 0 <= row["exact"] <= n - row["declined"]
                        and 0 <= row["novel_exact"] <= min(row["exact"], row["novel"])
                        and row["novel"] <= n
                        and row["accepted"] + sum(int(k) <= cut for k in entry["rejected"]) == cut
                        and prev <= periods[str(cut)]
                        and row["size"] > 0,
                        "wrong checkpoint",
                    )
                    prev = periods[str(cut)]
                    if cache and replay:
                        model = new["snapshots"][str(cut)][0]
                        ensure(
                            hashlib.sha256(model).hexdigest() == row["model"], "wrong checkpoint state"
                        )


def agree(a, b):
    from copy import deepcopy

    def content(doc):
        result = deepcopy(doc)
        for corpus in result["series"].values():
            for run in corpus["seeded"]:
                for method in run["methods"].values():
                    del method["times"]
        return result

    ensure(content(a) == content(b), "different choices or answers")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    ensure(not args.out.exists(), "choose a new output")
    doc = dict(
        schema=SCHEMA,
        files=files(),
        sizes=list(SIZES),
        series={k: experiment(args.cache / k) for k in source.SOURCE},
    )
    audit(doc, args.cache)
    write(args.out, doc)
    if args.compare:
        agree(bench.read(args.compare), doc)
        print("choices and predictions identical")


if __name__ == "__main__":
    main()
