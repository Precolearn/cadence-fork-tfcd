"""Evaluate active word learning online and on frozen, independently reloaded rooms."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import door_gym

from tfcd.artifacts import digest, write
from tfcd.door_walk import STEPS, walk
from tfcd.door_words import Lexicon, infer
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tfcd.doors.v1"
CHECKS = (4, 8, 16, 32, 64)
METHODS = ("active", "literal", "exact", "cold", "survey", "presence", "reward")
SITES = tuple(door_gym.SITES)
ORIGINS = dict(four=200000, two=300000, strict4=400000, strict2=500000)
PREVIEW = 12
TRAIN = 64
HELD = 128


def files():
    return {
        k: digest(ROOT / k)
        for k in (
            "research/DOORS_PROTOCOL.md",
            "research/DOORS_PLAN.md",
            "tools/door_gym.py",
            "tools/door_eval.py",
            "tools/doors-requirements.txt",
            "src/tfcd/door_words.py",
            "src/tfcd/door_walk.py",
            "tests/test_door_words.py",
        )
    }


def seeds(dev, h, site, n):
    source = 100000 if site == "train" else ORIGINS[site]
    origin = source + 1000 * h if not dev else (source // 100000) * 1000 + 200 * h
    return range(origin, origin + n)


def options(method, book):
    return dict(
        literal=method == "literal",
        survey=method in ("survey", "presence", "reward"),
        book=book if method in ("exact", "cold") else None,
    )


def pack(method, model, book):
    if method == "cold":
        return b""
    if method == "exact":
        raw = bytearray(b"TFCDR001")
        for words, order in sorted(book.items()):
            raw.extend((len(words), *words, len(order), *order))
        return bytes(raw)
    return model.pack()


def resume(method, raw):
    if method == "cold":
        ensure(raw == b"", "unexpected cold memory")
        return Lexicon(), {}
    if method == "exact":
        ensure(raw.startswith(b"TFCDR001"), "invalid exact memory")
        i = 8
        book = {}
        while i < len(raw):
            n = raw[i]
            words = tuple(raw[i + 1 : i + n + 1])
            i += n + 1
            k = raw[i]
            book[words] = tuple(raw[i + 1 : i + 1 + k])
            i += k + 1
        ensure(pack(method, None, book) == raw, "exact memory changed")
        return Lexicon(), book
    return Lexicon.unpack(raw), {}


def learn(method, model, book, t):
    lesson = t.lesson()
    if lesson:
        if method == "exact":
            if lesson.success:
                book[t.words] = t.selected
        elif method != "cold":
            model = model.revise(lesson, presence=method != "reward", reward=method != "presence")
            ensure(model.worlds, "stationary model contradicted")
    return model


def add(c, t, new):
    paid = int(t.outcome == "hit")
    c["episodes"] += 1
    c["hits"] += paid
    c[t.outcome] += 1
    c["unanswered"] += int(not t.selected)
    c["toggles"] += len(t.toggled)
    c["steps"] += len(t.actions)
    c["turns"] += sum(x in (0, 1) for x in t.actions)
    c["scans"] += t.scans
    c["early_scan"] += int(t.scans < 3)
    c["ambiguous"] += int(t.options != 1)
    c["ambiguous_hit"] += int(t.options != 1) * paid
    key = "single" if len(t.words) <= 6 else "double"
    c[key] += 1
    c[key + "_hit"] += paid
    if new:
        c["novel"] += 1
        c["novel_hit"] += paid


def counts(c):
    fields = [
        "episodes",
        "hits",
        "hit",
        "miss",
        "early",
        "unseen",
        "unreachable",
        "budget",
        "interrupted",
        "obstructed",
        "unanswered",
        "toggles",
        "steps",
        "turns",
        "scans",
        "early_scan",
        "ambiguous",
        "ambiguous_hit",
        "single",
        "single_hit",
        "double",
        "double_hit",
        "novel",
        "novel_hit",
        "contrast",
        "contrast_hit",
        "paired",
        "paired_hit",
    ]
    return {k: c[k] for k in fields}


def score_pairs(c, pairs):
    """Pair same spoken arguments in the same positions with different links."""
    for variants in pairs.values():
        if len(variants) == 2:
            (n1, h1), (n2, h2) = variants.values()
            c["contrast"] += n1 + n2
            c["contrast_hit"] += h1 + h2
            c["paired"] += 1
            c["paired_hit"] += int(n1 + n2 == h1 + h2)


def trial_record(t):
    return [
        t.words,
        t.visible,
        t.scans,
        t.worlds,
        t.support,
        t.options,
        t.selected,
        t.actions,
        t.toggled,
        t.outcome,
    ]


def line(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode() + b"\n"


def replay(words, trace, model, config):
    pos = 49

    def advance(a):
        nonlocal pos
        piece = trace[pos : pos + 52]
        ensure(
            len(piece) == 52 and a == piece[0] and piece[1] in (0, 1) and piece[2] in (0, 1),
            "unexpected movement",
        )
        pos += 52
        return piece[3:], bool(piece[1]), bool(piece[2])

    opts = config.copy()
    book = opts.pop("book")
    t = walk(
        words, trace[:49], advance, model, **opts, recall=None if book is None else book.get(words, ())
    )
    ensure(pos == len(trace), "extra steps")
    return t


class Stream:
    def __init__(self, envs, f, check):
        self.envs = envs
        self.f = f
        self.check = check
        self.common = hashlib.sha256()
        self.room = hashlib.sha256()

    def play(self, seed, site, encoder, memory, history, method):
        cfg = options(method, history)
        if self.check:
            row = self.f.readline(16384)
            s, mission, data, _ = json.loads(row)
            ensure(s == seed, "incorrect episode")
            trace = bytes.fromhex(data)
            t = replay(encoder.encode(mission), trace, memory, cfg)
            ensure(row == line([seed, mission, data, trial_record(t)]), "changed prediction")
        else:
            trace = bytearray()
            t, mission, _ = door_gym.episode(self.envs[site], seed, encoder, memory, **cfg, log=trace)
            self.f.write(line([seed, mission, trace.hex(), trial_record(t)]))
        ensure(
            0 <= len(t.actions) <= STEPS and len(t.toggled) <= 2 and 49 <= len(trace) <= 49 + 52 * STEPS,
            "invalid trial",
        )
        # Normalize sensor IDs for independent comparison across complete code swaps.
        original = {encoder.sensors[i]: i for i in range(6)}
        raw = bytearray(trace)
        for i in range(0, len(raw), 52):
            for j in range(i, i + 49):
                v = raw[j]
                if v >= 3:
                    raw[j] = original[(v - 3) % 6] + (9 if v >= 9 else 3)
        self.room.update(line([seed, mission, raw[:49].hex()]))
        self.common.update(line([seed, mission, t.scans, t.worlds, t.support, t.options, t.outcome]))
        self.common.update(raw)
        return t, mission


def evaluate(stream, dev, h, method, amount, site, encoder, raw, seen):
    model, book = resume(method, raw)
    count = Counter()
    pairs = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for seed in seeds(dev, h, site, PREVIEW if dev else HELD):
        t, mission = stream.play(seed, site, encoder.copy(), model, book, method)
        add(count, t, mission not in seen)
        if len(t.words) > 6:
            # Match arguments by text in the audit layer. A fresh encoder may assign
            # the same temporary ID to different unseen words on different trials.
            canonical = door_gym.Alphabet()
            tokens = canonical.encode(mission)
            inv = {i: k for k, i in canonical.seen.items()}
            args, link = infer(tokens).parse(tokens)
            p = pairs[tuple(inv[x] for x in args)][tuple(inv[x] for x in link)]
            p[0] += 1
            p[1] += int(t.outcome == "hit")
    score_pairs(count, pairs)
    ensure(pack(method, model, book) == raw, "test mutated the model")
    return dict(
        site=site,
        checkpoint=amount,
        counts=counts(count),
        size=len(raw),
        remaining=model.worlds.bit_count() if method not in ("cold", "exact") else None,
    )


def store(path, raw, check):
    if check:
        ensure(path.read_bytes() == raw, "checkpoint did not replay")
    else:
        with path.open("xb") as f:
            f.write(raw)
    return path.read_bytes()


def session(root, dev, h, method, recoded, envs, check):
    folder = root / f"{method}-{h:02d}"
    if not check:
        folder.mkdir()
    encoder = door_gym.Alphabet(recoded)
    memory = Lexicon()
    book = {}
    seen = set()
    stats = []
    train = Counter()
    curve = []
    path = folder / "episodes.jsonl.xz"
    with lzma.open(path, "rb" if check else "xb", preset=None if check else 1) as f:
        stream = Stream(envs, f, check)
        for i, seed in enumerate(seeds(dev, h, "train", TRAIN), start=1):
            t, mission = stream.play(seed, "four", encoder, memory, book, method)
            add(train, t, mission not in seen)
            seen.add(mission)
            memory = learn(method, memory, book, t)
            curve.append(memory.worlds.bit_count() if method not in ("cold", "exact") else len(book))
            if i in CHECKS:
                raw = store(folder / f"{i}.bin", pack(method, memory, book), check)
                table = store(folder / f"{i}.json", line(encoder.seen), check)
                saved = door_gym.Alphabet(recoded)
                saved.seen = json.loads(table)
                for site in SITES if i == 32 else ("four",):
                    stats.append(evaluate(stream, dev, h, method, i, site, saved, raw, seen))
        if check:
            ensure(f.read(1) == b"", "unconsumed episodes")
    return dict(
        h=h,
        method=method,
        counts=counts(train),
        curve=curve,
        stages=stats,
        behavior=stream.common.hexdigest(),
        rooms=stream.room.hexdigest(),
        files={p.name: digest(p) for p in sorted(folder.iterdir())},
    )


def run(root, dev, recoded, existing=None):
    check = existing is not None
    if not check:
        root.mkdir(mode=0o700)
    result = []
    with ExitStack() as stack:
        envs = {}
        if not check:
            for site in SITES:
                envs[site] = door_gym.create(site)
                stack.callback(envs[site].close)
        for h in range(2 if dev else 12):
            for method in METHODS:
                r = session(root, dev, h, method, recoded, envs, check)
                result.append(r)
                if not check:
                    print(
                        h,
                        method,
                        r["counts"]["hits"],
                        r["curve"][-1],
                        r["stages"][3]["counts"]["hits"],
                        flush=True,
                    )
    return dict(
        schema=SCHEMA,
        dev=dev,
        recoded=recoded,
        files=files(),
        sites=door_gym.SITES,
        versions=existing["versions"] if check else door_gym.packages(),
        runs=result,
    )


def audit(doc, root=None, *, replay_all=False):
    dev = doc["dev"]
    ensure(
        type(dev) is bool
        and doc["schema"] == SCHEMA
        and doc["files"] == files()
        and doc["sites"] == door_gym.SITES
        and type(doc["recoded"]) is bool,
        "wrong room contract",
    )
    ensure(
        doc["versions"]["minigrid"] == "3.3.0" and doc["versions"]["gymnasium"] == "1.4.0",
        "wrong simulator",
    )
    specs = [(h, m) for h in range(2 if dev else 12) for m in METHODS]
    ensure([(v["h"], v["method"]) for v in doc["runs"]] == specs, "wrong room cohorts")
    same = {}
    for v in doc["runs"]:
        h, method = v["h"], v["method"]
        ensure(v["rooms"] == same.setdefault(h, v["rooms"]), "different starting views")
        ensure(len(v["curve"]) == TRAIN and len(v["files"]) == 11, "wrong learning history")
        if method not in ("exact", "cold"):
            ensure(
                all(1 <= x <= 2880 for x in v["curve"])
                and v["curve"] == sorted(v["curve"], reverse=True),
                "lost consistency",
            )
        ensure(
            [(s["checkpoint"], s["site"]) for s in v["stages"]]
            == [(k, x) for k in CHECKS for x in (SITES if k == 32 else ("four",))],
            "changed sites",
        )
        for a in v["stages"]:
            k = a["checkpoint"]
            if method not in ("cold", "exact"):
                ensure(
                    a["remaining"] == v["curve"][k - 1] and 373 <= a["size"] <= 416,
                    "wrong grammar snapshot",
                )
        for i, g in enumerate([v, *v["stages"]]):
            c = g["counts"]
            n = TRAIN if i == 0 else PREVIEW if dev else HELD
            ensure(
                n
                == c["episodes"]
                == c["single"] + c["double"]
                == sum(
                    c[x]
                    for x in (
                        "hit",
                        "miss",
                        "early",
                        "unseen",
                        "unreachable",
                        "budget",
                        "interrupted",
                        "obstructed",
                    )
                )
                and c["hit"] == c["hits"] == c["single_hit"] + c["double_hit"] <= n
                and c["contrast_hit"] <= c["contrast"] <= c["double"]
                and c["paired_hit"] <= c["paired"] <= c["contrast"] // 2
                and c["novel_hit"] <= c["novel"] <= n
                and c["turns"] <= c["steps"] <= STEPS * n
                and c["scans"] <= 3 * n
                and c["toggles"] <= 2 * n
                and c["unanswered"] <= n - c["hit"]
                and all(type(x) is int and x >= 0 for x in c.values()),
                "inconsistent performance",
            )
        if root:
            folder = root / f"{method}-{h:02d}"
            ensure(
                v["files"] == {p.name: digest(p) for p in sorted(folder.iterdir())}, "different room log"
            )
    if root:
        ensure(json.loads((root / "report.json").read_bytes()) == doc, "invalid stored report")
        if replay_all:
            ensure(
                run(root, dev, doc["recoded"], existing=doc) == doc,
                "failed to reproduce local experience",
            )


def agree(a, b):
    ensure(not a["recoded"] and b["recoded"], "order original first")

    def common(d):
        return {**d, "recoded": False, "runs": [{**v, "files": {}} for v in d["runs"]]}

    ensure(common(a) == common(b), "recoding changed a trajectory")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--development", action="store_true")
    p.add_argument("--compare", type=Path)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    path = args.root / "report.json"
    if args.audit:
        doc = json.loads(path.read_bytes())
    else:
        doc = run(args.root, args.development, args.compare is not None)
        write(path, doc)
    audit(doc, args.root, replay_all=args.audit)
    if args.compare:
        agree(json.loads(args.compare.read_bytes()), doc)
    print("verified", len(doc["runs"]), "lifetimes")
