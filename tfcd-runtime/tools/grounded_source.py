"""Fingerprint, then stream only the visible parts of the two gSCAN corpora."""

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from urllib.request import urlopen

from tfcd.artifacts import digest, write
from tfcd.tiles import MAX_STEPS, UNKNOWN, Sight, Tile
from tfcd.trace import ensure

REF = "29d2247dff8f060f81910092a3bc01eef6874ff7"
BASE = f"https://raw.githubusercontent.com/LauraRuis/groundedSCAN/{REF}/"
SOURCE = {
    "compositional_splits": (
        86085779,
        "92228fef0551c5ac1de349c34a91ab714a159bd3f07979bd9704e1a89c7431f9",
    ),
    "target_length_split": (56002916, "6c506c9174c29d82aa4907f26d342c49cfce9fe6b970242bebcde8d540a9797c"),
}
LICENSE = (1066, "44c48f5a3ef8a5c399bc8df0cc1a6bb4f035b03a86fd3dee241b47efef88af53")
# Only demonstration actions, never compared to command text.
ACTIONS = ("turn left", "turn right", "stay", "walk", "push", "pull")
OPEN = re.compile(rb'^        "([a-z0-9_]+)": \[\n$')
EMPTY = re.compile(rb'^        "[a-z0-9_]+": \[\],?\n$')


def archives(root, fetch=False):
    if fetch:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    files = {f"data/{k}.zip": p for k, p in SOURCE.items()}
    for name, (size, sha) in {"LICENSE": LICENSE, **files}.items():
        dest = root / Path(name).name
        if fetch and not dest.exists():
            with urlopen(BASE + name, timeout=150) as client:
                data = client.read(size + 1)
            ensure(len(data) == size and hashlib.sha256(data).hexdigest() == sha, "bad download")
            with dest.open("xb") as f:
                f.write(data)
        ensure(dest.stat().st_size == size and digest(dest) == sha, f"wrong source {name}")


def cell(p, side):
    y, x = int(p["row"]), int(p["column"])
    ensure(0 <= y < side and 0 <= x < side, "cell outside the grid")
    return side * y + x


def one(bits):
    ensure(bits.count("1") == 1 and set(bits) <= {"0", "1"}, "invalid feature")
    return bits.index("1")


def tile(value, side):
    vec = value["vector"]
    ensure(len(vec) == 11, "different feature dimensions")
    return Tile(cell(value["position"], side), one(vec[:4]) + 1, one(vec[4:7]), one(vec[7:]))


def observation(record, vocab, training):
    scene = record["situation"]
    side = int(scene["grid_size"])
    ensure(side in (6, 12) and not scene["carrying_object"], "unsupported scene")
    code = []
    for word in record["command"].split(","):
        ensure(word, "empty word")
        if training:
            vocab.setdefault(word, len(vocab))
            ensure(len(vocab) < UNKNOWN, "too many words")
        code.append(vocab.get(word, UNKNOWN))
    items = tuple(sorted(tile(t, side) for t in scene["placed_objects"].values()))
    value = Sight(
        tuple(code), cell(scene["agent_position"], side), int(scene["agent_direction"]), items, side
    )
    value.check()
    return value


def pack(view):
    data = bytearray([view.side, view.origin, view.facing, len(view.words), *view.words])
    for t in view.tiles:
        data.extend((t.cell, (t.rank - 1) * 12 + t.form * 4 + t.hue))
    return bytes(data)


def unpack(data):
    side, origin, facing, n = data[:4]
    pos = 4 + n
    if pos >= len(data) or (len(data) - pos) % 2:
        raise ValueError("bad scene length")
    items = tuple(
        Tile(c, 1 + k // 12, k // 4 % 3, k % 4)
        for c, k in zip(data[pos::2], data[pos + 1 :: 2], strict=True)
    )
    return Sight(tuple(data[4:pos]), origin, facing, items, side)


def demonstration(record):
    actions = bytes(ACTIONS.index(x) for x in record["target_commands"].split(","))
    ensure(0 < len(actions) <= MAX_STEPS, "invalid action count")
    return actions


def answer(record, train):
    demo = demonstration(record)
    if train:
        return demo
    # Kept only for the scorer. Never enters either observations or demonstrations.
    scene = record["situation"]
    return bytes([cell(scene["target_object"]["position"], int(scene["grid_size"]))]) + demo


def records(reader, parse):
    body = []
    inside = False
    for line in reader:
        if line in (b"        ],\n", b"        ]\n"):
            ensure(not inside, "truncated row")
            return
        if not parse:
            continue
        if line == b"            {\n":
            ensure(not inside, "unexpected row")
            inside = True
        ensure(inside, "expected a row")
        if line in (b"            },\n", b"            }\n"):
            body.append(b"}")
            yield json.loads(b"".join(body))
            inside = False
            body = []
        else:
            body.append(line)
    raise ValueError("truncated group")


def frame(payload):
    return len(payload).to_bytes(2, "little") + payload


def frames(path):
    with path.open("rb") as f:
        while header := f.read(2):
            ensure(len(header) == 2, "truncated record length")
            n = int.from_bytes(header, "little")
            row = f.read(n)
            ensure(n and len(row) == n, "bad record")
            yield row


def sights(folder, group):
    return map(unpack, frames(folder / (group + ".seen")))


def lessons(folder):
    return zip(sights(folder, "train"), frames(folder / "train.demo"), strict=True)


def stream(reader, out, dev_only):
    for line in reader:
        if line == b'    "examples": {\n':
            break
    else:
        raise ValueError("no examples")
    result = {}
    vocab = {}
    for line in reader:
        if line in (b"    }\n", b"    },\n"):
            break
        if EMPTY.fullmatch(line):
            continue
        hit = OPEN.fullmatch(line)
        ensure(hit is not None, "unexpected group")
        key = hit[1].decode("ascii")
        train = key == "train"
        if dev_only and key not in ("train", "dev"):
            for _ in records(reader, False):
                raise AssertionError
            continue
        ensure((train or "train" in result) and key not in result, "unexpected split order")
        a = out / (key + ".seen")
        b = out / (key + (".demo" if train else ".gold"))
        count = 0
        with a.open("xb") as visible, b.open("xb") as scored:
            for row in records(reader, True):
                visible.write(frame(pack(observation(row, vocab, train))))
                scored.write(frame(answer(row, train)))
                count += 1
        ensure(count > 0, "empty group")
        result[key] = dict(count=count, seen=digest(a), labels=digest(b))
        print(out.name, key, count, flush=True)
    else:
        raise ValueError("incomplete dataset")
    ensure({"train", "dev"} <= result.keys(), "missing development set")
    return result, list(vocab)


def build(root, cache, dev_only):
    cache.mkdir(mode=0o700)
    for series, (_, sha) in SOURCE.items():
        folder = cache / series
        folder.mkdir(mode=0o700)
        with (
            zipfile.ZipFile(root / (series + ".zip")) as z,
            z.open(series + "/dataset.txt") as raw,
            io.BufferedReader(raw, 1 << 20) as reader,
        ):
            counts, tokens = stream(reader, folder, dev_only)
            while reader.read(1 << 20):
                pass
        write(
            folder / "index.json",
            dict(schema=1, source=sha, development=dev_only, groups=counts, tokens=tokens),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--development", action="store_true", help="skip all held rows")
    args = parser.parse_args()
    archives(args.source, args.fetch)
    build(args.source, args.cache, args.development)


if __name__ == "__main__":
    main()
