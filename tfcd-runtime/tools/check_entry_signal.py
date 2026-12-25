"""Independently solve for the largest number of robust first wins at each ticket cap."""

import argparse
import gzip
import hashlib
import json
import struct
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from check_last_vote import bill
from check_paired_receipt import split_rows
from check_qualified_check import offers
from check_query_cost import prepare
from check_validity import ROOT, require, sha


def join(left, right):
    """The two functions give maximum gain within a given charge."""
    if len(left) < len(right):
        left, right = right, left
    if len(right) == 1:
        return left + right[0]
    out = np.zeros(len(left) + len(right) - 1, np.int32)
    for j in (0, *list(np.flatnonzero(np.diff(right) > 0) + 1)):
        area = out[j : j + len(left)]
        np.maximum(area, left + right[j], out=area)
    np.maximum.accumulate(out, out=out)
    return out


@lru_cache(maxsize=512)
def prices(early, late, wins, required):
    floor = 3 * (1 + int(early > 0)) if required else 0

    def tariff(count):
        if not required:
            return bill(count)
        if not count:
            return 3
        return bill(count) + (0 if wins else 2)

    fees = []
    for q in range(early + late + 1 - int(wins and not required)):
        amount = tariff(q)
        if early:
            amount += tariff(max(0, q - late))
        fees.append(amount - floor)
    return np.searchsorted(fees, np.arange(fees[-1] + 1), side="right").astype(np.int32) - 1


def possibilities(paths):
    n = 0
    free = locked = np.zeros(1, np.int32)
    for wins, world, early, late in paths:
        if world != 3:
            continue
        n += wins
        free = join(free, prices(early, late, wins, False))
        locked = join(locked, prices(early, late, wins, True))
    if not n:
        return n, free
    # Three receipts are required on each path of this class, even on a
    # non-returning path or one with no positive outcomes.
    base = 3 * len(paths)
    size = base + len(locked)
    out = np.pad(free, (0, max(size - len(free), 0)), mode="edge")[:size]
    out[base:] = np.maximum(locked, out[base:])
    return n, out


def evaluate(groups, goal, limit, room):
    answer = np.zeros(1, np.int32)
    simple = cost = 0
    for group in groups.values():
        starts, curve = possibilities(group)
        if starts > room:
            cost += 3 * len(group)
            simple += 1
        answer = join(answer, curve)
    require(int(answer[-1]) == goal + room, "full profit")
    ceiling = np.searchsorted(answer, np.arange(goal + room + 1))
    binary = struct.pack(f"<{len(ceiling)}I", *ceiling)
    return dict(
        groups=len(groups),
        forced=simple,
        base=cost,
        needed=int(ceiling[goal]),
        possible=int(answer[min(limit, len(answer) - 1)]),
        curve=hashlib.sha256(binary).hexdigest(),
    )


def verify_one(rows, meta, reference):
    off = meta["origin"]
    ids = range(meta["draws"][0] - off, meta["draws"][1] - off + 1)
    tracks = defaultdict(list)
    goal = 0
    for frame, event in zip(rows, prepare(rows, draws=ids), strict=True):
        key = frame[1:6]
        tracks[key].append((event[0], int.from_bytes(frame[7:9], "big"), event[5] > 0, frame))
        if key[4] == 3:
            goal += event[5]
    require(goal == reference["goal"], "return goal")
    count = capacity = 0
    views = {k: defaultdict(list) for k in ("signal", "blank", "answer", "support", "clock", "both")}
    history = defaultdict(dict)
    for code, route in tracks.items():
        eligible = list(offers(sorted(route, key=lambda e: e[1]), "started"))
        if not eligible:
            continue
        count += 1
        side, index, model, _, world = code
        gen = np.random.default_rng([25122641, side, index + off, model])
        gen.integers(160, 241)
        stop = int(gen.integers(420, 501))
        early = late = 0
        for _, tick, plus, frame in eligible:
            if tick < stop and world >= 2:
                history[code[:-1], tick][world] = frame[6:]
            if plus and world == 3:
                if tick < stop:
                    early += 1
                else:
                    late += 1
        capacity += early + late
        k, t, y, fr = eligible[0]
        detail = (k, fr[13], bytes(fr[16:]))
        item = (int(y), world, early, late)
        views["blank"][None].append(item)
        views["signal"][k].append(item)
        views["answer"][k, fr[13]].append(item)
        views["support"][detail].append(item)
        views["clock"][k, t].append(item)
        views["both"][detail, t].append(item)
    require(
        all(set(both) == {2, 3} and both[2] == both[3] for both in history.values()), "matched prehistory"
    )
    limit = reference["cap"]
    slack = capacity - goal
    result = {k: evaluate(paths, goal, limit, slack) for k, paths in views.items()}
    result["free"] = reference["sets"]["started"]["one"]
    signals = []
    for key, batch in sorted(views["signal"].items()):
        signs = [w for w, _, _, _ in batch]
        back = [w for w, world, _, _ in batch if world == 3]
        signals.append([key, len(batch), sum(signs), len(back), sum(back)])
    return dict(goal=goal, cap=limit, slack=slack, entries=count, signals=signals, views=result)


def verify(folders, report):
    ev = ROOT / "research/evidence"
    result = json.loads(report.read_bytes())
    parent = ev / "last-vote.json"
    previous = json.loads(parent.read_bytes())["panels"]
    panels = {}
    for folder, name in zip(
        folders, ("qualified-check", "paired-replay", "personal-limit", "veto-memory"), strict=True
    ):
        trace = json.loads((ev / (name + ".json")).read_bytes())["trace"]
        require(trace == json.loads((folder / "trace.json").read_bytes()), "trace")
        for key, meta in trace["trials"].items():
            require(key not in panels, "overlap")
            with gzip.open(folder / (key + ".bin.gz")) as stream:
                record = stream.read(19 * meta["events"] + 1)
            require(hashlib.sha256(record).hexdigest() == meta["disputes"], "digest")
            current = {
                name: verify_one(items, meta, previous[key][name]) for name, items in split_rows(record)
            }
            require(current == result["panels"][key], "price table " + key)
            panels[key] = current
            print(key, flush=True)
    require(
        len(panels) == 31
        and set(panels) == set(previous)
        and result
        == dict(
            schema="tfcd.entry-signal.v1",
            protocol=sha(ev.parent / "ENTRY_SIGNAL_PROTOCOL.md"),
            parent=sha(parent),
            fields=["key", "paths", "wins", "returns", "return_wins"],
            panels=panels,
        ),
        "panels",
    )
    print("Verified the attainable-gain relaxations and every marginal ticket threshold for 62 rows.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs=4, type=Path)
    p.add_argument("report", type=Path)
    verify(**vars(p.parse_args()))
