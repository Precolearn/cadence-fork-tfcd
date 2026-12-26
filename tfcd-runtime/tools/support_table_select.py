"""Freeze one zero/positive support table using only the existing five panels."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from disagreement_route_eval import WIDTH
from disagreement_route_scores import BANDS, WORLDS
from fault_eval import demand, save
from intent_quota_scores import PARENT, PRIOR, panels
from live_context_eval import ROOT
from zero_point_scores import SEEDS

from tfcd.artifacts import digest

PLAN = "ca658e9618e6977501cdf9b98dda0dd8f6d1355c3697faccb548e80f5e652145"
CODE = "61696c3393746f651ac8344cdeb7b93dc8ac6313f9e32e1a5dfb4e0627eae333"
LEGACY = {255: "two", 207: "short", 175: "wide", 143: "both", 204: "all_short"}
SPANS = (*BANDS, ("held", 1032, 1544))
SOURCE = ROOT / "tools/support_table.c"


def build(tmp):
    demand(
        digest(ROOT / "research/SUPPORT_TABLE_PROTOCOL.md") == PLAN and digest(SOURCE) == CODE, "design"
    )
    exe = Path(tmp) / "tables"
    subprocess.run(
        ["gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-Wpedantic", SOURCE, "-o", exe],
        check=True,
    )
    return exe


def play(exe, raw):
    demand(len(raw) > 0 and not len(raw) % WIDTH, "group size")
    n = len(raw) // WIDTH
    tape = subprocess.check_output([exe], input=raw)
    demand(len(tape) == n * 40 * 256 * 4, "matrix length")
    a = np.frombuffer(tape, np.int16).reshape(n, 20, 2, 256, 2)
    g, c = a[..., 0], a[..., 1]
    demand(
        g.min() >= -1
        and c.max() <= 620
        and np.all(abs(g) <= c)
        and not np.any((g - c) % 2)
        and not np.any(a[:, :, :, 0]),
        "one loss",
    )
    return a


def baseline(raw):
    x = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(-1, 20, 2, 5, 680)[..., 60:]
    return (x[:, :, :, 3] == x[:, :, :, 4]).sum((1, 3)) - (x[:, :, :, 1] == x[:, :, :, 4]).sum((1, 3))


def old(exe, previous, extra):
    prior = json.loads(PRIOR.read_bytes())
    for (key, raw), (label, b, e) in zip(panels(previous, extra), SPANS, strict=True):
        m = play(exe, raw)
        demand(key == label and len(m) == e - b, "band")
        for w, world in enumerate(WORLDS):
            ref = prior["panels"][key][world]
            gain = m[:, :, w, :, 0].sum(1)
            for i, name in LEGACY.items():
                j = prior["order"].index(name)
                total = ref["totals"][name]
                demand(
                    gain[:, i].tolist() == [r[j] for r in ref["groups"]]
                    and int(m[:, :, w, i, 1].sum()) == total[5]
                    and int((m[:, :, w, i, 0] < 0).sum()) == total[-1],
                    "old decisions",
                )
        yield key, SEEDS[b:e], m, baseline(raw)


def rank(groups, worlds, busted, available):
    ids = np.flatnonzero(available)
    demand(len(ids) > 0, "no active table")
    metrics = np.stack([groups.min((0, 1)), worlds.min(0), -busted, -np.arange(len(available))], axis=1)
    return int(max(ids, key=lambda i: tuple(metrics[i]))), metrics


def totals(stream):
    gains = []
    bust = []
    moves = []
    trace = hashlib.sha256()
    for _, _, m, _ in stream:
        trace.update(m.astype("<i2", copy=False).tobytes())
        gains.append(m[..., 0].sum(1))
        bust.append((m[..., 0] < 0).sum((0, 1, 2)))
        moves.append(m[..., 1].sum(1))
    groups = np.concatenate(gains)
    ok = np.all(np.concatenate(moves) > 0, axis=(0, 1))
    world = groups.sum(0)
    count = np.sum(bust, axis=0)
    winner, metrics = rank(groups, world, count, ok)
    return dict(
        schema="tfcd.support-table-choice.v1",
        protocol=PLAN,
        parent=PARENT,
        code=CODE,
        paths=len(groups) * 40,
        trace=trace.hexdigest(),
        candidate=winner,
        active=int(ok.sum()),
        metrics=metrics[winner].tolist(),
        worlds=world[:, winner].tolist(),
        passing=np.flatnonzero(
            ok & np.all(groups >= 0, axis=(0, 1)) & np.all(world > 0, axis=0)
        ).tolist(),
    )


def lock(previous, extra):
    with TemporaryDirectory() as tmp:
        return totals(old(build(tmp), previous, extra))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "extra", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    save(a.output, lock(a.previous, a.extra))
