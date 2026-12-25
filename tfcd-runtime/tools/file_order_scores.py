"""Replay identical frozen HAR questions by original row, sample order, and half-window use."""

import argparse
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import har_eval
import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from finite_risk_scores import certificate, rank
from frozen_context_scores import BASE, DRAWS_ALL, ROOT, bits

from tfcd.artifacts import digest

PLAN = "c3925abe53fe2c2bccf2cb1e545440c9f26d45bdb47b3f569bc551b053bf71cd"
PARENT = "f9a0015558a8110b9f17f16492318a1144c5a873e8c70f524cb9d148fd28fd75"
N = 20
RULES = ("lead", "length", "both", "joint")
SETS = {"same": ("draw", "file", "back"), "early": ("draw", "file"), "unique": ("draw", "file")}
FEATURES = (
    "size",
    "early_minority",
    "late_minority",
    "early_missing",
    "late_missing",
    "shift_numerator",
    "shared",
    "early_stand",
    "late_stand",
)
FIELDS = (
    "changed",
    "chose_h",
    "clean",
    "worst",
    "improved",
    "hurt",
    "risk",
    "deficit",
    "new",
    "lost",
    "kept",
)
REFS = ("settled", "local", "knn48", "knn64")


def source(har):
    demand(digest(har) == har_eval.SHA, "HAR input")
    with ZipFile(har) as z, ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as raw:
        x, y, _ = har_eval.load(raw, "test")
        with raw.open("UCI HAR Dataset/test/subject_test.txt") as f:
            people = np.loadtxt(f, dtype=np.int64)
    selected = (y == hard.SIT) | (y == hard.STAND)
    halves = {}
    ids = []
    for row in x[selected]:
        ids.append([halves.setdefault(half.tobytes(), len(halves)) for half in np.split(row, 2)])
    return people[selected], y[selected] - hard.SIT, np.array(ids)


def orders(ix, rows, halves):
    raw = ix[rows[ix].argsort()]
    blocked = set()
    chosen = []
    for t in raw:
        if blocked.isdisjoint(halves[t]):
            chosen.append(t)
            blocked.update(halves[t])
            if len(chosen) == 32:
                break
    demand(len(chosen) == 32 and len(blocked) == 64 and len(raw) >= 40, "coverage")
    groups = {"same": ix[:40], "early": raw[:40], "unique": np.array(chosen)}
    for group, seq in groups.items():
        ordered = seq[rows[seq].argsort()]
        yield group + "/draw", np.sort(seq)
        yield group + "/file", ordered
        if group == "same":
            yield group + "/back", ordered[::-1]


def describe(y, halves):
    a = int(y[:N].sum())
    b = int(y[N:].sum())
    s = len(y) - N
    x = min(a, N - a)
    z = min(b, s - b)
    return np.array(
        [
            s,
            x,
            z,
            x == 0,
            z == 0,
            abs(a * s - b * N),
            len(set(halves[:N].flat) & set(halves[N:].flat)),
            a,
            b,
        ]
    )


def decisions(prefix, report, size):
    """Columns are no change, then one possible incorrect report at each position."""
    demand(prefix.shape[1] == N and report.shape == (N,) and size > N, "twenty reports")
    m = len(prefix) - 1
    ok = prefix == report
    diff = ok[1:].astype(int) - ok[0]
    k = np.count_nonzero(diff, axis=1)
    wins = (diff == 1).sum(1)
    seen = np.column_stack((wins, wins[:, None] - diff))
    gain = 2 * seen - k[:, None]
    bias = (prefix[1:] == 0).sum(1) - (prefix[0] == 0).sum()
    ones = int(report.sum()) + np.r_[0, 1 - 2 * report.astype(int)]
    lead = gain >= 3
    covered = (ones >= 2) & (ones <= N - 2)
    separate = lead & covered & (gain >= np.abs(bias[:, None]) + 2)
    bound = certificate(size, m)[1]
    lower = np.array([next((i for i in range(a + 1) if rank(int(a), i) <= bound), a + 1) for a in k])
    limited = lead & (seen >= lower[:, None])
    eligible = np.stack([lead, limited, separate, separate & limited])
    grades = np.where(eligible, gain, 0)
    return np.concatenate([np.zeros((len(RULES), 1, N + 1), int), grades], axis=1).argmax(1)


def matrices(row, family):
    path = row["paths"][family]
    default = path["end"]
    votes = path["banks"]
    choices = [votes[default], path["reads"]["local"], *votes[:default], *votes[default + 1 :]]
    return np.array([bits(s) for s in (*choices, row["refs"]["knn48"], row["refs"]["knn64"])])


def outcomes(scores, picks, baseline=None):
    values = scores[picks]
    ref = scores[0]
    clean = values[:, 0]
    low = values.min(1)
    harm = low < ref
    if baseline is None:
        baseline = harm
    row = np.stack(
        [
            picks[:, 0] != 0,
            picks[:, 0] == 1,
            clean,
            low,
            clean > ref,
            clean < ref,
            harm,
            np.maximum(ref - low, 0),
            harm & ~baseline,
            ~harm & baseline,
            harm & baseline,
        ],
        axis=1,
    )
    return row, harm


def one_cell(source_data, rows, seed, prior):
    ids, y, parts = source_data
    trends = defaultdict(lambda: np.zeros(len(FEATURES), dtype=int))
    refs = defaultdict(lambda: np.zeros(len(REFS), dtype=int))
    totals = defaultdict(lambda: np.zeros((len(RULES), len(FIELDS)), dtype=int))
    stamp = hashlib.sha256()
    examples = {}
    for i, row in enumerate(rows):
        rng = np.random.default_rng([200 + seed + i, hard.SEEDS["real_te"]])
        picked = hard.draw_balanced(parts, y, rng)[2]
        people = ids[picked]
        truth = y[picked]
        demand(
            people.tolist() == row["person"] and np.array_equal(truth, bits(row["truth"])),
            "source identity",
        )
        by_family = {family: matrices(row, family) for family in BASE}
        for person in np.unique(people):
            recent = {}
            ix = np.flatnonzero(people == person)
            for tag, seq in orders(ix, picked, parts[picked]):
                target = truth[seq]
                trends[tag] += describe(target, parts[picked[seq]])
                stamp.update(picked[seq].astype("<u2").tobytes())
                group = tag.split("/")[0]
                for family in sorted(by_family):
                    answers = by_family[family][:, seq]
                    scores = (answers[:, N:] == target[N:]).sum(axis=1)
                    refs[family, tag] += scores[[0, 1, -2, -1]]
                    for arm, matrix in (("all", answers[:-2]), ("local", answers[:2])):
                        key = family, arm, group
                        table = decisions(matrix[:, :N], target[:N], len(seq))
                        stamp.update(table.astype("u1").tobytes())
                        prior_harm = None if tag.endswith("/draw") else recent[key]
                        values, risk = outcomes(scores, table, prior_harm)
                        if prior_harm is None:
                            recent[key] = risk
                        totals[family, arm, tag] += values
                        if (
                            tag == "same/file"
                            and arm == "all"
                            and values[2, 5]
                            and family not in examples
                        ):
                            win = table[2, 0]
                            examples[family] = dict(
                                index=i,
                                person=int(person),
                                option=int(win),
                                target="".join(map(str, target)),
                                default="".join(map(str, matrix[0])),
                                alternative="".join(map(str, matrix[win])),
                            )
    for family in BASE:
        for arm in ("all", "local"):
            past = prior[family]["fixed40-" + arm]
            demand(refs[family, "same/draw"].tolist() == [past[f] for f in REFS], "same forty")
            for j, rule in enumerate(RULES[:2]):
                demand(
                    totals[family, arm, "same/draw"][j, :8].tolist()
                    == [past[rule + "_" + name] for name in FIELDS[:8]],
                    "prior score",
                )
    cells = {}
    for family, tag in refs:
        view = refs[family, tag]
        obj = {"references": view.tolist()}
        for arm in ("all", "local"):
            metrics = totals[family, arm, tag]
            obj[arm] = metrics.tolist()
            obj[arm + "_pass"] = ((metrics[:, 3] >= view[2]) & (metrics[:, 6] == 0)).tolist()
        cells.setdefault(family, {})[tag] = obj
    return dict(
        trace=stamp.hexdigest(),
        features={k: t.tolist() for k, t in trends.items()},
        examples=examples,
        cells=cells,
    )


def score(har, folder):
    plan = ROOT / "research/FILE_ORDER_PROTOCOL.md"
    old = ROOT / "research/evidence/finite-risk.json"
    path = folder / "contexts.gz"
    demand(digest(plan) == PLAN and digest(old) == PARENT, "pinned research")
    prior = json.loads(old.read_bytes())
    demand(digest(path) == prior["ledger"], "frozen answers")
    data = source(har)
    cells = {}
    with gzip.open(path, "rt") as g:
        for track, seed in DRAWS_ALL.items():
            for world, _ in hard.WORLDS:
                name = track + "/" + world
                rows = [json.loads(next(g)) for _ in range(20)]
                demand(
                    all(
                        (row["index"], row["track"], row["world"]) == (i, track, world)
                        for i, row in enumerate(rows)
                    ),
                    "row order",
                )
                cells[name] = one_cell(data, rows, seed, prior["cells"][name])
                print(name, cells[name]["cells"]["dual64"]["same/file"]["all"][2], flush=True)
        demand(not g.read(), "excess history")
    return dict(
        schema="tfcd.file-order.v1",
        protocol=PLAN,
        study=PARENT,
        har=digest(har),
        ledger=digest(path),
        rules=list(RULES),
        fields=list(FIELDS),
        features=list(FEATURES),
        references=list(REFS),
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "folder", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    save(args.out, score(args.har, args.folder))
