"""Audit eight fixed repetitions from original HAR records, including receiver-level losses."""

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from check_choice_transfer import ref_scores
from check_disjoint import draw, parse
from check_recent_confirmation import checklist
from check_switch_direction import independent_paths
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

SOURCE = "213d0fa6aebbc31c1ed104c8a95c486d6571c55ef22ec49845f64708ad1b4e72"
RULE = "0379fad6cd031bec7a6b93638569e685c14226bae9b1da20d7b04834d7f0f43e"
NAMES = [
    "n",
    "A",
    "H",
    "knn48",
    "knn64",
    "CH",
    "CA",
    "MH",
    "MA",
    "C3",
    "past",
    "now",
    "used",
    "neither",
    "H_only",
    "C_only",
    "both",
]
COMPARISONS = ("fixed", "fault", "lasting", "return")
KEYS = (*COMPARISONS, "aligned", "away")


def judge(worlds):
    result = {}
    for k in ("CH", "CA", "MH", "MA", "C3", "past", "now"):
        base = NAMES.index("A" if k.endswith("A") else "H")
        score = NAMES.index(k)
        guard = min(worlds[w][score] - worlds[w][base] for w in COMPARISONS)
        result[k] = guard >= 0 and worlds["aligned"][score] - worlds["aligned"][base] > 0
    result["specific"] = result["CH"] and not any(
        worlds[w][idx] > worlds[w][5] for w in COMPARISONS for idx in (7, 9)
    )
    return result


def recount(data, truth, shown, refs):
    choices = bytearray()
    labels = bytearray()
    for j, (decision, _, _) in enumerate(checklist(data, shown)):
        a, h, c, m, c3 = data[j][4:9]
        current = (
            a,
            h,
            int(refs[0][j]),
            int(refs[1][j]),
            c if decision[0] else h,
            c if decision[8] else a,
            m if decision[9] else h,
            m if decision[10] else a,
            c3,
            c if decision[3] else h,
            c if decision[2] else h,
        )
        choices.extend(current)
        labels.append(1)
        y = truth[j]
        labels.extend(int(v == y) for v in current)
        labels.append(decision[0])
        if decision[0]:
            labels.extend(
                (
                    int(y != c and y != h),
                    int(y != c and y == h),
                    int(y == c and y != h),
                    int(y == c and y == h),
                )
            )
        else:
            labels.extend((0, 0, 0, 0))
    return bytes(choices), bytes(labels)


def populations(people, results):
    totals = {}
    for world, all_people in people.items():
        rows = {str(j): v.tolist() for j, v in all_people.items()}
        matrix = np.stack([v for v in all_people.values()])
        require(len(rows) == 15, "people")
        require(
            np.array_equal(matrix.sum(axis=0), np.sum([b["worlds"][world] for b in results], axis=0)),
            "person totals",
        )
        require(np.all(matrix[:, 12] == matrix[:, 13:].sum(axis=1)), "active split")
        require(np.all(matrix[:, 15] - matrix[:, 14] == matrix[:, 5] - matrix[:, 2]), "personal gain")
        totals[world] = rows
    return totals


def initial_people():
    return {name: defaultdict(lambda: np.zeros(len(NAMES), dtype=np.int64)) for name in KEYS}


def validate_side(lib, models, source, side):
    train = source[side][0]
    center, scale = train.mean(0), train.std(0)
    people = [initial_people(), initial_people()]
    batches = [[], []]
    for batch in range(8):
        group = [{k: np.zeros(len(NAMES), dtype=np.int64) for k in KEYS} for _ in range(2)]
        hashes = [hashlib.sha256(), hashlib.sha256()]
        for rep, i, r, trials, z, c, d, stamp in independent_paths(
            source, models, lib, side, range(batch * 3 + 9, batch * 3 + 12)
        ):
            x, y, ids = draw(source[1 - side], 1 - side, rep, i, center, scale)
            require(np.array_equal(z, y), "targets")
            hashes[r].update(bytes.fromhex(stamp))
            for world in COMPARISONS:
                records, actual, shown = trials[world]
                refs = [v[0] for v in ref_scores(x, np.asarray(shown), x[:0])[:2]]
                answers, outcomes = recount(records, actual, shown, refs)
                hashes[r].update(answers)
                hashes[r].update(outcomes)
                series = np.frombuffer(outcomes, dtype=np.uint8).reshape(680, len(NAMES))
                windows = {world: slice(60, None)}
                if world == "return":
                    windows["aligned" if r else "away"] = slice(c + 1, c + 21)
                    windows["away" if r else "aligned"] = slice(d + 1, d + 21)
                for w, select in windows.items():
                    part = series[select]
                    owner = ids[select]
                    group[r][w] += part.sum(axis=0, dtype=np.int64)
                    for p in np.unique(owner):
                        people[r][w][int(p)] += part[owner == p].sum(axis=0, dtype=np.int64)
        for r in (0, 1):
            stats = {k: x.tolist() for k, x in group[r].items()}
            require(
                all(v[0] == (1200 if k in ("away", "aligned") else 37200) for k, v in stats.items()),
                "length",
            )
            batches[r].append(dict(trace=hashes[r].hexdigest(), worlds=stats, passed=judge(stats)))
        print("Checked side", side, "batch", batch, flush=True)
    return {str(r): dict(batches=batches[r], people=populations(people[r], batches[r])) for r in (0, 1)}


def verify(har, report):
    folder = ROOT / "research"
    earlier = folder / "evidence/recent-confirmation.json"
    require(sha(earlier) == SOURCE and sha(folder / "CONFIRMATION_REPEAT_PROTOCOL.md") == RULE, "lineage")
    require(sha(har) == json.loads(earlier.read_bytes())["har"], "HAR archive")
    layouts = json.loads((folder / "evidence/capacity.json").read_bytes())["source"]
    actual = {}
    records = list(parse(har))
    models = fixture()[0]
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ("native", "dual64"):
            lib = compile_variant(Path(tmp), arm)
            require(
                {k: sha(Path(tmp) / arm / "src" / (k + ".rs")) for k in ("actor", "control")}
                == layouts[arm],
                "layout",
            )
            for side in (0, 1):
                key = f"{arm}/{side}"
                view = validate_side(lib, models, records, side)
                actual[key] = view
                print("Reconstructed", key, flush=True)
    expected = dict(
        schema="tfcd.confirmation-repeat.v1",
        har=sha(har),
        parent=SOURCE,
        protocol=RULE,
        columns=NAMES,
        cells=actual,
        streams=2 * 2 * 2 * 4 * 20 * 24,
        ticks=2 * 2 * 2 * 4 * 20 * 24 * 680,
    )
    saved = json.loads(report.read_bytes())
    for key, view in actual.items():
        for r, group in view.items():
            for section in ("batches", "people"):
                require(group[section] == saved["cells"][key][r][section], key + " " + r + " " + section)
    require(saved == expected, "repeat summary")
    print("Verified all 64 cells and their person-level counts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    verify(args.har, args.report)
