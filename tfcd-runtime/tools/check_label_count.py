"""Recompute feasible net wins by assigning labels to disagreement and agreement positions."""

import argparse
import gzip
import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from check_file_order import positions, read
from check_validity import ROOT, require, sha
from check_vote_offset import DRAW


@cache
def enumerated(n, up, down):
    result = []
    for r in range(n + 1):
        scores = []
        for a in range(up + 1):
            for b in range(down + 1):
                if 0 <= r - a - b <= n - up - down:
                    scores.append((2 * a - up) + (down - 2 * b))
        result.append((min(scores), max(scores)))
    out = []
    for r, (a, b) in enumerate(result):
        alternatives = result[max(0, r - 1) : r + 2]
        out.append([a, b, min(z[0] for z in alternatives) - a, max(z[1] for z in alternatives) - b])
    return np.array(out, dtype=np.int16)


def partitions(labels):
    d, h = labels[:2]
    rows = [list(range(i, i + n)) for n in (20, 10, 5, 2, 1) for i in range(0, 20, n)]
    stops = [0, 1, 3, 7, 17, 37]
    for pairs in [
        [(v, None) for v in (0, 1)],
        [(a, b) for a in (0, 1) for b in (0, 1)],
        [(0, 1), (1, 0)],
    ]:
        for x, y in pairs:
            group = [j for j in range(20) if d[j] == x and (y is None or h[j] == y)]
            if group:
                rows.append(group)
        stops.append(len(rows))
    return rows, np.array(stops)


def ranges(votes, bits):
    parts, stop = partitions(votes)
    m = len(votes) - 1
    actual = np.repeat(bits[None, :], 21, axis=0)
    a = np.arange(20)
    actual[a + 1, a] ^= 1
    possible = np.zeros((len(parts) + 1, m, 21, 4), np.int16)
    lab = np.zeros(len(parts) + 1, int)
    more = (votes[1:] > votes[0]).astype(np.int16)
    less = (votes[1:] < votes[0]).astype(np.int16)
    incidence = np.zeros((20, len(parts)), np.int16)
    for i, ids in enumerate(parts):
        incidence[ids, i] = 1
    ones = actual @ incidence
    up = more @ incidence
    down = less @ incidence
    for i, ids in enumerate(parts):
        lab[i + 1] = lab[i] + len(ids)
        for j in range(m):
            possible[i, j] = enumerated(len(ids), int(up[j, i]), int(down[j, i]))[ones[:, i]]
    lo, hi, extra1, extra2 = possible.transpose(3, 0, 1, 2)

    def sum_parts(a):
        return np.add.reduceat(a, stop[:-1], axis=0)

    exact_min = sum_parts(lo)
    exact_max = sum_parts(hi)
    # Allow a single correction, in any one of the disjoint groups.
    robust_min = exact_min + np.minimum.reduceat(extra1, stop[:-1], axis=0)
    robust_max = exact_max + np.maximum.reduceat(extra2, stop[:-1], axis=0)
    for v in (exact_min, exact_max, robust_min, robust_max):
        v[-1, 1:] = 0
    return (
        np.diff(stop),
        np.diff(lab[stop]),
        exact_min[:, :, 0],
        exact_max[:, :, 0],
        robust_min,
        robust_max,
    )


def decisions(bound):
    default = np.zeros((len(bound), 1, *bound.shape[2:]), dtype=np.int16)
    return np.concatenate((default, bound), axis=1).argmax(1)


def independent(v, z):
    before = ranges(v[:-2, :20], z[:20])
    after = ranges(v[:-2, 20:], z[20:])
    hit = np.count_nonzero(v[:, 20:] == z[20:], axis=1)
    d = int(hit[0])
    stamp = hashlib.sha256()
    for record in (before, after):
        for array in record:
            stamp.update(np.asarray(array, "<i2").tobytes())
    count, lengths, start, end, bottom, top = after
    result = {}
    for arm, total, rows in (("local", 1, 8), ("all", len(v) - 3, 7)):
        actual = hit[1 : total + 1] - d
        ix = np.s_[:rows, :total]
        require(
            np.all(bottom[ix] <= actual[None, :, None]) and np.all(top[ix] >= actual[None, :, None]),
            "containment",
        )
        top_pick = decisions(start[ix])
        last_pick = decisions(bottom[ix])
        earlier = decisions(before[4][ix])
        for decision in (top_pick, last_pick, earlier):
            stamp.update(bytes(decision.astype("u1")))
        block = []
        for i in range(rows):
            final = hit[last_pick[i]]
            proposed = hit[earlier[i]]
            can_win = bottom[i, :total].max(axis=0) > 0
            can_lose = top[i, :total].min(axis=0) < 0
            require(min(final) >= d, "unjustified past preference")
            block.append(
                [
                    count[i],
                    lengths[i],
                    max(actual) > 0,
                    min(actual) < 0,
                    max(start[i, :total]) > 0,
                    min(end[i, :total]) < 0,
                    can_win[0],
                    can_lose[0],
                    all(can_win),
                    all(can_lose),
                    top_pick[i] != 0,
                    hit[top_pick[i]],
                    last_pick[i, 0] != 0,
                    final[0],
                    min(final),
                    all(last_pick[i]),
                    earlier[i, 0] != 0,
                    proposed[0],
                    min(proposed),
                    proposed[0] < d,
                    min(proposed) < d,
                    max(hit[: total + 1]),
                ]
            )
        result[arm] = np.array(block, dtype=int)
    return hit[[0, 1, -2, -1]], result, stamp.digest()


def verify(har, folder, path):
    file = folder / "contexts.gz"
    submitted = json.loads(path.read_bytes())
    people, labels, _, adj = read(har)
    reports = {}
    with gzip.open(file, "rt") as g:
        for task, seed in DRAW.items():
            if task == "margin":
                continue
            for state in ("reversing", "fixed"):
                name = task + "/" + state
                receipt = hashlib.sha256()
                out = {
                    k: {
                        o: {
                            "ref": np.zeros(4, int),
                            "all": np.zeros((7, 22), int),
                            "local": np.zeros((8, 22), int),
                        }
                        for o in ("draw", "file", "back")
                    }
                    for k in ("native", "dual64")
                }
                for i in range(20):
                    row = json.loads(next(g))
                    rng = np.random.default_rng([200 + seed + i, 56])
                    ids = rng.permutation(
                        np.concatenate(
                            [rng.choice(np.where(labels == j)[0], 340, replace=False) for j in (4, 5)]
                        )
                    )
                    target = labels[ids] - 4
                    require(
                        row["person"] == people[ids].tolist()
                        and list(map(int, row["truth"])) == target.tolist()
                        and (row["track"], row["world"], row["index"]) == (task, state, i),
                        "order",
                    )
                    source = {}
                    for key in out:
                        item = row["paths"][key]
                        rest = item["banks"].copy()
                        options = [
                            rest.pop(item["end"]),
                            item["reads"]["local"],
                            *rest,
                            row["refs"]["knn48"],
                            row["refs"]["knn64"],
                        ]
                        source[key] = np.array([list(map(int, k)) for k in options], np.int16)
                    for pid in sorted(set(row["person"])):
                        indices = {j: int(t) for j, t in enumerate(ids) if people[t] == pid}
                        order = positions(indices, adj)
                        for clock in ("draw", "file", "back"):
                            chosen = order["same/" + clock]
                            for tag in ("native", "dual64"):
                                scores, both, hashed = independent(source[tag][:, chosen], target[chosen])
                                receipt.update(hashed)
                                dest = out[tag][clock]
                                dest["ref"] += scores
                                for k, v in both.items():
                                    dest[k] += v
                for tracks in out.values():
                    for arm in tracks.values():
                        for k, t in arm.items():
                            arm[k] = t.tolist()
                reports[name] = dict(trace=receipt.hexdigest(), panels=out)
                require(submitted["cells"][name] == reports[name], name)
                print(name, flush=True)
        require(not g.read(), "end of file")
    expect = "groups labels wins losses exact_plus exact_minus safe_plus safe_minus forced_plus forced_minus ideal_picks ideal_score review_picks review_score review_low review_guaranteed advance_picks advance_score advance_low advance_hurt advance_risk upper_score"
    require(
        submitted
        == dict(
            schema="tfcd.label-count.v1",
            protocol=sha(ROOT / "research/LABEL_COUNT_PROTOCOL.md"),
            parent=sha(ROOT / "research/evidence/file-order.json"),
            har=sha(har),
            archive=sha(file),
            fields=expect.split(),
            groups=["20", "10", "5", "2", "1", "default", "pair", "disagree"],
            primary=["dual64", "file", "local"],
            cells=reports,
        ),
        "score",
    )
    print("Reconstructed all grouped class bounds and decisions by independent assignment.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "folder", "path"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    verify(args.har, args.folder, args.path)
