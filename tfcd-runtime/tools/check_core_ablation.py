"""Independent replay for the capacity, fallback, feedback and fork claims.
No policy selected here gets an additional attempt or a new input.
"""

import argparse
import gzip
import hashlib
import json
import math
import statistics
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
from check_cohort_alarm import read
from check_context_lock import check, sample
from context_lock_build import ACTOR, BASE, build
from context_lock_eval import run_native
from core_ablation_ceiling import mandatory, request, units

from tfcd.artifacts import digest, fixture

FAMILIES = ("fixed", "flip", "partial", "margin", "founders")
SERIES = [("S", "C", "R", "V"), ("L", "G", "P"), ("N", "H24", "H48", "K48", "K192")]
RETURNS = (300, 560)
MASK = np.r_[np.zeros(160), np.ones(140), np.zeros(120), np.ones(140), np.zeros(120)].astype(int)
LAB = "c887b8aac94af17f00d0ba54feca6c5842986ac0015ce34f273113bf519ec4b3"


def trials(har):
    models, raw, truth = fixture()
    groups = read(har)
    center = np.median(groups[0][0][:, 0])
    table = {}
    for i, model in enumerate(models):
        data = []
        for part, (x, y, p) in enumerate(groups):
            rng = np.random.default_rng([20200 + i, 55 + part])
            indices = np.concatenate([rng.choice(np.where(y == v)[0], 340, False) for v in (0, 1)])
            j = rng.permutation(indices)[: 48 if part else 680]
            data.append((x[j], y[j], p[j]))
        points, target, who = (np.concatenate(rows) for rows in zip(*data, strict=True))
        (mix, my), (test, ty) = sample(None, raw, i, False)
        second = raw[(i + 10) % 20, :48]
        for track in FAMILIES:
            p = np.zeros(728, dtype="u1")
            if track == "founders":
                x = np.vstack((raw[i], second))
                y = np.r_[truth[i], second[:, 1] > second[:, 0]]
            elif track == "margin":
                x = np.vstack((mix, test[:48]))
                y = np.r_[my ^ MASK, ty[:48]]
            else:
                x = points
                y = target.copy()
                p = who.astype("u1")
                if track == "flip":
                    y[:680] ^= MASK
                elif track == "partial":
                    y[:680] ^= MASK & (x[:680, 0] > center)
            for lag in (0, 4):
                called = request(i) if lag else np.ones(680, bool)
                table[f"{track}/{lag}/{i:02}"] = (model, x, y.astype("u1"), called, p)
    combined = hashlib.sha256()
    for name, arrays in sorted(table.items()):
        h = hashlib.sha256(name.encode())
        for arr in arrays:
            h.update(arr.tobytes())
        combined.update(h.digest())
    return table, combined.hexdigest()


def local_neighbours(x, y, called, lag, n):
    # Full lexicographic sort. A tie goes to the newer label.
    src = np.where(called)[0]
    limit = np.minimum(np.arange(len(x)), 680) - lag - 1
    count = np.searchsorted(src, limit, side="right")
    pos = count[:, None] - 1 - np.arange(n)
    ids = src[pos.clip(min=0)]
    a, b, c, d = np.moveaxis(x[ids] - x[:, None, :], 2, 0)
    ds = a * a + b * b + c * c + d * d
    ds[pos < 0] = np.inf
    idx = np.argsort(ds, axis=1, kind="stable")[:, :5]
    j = np.arange(len(x))[:, None]
    signs = np.where(pos[j, idx] >= 0, 2 * y[ids[j, idx]].astype(int) - 1, 0)
    return np.where(signs.sum(1) == 0, (count > 0) & (y[src[count - 1]] == 1), signs.sum(1) > 0)


def matching(x):
    # Do not let BLAS change the ordering of products in an exact tie.
    z = units(x)
    mat = sum(np.outer(a, a[:680]) for a in z.T)
    return np.maximum(0.0, (mat - 0.7) / 0.3)


def rank(bank, weights):
    # Use a stable sort instead of scanning and masking three times.
    picked = sorted(bank, key=lambda item: weights[item[0]], reverse=True)[:3]
    v = [0.0, 0.0]
    for j, action, sign in picked:
        v[action] += sign * float(weights[j])
    return v


def ring(bank, m, entry):
    j = len(bank)
    if j < m:
        bank.append(entry)
    else:
        index = min(range(m), key=lambda k: bank[k][0])
        bank[index] = entry


def signal(v, correct, chosen, low):
    r = 0.2 if low else 1.0
    return v[chosen] < -r if correct else v[chosen] > r


def diagnose(x, y, called, lag, arm, path, branches, matrix):
    """Follow the *recorded* actions, checking each before using it as evidence."""
    counts = Counter()
    start = [int(t) for t, rows in branches]
    local_arm = arm.startswith("H")

    def walk(origin, history, state, key, override=None):
        local, banks, success, book, latest, f, s, epoch, last = state
        for k, row in enumerate(history):
            t = k + origin
            held = t > 680
            u = t - 1 if held else (0 if t == 680 else t)
            prev = latest
            if t in start and override is None:
                s0 = deepcopy((local, banks, success, book, latest, f, s, epoch, last))
            j = t - lag - 1
            seen = not held and j >= 0 and called[j]
            check(row[6] == (j + 1 if seen else 0), key + " origin")
            accepted = conflict = trigger = False
            if seen:
                generation, choice, vote, main, was_local = book[j]
                ok = bool(choice == y[j])
                event = (j, choice, 1 if ok else -1)
                ring(local, int(arm[1:]) if local_arm else 24, event)
                if generation == epoch:
                    accepted = True
                    latest = j
                    if not local_arm:
                        conflict = signal(vote, ok, choice, s < 0.03)
                        trigger = arm in "CRV" and conflict and (s < 0.03 or f >= 1.1)
                        if conflict and last + 4 <= t:
                            check(f < 1.03, "fast bound")
                        if trigger:
                            if override is None:
                                counts["flush" if t == 680 else ("slow" if s < 0.03 else "fast")] += 1
                                counts["local" if was_local else "main"] += 1
                                if was_local:
                                    a = int(main[1] > main[0])
                                    counts["local_only"] += int(not signal(main, a == y[j], a, s < 0.03))
                                    counts["disagree"] += int(choice != a)
                                counts["wide"] += int(t - last >= 4)
                            mode = override if k == 0 and override else arm
                            old = epoch % 2
                            epoch += 1
                            dest = epoch % 2
                            if mode == "C":
                                banks[dest] = []
                                success[dest] = 0
                            elif mode == "V":
                                banks[dest] = [(r, 1 - a, b) for r, a, b in banks[old]]
                                success[dest] = success[old]
                        if conflict:
                            last = t
                        event = (j, int(y[j]), 1) if arm == "L" else event
                        ring(banks[epoch % 2], 96, event)
                        success[epoch % 2] += int(ok)
            if not held:
                visible = prev
            expired = not local_arm and (visible < 0 or min(t, 680) - visible >= 8)
            if t == 680 and local_arm:
                check(row[4] == accepted, "closing local receipt")
                continue
            main = [0.0, 0.0] if local_arm else rank(banks[epoch % 2], matrix[u])
            issued = rank(local, matrix[u]) if (expired or local_arm) else main
            answer = int(issued[1] > issued[0])
            if t < 680 and called[t]:
                book[t] = (epoch, answer, issued, main, expired)
            if t < 680:
                uncertainty = max(main) <= 0.2 or success[epoch % 2] < 8
                z = 1.63 * conflict + 0.96 * uncertainty
                f = 0.35 * f + 0.65 * z
                s = 0.97 * s + 0.03 * z
            if not held and t in start and override is None:
                for mode, trace in zip("RCV", branches[start.index(t)][1], strict=True):
                    walk(t, trace, deepcopy(s0), key + "/" + mode, mode)
            if t == 680:
                answer = 0
            size = len(local) if local_arm else len(banks[epoch % 2])
            cost = size + (len(local) if expired and t != 680 else 0)
            expected = (
                answer,
                epoch % 2,
                int(trigger),
                int(expired),
                int(accepted),
                int(conflict),
                row[6],
                epoch,
                cost,
                0 if local_arm else visible + 1,
                size,
                0,
                0,
            )
            check(tuple(row) == expected, f"{key} at {t}")

    walk(0, path, ([], [[], []], [0, 0], {}, -1, 0.0, 0.0, 0, -1000), arm)
    return counts


def native_agrees(lib, model, x, y, v):
    out = run_native(model, lib, x[:680], y[:680], x[680:])
    for name, col in (("action", 0), ("context", 1), ("safe", 3)):
        check(out[name] == "".join(map(str, v[:680, col])), "native " + name)
    check(out["hold"] == "".join(map(str, v[681:729, 0])) and out["final"] == v[680, 1], "native hold")


def verify_pairs(rows, matched, pairs):
    for ab, report in pairs.items():
        a, b = ab.split("-")
        shifts = [x - y for x, y in zip(rows[a]["rows"], rows[b]["rows"], strict=True)]
        mean = statistics.mean(shifts)
        se = statistics.stdev(shifts) / math.sqrt(20)
        check(
            (report["total"], report["worst"], report["best"], report["losses"], report["wins"])
            == (
                sum(shifts),
                min(shifts),
                max(shifts),
                sum(t < 0 for t in shifts),
                sum(t > 0 for t in shifts),
            ),
            ab,
        )
        check(report["se"] == round(se, 6) and report["clear"] == (mean > 2.5 * se), "uncertainty " + ab)
        check(report["band_pp"] == [round((mean + x * se) / 6.2, 5) for x in (-2.5, 2.5)], "band")
        d = matched[a].astype(int) - matched[b]
        check(
            int(np.count_nonzero(d[:, 60:680])) == report["disagree"]
            and int(np.sum(d[:, 680:])) == report["hold"]
            and int(min(0, d[:, :680].cumsum(1).min())) == report["prefix"],
            "whole path",
        )
        both = d[:, 300:320].sum(1) + d[:, 560:580].sum(1)
        check(int(both.sum()) == report["return20"]["total"], "return sum")


def recount(evidence, paths):
    for key, cell in evidence["cells"].items():
        hits = paths[key]
        summaries = cell["arms"]
        check(set(hits) == set(summaries), "missing method")
        for a, row in summaries.items():
            h = np.stack(hits[a])
            hits[a] = h
            check(
                h.shape == (20, 728)
                and h[:, 60:680].sum(1).tolist() == row["rows"]
                and h[:, 680:].sum(1).tolist() == row["hold"]
                and int(h[:, 60:680].sum()) == row["correct"],
                "recount",
            )
        verify_pairs(summaries, hits, cell["pairs"])
        for a, h in hits.items():
            s = summaries[a]
            dif = h[:, :680].astype(int) - hits["H24"][:, :680]
            check(s["prefix"] == np.minimum(0, dif.cumsum(1).min(1)).tolist(), "prefix")
            if key.startswith("founders/"):
                steady = 0
                for j, series in enumerate(h):
                    for k, t in enumerate((160, 300, 420, 560)):
                        enough = [sum(series[t + e - 20 : t + e]) >= 19 for e in range(20, 63)]
                        first = next((n for n, b in enumerate(enough, 20) if b), 0)
                        check(first == s["recovery"]["times"][j][k], "recovery")
                        steady += int(0 < first <= 42 and all(enough[first - 20 :]))
                check(s["recovery"]["maintained"] == steady, "sustained")


def replay(har, record, result, lib):
    cases, identity = trials(har)
    proof = json.loads(result.read_bytes())
    check(proof["manifest"]["inputs"] == identity, "raw dataset, people or schedule changed")
    actual = json.loads((record / "manifest.json").read_bytes())
    check(actual == proof["manifest"] and proof["route"]["base"] == "S", "manifest")
    chain = hashlib.sha256()
    query = events = splits = flags = 0
    paths = {}
    cause = {}
    n = 0
    with gzip.open(record / "history.gz", "rb") as f:
        for group in SERIES:
            for track in FAMILIES:
                if "G" in group and track in ("margin", "partial"):
                    continue
                for lag in (0, 4):
                    key = f"{track}/{lag}"
                    paths.setdefault(key, {})
                    cause.setdefault(key, {"C": Counter(), "R": Counter(), "V": Counter()})
                    for i in range(20):
                        code = f"{key}/{i:02}"
                        model, x, y, asked, _who = cases[code]
                        matrix = matching(x) if "G" not in group else None
                        for a in group:
                            buf = f.read(48 + 26 * 981)
                            check(len(buf) == 48 + 26 * 981, "truncated")
                            chain.update(f"{a}/{code}".encode() + buf)
                            loc = np.frombuffer(buf, dtype="<u8", count=2).astype(int)
                            v = np.frombuffer(buf, dtype="<u2", offset=48).reshape(981, 13)
                            chosen = np.r_[v[:680, 0], v[681:729, 0]]
                            paths[key].setdefault(a, []).append(chosen == y)
                            query += int(asked.sum())
                            events += 728
                            n += 1
                            branches = []
                            if a == "R" and track in ("flip", "partial", "founders"):
                                for j, cut in enumerate(RETURNS):
                                    extra = v[729 + 126 * j : 855 + 126 * j].reshape(3, 42, 13)
                                    t = next(
                                        (u for u in range(cut, cut + 42) if v[u, 2] and v[u, 7] >= 2), 0
                                    )
                                    check(loc[j] == t, "ineligible branch")
                                    entry = proof["forks"][key]["rows"][i][j]
                                    if t:
                                        check(
                                            entry["correct"]
                                            == (extra[:, :, 0] == y[t : t + 42]).sum(1).tolist()
                                            and np.array_equal(v[t : t + 42], extra[0]),
                                            "branch score",
                                        )
                                        events += 126
                                        splits += 1
                                        branches.append((t, extra.tolist()))
                                    else:
                                        check(entry is None and not extra.any(), "missing eligibility")
                            if a in ("C", "R", "S", "V", "L", "H24", "H48"):
                                stats = diagnose(
                                    x,
                                    y,
                                    asked,
                                    lag,
                                    a,
                                    v[:729].tolist(),
                                    branches,
                                    matching(x) if matrix is None else matrix,
                                )
                                if a in ("C", "R", "V"):
                                    cause[key][a].update(stats)
                            elif a.startswith("K"):
                                check(
                                    np.array_equal(
                                        chosen, local_neighbours(x, y, asked, lag, int(a[1:]))
                                    ),
                                    "k nearest",
                                )
                            elif a == "N" and lag == 0:
                                native_agrees(lib, model, x, y, v)
                            if a in ("S", "C", "R", "V", "L", "G", "P", "N") and lag == 4:
                                fallback = mandatory(asked)
                                check(v[:680, 3][fallback].all(), "stale proposal")
                                flags += int(fallback.sum())
        check(not f.read(1) and chain.hexdigest() == LAB == actual["trajectory"], "trajectory")
    recount(proof, paths)
    check((events, splits, n, query) == (1586718, 113, 2160, 1002240), "unreserved cost")
    gates = proof["decision"]
    check(
        not any(d["eligible"] for d in gates["arms"].values())
        and not any(gates[p] for p in ("dual", "reuse", "promotion", "coverage"))
        and not any(gates["components"].values()),
        "false promotion",
    )
    print(
        "Recounted",
        events,
        "decisions,",
        query,
        "checks,",
        splits,
        "forks and",
        flags,
        "compulsory fallbacks.",
    )
    return cause


def check_record(har, record, result):
    actor = BASE / "src/actor.rs"
    check(digest(actor) == ACTOR, "native reference")
    with tempfile.TemporaryDirectory() as temp:
        lib = build(Path(temp) / "base", actor.read_text(encoding="utf8"))
        return replay(har, record, result, lib)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("record", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    counts = check_record(args.har, args.record, args.result)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as f:
            json.dump(counts, f, indent=2, sort_keys=True)
            f.write("\n")
    else:
        check(
            counts
            == json.loads((BASE.parent / "research/evidence/core-ablation-switches.json").read_bytes()),
            "trigger audit",
        )
    print(
        "Checked signed votes, armed clocks, all intervention branches, four local baselines and the native reference."
    )
