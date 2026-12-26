"""Independently recompute every zero, one and two flip world, then simulate tickets."""

import argparse
import hashlib
import json
from collections import Counter
from functools import cache
from itertools import groupby
from pathlib import Path

import numpy as np
from check_first_risk import blocks, individuals, word
from check_validity import ROOT, require, sha


@cache
def masks(n):
    # Index zero denotes no flip. Repeated indices cancel.
    end = n - 5
    left, right = np.triu_indices(end + 1, 1)
    count = len(left) + 1
    matrix = np.zeros((count, n), dtype=bool)
    r = np.arange(1, count)
    matrix[r, right - 1] = True
    valid = left > 0
    matrix[r[valid], left[valid] - 1] = True
    desc = np.zeros((end + 1, end + 1), dtype=np.int32)
    desc[left, right] = desc[right, left] = r
    lookup = np.zeros(n + 1, dtype=np.int32)
    lookup[: end + 1] = np.arange(end + 1)
    lanes = desc[lookup[:, None], lookup[None, :]]
    return matrix, lanes


def variants(n, truth, opts):
    """Each row is an ordinary, singly or doubly edited history, independent of C."""
    flags, index = masks(n)
    m = len(flags)
    values = np.frombuffer(word(n, truth), dtype=np.uint8) ^ flags
    options = np.frombuffer(b"".join(word(n, v) for v in opts), dtype=np.uint8).reshape(len(opts), n)
    mismatch = values != options[0]
    score = mismatch.cumsum(axis=1, dtype=np.int16)[:, 15 : n - 5]
    best = score.copy()
    chosen = np.broadcast_to(options[0, 20:], best.shape).copy()
    for alt in options[1:]:
        costs = (values != alt).cumsum(axis=1, dtype=np.int16)[:, 15 : n - 5]
        lower = costs < best
        np.copyto(chosen, alt[20:], where=lower)
        best = np.minimum(best, costs)
    proposals = np.where(best + 2 < score, chosen, options[0, 20:])
    change = (proposals != options[1, 20:]).T
    wins = values != options[1]
    history = np.zeros((2, n, m), dtype=bool)
    reserve = np.ones((2, m), dtype=np.int16)
    started = np.zeros(m, dtype=bool)
    for t in range(20, n):
        j = t - 5
        good = history[:, j] & wins[:, j]
        reserve += 2 * good
        adopt = (reserve > 0) & change[t - 20]
        history[:, t] = adopt
        reserve -= adopt
        reserve[0] -= adopt[0] & ~started
        started |= adopt[0]
    # The first scheme temporarily debits the extra unit at its first
    # divergence, so its first success can only release one spendable unit.
    view = np.empty((n + 1, 2, 2, n), dtype=np.uint8)
    for k in range(2):
        all_moves = history[k].T
        primary = all_moves[index[:, 0]]
        view[:, k, 0] = primary
        wide = all_moves[index[:, 1:]] != primary[:, None, :]
        view[:, k, 1] = wide.argmax(axis=2)
    return view


def resume(n, losses, opts, rule):
    """Rebuild the complete history with the adjudicated return inserted."""
    truth = losses ^ opts[1]
    moves = 0
    for t in range(20, n):
        visible = (1 << (t - 4)) - 1
        counts = [((a ^ truth) & visible).bit_count() for a in opts]
        idx = counts.index(min(counts))
        selected = opts[idx] if counts[0] - counts[idx] > 2 else opts[0]
        funds = 2 * (moves & visible & losses).bit_count() - moves.bit_count()
        funds += int(not moves or rule == "line")
        if funds > 0:
            moves |= (selected ^ opts[1]) & (1 << t)
    return word(n, moves)


def trace(moves, due, lost, opts, rule):
    n = len(lost)
    plan = []
    for row in due:
        indices = np.flatnonzero(row)
        plan.append(sorted((int(row[q]), int(q)) for q in indices))
    clean = plan[0]
    affordable = sum(1 for _, i in clean if moves[0, i])
    initial = sum(i < 20 for _, i in clean)
    target = moves[0].tobytes()
    gain = minimum = 0
    score = 0
    for p in range(20, n):
        if moves[0, p]:
            gain += 1 if lost[p] else -1
            minimum = min(minimum, gain)
        score += int(moves[0, p] == lost[p])
    require(minimum >= -1, "clean score")
    maximum = burst = hidden = 0
    peak = max((len(list(g)) for _, g in groupby(clean, key=lambda item: item[0])), default=0)

    initial_loss = sum(b << j for j, b in enumerate(lost))
    rebuilt = {}

    def exercise(j, wrong):
        schedule = plan[j + 1]
        spent = used = most = 0
        last = -1
        found = False
        action = moves[j + 1].tobytes()
        for t, q in schedule:
            require(t >= q + 5, "unavailable reply")
            if last != t:
                used = 0
                last = t
            spent += 1
            used += 1
            ordinary = bool(lost[q]) ^ (j == q)
            again = bool(lost[q]) ^ (wrong == q)
            if ordinary != again:
                # A third reply is truthful after one disagreement.
                chosen = int(ordinary) + int(again) + int(lost[q]) >= 2
                require(chosen == bool(lost[q]), "resolution")
                received = initial_loss if j < 0 else initial_loss ^ (1 << j)
                resolved = (received & ~(1 << q)) | (int(chosen) << q)
                if resolved not in rebuilt:
                    rebuilt[resolved] = resume(n, resolved, opts, rule)
                action = action[:t] + rebuilt[resolved][t:]
                found = True
                spent += 1
                used += 1
                most = max(most, used)
                break
            most = max(most, used)
        require(
            action == target and found == ((j >= 0 and any(i == j for _, i in clean)) or wrong >= 0),
            "action replay",
        )
        return spent, most, found

    for j in range(-1, n):
        cost, block, split = exercise(j, -1)
        maximum = max(maximum, cost)
        burst = max(burst, block)
        if not split and j >= 0:
            hidden = max(hidden, cost)
    for _, i in clean:
        cost, block, _ = exercise(-1, i)
        maximum = max(maximum, cost)
        burst = max(burst, block)
    return dict(
        size=n - 20,
        score=score,
        changes=int(moves[0].sum()),
        cases=1 + n + len(clean),
        asked=len(clean),
        active=int(bool(clean)),
        warm=initial,
        unused=len(clean) - affordable,
        missed=int(len(clean) > affordable),
        worst=maximum,
        peak=maximum,
        burst=burst,
        clean_peak=len(clean),
        clean_burst=peak,
        blind=n - 5,
        blind_worst=n - 4,
        no_clean=int(not clean and maximum > 0),
        invisible=hidden,
        growth=maximum - len(clean),
    )


def group(rows, paired, name):
    signs = {}
    totals = {}
    for tag, i, person, n, y, opts, _ in individuals(rows, paired, name):
        if not tag.startswith("full/"):
            continue
        key = name + "/" + tag.split("/")[1]
        if key not in totals:
            totals[key] = {"first": Counter(), "line": Counter()}
            signs[key] = hashlib.sha256()
        fingerprint = signs[key]
        choices = variants(n, y, opts)
        fingerprint.update(bytes([i, person, n]))
        fingerprint.update(choices.tobytes())
        for j, policy in enumerate(("first", "line")):
            row = trace(choices[:, j, 0], choices[:, j, 1], word(n, opts[1] ^ y), opts, policy)
            entry = totals[key][policy]
            for field in ("peak", "burst", "clean_peak", "clean_burst", "growth"):
                entry[field] = max(entry[field], row.pop(field))
            entry.update(row)
    for key, sign in signs.items():
        totals[key]["trace"] = sign.hexdigest()
    return totals


def verify(har, folder, report):
    ref = json.loads(report.read_bytes())
    completed = {}
    for label, rows, paired in blocks(har, folder):
        current = {}
        for name in ("native", "dual64"):
            current.update(group(rows, paired, name))
        require(current == ref["cells"][label], label)
        completed[label] = current
        print(label, flush=True)
    require(
        ref
        == dict(
            schema="tfcd.pivotal-return.v1",
            protocol=sha(ROOT / "research/PIVOTAL_RETURN_PROTOCOL.md"),
            parent=sha(ROOT / "research/evidence/false-return.json"),
            ledger=sha(folder / "contexts.gz"),
            har=sha(har),
            program=sha(ROOT / "tools/pivotal_return.c"),
            primary="first",
            cells=completed,
        ),
        "report",
    )
    print("Verified all ordinary and reachable follow-up flips, restoration and decision-time costs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "report"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, args.report)
