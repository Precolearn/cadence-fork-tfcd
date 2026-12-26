"""Reconstruct all schedules using a combinatorial lower bound and first two disagreement clocks."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from check_validity import ROOT, require, sha

PLAN = "dbf3730042337a1842f9eb33f0c633b40cd1246e0cb86e832cc1ed90dd43f221"
PARENT = "2a5cd7fcc2c1b5e10fe6c357e8c21f7d0e3b4009c65c1b018f86b8dcd3ea65f3"
FIELDS = ["paths", "alarm", "early", "wrong", "void", "unresolved", "correct", "by8", "latest"]
OPTIONS = ("compact", "early_single", "spread", "single", "missing", "middle")
NAMES = ("fixed", "zero", "one", "all", "late", "detached")


def plan(name):
    out = [0] * 116
    if name in ("compact", "missing"):
        out[:3] = [3] * 3
    else:
        out[:6] = [1, 2, 1, 2, 1, 2]
    turn = 1
    for j in range(24, 116):
        block, position = divmod(j - 24, 5)
        if name == "single":
            v = 1 + j % 2
        elif name == "spread":
            v = (1, 2, 1, 2, 3)[position]
        elif name == "middle":
            v = (0, 2, 3, 3, 1)[position]
        elif name.startswith("paired-") and block >= int(name[7:]) - 36:
            if position >= 3:
                v = 3
            else:
                v = turn
                turn = 3 - turn
        elif name == "missing" and j == 26:
            v = 2
        else:
            v = 3 if position >= 2 else 0
        out[j] = v
    return out


def permitted(word):
    if word.count(3) >= 3:
        return True
    short = [w for w in word if w in (1, 2)]
    return word.count(3) == 2 and short in ([1, 2, 1], [2, 1, 2])


def short():
    result = []
    for length in range(1, 9):
        cost = []
        for seq in product(range(4), repeat=length):
            if all(permitted(seq[j : j + 5]) for j in range(length - 4)):
                cost.append((length - seq.count(0) + seq.count(3), seq.count(3)))
        choices = set(cost)
        front = [
            (q, d) for q, d in choices if not any(t <= q and p <= d and t + p < q + d for t, p in choices)
        ]
        result.append([length, len(cost), [list(x) for x in sorted(front)]])
    return result


def cost_curve():
    # Outside any of the nineteen disjoint two-position gaps, 18 five-position
    # blocks each cost >= 9 when a pair has weight 3 and a single has weight 1.
    # If the total is < 164, every such gap has at least one idle clock.
    # Then the first 18 blocks all contain an idle, so each needs three pairs.
    return [[114, 54], *[[170 - p, p] for p in range(53, 35, -1)]]


def validate_timing(times):
    blocks = [times[j : j + 5] for j in range(24, 112)]
    sufficient = all(permitted(block) for block in blocks)
    obvious = all(all(sum(bool(x & bit) for x in b) >= 3 for bit in (1, 2)) for b in blocks)
    pairs = times.count(3)
    questions = len(times) - times.count(0) + pairs
    if sufficient:
        sub = times[24:]
        b = sub.count(3)
        weight = 92 - sub.count(0) + 2 * b
        require(min(x.count(3) for x in blocks) >= 2 and b >= 36, "simultaneous slots")
        require(all(sum([0, 1, 1, 3][x] for x in seq) >= 9 for seq in blocks), "window price")
        require(questions >= 114, "ticket count")
        if weight < 164:
            require(all(0 in sub[j : j + 2] for j in range(0, 91, 5)), "idle slots")
            require(b >= 54, "compressed minimum")
        require(any(q <= questions and d <= pairs for q, d in cost_curve()), "below bound")
    return [questions, pairs], obvious, sufficient


def faults(seq):
    rows = [bytearray(len(seq))]
    for j, b in enumerate(seq):
        for v in range(1, 4):
            if (b & v) == v:
                r = bytearray(len(seq))
                r[j] = v
                rows.append(r)
    return np.array(rows, dtype="u1")


def encode(data):
    return sum(int(x) << (j + j) for j, x in enumerate(data))


EVEN = sum(1 << (2 * j) for j in range(116))


def until_second(residual):
    # Fold the two reported bits from each clock into one disagreement indicator.
    bad = (residual | (residual >> 1)) & EVEN
    second = bad & (bad - 1)
    if not second:
        return 116
    return ((second & -second).bit_length() - 1) // 2


def supports(residual, patterns):
    base = until_second(residual)
    limits = [base]
    if base == 116:
        return [116] * 4
    for candidates in patterns:
        longest = base
        for t, model in candidates:
            if t > base or longest == 116:
                break
            result = until_second(residual ^ model)
            if result > longest:
                longest = result
        limits.append(longest)
    return limits


def variants(seq):
    words = []
    for mode in (1, 2, 3):
        full = encode([j & mode for j in seq])
        words.append([(t, full & (-1 << (2 * t))) for t in range(24, 116) if seq[t] & mode])
    return words


def tally(limits, moment, truth):
    answer = limits.astype(np.int16)
    top = answer.max(1)
    winner = answer.argmax(1)
    second = np.where(np.arange(4) == winner[:, None], -1, answer).max(1)
    settled = top > second
    first = second + 4
    early = settled & (first < moment)
    wrong = settled & (winner != truth)
    visible = answer >= 116
    expired = ~visible.any(1)
    undecided = (visible.sum(1) > 1) & (truth != 0)
    ok = visible[:, 0] if not truth else visible[:, truth] & ~undecided & ~early
    early_enough = ok & (truth != 0) & (first - moment <= 8)
    metrics = np.stack(
        (np.ones(len(top), bool), ~visible[:, 0], early, wrong, expired, undecided, ok, early_enough)
    )
    slow = np.max(first[ok] - moment[ok]) if truth and ok.any() else -1
    return [*metrics.sum(1).tolist(), int(slow)]


def case(seq, errors, patterns, name):
    mode = min(3, NAMES.index(name))
    starts = list(range(24, 112)) if mode else [120]
    data = []
    rows = []
    packed = [encode(e) for e in errors]
    for s in starts:
        # Construct live trajectories and apply each proposed transfer relation explicitly.
        actual = [mode if t >= s else 0 for t in range(116)]
        probe = []
        for t, questions in enumerate(seq):
            if name == "detached":
                ans = 0
            elif name == "late":
                ans = (actual[t] & 1) | ((actual[t - 2] & 2) if t >= 2 else 0)
            else:
                ans = actual[t]
            probe.append(ans & questions)
        if name == "detached":
            require(actual[-1] == 3 and not any(probe), "transfer break")
        signature = encode(probe)
        data.append([supports(signature ^ b, patterns) for b in packed])
        rows.append(probe)
    # The first six clocks fix the only possible initial answers by a two-of-three vote.
    # Before the sixth clock the unchanged explanation is always feasible here.
    table = np.array(data, dtype="u1")
    last = np.broadcast_to(table, (4, *table.shape))
    errors_in = np.asarray(rows, "u1")[:, None, :] ^ errors
    action = np.asarray(seq, "u1") & np.arange(4, dtype="u1")[:, None]
    obs = action[:, None, None, :] ^ errors_in[None, :, :, :]
    for bit in (1, 2):
        vote = np.count_nonzero(obs[..., :6] & bit, axis=-1) >= 2
        require(np.all(vote == ((np.arange(4)[:, None, None] & bit) > 0)), "startup vote")
    stamp = hashlib.sha256(obs.tobytes() + last.tobytes()).hexdigest()
    drops = np.broadcast_to(np.asarray(starts)[None, :, None], last.shape[:3])
    allrows = tally(last.reshape(-1, 4), drops.flatten(), mode)
    base = tally(last[:, :, 0].reshape(-1, 4), drops[:, :, 0].flatten(), mode)
    eligible = table[..., mode] == 116
    if mode:
        other = np.delete(table, mode, axis=-1).max(axis=-1).astype(int)
        ages = other + 4 - np.array(starts)[:, None]
        eligible &= (ages >= 0) & (ages <= 8)
    return dict(
        complete=4 * int(np.count_nonzero(eligible.all(1))),
        total=4 * len(starts),
        clean=base,
        all=allrows,
        trace=stamp,
    )


def verify(report):
    folder = ROOT / "research"
    require(
        sha(folder / "PROBE_TIMING_PROTOCOL.md") == PLAN
        and sha(folder / "evidence/change-scope.json") == PARENT,
        "inputs",
    )
    saved = json.loads(report.read_bytes())
    results = {}
    for name in (*OPTIONS, *(f"paired-{i}" for i in range(36, 54))):
        seq = plan(name)
        price, easy, exact = validate_timing(seq)
        errors = faults(seq)
        masks = variants(seq)
        choices = NAMES if name == "compact" else NAMES[:4]
        cases = {k: case(seq, errors, masks, k) for k in choices}
        results[name] = dict(
            count=price, three_each=easy, coverage=exact, faults=len(errors), cases=cases
        )
        require(results[name] == saved["results"][name], name + " history or scoring")
        print("Validated", name, len(errors), flush=True)
    tape = plan("missing")
    changed = [q & 1 for q in tape[24:29]]
    changed[4] ^= 1
    require(changed == [0, 0, 0, 1, 0], "two worlds")
    collision = dict(old=0, changed_at=24, region=0, fixed_fault=27, changed_fault=28, received=changed)
    require(
        saved
        == dict(
            schema="tfcd.probe-timing.v1",
            parent=PARENT,
            protocol=PLAN,
            labels=FIELDS,
            results=results,
            missing=collision,
            frontier=cost_curve(),
            small=short(),
        ),
        "summary",
    )
    print(
        "Verified every schedule, all initial tables and error clocks, both transfer controls and cost frontier."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    verify(parser.parse_args().report)
