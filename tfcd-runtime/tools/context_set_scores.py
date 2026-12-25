"""Count disagreements against a frozen bank using only already returned labels."""

import argparse
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from context_set_eval import ARMS, ERRORS, MODES, PLAN, PRIOR, ROW, STEPS, R, prepare
from fault_eval import demand

from tfcd.artifacts import digest, write


def consensus(votes, feedback, limit):
    """Votes are [context, step]. Each row in feedback is a separate report history."""
    demand(
        votes.ndim == feedback.ndim == 2
        and len(votes) > 0
        and votes.shape[1] == feedback.shape[1]
        and limit >= 0
        and np.all((votes == 0) | (votes == 1))
        and np.all((feedback == 0) | (feedback == 1)),
        "not binary",
    )
    count = np.cumsum(feedback[:, None, :] != votes[None, :, :], axis=2)
    alive = np.ones_like(count, dtype=bool)
    alive[:, :, 1:] = count[:, :, :-1] <= limit
    yes = (alive & (votes == 1)).any(axis=1)
    no = (alive & (votes == 0)).any(axis=1)
    empty = (count > limit).all(axis=1)
    end = np.where(empty.any(axis=1), empty.argmax(axis=1) + 1, 0)
    return np.where(yes ^ no, yes.astype(int), np.where(yes, -1, -2)), end


def separation(votes, limit=1):
    choices = np.unique(votes, axis=0)
    late = missing = 0
    for p, q in combinations(choices, 2):
        where = np.flatnonzero(p != q)
        if len(where) <= 2 * limit:
            missing += 1
        else:
            late = max(late, int(where[2 * limit]) + 1)
    return [len(votes), len(choices), len(choices) * (len(choices) - 1) // 2, missing, late]


def inspect(matrix, truth, ids, world):
    history, selected, local, decision = matrix[:, world], matrix[:, 3], matrix[:, 4], matrix[:, 5]
    raw = matrix[:, 6:].T
    votes = raw[raw[:, 0] < 2]
    n = len(votes)
    demand(
        n > 0
        and np.all(votes < 2)
        and np.all(raw[n:] == 255)
        and max(ids) < n
        and np.all(selected < n)
        and np.array_equal(votes[selected, np.arange(len(selected))], decision),
        "bank availability",
    )
    target = votes[ids[world]]
    changed = target != history
    hit = votes == truth
    best = hit.sum(1).max()
    any_right = hit.any(0)
    q = len(truth)
    stats = [
        *(
            np.count_nonzero(v == truth)
            for v in (history, target, matrix[:, 2], votes[ids[2]], decision, local)
        ),
        changed.sum(),
        (matrix[:, 2] != votes[ids[2]]).sum(),
        best,
        any_right.sum(),
        ((decision != truth) & any_right).sum(),
        (~any_right).sum(),
    ]
    shown = np.vstack([np.zeros(q, int), np.eye(q, dtype=int)]) ^ truth
    answer, empty = consensus(votes, shown, 1)
    taken = answer >= 0
    wrong = (answer != truth) & taken
    if best == q:
        demand(not np.any(wrong) and not np.any(empty), "lost exact hypothesis")
    trial = [
        int(best == q),
        taken.sum(),
        wrong.sum(),
        wrong.any(1).sum(),
        taken.sum(1).min(),
        wrong.sum(1).max(),
        (empty > 0).sum(),
    ]
    return list(map(int, stats)), list(map(int, trial)), votes


def continuous(votes, y, stream):
    prefix = (np.arange(len(y))[None, :] < np.asarray(ERRORS)[:, None]).astype(int)
    h, run = stream.transpose(2, 0, 1)
    demand(np.all(h < 2) and np.all(run < 2), "nonbinary stream")
    out = {}
    for allowed in (0, 1):
        reads, cleared = consensus(votes, y ^ prefix, allowed)
        for pos, delay in enumerate(ERRORS):
            answer = reads[pos]
            responded = answer >= 0
            partial = np.where(responded, answer, h[pos]) == y
            original = h[pos] == y
            row = [
                responded.sum(),
                (responded & (answer != y)).sum(),
                (answer == -1).sum(),
                (answer == -2).sum(),
                original.sum(),
                (run[pos] == y).sum(),
                partial.sum(),
                (partial & ~original).sum(),
                (~partial & original).sum(),
                int(partial.sum() < original.sum()),
                cleared[pos],
            ]
            out[f"{allowed}/{delay}"] = list(map(int, row))
    return out


def analyze(record, y):
    raw = np.frombuffer(record, "u1")
    ids = raw[:3]
    matrix = raw[3 : 3 + STEPS * 14].reshape(STEPS, 14)
    expected = 3 + STEPS * 14
    live = raw[expected:].reshape(2, len(ERRORS), STEPS, 2)
    demand(np.all(live[:, :, 0] == matrix[0, [4, 5]]), "different start")
    by = {}
    for w in (0, 1):
        truth = y ^ w
        frozen, risk, bank = inspect(matrix, truth, ids, w)
        by["AB"[w]] = (frozen, risk, continuous(bank, truth, live[w]))
    return separation(bank), by


def report(rows):
    coverage = np.array([x[0] for x in rows])
    data = {}
    for name in ("A", "B"):
        trial = [x[1][name] for x in rows]
        totals = np.array([e[0] for e in trial]).sum(axis=0)
        risk = np.array([e[1] for e in trial])
        stress = {}
        for k in (0, 1):
            group = risk[risk[:, 0] == k]
            stress["exact" if k else "approximate"] = [
                len(group),
                *group[:, 1:4].sum(0).tolist(),
                int(group[:, 4].min()) if len(group) else None,
                int(group[:, 5].max()) if len(group) else None,
                int(group[:, 6].sum()),
            ]
        rolling = {}
        for k in trial[0][2]:
            scores = np.array([e[2][k] for e in trial])
            rolling[k] = dict(sum=scores[:, :10].sum(0).tolist(), empty_after=scores[:, 10].tolist())
        data[name] = dict(frozen=totals.tolist(), pressure=stress, rolling=rolling)
    return dict(separation=coverage.tolist(), worlds=data)


def admitted(table):
    for family in table.values():
        for world in family["consolidated"]["worlds"].values():
            for key in ("1/0", "1/1"):
                cover, wrong, _, _, _, actual, mix, _, _, harm = world["rolling"][key]["sum"]
                if cover < 1200 or wrong or harm or mix < actual:
                    return False
    return True


def compute(har, folder):
    reference = json.loads((R / "evidence/uncued.json").read_bytes())
    trace = json.loads((folder / "trace.json").read_bytes())
    demand(
        digest(R / "evidence/uncued.json") == PRIOR
        and digest(R / "CONTEXT_SET_PROTOCOL.md") == PLAN
        and reference["har"] == digest(har) == trace["har"]
        and reference["trace"] == trace["wire"]["native"],
        "origin",
    )
    tables = {}
    sign = hashlib.sha256()
    inputs = [(family, y) for family, _, _, _, _, _, y in prepare(har)]
    with gzip.open(folder / "contexts.bin.gz") as f:
        for key in ARMS:
            cells = {g: {m: [] for m in MODES} for g in ("founder", "har")}
            for family, y in inputs:
                for mode in MODES:
                    raw = f.read(ROW)
                    demand(len(raw) == ROW, "truncated")
                    sign.update(raw)
                    cells[family][mode].append(analyze(raw, y))
            tables[key] = {
                g: {m: report(seeds) for m, seeds in cell.items()} for g, cell in cells.items()
            }
        demand(not f.read(1) and sign.hexdigest() == trace["derived"], "ledger")
    return dict(
        schema="tfcd.context-set.v1",
        protocol=PLAN,
        prior=PRIOR,
        trace=trace,
        tables=tables,
        passed=all(admitted(row) for row in tables.values()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    opt = cli.parse_args()
    write(opt.folder / "context-set.json", compute(opt.har, opt.folder))
