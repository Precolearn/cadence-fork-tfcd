"""Reconstruct the live menu by ABI calls, bit-set paths and time-indexed score tables."""

import argparse
import gzip
import hashlib
import io
import json
import operator
from collections import defaultdict, deque
from functools import reduce
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from capacity_build import compile_variant
from check_context_lock import ROOT, as_bits, bank, check, sample, validate
from check_expiry import Host
from check_vote_offset import DRAW, SIZES

from tfcd.artifacts import digest, fixture
from tfcd.session import native

CAPS = {"native": 8, "dual64": 3}
TRACKS = ("real", "repeat", "fresh1", "fresh2", "check1", "check2")
COLUMNS = [
    "right",
    "tried",
    "wins",
    "lost",
    "first",
    "first_loss",
    "ever_down",
    "end_down",
    "deepest",
    "early",
    "slots",
]
BUDGETS = [0, 1, 2, 4, 8]


def membership(har):
    with ZipFile(har) as z, ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as data:
        folder = "UCI HAR Dataset/train/"
        people = np.array(list(map(int, data.read(folder + "subject_train.txt").split())))
        labels = np.array(list(map(int, data.read(folder + "y_train.txt").split())))
    check(set(people) == set(people[np.isin(labels, [4, 5])]) and len(set(people)) == 21, "identity")
    return people, labels


def subjects(ids, labels, seed):
    # Raw UCI labels are one-based: 4 is sitting, 5 is standing.
    rng = np.random.default_rng([seed, 55])
    rows = np.concatenate([rng.choice(np.flatnonzero(labels == c), 340, replace=False) for c in (4, 5)])
    return ids[rng.permutation(rows)].tolist()


def reread(lib, model, x, y, q, origin, width):
    host = Host(lib, model, x, y)
    ch, actor, teacher = host.addr
    stamp = host.model.ctypes.data
    f = host.frame
    answer = [[] for _ in range(width)]
    for t in range(681):
        tick = 1 + t * 1000000
        point = host.x.ctypes.data + 32 * (t % 680)
        reward = 2 if t == 0 else int(f[11] == host.y[t - 1])
        check(
            lib.tfcd_begin(ch, actor, stamp, point, t, 1 << 63, tick, tick, reward, 8000000, 1, f) == 0,
            "begin",
        )
        check(lib.tfcd_seal(actor, tick + 10, 8000000, 1, f) == 0, "seal")
        ok = lib.tfcd_microstep(ch, teacher, stamp, 1, 1 << 63, 0, host.record)
        check(ok == int(t != 0), "update")
        if ok:
            check(lib.tfcd_submit(ch, teacher, 1) == 0, "submit")
        # Saving is illegal before the second decision. Neither warm step
        # exposes a foreground snapshot, so check the empty API directly.
        wire = host.state() if t >= 2 else None
        count = int.from_bytes(wire[48:56], "little") if wire else width
        check(0 <= f[5] < count <= width, "slots")
        if t == 680:
            break
        for pos, key in ((5, "context"), (10, "local"), (11, "action"), (12, "safe")):
            check(f[pos] == int(origin[key][t]), "original decision")
        for c in range(width):
            read = lib.tfcd_recall(actor, stamp, point, c)
            if t < 2 or c >= count:
                check(read == -1, "hidden bank")
                read = f[10]
            check(read in (0, 1) and (c != f[5] or read == f[11]), "current bank")
            answer[c].append(read)
        if wire:
            check(wire == host.state(), "read changed learner")
    hold = np.ascontiguousarray(q, dtype="<f8")
    recalled = [lib.tfcd_recall(actor, stamp, hold.ctypes.data + 32 * i, f[5]) for i in range(680)]
    check(
        f[5] == origin["final"]
        and as_bits(recalled) == origin["hold"]
        and all(x in (0, 1) for x in recalled),
        "held answers",
    )
    return dict(
        default=origin["action"],
        home=origin["local"],
        context=origin["context"],
        banks=[as_bits(col) for col in answer],
        state=hashlib.sha256(wire).hexdigest(),
    )


def rebuild(har, history, folder):
    parent = ROOT / "research/evidence/vote-offset.json"
    prior = json.loads(parent.read_bytes())["trace"]
    source = json.loads((folder / "live.json").read_bytes())
    data = folder / "live.gz"
    check(
        source
        == dict(
            protocol=digest(ROOT / "research/LIVE_CONTEXT_PROTOCOL.md"),
            parent=digest(parent),
            origin=digest(history),
            har=digest(har),
            source={k: prior["source"][k + "-base"] for k in CAPS},
            ledger=digest(data),
        ),
        "capture",
    )
    check((source["origin"], source["har"]) == (prior["ledger"], prior["har"]), "archive")
    pool = bank(har)
    membership_data = membership(har)
    models, raw, _ = fixture()
    with (
        TemporaryDirectory() as tmp,
        gzip.open(history, "rt") as before,
        gzip.open(data, "rt") as current,
    ):
        libs = {k: native(compile_variant(Path(tmp), k)) for k in CAPS}
        for task in TRACKS:
            for world in ("reversing", "fixed"):
                rows = []
                for i, model in enumerate(models):
                    old = json.loads(next(before))
                    check((old["track"], old["world"], old["index"]) == (task, world, i), "history")
                    tests = sample(pool, raw, i, True, draw=DRAW[task])
                    validate(old, tests, {}, capacities=SIZES)
                    owners = subjects(*membership_data, 200 + i + DRAW[task])
                    arms = {
                        k: reread(
                            libs[k],
                            model,
                            tests[0][0],
                            old["truth"],
                            tests[1][0],
                            old["paths"][k + "-base"],
                            width,
                        )
                        for k, width in CAPS.items()
                    }
                    row = json.loads(next(current))
                    check(
                        row
                        == dict(
                            index=i,
                            track=task,
                            world=world,
                            truth=old["truth"],
                            owners=owners,
                            knn=old["paths"]["knn48"]["action"],
                            paths=arms,
                        ),
                        "complete menu",
                    )
                    rows.append(row)
                yield task + "/" + world, rows
        check(not current.read(), "extra rows")


def bit_limits(gains, limit):
    """Carry all attainable net scores, one bit each. Right shift drops illegal paths."""
    offset = 1 if limit else len(gains)
    width = len(gains[0])
    table = [[1 << offset] * width for _ in range(9)]
    for g in gains:
        for k in range(8, -1, -1):
            move = reduce(operator.or_, table[k - 1]) if k else 0
            for i, point in enumerate(g):
                old = table[k][i] | move
                table[k][i] = old << 1 if point == 1 else old >> 1 if point == -1 else old
    return [max(table[k]).bit_length() - 1 - offset for k in BUDGETS]


def oracle(points, owners, reverse):
    windows = [(0, 100), (100, 240), (240, 360), (360, 500), (500, 620)] if reverse else [(0, 620)]
    known = sum(int(points[a:b].sum(0).max()) for a, b in windows)
    free = int(points.max(1).sum())
    totals = [known, free, *bit_limits(points.tolist(), False)]
    for limit in (False, True):
        individual = [bit_limits(points[owners == who].tolist(), limit) for who in np.unique(owners)]
        totals.extend(np.sum(individual, axis=0).tolist())
    return totals


def ranking(mistakes, who, lag, pool, short, warm=60):
    """Use row numbers and prefix sums, with strict separation of owners."""
    ranks = np.full(len(who), -1, dtype=int)
    for person in [None] if pool else np.unique(who):
        ix = np.arange(len(who)) if person is None else np.flatnonzero(who == person)
        prefix = np.vstack((np.zeros(mistakes.shape[1], int), mistakes[ix].cumsum(0)))
        end = ix.searchsorted(ix - lag, side="right")
        old = np.maximum(end - 16, 0) if short else 0
        score = prefix[end] - prefix[old]
        leader = score.argmin(axis=1)
        ranks[ix] = np.where(score[:, 0] > score.min(axis=1) + 2, leader, 0)
    check(np.all(ranks >= 0), "owner gaps")
    return ranks[warm:]


def reprice(proposal, ids, delay, scheme):
    # A successful first trial starts with its realized lead only.
    # The permanent allowance may repeatedly fall to minus one.
    settled = defaultdict(int)
    pending = defaultdict(deque)
    spoken = set()
    used = []
    for t, who in enumerate(ids):
        events = pending[who]
        while events and events[0][0] <= t - delay:
            settled[who] += events.popleft()[1]
        low = settled[who] - len(events)
        ok = scheme == "open" or who not in spoken or low >= int(scheme == "first")
        value = proposal[t] if ok else 0
        if value:
            spoken.add(who)
            events.append((t, value))
        used.append(value)
    return used


def summarize_policy(uses, ids, home, changing, count):
    sequence = defaultdict(list)
    for who, v in zip(ids, uses, strict=True):
        if v:
            sequence[who].append(v)
    path = [np.cumsum(v) for v in sequence.values()]
    floors = [min(0, int(p.min())) for p in path]
    opening = sum(uses[a : a + 20][j] for a in (100, 240, 360, 500) for j in range(20)) if changing else 0
    return [
        home + sum(uses),
        sum(map(abs, uses)),
        uses.count(1),
        uses.count(-1),
        len(path),
        sum(v[0] < 0 for v in sequence.values()),
        sum(x < 0 for x in floors),
        sum(int(t[-1] < 0) for t in path),
        -min(floors, default=0),
        opening,
        count,
    ]


def recalc(row, kind, hasher):
    arm = row["paths"][kind]
    opts = [arm["default"], arm["home"], *arm["banks"]]
    labels = np.frombuffer(row["truth"].encode("ascii"), dtype="u1")
    missed = np.column_stack(
        [np.frombuffer(a.encode("ascii"), dtype="u1") != labels for a in opts]
    ).astype(int)
    score = missed[60:, 1, None] - missed[60:]
    ids = np.array(row["owners"])
    reversing = row["world"] == "reversing"
    home = 620 - int(missed[60:, 1].sum())
    k = int((np.frombuffer(row["knn"].encode("ascii"), dtype="u1")[60:] == labels[60:]).sum())
    people = ids[60:].tolist()
    front = oracle(score, ids[60:], reversing)
    rules = {}

    def one(name, position, lag):
        hasher.update(bytes(position.tolist()))
        values = score[np.arange(620), position].tolist()
        for scheme in ("open", "one", "first"):
            seq = reprice(values, people, lag, scheme)
            hasher.update(bytes(v + 1 for v in seq))
            for j, diff in enumerate(seq, 60):
                # The issued action and its own receipt suffice to reproduce
                # the (possibly different) reference feedback.
                sent = int(arm["home"][j]) ^ int(diff != 0)
                reward = int(sent == int(row["truth"][j]))
                check(
                    reward ^ (sent != int(arm["default"][j])) == 1 - missed[j, 0], "feedback translation"
                )
            out = summarize_policy(seq, people, home, reversing, int((position > 1).sum()))
            check(scheme == "open" or out[8] <= 1, "floor")
            rules[name + "/" + scheme] = out

    one("default", np.zeros(620, dtype=int), 1)
    for menu in ("all", "pair"):
        for group in ("individual", "shared"):
            for delay in (1, 5):
                for age in (0, 16):
                    col = missed if menu == "all" else missed[:, :2]
                    ranks = ranking(col, ids, delay, group == "shared", bool(age))
                    one(f"{menu}/{group}/{delay}/{age}", ranks, delay)
    return dict(
        home=home,
        knn=k,
        people=len(set(people)),
        all_wrong=620 - home - front[1],
        ceilings=[home + v for v in front],
        choices=rules,
    )


def combine(group):
    table = {}
    for name in group[0]["choices"]:
        block = np.array([r["choices"][name] for r in group])
        result = block.sum(axis=0)
        result[8] = block[:, 8].max()
        table[name] = result.tolist()
    pairs = [
        [v["home"], v["knn"], v["choices"]["default/open"][0], v["choices"]["all/individual/1/0/one"][0]]
        for v in group
    ]
    return dict(
        **{k: sum(v[k] for v in group) for k in ("people", "home", "knn", "all_wrong")},
        ceilings=np.sum([v["ceilings"] for v in group], axis=0).tolist(),
        pairs=pairs,
        choices=table,
    )


def verify(har, history, folder, report):
    record = json.loads(report.read_bytes())
    result = {}
    for label, rows in rebuild(har, history, folder):
        groups = {k: [] for k in CAPS}
        hasher = hashlib.sha256()
        for row in rows:
            for k in CAPS:
                groups[k].append(recalc(row, k, hasher))
        cell = dict(trace=hasher.hexdigest(), arms={name: combine(g) for name, g in groups.items()})
        check(cell == record["cells"][label], label)
        result[label] = cell
        print(label, flush=True)
    check(
        record
        == dict(
            schema="tfcd.live-context.v1",
            protocol=digest(ROOT / "research/LIVE_CONTEXT_PROTOCOL.md"),
            trace=json.loads((folder / "live.json").read_bytes()),
            fields=COLUMNS,
            budgets=BUDGETS,
            cells=result,
        ),
        "summary",
    )
    print("Verified live contexts, original inputs, every score path and per-person debits.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "history", "folder", "report"):
        cli.add_argument(arg, type=Path)
    a = cli.parse_args()
    verify(a.har, a.history, a.folder, a.report)
