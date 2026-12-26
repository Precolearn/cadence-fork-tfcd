"""Audit the reserved schedule, independent per-window and per-site tallies and API histories."""

import argparse
import gzip
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_issued_outcome import action
from check_resolve_split import finite
from check_ticket_cap import trace
from check_validity import ROOT, require, sha
from reserved_rounds_eval import build, instrument

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

NAMES = (
    "founder",
    "split",
    "r1",
    "r2",
    "r3",
    "r4",
    "tail",
    "misses",
    "slips",
    "hold",
    "final",
    "cue",
    "clean",
    "queries",
    "tickets",
    "last",
    "lost",
    "blocked",
    "peak",
    "moved",
    "deadline",
    "safe",
    "complete",
)


def unpack(raw):
    buf = np.frombuffer(raw, "u1").reshape(-1, 767)
    channels = buf[:, :765].reshape(-1, 9, 85)
    return np.unpackbits(channels[:, :, ::-1], axis=-1)[:, :, ::-1].astype(bool), buf[:, -2:]


def times(pred, truth, late):
    errors = (pred != truth).astype("u1")
    failures = np.lib.stride_tricks.sliding_window_view(errors, 20, axis=1).sum(2) > 1
    out = np.zeros((7, len(errors)), int)
    for k, start in enumerate([160, 300, 420, 560, late]):
        if start is None:
            out[6] += failures[:, 636:].any(1)
            continue
        seen = np.zeros(len(errors), bool)
        after = seen.copy()
        for t in range(start + 19, 680 if k == 4 else start + 62):
            good = ~failures[:, t - 19]
            d = t - start + 1
            if d <= 42:
                out[k, good & ~seen] = d
            after |= seen & ~good
            seen |= good
        out[5] += out[k] == 0
        out[6] += after
    return out


def metrics(raw, task, arm, late, y, hold):
    rows, ctx = unpack(raw)
    p, i = divmod(task, 20)
    ids = np.concatenate(([-1], rows[0, 1].nonzero()[0]))
    require(len(ids) == len(rows) and ctx.max() <= 1, "boundaries")
    warm = 32 if arm in ("D", "C") else 64
    count, price, last, _, peak, hit, blocked = trace(
        rows[:, :8], ids, p, y, hold, dense=warm, reserve=arm in ("B", "D")
    ).T
    mandatory = sorted(set(range(warm)) | set(range(p, 676, 4)))
    lost = len(mandatory) - rows[:, 1, mandatory].sum(1)
    cue = (rows[:, 8] == hold).sum(1)
    moved = np.diff(ctx.astype(int), axis=1).ravel() != 0
    require(not np.any((rows[:, 2] ^ rows[:, 8]) & ~moved[:, None]), "recall by ID")
    require(count.max() <= 232 and price.max() <= 698, "budget")
    windows = times(rows[:, 0], y, late)
    passing = (windows[-2:] == 0).all(0)
    good = passing & (lost == 0)
    return np.stack(
        [
            np.full_like(ids, i + 200),
            ids,
            *windows,
            hit,
            680 - hit if late else hit,
            cue,
            np.full_like(hit, hit[0]),
            count,
            price,
            last,
            lost,
            blocked,
            peak,
            moved,
            passing,
            good,
            good & (hit == 680),
        ],
        axis=1,
    ).astype("<i2")


def report(blocks, late):
    a = np.concatenate(blocks)
    r1, r2, r3, r4, t, miss, _slip, orig, final, cue = a.T[2:12]
    lost, blocked = a.T[16:18]
    totals = {k: int(a[:, j].sum()) for j, k in enumerate(NAMES) if j in (7, 8, 16, 17, 19, 20, 21, 22)}
    totals.update(
        hold=int((orig == 680).sum()),
        final=int((final == 680).sum()),
        cue=int((cue == 680).sum()),
        worse=int((orig < a[:, 12]).sum()),
        unresolved=int(np.count_nonzero(blocked)),
        missing=int(np.count_nonzero(lost)),
        no_fifth_recovery=int((t == 0).sum()) if late else 0,
    )
    require(
        np.array_equal(miss, (r1 == 0) * 1 + (r2 == 0) + (r3 == 0) + (r4 == 0) + ((t == 0) & bool(late))),
        "misses",
    )
    examples = {}
    for key, j, fail in (
        ("late", 7, 0),
        ("slip", 8, 0),
        ("skip", 16, 0),
        ("original", 9, 680),
        ("cue", 11, 680),
        ("final", 10, 680),
    ):
        z = np.flatnonzero(a[:, j] != fail)
        if len(z):
            examples[key] = list(map(int, a[z[0]]))
    return {
        "n": len(a),
        "min": a.min(0).tolist(),
        "max": a.max(0).tolist(),
        "totals": totals,
        "examples": examples,
        "rows": hashlib.sha256(a.tobytes()).hexdigest(),
    }


def replay(lib, model, x, held, record, fault, truth, ids):
    sent, asked, target, used, _, p, q, r = record[:8]
    live = AuditSession(model, library=lib, guarded=True)
    pending = seed = checkpoint = None

    def fork(point):
        if checkpoint is None:
            copy = AuditSession(model, library=lib, guarded=True)
            if seed is not None:
                action(copy, x[seed], None)
        else:
            copy = AuditSession.restore(model, checkpoint, library=lib)
        return copy, action(copy, point, pending)

    queue = []
    expected = np.zeros(680, bool)
    for t, point in enumerate(x):
        _, issued = fork(point)
        require(issued.action == sent[t], "native issue")
        j = t - 4
        if j >= 0 and asked[j]:
            if j != fault:
                queue.append((j, t))
            else:
                queue.append((j, t + 4))
        writes = 0
        while queue and queue[0][1] <= t:
            a, _ = queue.pop(0)
            _, again = fork(x[a])
            if again.action == sent[a]:
                require(action(live, x[a], pending).action == sent[a], "native write")
                writes += 1
                expected[a] = True
                pending = bool(sent[a] == truth[a])
                if seed is None:
                    seed = a
                else:
                    checkpoint = live.checkpoint()
        require(writes == int(p[t]) + 2 * int(q[t]) + 4 * int(r[t]), "FIFO delivery")
        if t == 63:
            _, first = fork(held[0])
            require(first.context == ids[0], "early context")
    require(np.array_equal(expected, used), "eligibility")
    finish, obs = fork(held[0])
    require(obs.context == ids[1], "end context")
    before = finish.checkpoint()
    require(
        [finish.recall(z, obs.context) for z in held] == target.tolist()
        and [finish.recall(z, int(ids[0])) for z in held] == record[8].tolist()
        and before == finish.checkpoint(),
        "hold",
    )
    return 1


def sample(exe, task, arm, when, blob, fault, truth):
    models, x, y = fixture()
    phase, i = divmod(task, 20)
    other = (i + 10) % 20
    visits = np.zeros(680, "u1")
    visits[: 64 if arm in "AB" else 32] = 1
    visits[phase::4] = 1
    source = b"".join(
        a.tobytes() for a in (models[i], x[i], truth.astype("<u8"), x[other], y[other], visits)
    )
    result = subprocess.check_output([exe, str(int(arm in "BD")), str(fault)], input=source)
    require(result == blob, "single native trajectory")
    if (task + ord(arm)) % 4 != when:
        return 0
    rows, ctx = unpack(result)
    return replay(
        exe.parent / "target/release/libtfcd_s1.so",
        models[i],
        x[i],
        x[other],
        rows[0],
        fault,
        truth,
        ctx[0],
    )


def verify(folder, saved, workers):
    require(1 <= workers <= 8, "workers")
    tape = folder / "rounds.gz"
    _, x, _ = fixture()
    base = x[:, :, 1] > x[:, :, 0]
    meta = json.loads((folder / "rounds.json").read_bytes())
    address = hashlib.sha256()
    sizes = []
    jobs = []
    groups = {}
    print("Ballot cases", finite(), flush=True)
    with (
        gzip.open(tape, "rb") as stream,
        TemporaryDirectory() as temp,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        program = build(Path(temp))
        for task in range(80):
            i = task % 20
            for epoch, late in enumerate([None, 636, 640, 644]):
                truth = base[i].copy()
                for start in (160, 300, 420, 560, late):
                    if start is not None:
                        truth[start:] ^= True
                for arm in "ABCD":
                    start = stream.read(767)
                    require(len(start) == 767, "clean block")
                    keys = np.r_[-1, unpack(start)[0][0, 1].nonzero()[0]]
                    n = len(keys)
                    sizes.append(n)
                    buf = start + stream.read((n - 1) * 767)
                    address.update(buf)
                    require(194 <= n <= 233 and len(buf) == 767 * n, "block size")
                    block = metrics(buf, task, arm, late, truth, base[(i + 10) % 20])
                    groups.setdefault((task // 20, late, arm), []).append(block)
                    slot = (0, 1, n // 2, n - 1)[i % 4]
                    jobs.append(
                        pool.submit(
                            sample,
                            program,
                            task,
                            arm,
                            epoch,
                            buf[767 * slot : 767 * (slot + 1)],
                            int(keys[slot]),
                            truth,
                        )
                    )
        require(not stream.read(1), "unused payload")
        replayed = sum(j.result() for j in jobs)
    expected = dict(
        schema="tfcd.reserved-rounds-tape.v1",
        protocol=sha(ROOT / "research/RESERVED_ROUNDS_PROTOCOL.md"),
        addendum=sha(ROOT / "research/RESERVED_ROUNDS_RECALL.md"),
        driver=hashlib.sha256(instrument().encode()).hexdigest(),
        counts=sizes,
        trace=address.hexdigest(),
        archive=sha(tape),
    )
    require(meta == expected, "manifest")
    panels = [
        dict(
            phase=p,
            late=late,
            arm=arm,
            clean=report([a[:1] for a in series], late),
            split=report([a[1:] for a in series], late),
        )
        for (p, late, arm), series in groups.items()
    ]
    result = dict(schema="tfcd.reserved-rounds.v1", inputs=expected, fields=list(NAMES), panels=panels)
    require(json.loads(saved.read_bytes()) == result, "path metrics, extrema and examples")
    print("Verified", sum(sizes), "paths,", len(jobs), "isolated native and", replayed, "API replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "saved"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    verify(**vars(parser.parse_args()))
