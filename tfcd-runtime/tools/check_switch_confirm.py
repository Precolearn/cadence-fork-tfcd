"""Reconstruct shifted schedules and score all 64 paired orders with the frozen midpoint."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import FIELDS
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_impulse_limit import unpack, verify_trajectory
from check_issued_outcome import check_ledger
from check_margin_immediate import BASIS, audit_batch
from check_margin_witness import GATE
from check_shifted_delay import LAYOUT, recover
from check_single_fault import base_mask
from check_switch_immediate import ORIGINAL, new_actor
from check_switch_sealed import COMMAND, compare, compile_sealed

from tfcd.artifacts import digest, fixture

CHOICE = 0.7114450898773808
NAME = "fixed-switch"
RANGE = ROOT / "research/evidence/switch-range.json"
BATCH = list(range(2027070101, 2027076501, 100))


def band(wire, _, point, t, last, reward):
    if not t:
        return 0
    words = np.frombuffer(wire, "<u8")
    v = words.view("<f8")
    k = GATE + 6
    check(
        words[0] == 0x5446434400050002
        and words[1] == t + 1
        and words[5] == last
        and np.array_equal(v[k + 16 : k + 20], point)
        and words[k + 22] == t,
        "alignment",
    )
    speed, slow = v[GATE + 4 : GATE + 6]
    margin = 0.2 if slow < 0.03 else CHOICE
    if v[k + 20 + last] * (-1 if reward else 1) <= margin:
        return 0
    return 1 if slow < 0.03 else 2 + int(speed >= 1.01) + int(speed >= 1.1)


def audit_shift(task):
    exe, lib, no, raw = task
    k, i = divmod(no, 20)
    number, p = divmod(k, 4)
    models, x, _ = fixture()
    cuts = LAYOUT[number]
    base = x[i, :, 1] > x[i, :, 0]
    y = base.copy()
    y[cuts[0] : cuts[1]] ^= True
    y[cuts[2] : cuts[3]] ^= True
    states, _ = unpack(raw)
    faults = check_ledger(states, y, p, i, "matched")[0]
    predictions, asked, held, used = states.transpose(1, 0, 2)[:4]
    peer = x[(i + 10) % 20]
    memory = (held == (peer[:, 1] > peer[:, 0])).sum(1)
    times, bounces = recover(predictions, base, cuts.reshape(1, 4))
    delays = times[0].T
    late = np.any((delays == 0) | (delays > 42), axis=1)
    loss = memory < memory[0]
    slip = bounces[0].any(0)
    bad = late | loss | slip
    j = int(np.where(bad)[0][0]) if bad.any() else int(delays.max(1).argmax())

    def frame(row):
        relapses = []
        for col, start in enumerate(cuts):
            hits = predictions[row, start : start + 62] == y[start : start + 62]
            low = [t for t in range(20, 63) if 0 < delays[row, col] < t and hits[t - 20 : t].sum() < 19]
            relapses.append(low[0] if low else 0)
        return [
            int(faults[row]),
            int((predictions[row] == y).sum()),
            int(asked[row].sum()),
            int(used[row].sum()),
            int(memory[row]),
            *delays[row].tolist(),
            *relapses,
        ]

    records = [raw[r * 850 : (r + 1) * 850] for r in range(len(states))]
    for selected in sorted({0, j, *np.flatnonzero(bad)}):
        verify_trajectory(
            (NAME, lib, models[i], x[i], peer, records[selected], int(faults[selected])), band
        )
    commands = b"".join(COMMAND.pack(int(s + 1), CHOICE, CHOICE, CHOICE, CHOICE) for s in faults)
    compare(exe, p, i, y, base_mask(p, i, True), commands, [v[:595] for v in records])
    return dict(
        phase=p,
        person=i,
        cuts=cuts.tolist(),
        normal=frame(0),
        sample=frame(j),
        stages=[int(r.sum()) for r in (late, loss, slip, bad)],
        paths=len(faults),
        failed=faults[bad].tolist(),
        trace=hashlib.sha256(raw).hexdigest(),
    )


def order_stats(cells):
    result = {}
    for w in ("fixed", "reversing"):
        row = {}
        for name in BASIS:
            d = []
            for s in BATCH:
                v = cells[str(s)][w]
                d.append(v["arm"][NAME][0] - v["base"][name])
            row[name] = [sum(d), min(d), sum(v < 0 for v in d), BATCH[d.index(min(d))]]
        result[w] = row
    return result


def verify(har, folder, workers, parent=ORIGINAL, selection=RANGE):
    check(1 <= workers <= 8, "workers")
    bounds = json.loads(selection.read_bytes())["allowed"]
    check(bounds["chosen"] == CHOICE, "frozen choice")
    prior = json.loads(parent.read_bytes())["now"]
    check(prior["har"] == digest(har), "dataset")
    record = json.loads((folder / "switch-confirm.json").read_bytes())
    archive = folder / "confirmation.gz"
    data = read(har)[0]
    groups = []
    cells = {}
    with TemporaryDirectory() as temp:
        root = Path(temp)
        lib = new_actor(root / NAME, CHOICE)
        exe = compile_sealed(root)
        with gzip.open(archive, "rb") as z:
            for idx in range(len(record["runs"])):
                clean = z.read(850)
                sites = sum(v.bit_count() for v in clean[85:170])
                check(218 <= sites <= 680, "actual questions")
                block = clean + z.read(sites * 850)
                check(len(block) == 850 * (sites + 1), "trace size")
                groups.append((exe, lib, idx, block))
            check(not z.read(1), "trailing bytes")
        runs = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for idx, row in enumerate(pool.map(audit_shift, groups)):
                check(row == record["runs"][idx], "trial")
                runs.append(row)
                print("family", idx, row["failed"], flush=True)
            orders = [(root, s, data) for s in BATCH]
            for key, r in pool.map(partial(audit_batch, keys=[NAME]), orders):
                check(r == record["cells"][key], "order")
                cells[key] = r
                print(key, flush=True)
    seen = {z for rec in (prior["cells"], cells) for entry in rec.values() for z in entry["inputs"]}
    check(len(seen) == 4000, "index reuse")
    complete = 80 * len(LAYOUT)
    check(0 < len(runs) <= complete and all(not q["failed"] for q in runs[:-1]), "stopping time")
    check(len(runs) == complete or runs[-1]["failed"], "early termination")
    margins = order_stats(cells)
    instant = all(r["K48"][1] >= 0 for r in margins.values())
    shifted = not runs[-1]["failed"]
    check(
        record
        == dict(
            schema="tfcd.switch-confirm.v1",
            contract=digest(ROOT / "research/SWITCH_CONFIRM_PROTOCOL.md"),
            roles=digest(parent),
            har=digest(har),
            switch=CHOICE,
            fields=FIELDS,
            order=[*BASIS, NAME],
            cells=cells,
            summary=margins,
            runs=runs,
            paths=sum(q["paths"] for q in runs),
            missing=complete - len(runs),
            archive=digest(archive),
            gates=dict(immediate=instant, shifted=shifted, joint=instant and shifted),
        ),
        "confirmation",
    )
    print("Verified", record["paths"], "shifted paths and 1,280 paired orders.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    verify(args.har, args.folder, args.workers)
