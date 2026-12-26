"""Confirm the locked switch value on new orders and the first failing shifted family, if any."""

import argparse
import gzip
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from conflict_roles_eval import variant
from context_lock_build import replace_one
from fault_eval import demand, save
from impulse_limit_scores import decode
from independent_cuts_eval import flips, positions
from issued_outcome_scores import split_bits
from live_context_eval import train_data
from margin_grid_eval import ROOT, ROW, make, mask
from margin_grid_immediate import CONTROLS, FIELDS, series

from tfcd.artifacts import digest, fixture

PROTOCOL = ROOT / "research/SWITCH_CONFIRM_PROTOCOL.md"
CONTRACT = "65dea4df8aea218b9206b563c787d1b44922bc992c312f37798008dd0197ada5"
CHOICE = float.fromhex("0x1.6c4287e3d8a4ap-1")
LABEL = "fixed-switch"
OLD = ROOT / "research/evidence/conflict-roles.json"
ROLES = "4dfc0a7c8525894075ee8c9973a8dce46edf97d27e38f1e7a47f09255cdd73d5"
STARTS = tuple(range(2027070101, 2027076501, 100))


def locked(name):
    demand(name == LABEL, "control")
    source, ctl, sensor = variant("LHH")
    body = "let wrong = signed > (if self.slow < 0.03 { 0.2 } else { 1.0 });"
    return (
        replace_one(source, body, body.replace("1.0", str(CHOICE))),
        ctl,
        replace_one(sensor, "else {1.0}", "else {" + str(CHOICE) + "}"),
    )


def instant(folder, har, workers):
    cells = {}
    data = train_data(har)[0][:2]
    make(folder, LABEL, False, variant=locked)
    tasks = [(folder, data, s) for s in STARTS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, cell in pool.map(partial(series, keys=[LABEL]), tasks):
            cells[name] = cell
            print("order", name, flush=True)
    return cells


def contrast(cells):
    totals = {}
    for world in ("fixed", "reversing"):
        left = [cells[str(s)][world] for s in STARTS]
        rows = np.array([v["paired"] for v in left])
        demand(rows.shape == (64, 20, 4) and rows.min() >= 0 and rows.max() <= 620, "shape")
        scores = rows.sum(1)
        summary = {}
        for j, name in enumerate(CONTROLS):
            change = scores[:, 3] - scores[:, j]
            summary[name] = [
                int(change.sum()),
                int(change.min()),
                int((change < 0).sum()),
                STARTS[int(change.argmin())],
            ]
        totals[world] = summary
    return totals


def windows(correct, cuts):
    rises = []
    falls = []
    for a, b in zip(cuts, [*cuts[1:], 680], strict=True):
        prefix = np.pad(correct[:, a:b].cumsum(1), ((0, 0), (1, 0)))
        ok = prefix[:, 20:] - prefix[:, :-20] >= 19
        steps = np.arange(20, b - a + 1)
        first = np.where(ok.any(1), ok.argmax(1) + 20, 0)
        low = (~ok[:, :43]) & (first[:, None] > 0) & (steps[None, :43] > first[:, None])
        rises.append(first)
        falls.append(np.where(low.any(1), low.argmax(1) + 20, 0))
    return np.stack(rises, axis=1), np.stack(falls, axis=1)


def family(raw, cuts, p, i, y, held):
    states, _ = decode(raw)
    q = np.r_[-1, np.flatnonzero(states[0, 1])]
    split_bits(states, q, p, i, y, "matched")
    correct = states[:, 0] == y
    right = (states[:, 2] == held).sum(1)
    times, drops = windows(correct, cuts)
    late = ((times > 42) | (times == 0)).any(1)
    lost = right < right[0]
    slip = (drops != 0).any(1)
    failed = late | lost | slip
    j = int(failed.argmax()) if failed.any() else int(times.max(1).argmax())

    def example(k):
        return [
            int(q[k]),
            int(correct[k].sum()),
            int(states[k, 1].sum()),
            int(states[k, 3].sum()),
            int(right[k]),
            *times[k].tolist(),
            *drops[k].tolist(),
        ]

    return dict(
        phase=p,
        person=i,
        cuts=list(map(int, cuts)),
        normal=example(0),
        sample=example(j),
        stages=[int(r.sum()) for r in (late, lost, slip, failed)],
        paths=len(q),
        failed=q[failed].tolist(),
        trace=hashlib.sha256(raw).hexdigest(),
    )


def delayed(root, target):
    exe = make(root, LABEL, True, variant=locked)
    models, x, y = fixture()
    base = np.argmax(x[:, :, :2], axis=2)
    result = []
    with target.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        for number, (cuts, labels) in enumerate(zip(positions(), flips(positions()), strict=True)):
            for p in range(4):
                for i, m in enumerate(models):
                    h = (i + 10) % 20
                    truth = (base[i] ^ labels).astype("<u8")
                    data = (
                        m.tobytes()
                        + x[i].tobytes()
                        + truth.tobytes()
                        + x[h].tobytes()
                        + y[h].tobytes()
                        + mask("delayed", p, i).tobytes()
                    )
                    raw = subprocess.check_output([exe], input=data)
                    row = family(raw, cuts, p, i, truth, base[h])
                    demand(len(raw) == row["paths"] * ROW, "record count")
                    z.write(raw)
                    result.append(row)
                    print(number, p, i, row["stages"], row["sample"], flush=True)
                    if row["failed"]:
                        return result
    return result


def produce(har, folder, workers, prior=OLD):
    demand(1 <= workers <= 8 and digest(PROTOCOL) == CONTRACT and digest(prior) == ROLES, "scope")
    parent = json.loads(prior.read_bytes())
    demand(digest(har) == parent["har"], "input")
    folder.mkdir()
    archive = folder / "confirmation.gz"
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "late").mkdir()
        (Path(tmp) / "now").mkdir()
        late = delayed(Path(tmp) / "late", archive)
        cells = instant(Path(tmp) / "now", har, workers)
    keys = {v for c in parent["now"]["cells"].values() for v in c["inputs"]}
    keys.update(v for c in cells.values() for v in c["inputs"])
    demand(len(keys) == 4000, "order collision")
    margins = contrast(cells)
    ok = all(row["K48"][2] == 0 for row in margins.values())
    passed = len(late) == 327680 and not any(v["failed"] for v in late)
    return dict(
        schema="tfcd.switch-confirm.v1",
        contract=CONTRACT,
        roles=ROLES,
        har=parent["har"],
        switch=CHOICE,
        fields=list(FIELDS),
        order=[*CONTROLS, LABEL],
        cells=cells,
        summary=margins,
        runs=late,
        paths=sum(v["paths"] for v in late),
        missing=327680 - len(late),
        archive=digest(archive),
        gates=dict(immediate=ok, shifted=passed, joint=ok and passed),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    save(args.output / "switch-confirm.json", produce(args.har, args.output, args.workers))
