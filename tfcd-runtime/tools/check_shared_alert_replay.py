"""Recompute the six issued decisions directly from unmodified sealed checkpoints."""

import argparse
import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import HOT
from check_context_lock import ROOT, check
from check_issued_outcome import action, replay, table
from check_reasons_immediate import source
from check_switch_outage import encode
from context_lock_build import build

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

ORDER = ["m7", "n5", "n4"]
PRIOR = ROOT / "research/evidence/write-reasons.json"


def neighbors(w, where, n, x):
    stored = int(w[where])
    check(stored <= n and w[where + 1] < n, "capacity")
    block = w[where + 2 : where + 2 + 5 * stored].reshape(stored, 5)
    bits = block[:, 4].astype(int) - 2
    sims = (x[:, None, :4] * block[None, :, :4].view("<f8")).cumsum(2)[:, :, 3]
    score = np.zeros((len(x), 2))
    tick = np.arange(len(x))
    for col in np.argsort(-sims, axis=1, kind="stable")[:, :3].T:
        which = bits[col]
        check((abs(which) >= 1).all() and (abs(which) <= 2).all(), "labels")
        score[tick, abs(which) - 1] += np.maximum(sims[tick, col] - 0.7, 0.0) / 0.3 * np.sign(which)
    return score


def calculate(model, w, x):
    c = int(w[7])
    check(c in (0, 1), "region")
    keys, motor = encode(model, w, x)
    ring = neighbors(w, HOT + c * 482, 96, keys)
    backup = neighbors(w, HOT + 2 * 482, 24, keys)
    read = w[269 + 32 * c : 301 + 32 * c].view("<f8").reshape(2, 16)
    dot = (keys[:, None, :] * read).cumsum(2)[:, :, -1]
    proto = 4 * np.maximum(dot * math.sqrt(0.5) - 0.7, 0.0)
    variants = [ring + proto + motor, ring + motor, backup, ring + proto, ring, proto + motor]
    out = np.full(len(x), 64, dtype="u1")
    for j, v in enumerate(variants):
        out += (v[:, 1] > v[:, 0]).astype("u1") << j
    return out


def audit(job):
    lib, index, raw = job
    slot = min(index, 80)
    i = slot % 20 if slot < 80 else 17
    fault = 8 if index == 81 else -1
    check(raw[:3] == bytes([slot, i, fault + 1]), "index")
    model, x, _ = fixture()
    m = model[i]
    z = x[i]
    body = raw[3:598]
    replay(("matched", lib, m, z, x[(i + 10) % 20], body, fault))
    sent, _, _, kept, _, _, paid = table(body)[0]
    mask = np.frombuffer(raw[598:], "u1")
    indices = np.flatnonzero(kept)
    start = int(indices[1]) + 5
    check(np.array_equal(mask[:start], sent[:start] * 63), "cold start")
    core = AuditSession(m, library=lib, guarded=True)
    reward = None
    for k, j in enumerate(indices):
        actual = action(core, z[j], reward)
        check(actual.action == sent[j], "stored action")
        reward = bool(paid[j])
        if k == 0:
            continue
        a = j + 5
        b = indices[k + 1] + 5 if k + 1 < len(indices) else 680
        if a >= b or a >= 680:
            continue
        shadow = AuditSession.restore(m, core.checkpoint(), library=lib)
        action(shadow, z[j], reward)
        w = np.frombuffer(shadow.checkpoint(), "<u8", offset=64)
        check(np.array_equal(mask[a:b], calculate(m, w, z[a:b])), f"alternatives {index} {a} {b}")
    return len(indices)


def verify(directory, workers):
    check(1 <= workers <= 8, "workers")
    prior = json.loads(PRIOR.read_bytes())
    meta = json.loads((directory / "receipt.json").read_bytes())
    check(
        meta["parent"] == digest(PRIOR) and meta["archive"] == digest(directory / "decisions.gz"),
        "archive",
    )
    with (
        TemporaryDirectory() as tmp,
        gzip.open(directory / "decisions.gz", "rb") as stream,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for key in ORDER:
            lib = build(Path(tmp) / key, *source(key))
            jobs = [(lib, i, stream.read(1278)) for i in range(82)]
            counts = list(pool.map(audit, jobs))
            check(counts[:81] == [r["normal"][3] for r in prior["late"][key]], "admits")
            print(key, len(counts), sum(counts), flush=True)
        check(not stream.read(1), "trailing")
    print("Rebuilt 246 histories, 167280 issued actions and their frozen alternatives.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    verify(opt.folder, opt.workers)
