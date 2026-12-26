"""Reconstruct the natural endpoints and test whether equal confidence fixes each hybrid."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import HOT
from check_closed_alert import actor_sources
from check_issued_outcome import action
from check_margin_witness import GATE
from check_mode_site import decode, eligible, reconstruct
from check_reasons_trace import value
from check_shared_alert_replay import neighbors
from check_switch_outage import encode
from check_validity import ROOT, require, sha
from context_lock_build import build

from tfcd.artifacts import fixture
from tfcd.session import AuditSession, native

REFERENCE = ROOT / "research/evidence/mode-site.json"


def unpack(session):
    raw = session.checkpoint()
    words = np.frombuffer(raw, "<u8", offset=64)
    c = words[7]
    vals = words.view("<f8")
    state = dict(
        checkpoint=hashlib.sha256(raw).hexdigest(),
        context=int(c),
        regions=int(words[6]),
        gate=list(map(int, words[GATE : GATE + 4])),
        filters=list(map(float, vals[GATE + 4 : GATE + 6])),
        votes=list(map(float, vals[GATE + 26 : GATE + 28])),
        positives=list(map(int, words[525:527])),
        slots=[[int(words[o]), int(words[o + 1])] for o in (HOT, HOT + 482)],
    )
    return state, words


def natural(lib, model, x, y, held, phase, arm, j, row, flipped):
    reconstruct(row, lib, model, x, y, held, phase, arm, j if flipped else -1, True)
    cue = native(lib).choose_cue
    cue.argtypes = [ct.c_size_t]
    cue.restype = None
    session = AuditSession(model, library=lib, guarded=True)
    pending = None
    for k in range(j + 1):
        if not row[3, k]:
            continue
        if k == j:
            origin = hashlib.sha256(session.checkpoint()).hexdigest()
        cue(int(row[9, k]))
        commit = action(session, x[k], pending)
        require(commit.action == row[0, k], "commit")
        pending = bool(y[k] == row[0, k])
    cue(0)
    item, w = unpack(session)
    f = w.view("<f8")
    guess = int(w[5])
    v = item["votes"][guess]
    active = item["context"]
    for i in range(2):
        expected = value(w, w, f[GATE + 6 : GATE + 22], active, i, not row[9, j])
        require(math.isclose(expected, item["votes"][i], abs_tol=1e-12, rel_tol=1e-13), "vote strength")
    unsure = int(w[525 + active]) < 8 or all(n <= 0.2 for n in item["votes"])
    signed = -v if pending else v
    quiet = f[GATE + 5] < 0.03
    conflict = signed > 0.2
    impulse = conflict if quiet else signed > 1
    search = conflict if quiet else (f[GATE + 4] >= 1.01 and signed > 0.7114450898773808)
    action(session, x[j], pending)
    projected, now = unpack(session)
    c = projected["context"]
    require(not search or c != active, "no alternate was selected")
    require(search or c == active, "unexpected search")
    amount = value(w, now, f[GATE + 6 : GATE + 22], c, guess, True)
    insert = conflict or w[GATE] == 1 or amount < 0.2
    h = HOT + 482 * c
    require(int(now[h + 1]) == (int(w[h + 1]) + int(insert)) % 96, "write pointer")
    keys, motor = encode(model, now, x[j + 5 : j + 6])
    ballots = neighbors(now, h, 96, keys) + motor
    votes = [int(session.recall(x[j + 5], c)), int(ballots[0, 1] > ballots[0, 0])]
    require(votes == row[7:9, j + 5].astype(int).tolist(), "next decisions")
    return (
        origin,
        bool(unsure),
        dict(
            after_commit=item,
            after_feedback=projected,
            signed=float(signed),
            flags=list(map(bool, [conflict, impulse, search, active != c, insert])),
            next_votes=votes,
            issued=int(row[0, j + 5]),
        ),
    )


def expand(mixed, ring):
    # The only use of U is the unsure bit. The two natural runs fix both rows
    # when that bit agrees. Otherwise this checker must reject the shortcut.
    origin, u, a = mixed
    same, v, b = ring
    require(origin == same and u == v, "cannot infer hybrids")
    require(
        a["after_commit"]["checkpoint"] != b["after_commit"]["checkpoint"] and a["issued"] != b["issued"],
        "no split",
    )
    return origin, [u, v], [a, b, a, b]


def verify(folder, saved):
    old = json.loads(REFERENCE.read_bytes())
    tape = folder / "sites.gz"
    require(sha(tape) == old["tape"]["archive"], "source")
    rows = []
    models, x, y = fixture()
    with TemporaryDirectory() as tmp, gzip.open(tape, "rb") as f:
        lib = build(Path(tmp) / "natural", *actor_sources("m7"))
        for idx, n in enumerate(old["tape"]["groups"]):
            data = decode(f.read(n * 1275), 15)
            changes = np.flatnonzero(data[0, 0] != data[1, 0])
            if not len(changes):
                continue
            j = int(changes[0]) - 5
            p, i = divmod(idx, 20)
            start = 4
            for side, name in enumerate("CE"):
                a = data[side]
                sites = eligible(a)
                b = data[start + sites.index(j)]
                start += len(sites)
                require(a[3, j] and b[3, j] and a[12, j] == a[13, j] and a[9, j] != b[9, j], "target")
                pair = sorted((a, b), key=lambda x: x[9, j])
                pair = [
                    natural(lib, models[i], x[i], y[i], x[(i + 10) % 20], p, name, j, r, r is b)
                    for r in pair
                ]
                key, u, arms = expand(*pair)
                rows.append(
                    dict(
                        phase=p,
                        founder=200 + i,
                        origin=name,
                        site=j,
                        issued=int(a[0, j]),
                        success=bool(a[0, j] == y[i, j]),
                        pre=key,
                        uncertain=u,
                        arms=arms,
                        same=[True, True, False, True],
                    )
                )
            require(start == n, "row count")
        require(len(rows) == 12 and not f.read(1), "coverage")
    result = dict(
        schema="tfcd.vote-state.v1",
        protocol=sha(ROOT / "research/VOTE_STATE_PROTOCOL.md"),
        parent=sha(REFERENCE),
        order=["JJ", "JL", "LJ", "LL"],
        flags=["write_conflict", "impulse", "search", "moved", "inserted"],
        tests=["distinct", "V", "U", "action_changed"],
        matched=[12, 12, 0, 12],
        rows=rows,
    )
    require(result == json.loads(saved.read_bytes()), "natural and split states")
    print("Verified 24 natural histories and 48 commit and projection pairs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("saved", type=Path)
    verify(**vars(p.parse_args()))
