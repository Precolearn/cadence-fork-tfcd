"""Isolate confidence and stored vote changes at the six known equal-action sites."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_bank_count import HOT
from check_issued_outcome import action
from check_margin_witness import GATE
from check_shared_alert_replay import calculate
from context_lock_build import build, replace_one
from fault_eval import demand, save
from mode_site_eval import ROOT, WIDTH, decode
from write_reasons_eval import variant

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession, native

PLAN = "20dc816ec64fff9703a364e18d2f2078b8414d351c4b4b2974e62f955b400413"
PRIOR = ROOT / "research/evidence/mode-site.json"
PARENT = "9333e096dd458def010ff5c8ddd3845245d5b70376c398f0f3f5894b06e3a5f4"
FOCUS = {7: 430, 19: 430, 26: 430, 29: 570, 39: 571, 57: 571}
PAIRS = ("JJ", "JL", "LJ", "LL")
CONTROL = """
static SITE_MODE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
#[no_mangle]
pub extern "C" fn site_mode(active: usize) {
    SITE_MODE.store(active, core::sync::atomic::Ordering::Relaxed);
}
"""


def sources():
    text, ctl, _ = variant("m7")
    text = replace_one(
        text,
        "let value = self.votes(self.context, &key, fresh);",
        """let choice = SITE_MODE.load(core::sync::atomic::Ordering::Relaxed);
        let value = self.votes(self.context, &key, fresh && choice & 1 == 0);
        let confidence = self.votes(self.context, &key, fresh && choice & 2 == 0);""",
    )
    text = replace_one(
        text, "let unsure = value[0].max(value[1])", "let unsure = confidence[0].max(confidence[1])"
    )
    return text + CONTROL, ctl


def view(checkpoint):
    return np.frombuffer(checkpoint, "<u8", offset=64)


def state(payload):
    w = view(payload)
    v = w.view("<f8")
    return dict(
        checkpoint=hashlib.sha256(payload).hexdigest(),
        context=int(w[7]),
        regions=int(w[6]),
        gate=w[GATE : GATE + 4].tolist(),
        filters=v[GATE + 4 : GATE + 6].tolist(),
        votes=v[GATE + 26 : GATE + 28].tolist(),
        positives=w[HOT - 8 : HOT - 6].tolist(),
        slots=[w[HOT + 482 * c : HOT + 482 * c + 2].tolist() for c in range(2)],
    )


def prefix(lib, model, x, row, j, cue):
    session = AuditSession(model, library=lib, guarded=True)
    reward = None
    for t in np.flatnonzero(row[3, :j]):
        cue(3 * int(row[14, t]))
        d = action(session, x[t], reward)
        demand(d.action == row[0, t], "earlier commit")
        reward = bool(row[6, t])
    cue(0)
    return session.checkpoint(), reward


def truth_flags(score, slow, fast):
    quiet = slow < 0.03
    return [
        score > 0.2,
        score > (0.2 if quiet else 1.0),
        score > (0.2 if quiet else 0.7114450898773808) and (quiet or fast >= 1.01),
    ]


def one(lib, model, x, base, j, cue, pre, pending, mode):
    replay = AuditSession.restore(model, pre, library=lib)
    cue(mode)
    result = action(replay, x[j], pending)
    cue(0)
    sent = int(base[0, j])
    demand(result.action == sent and not result.local, "equal delivered action")
    a = replay.checkpoint()
    success = bool(base[6, j])
    shadow = AuditSession.restore(model, a, library=lib)
    action(shadow, x[j], success)
    b = shadow.checkpoint()
    before, after = state(a), state(b)
    signed = before["votes"][sent] * (-1 if success else 1)
    fast, slow = before["filters"]
    flags = truth_flags(signed, slow, fast)
    index = after["context"]
    flags.extend([index != before["context"], before["slots"][index] != after["slots"][index]])
    ballots = int(calculate(model, view(b), x[j + 5 : j + 6])[0])
    votes = [ballots & 1, (ballots >> 1) & 1]
    chosen = votes[int(base[11, j + 5] and base[10, j + 5])]
    return dict(
        after_commit=before,
        after_feedback=after,
        signed=signed,
        flags=flags,
        next_votes=votes,
        issued=chosen,
    )


def identity(item):
    return item["after_commit"]["checkpoint"], item["after_feedback"]["checkpoint"], item["issued"]


def distinguish(group):
    jj, jl, lj, ll = [identity(x) for x in group]
    return [
        jj != ll,
        jj == lj and jl == ll,
        jj == jl and lj == ll,
        group[0]["issued"] != group[3]["issued"],
    ]


def episode(lib, task, side, base, altered, j):
    models, x, _ = fixture()
    p, i = divmod(task, 20)
    cue = native(lib).site_mode
    cue.argtypes = [ct.c_size_t]
    cue.restype = None
    demand(
        base[1, j]
        and base[3, j]
        and base[10, j]
        and base[11, j]
        and base[7, j] == base[8, j]
        and base[12, j] == base[13, j]
        and base[9, j] == (side == "C"),
        "exposure",
    )
    demand(
        altered[3, j]
        and altered[14, j] != base[14, j]
        and np.array_equal(base[0, : j + 5], altered[0, : j + 5])
        and np.array_equal(base[3, :j], altered[3, :j])
        and np.array_equal(base[14, :j], altered[14, :j]),
        "timing",
    )
    pre, pending = prefix(lib, models[i], x[i], base, j, cue)
    runs = [one(lib, models[i], x[i], base, j, cue, pre, pending, k) for k in range(4)]
    for arm, row in zip(
        (runs[0], runs[3]), (base, altered) if side == "E" else (altered, base), strict=True
    ):
        demand(
            arm["next_votes"] == row[7:9, j + 5].astype(int).tolist() and arm["issued"] == row[0, j + 5],
            "natural endpoint",
        )
    uncertain = [
        max(v["after_commit"]["votes"]) <= 0.2
        or v["after_commit"]["positives"][v["after_commit"]["context"]] < 8
        for v in (runs[0], runs[3])
    ]
    return dict(
        phase=p,
        founder=i + 200,
        origin=side,
        site=j,
        issued=int(base[0, j]),
        success=bool(base[6, j]),
        pre=hashlib.sha256(pre).hexdigest(),
        uncertain=uncertain,
        arms=runs,
        same=distinguish(runs),
    )


def score(folder):
    demand(
        digest(ROOT / "research/VOTE_STATE_PROTOCOL.md") == PLAN and digest(PRIOR) == PARENT, "protocol"
    )
    inputs = json.loads(PRIOR.read_bytes())
    file = folder / "sites.gz"
    demand(digest(file) == inputs["tape"]["archive"], "archive")
    origins = []
    with TemporaryDirectory() as tmp, gzip.open(file, "rb") as g:
        lib = build(Path(tmp) / "split", *sources())
        for i, n in enumerate(inputs["tape"]["groups"]):
            raw = g.read(n * WIDTH)
            if i not in FOCUS:
                continue
            block = decode(raw)
            offset = 4
            for side, arm in enumerate("CE"):
                original = block[side]
                effects = inputs["rows"][i]["effects"][side]
                j = FOCUS[i]
                position = [v[0] for v in effects].index(j)
                altered = block[offset + position]
                origins.append(episode(lib, i, arm, original, altered, j))
                offset += len(effects)
            demand(offset == n, "sites")
        demand(not g.read(1) and len(origins) == 12, "coverage")
    summary = np.asarray([r["same"] for r in origins]).sum(0)
    print(summary.tolist())
    return dict(
        schema="tfcd.vote-state.v1",
        protocol=PLAN,
        parent=PARENT,
        order=PAIRS,
        flags=["write_conflict", "impulse", "search", "moved", "inserted"],
        tests=["distinct", "V", "U", "action_changed"],
        matched=summary.tolist(),
        rows=origins,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, score(a.folder))
