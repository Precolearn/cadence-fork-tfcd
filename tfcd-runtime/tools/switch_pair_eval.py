"""Paired HAR diagnostic. No-switch, one incorrect report, and persistent reversal."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import hard_eval
import numpy as np
from capacity_build import compile_variant
from choice_transfer_eval import batches, decisions, replay, shifted
from context_lock_build import ROOT
from disjoint_eval import banks
from fault_eval import demand
from learning_eval import SWITCHES, advance

from tfcd.artifacts import digest, fixture, write
from tfcd.session import AuditSession

PLAN = "0d7c88215d33a097a572b594d0adc497db27d8f1116256c425216f9ee1488b3b"
PARENT = "35e8d6b9bd982ce4a4bc2a2ed416d6ed4c5bc4aefcf761d0b4ce5ab809f3e285"
TIMES = (1, 2, 3, 5, 10, 20)
WORLDS = ("stay", "fault", "flip")
NAMES = ("A", "H", "P", "C", "M", "C3", "M3", "switch_H", "switch_C", "replace_H", "replace_C")


def choose(rows, candidate, current, local):
    gain = sum(int(r[candidate] == r[1]) - int(r[5] == r[1]) for r in rows[-3:])
    return current if gain > 0 else local


def record(session, x, t, old, donor, matched, history, previous_verdict):
    """Use only previously settled labels. The caller appends the current label later."""
    out = advance(session, x[t], previous_verdict, t, 0)
    a, h = out.action, struct.unpack_from("<Q", out.raw, 80)[0]
    demand(out.local == (t < 2), "unexpected fallback")
    jump = out.context != old
    if out.local:
        demand(a == h and not jump, "forced start")
        return out, (out.context, 0, a, h, a, h, h, h, h)
    frozen = session.checkpoint() if jump else None
    p = session.recall(x[t], old)
    if jump:
        demand(session.recall(x[t], out.context) == a, "current read")
        demand(session.checkpoint() == frozen, "diagnostic changed state")
    else:
        demand(p == a, "unchanged context")
    c, m = int(donor[t]), int(matched[t])
    c3, m3 = choose(history, 7, c, h), choose(history, 8, m, h)
    return out, (out.context, int(jump), a, h, p, c, m, c3, m3)


def variant(y, cut, world):
    truth = y[cut : cut + 21].copy()
    if world != "flip":
        truth ^= 1
    shown = truth.copy()
    if world == "fault":
        shown[0] ^= 1
    return truth, shown


def fork(lib, model, x, y, cut, frozen, common, donor, matched):
    trio = []
    first = []
    for world in WORLDS:
        state = AuditSession.restore(model, frozen, library=lib)
        demand(state.next_tick == cut + 1 and state.checkpoint() == frozen, "restored state")
        truth, shown = variant(y, cut, world)
        history = list(common)
        history[-1] = (int(truth[0]), int(shown[0]), *history[-1][2:])
        for j in range(1, 21):
            t = cut + j
            reward = state.last_action == int(shown[j - 1])
            answer, data = record(state, x, t, history[-1][2], donor, matched, history, reward)
            if j == 1:
                first.append((answer.raw, state.checkpoint()))
            history.append((int(truth[j]), int(shown[j]), *data))
        trio.append(history[-20:])
    demand(first[1] == first[2], "distinct first states")
    return np.array(trio, dtype=np.uint8)


def path(lib, model, x, y, donor, matched, cuts, reference):
    session = AuditSession(model, library=lib, guarded=True)
    events = []
    branches = {}
    old, prior = 0, None
    for t, target in enumerate(y):
        out, row = record(session, x, t, old, donor, matched, events, prior)
        events.append((int(target), int(target), *row))
        old, prior = out.context, out.action == int(target)
        if t in cuts:
            branches[t] = fork(lib, model, x, y, t, session.checkpoint(), events[-3:], donor, matched)
    actions = np.array(events, dtype=np.uint8)
    demand(
        np.array_equal(actions[:, [4, 5, 7, 8, 9, 10]], reference[:, [0, 1, 8, 9, 10, 11]]),
        "prior decisions",
    )
    for t, triple in branches.items():
        demand(np.array_equal(triple[2], actions[t + 1 : t + 21]), "uninterrupted branch")
        demand(
            np.array_equal(triple[1, 0, 2:], triple[2, 0, 2:]) and triple[1, 0, 0] != triple[2, 0, 0],
            "fork",
        )
    return actions, branches


def scores(rows):
    labels = rows[:, 0]
    jump = rows[:, 3].astype(bool)
    a, h, p, c, m, c3, m3 = rows[:, 4:].T
    demand(np.array_equal(a[~jump], p[~jump]), "P must agree off switch")
    votes = np.column_stack(
        [
            a,
            h,
            p,
            c,
            m,
            c3,
            m3,
            np.where(jump, h, c3),
            np.where(jump, c, c3),
            np.where(jump, h, a),
            np.where(jump, c, a),
        ]
    )
    correct = votes == labels[:, None]

    def count(mask):
        wins = correct[mask]
        return dict(
            n=int(mask.sum()),
            **dict(zip(NAMES, wins.sum(axis=0).tolist(), strict=True)),
            PA_both=int((wins[:, 2] & wins[:, 0]).sum()),
            CH_both=int((wins[:, 3] & wins[:, 1]).sum()),
        )

    return dict(all=count(np.ones_like(jump)), changed=count(jump), same=count(~jump))


def divergence(pair, feature):
    diff = pair[:, 1, :, feature] != pair[:, 2, :, feature]
    first = np.where(diff.any(axis=1), 1 + diff.argmax(axis=1), 0)
    return np.bincount(first, minlength=21).tolist()


def evaluate(pair):
    n = len(pair)
    flags = (pair[:, :, :, 3] != 0).cumsum(axis=2) > 0
    joint = {}
    for t in TIMES:
        code = flags[:, :, t - 1] @ np.array([4, 2, 1])
        joint[str(t)] = np.bincount(code, minlength=8).tolist()
    demand(joint["1"][1:3] == [0, 0] and joint["1"][5:7] == [0, 0], "early separation")
    summary = {}
    first = {}
    for i, key in enumerate(WORLDS):
        summary[key] = scores(pair[:, i].reshape(-1, 11))
        first[key] = scores(pair[:, i, 0])
    values = [m["all"] for m in summary.values()]
    better = all(r["switch_H"] >= max(r["C3"], r["H"], r["M3"]) for r in values) and any(
        r["switch_H"] > r["C3"] for r in values
    )
    return dict(
        n=n,
        joint=joint,
        divergent_context=divergence(pair, 2),
        divergent_action=divergence(pair, 4),
        worlds=summary,
        first=first,
        detects=joint["20"][1] * 2 > n,
        selects=better,
    )


def direction(lib, models, people, side, parent):
    source, recv = people[side], people[1 - side]
    x, q, _, _ = hard_eval.zscore(source[0], recv[0])
    parts = ((x, *source[1:]), (q, *recv[1:]))
    long = {"fixed": [], "reversing": []}
    short = {"enter": [], "return": []}
    hashes = []
    for rep in range(3):
        for i, model in enumerate(models):
            (u, y), (v, z, p) = batches(parts, rep, i, side)
            _, _, (c, m) = replay(lib, model, u, y, v)
            rng = np.random.default_rng([25122617, side, rep, i])
            cuts = np.array(SWITCHES) + rng.integers(-16, 17, 4)
            stamp = hashlib.sha256()
            for name in long:
                truth = z if name == "fixed" else shifted(z, cuts)
                mark, old, _ = replay(lib, model, v, truth)
                ref = np.array(list(decisions(old, c, m, parent["table"])), dtype=np.uint8)
                sealed = hashlib.sha256(
                    bytes.fromhex(mark)
                    + p.astype("u1").tobytes()
                    + cuts.astype("<u2").tobytes()
                    + ref.tobytes()
                ).hexdigest()
                demand(sealed == parent["worlds"][name]["traces"][len(hashes)], "parent mismatch")
                stamp.update(bytes.fromhex(sealed))
                events, triads = path(lib, model, v, truth, c, m, () if name == "fixed" else cuts, ref)
                long[name].append(events[60:])
                stamp.update(events.tobytes())
                for k, block in enumerate(triads.values()):
                    short["return" if k % 2 else "enter"].append(block)
                    stamp.update(block.tobytes())
            hashes.append(stamp.hexdigest())
    windows = {name: evaluate(np.stack(v)) for name, v in short.items()}
    result = {name: scores(np.concatenate(v)) for name, v in long.items()}
    demand(len(hashes) == 60 and all(w["n"] == 120 for w in windows.values()), "windows")
    return dict(traces=hashes, long=result, windows=windows)


def run(har, folder):
    prior = ROOT / "research/evidence/choice-transfer.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/SWITCH_PAIR_PROTOCOL.md") == PLAN, "lineage"
    )
    parent = json.loads(prior.read_bytes())
    demand(digest(har) == parent["har"], "HAR archive")
    source = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    folder.mkdir(exist_ok=False)
    people = banks(har)
    models = fixture()[0]
    details = {}
    for arm in ("native", "dual64"):
        lib = compile_variant(folder, arm)
        demand(
            {k: digest(folder / arm / "src" / (k + ".rs")) for k in ("actor", "control")} == source[arm],
            "source",
        )
        for side in (0, 1):
            key = arm + "/" + str(side)
            details[key] = direction(lib, models, people, side, parent["directions"][key])
            print("Compared", key, flush=True)
    return dict(
        schema="tfcd.switch-pair.v1",
        har=parent["har"],
        parent=PARENT,
        protocol=PLAN,
        windows=960,
        paired_steps=57600,
        stream_steps=326400,
        directions=details,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    write(args.folder / "switch-pair.json", run(args.har, args.folder))
