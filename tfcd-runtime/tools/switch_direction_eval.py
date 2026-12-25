"""Does the pre-switch record tell whether to borrow again? Diagnostic readouts only."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import hard_eval
import numpy as np
from capacity_build import compile_variant
from choice_transfer_eval import batches, replay
from context_lock_build import ROOT
from disjoint_eval import banks
from fault_eval import demand
from learning_eval import advance

from tfcd.artifacts import digest, fixture, write
from tfcd.session import AuditSession

PLAN = "a2128a2baab4b354fb40a1da8c95e89497413375d4e4b6fe9c813c81773951d4"
PARENT = "3d8599a959c9f4272792ce00e36a78bfe3d28da4f4754640a9890e95a311e3a3"
CASES = ("fixed", "fault", "lasting", "return")
METHODS = ("A", "H", "C", "M", "C3", "M3", "CH", "CA", "MH", "MA", "recent", "once", "always")


def histories(bits, initial, c, d):
    base = bits ^ initial
    error = base.copy()
    error[c] ^= 1
    persist = base.copy()
    persist[c:] ^= 1
    back = persist.copy()
    back[d:] ^= 1
    return ((base, base), (base, error), (persist, persist), (back, back))


def route(ctx, a, h, donor, matched, settled):
    """Columns for each step depend only on prior reports and declared actions."""
    ticks = np.arange(len(ctx))
    jumps = np.r_[False, ctx[1:] != ctx[:-1]]
    last = np.maximum.accumulate(np.where(jumps, ticks, -1))
    eligible = (last >= 42) & (ticks - last < 20)
    c = np.where(ticks < 2, h, donor)
    m = np.where(ticks < 2, h, matched)

    def borrow(source, gap):
        mistakes = np.r_[0, np.cumsum(source != settled)]
        end = np.maximum(last - gap, 0)
        start = np.maximum(end - 20, 0)
        return (last >= 22 + gap) & (ticks - last < 20) & (mistakes[end] - mistakes[start] > 10)

    def recent(source):
        value = (source == settled).astype(int) - (h == settled)
        cumulative = np.r_[0, np.cumsum(value)]
        return np.where(cumulative[ticks] > cumulative[np.maximum(0, ticks - 3)], source, h)

    use = borrow(c, 20)
    alt = borrow(m, 20)
    actions = np.column_stack(
        [
            a,
            h,
            c,
            m,
            recent(c),
            recent(m),
            np.where(use, c, h),
            np.where(use, c, a),
            np.where(alt, m, h),
            np.where(alt, m, a),
            np.where(borrow(c, 0), c, h),
            np.where(use & jumps, c, h),
            np.where(eligible, c, h),
        ]
    )
    return np.column_stack([ctx, jumps, use, alt, actions]).astype("u1")


def stream(lib, model, x, shown, donor, matched):
    actor = AuditSession(model, library=lib, guarded=True)
    observation = []
    success = None
    for t, row in enumerate(x):
        out = advance(actor, row, success, t, 0)
        h = struct.unpack_from("<Q", out.raw, 80)[0]
        demand(out.local == (t < 2) and (not out.local or out.action == h), "fallback")
        success = out.action == int(shown[t])
        observation.append((out.context, out.action, h, out.action if success else 1 - out.action))
    ctx, a, h, received = np.array(observation).T
    demand(np.array_equal(received, shown), "settled result")
    return route(ctx, a, h, donor, matched, received)


def prefixes(outputs, c, d):
    demand(all(np.array_equal(out[: c + 1], outputs[0][: c + 1]) for out in outputs[1:]), "future cut")
    demand(all(np.array_equal(out[c + 1], outputs[1][c + 1]) for out in outputs[2:]), "one report")
    demand(np.array_equal(outputs[2][: d + 1], outputs[3][: d + 1]), "future return")


def count(out, truth, original):
    use = out[:, 2].astype(bool)
    same = original == truth
    good = out[:, 4:] == truth[:, None]
    a, h, c = good[:, :3].T
    stats = dict(
        n=len(truth),
        changed=int(out[:, 1].sum()),
        active=int(use.sum()),
        aligned=int((use & same).sum()),
        alt=int(out[:, 3].sum()),
        **dict(zip(METHODS, good.sum(axis=0).tolist(), strict=True)),
    )
    for base, v in (("H", h), ("A", a)):
        hist = np.bincount(2 * c[use] + v[use], minlength=4).tolist()
        demand(hist[2] - hist[1] == stats["C" + base] - stats[base], "handover accounting")
        stats["C_" + base] = hist
    return stats


def totals(blocks):
    out, y, z, masks = [np.concatenate(data) for data in zip(*blocks, strict=True)]
    results = {}
    for phase, mask, n in zip(("post", "first", "second"), masks.T, (37200, 1200, 1200), strict=True):
        demand(int(mask.sum()) == n, "wrong count")
        results[phase] = count(out[mask], y[mask], z[mask])
    return results


def grade(worlds, initial):
    focus = worlds["return"]["first" if initial else "second"]
    post = [group["post"] for group in worlds.values()]

    def useful(base):
        return all(row["C" + base] >= row[base] for row in post) and focus["C" + base] > focus[base]

    local = useful("H")
    return dict(
        local=local,
        controller=useful("A"),
        alternative=local and all(row["CH"] >= max(row["MH"], row["C3"]) for row in post),
    )


def sequences(lib, models, data, side, repetitions):
    donor, receiver = data[side], data[1 - side]
    x, q, _, _ = hard_eval.zscore(donor[0], receiver[0])
    groups = ((x, *donor[1:]), (q, *receiver[1:]))
    ticks = np.arange(680)
    for rep in repetitions:
        for i, model in enumerate(models):
            (u, v), (w, z, p) = batches(groups, rep, i, side)
            _, _, (c, m) = replay(lib, model, u, v, w)
            rng = np.random.default_rng([25122641, side, rep, i])
            first, second = int(rng.integers(160, 241)), int(rng.integers(420, 501))
            masks = np.column_stack(
                [
                    ticks >= 60,
                    (ticks > first) & (ticks <= first + 20),
                    (ticks > second) & (ticks <= second + 20),
                ]
            )
            for initial in (0, 1):
                h = hashlib.sha256(
                    u.astype("<f8").tobytes()
                    + v.astype("u1").tobytes()
                    + w.astype("<f8").tobytes()
                    + z.astype("u1").tobytes()
                    + p.astype("u1").tobytes()
                    + struct.pack("<HH", first, second)
                    + bytes(c)
                    + bytes(m)
                )
                rows = {}
                for key, (truth, shown) in zip(CASES, histories(z, initial, first, second), strict=True):
                    result = stream(lib, model, w, shown, c, m)
                    h.update(np.column_stack([truth, shown, result]).astype("u1").tobytes())
                    rows[key] = (result, truth, shown)
                prefixes([v[0] for v in rows.values()], first, second)
                yield rep, i, initial, rows, z, masks, h.hexdigest()


def direction(lib, models, data, side):
    bins = [{key: [] for key in CASES} for _ in range(2)]
    stamps = [[], []]
    for _, _, initial, rows, z, masks, stamp in sequences(lib, models, data, side, (3, 4, 5)):
        stamps[initial].append(stamp)
        for key, (result, truth, _) in rows.items():
            bins[initial][key].append((result, truth, z, masks))
    info = {}
    for initial in (0, 1):
        worlds = {k: totals(lst) for k, lst in bins[initial].items()}
        info[str(initial)] = dict(traces=stamps[initial], worlds=worlds, passed=grade(worlds, initial))
    return info


def run(har, path):
    previous = ROOT / "research/evidence/switch-pair.json"
    demand(
        digest(previous) == PARENT and digest(ROOT / "research/SWITCH_DIRECTION_PROTOCOL.md") == PLAN,
        "lineage",
    )
    demand(digest(har) == json.loads(previous.read_bytes())["har"], "archive")
    source = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    path.mkdir(exist_ok=False)
    models = fixture()[0]
    people = banks(har)
    details = {}
    for name in ("native", "dual64"):
        lib = compile_variant(path, name)
        demand(
            {k: digest(path / name / "src" / (k + ".rs")) for k in ("actor", "control")} == source[name],
            "native sources",
        )
        for side in (0, 1):
            key = name + "/" + str(side)
            details[key] = direction(lib, models, people, side)
            print("Measured", key, flush=True)
    return dict(
        schema="tfcd.switch-direction.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        streams=1920,
        ticks=1305600,
        methods=list(METHODS),
        cells=details,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    write(args.folder / "switch-direction.json", run(args.har, args.folder))
