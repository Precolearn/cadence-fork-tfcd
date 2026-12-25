"""Sequential validation of every borrow decision using only settled history."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from check_choice_transfer import frozen, ref_scores
from check_disjoint import draw, parse
from check_late_audit import step
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

RULE = "a2128a2baab4b354fb40a1da8c95e89497413375d4e4b6fe9c813c81773951d4"
PREVIOUS = "3d8599a959c9f4272792ce00e36a78bfe3d28da4f4754640a9890e95a311e3a3"
NAMES = ["A", "H", "C", "M", "C3", "M3", "CH", "CA", "MH", "MA", "recent", "once", "always"]


def targets(z, r, case, c, d):
    actual = []
    shown = []
    for j, b in enumerate(z.tolist()):
        changed = (case == "lasting" and j >= c) or (case == "return" and c <= j < d)
        actual.append(int(b) ^ r ^ int(changed))
        shown.append(actual[-1] ^ int(case == "fault" and j == c))
    return actual, shown


def options(ctx, old, history, a, h, c, m, last):
    t = len(history)
    changed = int(ctx != old)
    if changed:
        last = t
    if t < 2:
        c = m = h

    def three(k):
        wins = 0
        for row in history[-3:]:
            if row[k] != row[1]:
                wins += 1 if row[k] == row[0] else -1
        return (c if k == 2 else m) if wins > 0 else h

    def allow(k, gap):
        if last is None or t - last >= 20 or last < gap + 22:
            return False
        prior = history[last - gap - 20 : last - gap]
        require(len(prior) == 20, "incomplete sample")
        return sum(r[k] == r[0] for r in prior) < 10

    u, v = allow(2, 20), allow(3, 20)
    on = last is not None and last >= 42 and last + 20 > t
    return last, (
        ctx,
        changed,
        int(u),
        int(v),
        a,
        h,
        c,
        m,
        three(2),
        three(3),
        c if u else h,
        c if u else a,
        m if v else h,
        m if v else a,
        c if allow(2, 0) else h,
        c if changed and u else h,
        c if on else h,
    )


def trace(lib, model, x, reported, donor, matched):
    session = AuditSession(model, library=lib, guarded=True)
    labels = np.array(reported)
    h0 = ref_scores(x, labels, x[:0])[2][0]
    past = []
    records = []
    previous = 0
    event = None
    for j in range(680):
        out = step(session, x, reported[j - 1] if j else None, j)
        h = int.from_bytes(out.raw[80:88], "little")
        require(
            h == int(h0[j]) and out.local == (j < 2) and (j >= 2 or out.action == h), "local decision"
        )
        event, row = options(out.context, previous, past, out.action, h, donor[j], matched[j], event)
        previous = out.context
        records.append(row)
        past.append((reported[j], h, *row[6:8]))
    return records


def accumulate(bins, records, y, z, c, d):
    for name, first, count in (("post", 60, 620), ("first", c + 1, 20), ("second", d + 1, 20)):
        rec = bins[name]
        for j in range(first, first + count):
            target = y[j]
            _, changed, u, v, *actions = records[j]
            rec["n"] += 1
            rec["changed"] += changed
            rec["active"] += u
            rec["alt"] += v
            rec["aligned"] += u * int(target == z[j])
            for k, a in zip(NAMES, actions, strict=True):
                rec[k] += int(a == target)
            if u:
                for k, base in zip(("A", "H"), actions[:2], strict=True):
                    index = 2 * int(actions[2] == target) + int(base == target)
                    rec[k, index] += 1


def summarize(bins):
    out = {}
    for name, values in bins.items():
        report = {k: v for k, v in values.items() if type(k) is str}
        for k in ("A", "H"):
            group = [values[k, j] for j in range(4)]
            require(
                sum(group) == report["active"] and group[2] - group[1] == report["C" + k] - report[k],
                "pairs",
            )
            report["C_" + k] = group
        require(report["n"] == (37200 if name == "post" else 1200), "wrong sample size")
        out[name] = report
    return out


def passed(group, start):
    window = group["return"][("second", "first")[start]]

    def floor(k, baseline):
        return min(row["post"][k] - row["post"][baseline] for row in group.values())

    h = floor("CH", "H") >= 0 and window["CH"] > window["H"]
    a = floor("CA", "A") >= 0 and window["CA"] > window["A"]
    return dict(local=h, controller=a, alternative=h and min(floor("CH", "MH"), floor("CH", "C3")) >= 0)


def independent_paths(source, models, lib, side, reps):
    first = source[side][0]
    center, scale = first.mean(axis=0), first.std(axis=0)
    for rep in reps:
        for i, model in enumerate(models):
            u, v, owners = draw(source[side], side, rep, i, center, scale)
            w, z, people = draw(source[1 - side], 1 - side, rep, i, center, scale)
            require(set(owners).isdisjoint(people), "person leak")
            donor = frozen(lib, model, u, v, w)
            matched = bytes(map(int, ref_scores(u, v, w)[1][1]))
            offsets = np.random.default_rng([25122641, side, rep, i]).integers(0, 81, size=2)
            c, d = 160 + int(offsets[0]), 420 + int(offsets[1])
            for r in (0, 1):
                h = hashlib.sha256()
                for arr in (u, v, w, z, people):
                    h.update(arr.astype("<f8" if arr.ndim == 2 else "u1").tobytes())
                h.update(c.to_bytes(2, "little") + d.to_bytes(2, "little") + donor + matched)
                outputs = {}
                stream_data = {}
                for case in ("fixed", "fault", "lasting", "return"):
                    actual, shown = targets(z, r, case, c, d)
                    records = trace(lib, model, w, shown, donor, matched)
                    outputs[case] = records
                    for label, given, row in zip(actual, shown, records, strict=True):
                        h.update(bytes((label, given, *row)))
                    stream_data[case] = (records, actual, shown)
                require(all(a[: c + 1] == outputs["fixed"][: c + 1] for a in outputs.values()), "prefix")
                require(outputs["fault"][: c + 2] == outputs["lasting"][: c + 2], "first fault")
                require(outputs["lasting"][: d + 1] == outputs["return"][: d + 1], "early knowledge")
                yield rep, i, r, stream_data, z, c, d, h.hexdigest()


def verify_cell(source, models, lib, side):
    stats = [
        {
            k: {p: Counter() for p in ("post", "first", "second")}
            for k in ("fixed", "fault", "lasting", "return")
        }
        for _ in range(2)
    ]
    stamps = [[], []]
    for _, _, r, stream_data, z, c, d, stamp in independent_paths(source, models, lib, side, range(3, 6)):
        stamps[r].append(stamp)
        for case, (records, actual, _) in stream_data.items():
            accumulate(stats[r][case], records, actual, z.tolist(), c, d)
    result = {}
    for r, bank in enumerate(stats):
        group = {case: summarize(bins) for case, bins in bank.items()}
        result[str(r)] = dict(traces=stamps[r], worlds=group, passed=passed(group, r))
    return result


def verify(har, report):
    base = ROOT / "research"
    parent = base / "evidence/switch-pair.json"
    require(
        sha(parent) == PREVIOUS and sha(base / "SWITCH_DIRECTION_PROTOCOL.md") == RULE, "input sources"
    )
    require(sha(har) == json.loads(parent.read_bytes())["har"], "HAR")
    source = list(parse(har))
    models = fixture()[0]
    sealed = json.loads(report.read_bytes())
    layouts = json.loads((base / "evidence/capacity.json").read_bytes())["source"]
    cells = {}
    with tempfile.TemporaryDirectory() as temp:
        for arm in ("native", "dual64"):
            lib = compile_variant(Path(temp), arm)
            require(
                {k: sha(Path(temp) / arm / "src" / (k + ".rs")) for k in ("actor", "control")}
                == layouts[arm],
                "layout",
            )
            for side in (0, 1):
                key = arm + "/" + str(side)
                cells[key] = verify_cell(source, models, lib, side)
                for r in ("0", "1"):
                    for item in ("traces", "worlds", "passed"):
                        require(
                            cells[key][r][item] == sealed["cells"][key][r][item],
                            key + " " + r + " " + item,
                        )
                print("Audited", key, flush=True)
    expected = dict(
        schema="tfcd.switch-direction.v1",
        har=sha(har),
        protocol=RULE,
        parent=PREVIOUS,
        streams=4 * 2 * 60 * 4,
        ticks=4 * 2 * 60 * 4 * 680,
        methods=NAMES,
        cells=cells,
    )
    require(expected == sealed, "direction summary")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    verify(args.har, args.report)
