"""Check all switch causes from sealed votes and a split-call replay."""

import argparse
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from capacity_build import sources
from check_capacity import recover
from check_context_lock import as_bits, bank, sample, votes
from check_expiry import Host
from check_validity import ROOT, require, sha
from context_lock_build import build

from tfcd.artifacts import fixture
from tfcd.session import native

SPEC = "84b59e47c4052b815eb9b1e40f2dee6d86714a199ca9a841779cb6dffa4e7fdf"
VARIANTS = {"both": {True, False}, "success": {True}, "failure": {False}, "neither": set()}


def control(layout, arm, folder, identities):
    # Match exactly the complete guard, and reject any changes outside its one line.
    actor, code = sources(layout)
    threshold = " && (self.slow < 0.03 || self.fast >= 1.1)" if layout == "dual64" else ""
    condition = {
        "both": "wrong",
        "success": "wrong && reward",
        "failure": "wrong && !reward",
        "neither": "false",
    }[arm]
    old = f"        if wrong{threshold} {{"
    lines = actor.splitlines(keepends=True)
    require(lines.count(old + "\n") == 1, "one switch")
    lines[lines.index(old + "\n")] = f"        if {condition}{threshold} {{\n"
    path = folder / (layout + arm)
    lib = native(build(path, "".join(lines), code))
    require(
        {k: sha(path / "src" / (k + ".rs")) for k in ("actor", "control")} == identities,
        "compiled sources",
    )
    return lib


def triggers(layout, arm, hit, vote, fast, slow):
    if hit not in VARIANTS[arm]:
        return False
    hard = layout == "dual64" and slow >= 0.03
    limit = 1.0 if hard else 0.2
    return (not hard or fast >= 1.1) and (-vote if hit else vote) > limit


def previous_state(state, layout, point, t, action):
    # Actor::transfer writes eight header words after magic, a complete snapshot,
    # eight positive counts, hot banks with 192 entries and the 24-entry fallback.
    banks = {"native": 8, "dual64": 3}[layout]
    hot = 1 + 8 + 4 + 4 * 64 + 8 * 2 * 16 + 8
    gate = hot + 2 * (banks + 1) + 5 * (192 + 24)
    key = gate + 6
    words = np.frombuffer(state, dtype="<u8")
    require(words[0] == 0x5446434400050002 and words[1] == t + 1 and words[5] == action, "wire header")
    values = words.view("<f8")
    require(np.array_equal(values[key + 16 : key + 20], point) and words[key + 22] == t, "wire alignment")
    return (
        tuple(map(float, values[key + 20 : key + 22])),
        float(values[gate + 4]),
        float(values[gate + 5]),
    )


def reconstruct(machine, layout, arm, questions):
    last = ctx = None
    eligible = False
    trace = []
    for t in range(681):
        machine.next(t, last, "timely")
        f = machine.frame
        require(t == 0 or eligible == (ctx != f[5]), "wrong switch cause")
        ctx, last = f[5], f[11]
        if t == 680:
            break
        trace.append([last, ctx, f[10], f[12]])
        if t > 0:
            row, fast, slow = previous_state(machine.state(), layout, machine.x[t], t, last)
            eligible = triggers(layout, arm, last == machine.y[t], row[last], fast, slow)
    a, c, h, s = ["".join(map(str, field)) for field in zip(*trace, strict=True)]
    questions = np.ascontiguousarray(questions, dtype="<f8")
    before = machine.state()
    out = [
        machine.lib.tfcd_recall(machine.addr[1], machine.model.ctypes.data, point.ctypes.data, ctx)
        for point in questions
    ]
    require(set(out) <= {0, 1} and before == machine.state(), "recall")
    return dict(action=a, context=c, local=h, safe=s, hold=as_bits(out), final=ctx)


def inspect_example(lib, m, x, y, layout):
    event = 60 if layout == "native" else 173
    for end in ("timely", "late"):
        host = Host(lib, m, x, y)
        last = None
        for i in range(event + 1):
            host.next(i, last, end if i == event else "timely")
            last = host.frame[11]
        row, fast, slow = previous_state(host.state(), layout, x[event], event, last)
        old = host.frame[5]
        host.next(event + 1, last, "timely")
        require(
            triggers(layout, "both", last == y[event], row[last], fast, slow) == (old != host.frame[5]),
            "example",
        )
        print(layout, event, end, last, y[event], row, fast, slow, old, host.frame[5], flush=True)


def reconstruct_input(pool, raw, track, world, i):
    if track == "founders":
        x, q = raw[i], raw[(i + 10) % 20]
        label, target = [(u[:, 1] > u[:, 0]).astype(int) for u in (x, q)]
    else:
        draw = {"repeat": 25122508, "third": 25122571}.get(track, 20000)
        (x, label), (q, target) = sample(pool, raw, i, track != "margin", draw=draw)
    if world == "reversing":
        label[160:300] ^= 1
        label[420:560] ^= 1
    return x, list(map(int, label)), q, as_bits(target)


def summarize(group, task):
    outcomes = {}
    for key in (*VARIANTS, "knn48", "knn64"):
        hit = []
        retained = good = bad = 0
        rates = []
        for row in group:
            data = row["paths"][key]
            actions = data["action"]
            y = row["truth"]
            match = np.array(list(actions)) == np.array(list(y))
            hit.append(int(match[60:].sum()))
            retained += sum(a == b for a, b in zip(data["hold"], row["target"], strict=True))
            if key in VARIANTS:
                z = np.array(list(data["context"]))
                events = np.flatnonzero(z[60:] != z[59:-1]) + 59
                good += int(match[events].sum())
                bad += int((~match[events]).sum())
            if task == "founders":
                rates.extend(
                    recover(actions[lo:hi], y[lo:hi])
                    for lo, hi in ((160, 300), (300, 420), (420, 560), (560, 680))
                )
        entry = dict(correct=sum(hit), hold=retained, by_founder=hit)
        if key in VARIANTS:
            entry.update(on_success=good, on_failure=bad)
        if rates:
            entry.update(times=rates, met=sum(k is not None and k <= 42 for k in rates))
        outcomes[key] = entry
    totals = {key: arm["correct"] for key, arm in outcomes.items()}
    gap = totals["failure"] - totals["both"]
    interaction = totals["neither"] - totals["success"] - gap
    if task == "founders":
        decision = totals["failure"] >= 12152 and outcomes["failure"]["met"] == 80
    elif task in {"real", "repeat", "third"}:
        decision = totals["failure"] >= max(totals["knn48"], totals["both"])
    else:
        decision = gap >= 0
    return dict(arms=outcomes, delta=gap, interaction=interaction, passed=decision)


def verify(har, capacity, ledger, summary):
    expected = json.loads(summary.read_bytes())
    info = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())
    require(sha(har) == info["har"] and sha(capacity) == info["ledger"] == expected["capacity"], "source")
    require(
        sha(ROOT / "research/SURPRISE_PROTOCOL.md") == SPEC == expected["protocol"]
        and sha(ledger) == expected["ledger"],
        "plan or records",
    )
    old = {}
    with capacity.open() as f:
        for line in f:
            oldrow = json.loads(line)
            old[oldrow["track"], oldrow["world"], oldrow["index"]] = oldrow
    models, raw, _ = fixture()
    pool = bank(har)
    output = {}
    decisions = {}
    with tempfile.TemporaryDirectory() as folder, gzip.open(ledger, "rt", encoding="ascii") as stream:
        for layout in ("native", "dual64"):
            source = expected["source"][layout]
            require(source["both"] == info["source"][layout] and set(source) == set(VARIANTS), "baseline")
            libs = {k: control(layout, k, Path(folder), source[k]) for k in VARIANTS}
            group = {}
            beats = False
            for task in ("real", "repeat", "third", "margin", "founders"):
                for world in ("reversing", "fixed"):
                    if task == "founders" and world == "fixed":
                        continue
                    series = []
                    for i in range(20):
                        line = json.loads(stream.readline())
                        x, y, q, target = reconstruct_input(pool, raw, task, world, i)
                        if task == "real" and world == "reversing" and i == 0:
                            inspect_example(libs["both"], models[i], x, y, layout)
                        scores = {}
                        for key, lib in libs.items():
                            scores[key] = reconstruct(Host(lib, models[i], x, y), layout, key, q)
                        for size, (action, hold) in zip(
                            (48, 64), votes(x, np.array(y, dtype=int), q, lengths=(48, 64)), strict=False
                        ):
                            scores[f"knn{size}"] = dict(action=action, hold=hold)
                        data = hashlib.sha256(np.vstack((x, q)).astype("<f8").tobytes()).hexdigest()
                        require(
                            line
                            == dict(
                                id=[layout, task, world, i],
                                input=data,
                                truth=as_bits(y),
                                target=target,
                                paths=scores,
                            ),
                            "replay",
                        )
                        if task != "third":
                            prev = old[task, world, i]
                            require(
                                prev["input_sha256"] == data
                                and prev["truth"] == line["truth"]
                                and prev["target"] == target,
                                "parent",
                            )
                            require(
                                scores["both"]
                                == {
                                    k: v
                                    for k, v in prev["paths"][layout].items()
                                    if k != "checked_after_restart"
                                },
                                "anchor",
                            )
                        series.append(line)
                    name = f"{task}/{world}"
                    group[name] = summarize(series, task)
                    require(group[name] == expected["layouts"][layout][name], "cell")
                    if task in {"real", "repeat", "third"}:
                        beats |= group[name]["delta"] > 0
                    print("Verified", layout, name, flush=True)
            output[layout] = group
            decisions[layout] = beats and all(v["passed"] for v in group.values())
        require(not stream.read(1), "extra records")
    require(
        set(expected["source"]) == set(output)
        and expected
        == dict(
            protocol=SPEC,
            capacity=sha(capacity),
            ledger=sha(ledger),
            source=expected["source"],
            layouts=output,
            passed=decisions,
        ),
        "verdict",
    )
    print("Replayed 1440 streams and checked boundary decisions", decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "capacity", "ledger", "summary"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    verify(args.har, args.capacity, args.ledger, args.summary)
