"""Run a locked set of unprompted native variants, preserving the 24-entry fallback."""

import argparse
import hashlib
import json
from pathlib import Path

import hard_eval as hard
import numpy as np
from capacity_build import LAYOUTS, MAIN, compile_variant
from context_lock_eval import CONTROL, HARD, ROOT, aggregate, digits, run_knn, run_native, score
from fault_eval import demand, save
from learning_eval import SWITCHES, advance, recovery

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession, native

PROTOCOL = ROOT / "research/CAPACITY_PROTOCOL.md"
PLAN = "0d7c2454f28f8f644af2b6490af77799b3c6caa386f83f27c09f379111338a0f"
DRAW = 25122508
OTHERS = ("native", "knn48", "knn64", "dual24", "dual48", "original64", "margin64", "fast64")


def pack(track, world, i, banks, raw, original):
    if track == "founders":
        q = raw[(i + 10) % 20]
        return raw[i], original[i], q, np.argmax(q[:, :2], axis=1)
    draw = DRAW if track == "repeat" else hard.FORMAL_SEED
    kind = "real" if track == "repeat" else track
    return hard.founder_pack(kind, i, raw, 200 + i + draw, banks, world == "reversing", None)[:4]


def cycle_times(action, truth):
    correct = [a == y for a, y in zip(action, truth, strict=True)]
    return [recovery(correct[a:b]) for a, b in zip(SWITCHES, (*SWITCHES[1:], 680), strict=True)]


def run(model, libs, data, track, world, index):
    x, y, q, target = data
    paths = {}
    for name, lib in libs.items():
        restart = name == MAIN or index == 0
        log = run_native(model, lib, x, y, q, restart=restart)
        if name != "native":
            demand(log["local"] == paths["native"]["local"], "fallback drift")
        demand(log["safe"] == "11" + "0" * 678, "safety drift")
        log["checked_after_restart"] = 553 if restart else 0
        paths[name] = log
    for k in (48, 64):
        paths[f"knn{k}"] = run_knn(x, y, q, k)
    return dict(
        track=track,
        world=world,
        index=index,
        paths=paths,
        truth=digits(y),
        target=digits(target),
        input_sha256=hashlib.sha256(x.astype("<f8").tobytes() + q.astype("<f8").tobytes()).hexdigest(),
    )


def compare(cells, founder_times):
    checks = {}
    for track in ("real", "repeat", "margin"):
        other = "native" if track == "margin" else "knn48"
        for world, _ in hard.WORLDS:
            key = track + "/" + world
            checks[key] = cells[key]["contrasts"][other]["delta"] >= 0
    checks["founders/accuracy"] = cells["founders/reversing"]["totals"][MAIN]["correct"] / 12400 >= 0.98
    checks["founders/recovery"] = len(founder_times) == 80 and all(
        t is not None and t <= 42 for t in founder_times
    )
    return checks


def repeated(libs, models, raw, out):
    # An additional 200 changes per founder; keep each action for an independent window recount.
    results = {}
    with out.open("x", encoding="ascii", newline="\n") as f:
        for name in ("native", MAIN):
            times = []
            for i, model in enumerate(models):
                agent = AuditSession(model, library=libs[name], guarded=True)
                bit = None
                actions = []
                for block in range(201):
                    correct = []
                    for k in range(64):
                        t = 64 * block + k
                        x = raw[i, t % 680]
                        c = advance(agent, x, bit, t, 0)
                        bit = c.action == (int(np.argmax(x[:2])) ^ (block % 2))
                        correct.append(bit)
                        actions.append(c.action)
                    if block:
                        times.append(recovery(correct))
                print(name, i, digits(actions), file=f)
            results[name] = dict(
                total=len(times),
                late=sum(t is None or t > 42 for t in times),
                missed=times.count(None),
                slowest=max(t or 65 for t in times),
            )
    return results


def evaluate(har, out):
    demand(digest(PROTOCOL) == PLAN and digest(HARD) == CONTROL, "changed protocol or baseline")
    models, raw, original = fixture()
    tr, a, _, te, b, _ = hard.load_har(har)
    banks = dict(real=hard.real_bank(tr, a, te, b))
    baseline = json.loads(HARD.read_bytes())["tracks"]
    old = json.loads((ROOT / "research/evidence/audit.json").read_bytes())["arms"]["none"]
    out.mkdir(parents=True, exist_ok=False)
    libs = {name: compile_variant(out, name) for name in LAYOUTS}
    sizes = {name: native(lib).tfcd_size(1) for name, lib in libs.items()}
    hashes = {
        name: {k: digest(out / name / "src" / f"{k}.rs") for k in ("control", "actor")} for name in libs
    }
    cells = {}
    times = {name: [] for name in (*libs, "knn48", "knn64")}
    ledger = out / "events.jsonl"
    with ledger.open("x", encoding="ascii", newline="\n") as f:
        for track in ("real", "repeat", "margin", "founders"):
            for world, _ in hard.WORLDS:
                if track == "founders" and world == "fixed":
                    continue
                scores = []
                for i, m in enumerate(models):
                    row = run(m, libs, pack(track, world, i, banks, raw, original), track, world, i)
                    counts = score(row, intervention=False)
                    if track in ("real", "margin"):
                        for name, ref in (("native", "native_on"), ("knn48", "knn")):
                            prev = baseline[track][world]["rows"][ref][i]
                            demand(
                                (counts[name]["correct"], counts[name]["holdout"])
                                == (prev["correct_60"], prev["holdout"]),
                                "changed hard reference",
                            )
                    elif track == "founders":
                        demand(
                            counts["native"]["correct"] == old[i]["correct_60"]
                            and counts["native"]["holdout"] == old[i]["holdout"],
                            "changed founder",
                        )
                        for name, entry in row["paths"].items():
                            times[name].extend(cycle_times(entry["action"], row["truth"]))
                    scores.append(counts)
                    print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
                part = aggregate(scores, main=MAIN, seed=DRAW, others=OTHERS)
                cells[track + "/" + world] = part
                print(track, world, {k: v["correct"] for k, v in part["totals"].items()}, flush=True)
    checks = compare(cells, times[MAIN])
    long = out / "repeated.txt"
    extra = repeated(libs, models, raw, long)
    save(
        out / "capacity.json",
        dict(
            protocol=PLAN,
            hard=CONTROL,
            har=digest(har),
            source=hashes,
            bytes=sizes,
            cells=cells,
            ledger=digest(ledger),
            repeated_ledger=digest(long),
            checks=checks,
            passed=all(checks.values()),
            times=times,
            repeated=extra,
        ),
    )
    print("Original and repeat checks", checks, "Additional reversals", extra, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    evaluate(args.har, args.out)
