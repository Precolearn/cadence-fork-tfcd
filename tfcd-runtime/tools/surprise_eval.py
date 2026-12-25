"""Remove success or failure as a cause of context switching in isolated controls."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval as hard
from capacity_build import sources
from capacity_eval import pack
from context_lock_build import ROOT, build, replace_one
from context_lock_eval import digits, run_knn, run_native
from fault_eval import demand
from learning_eval import recovery

from tfcd.artifacts import digest, fixture, write

DESIGN = "84b59e47c4052b815eb9b1e40f2dee6d86714a199ca9a841779cb6dffa4e7fdf"
MODES = ("both", "failure", "success", "neither")
LAYOUTS = ("native", "dual64")


def isolate(layout, mode):
    actor, control = sources(layout)
    switch = (
        "        if wrong"
        + (" && (self.slow < 0.03 || self.fast >= 1.1)" if layout == "dual64" else "")
        + " {\n"
    )
    term = {
        "both": "wrong",
        "failure": "wrong && !reward",
        "success": "wrong && reward",
        "neither": "false",
    }[mode]
    return replace_one(actor, switch, switch.replace("wrong", term)), control


def comparison(layout, folder):
    libs = {}
    checks = {}
    for mode in MODES:
        directory = folder / (layout + "-" + mode)
        libs[mode] = build(directory, *isolate(layout, mode))
        checks[mode] = {name: digest(directory / "src" / (name + ".rs")) for name in ("actor", "control")}
    return libs, checks


def score(row, truth, target, founder):
    a = row["action"]
    hits = [u == v for u, v in zip(a, truth, strict=True)]
    retained = sum(u == v for u, v in zip(row["hold"], target, strict=True))
    switches = [0, 0]
    if "context" in row:
        c = row["context"]
        for t in range(60, 680):
            if c[t] != c[t - 1]:
                switches[int(hits[t - 1])] += 1
    rates = []
    if founder:
        rates = [recovery(hits[lo:hi]) for lo, hi in ((160, 300), (300, 420), (420, 560), (560, 680))]
    return sum(hits[60:]), retained, *switches, rates


def totals(batch, track):
    founder = track == "founders"
    details = {}
    for arm in (*MODES, "knn48", "knn64"):
        points = [score(row["paths"][arm], row["truth"], row["target"], founder) for row in batch]
        hit, hold, negative, positive, times = zip(*points, strict=True)
        record = dict(correct=sum(hit), hold=sum(hold), by_founder=list(hit))
        if arm in MODES:
            record.update(on_failure=sum(negative), on_success=sum(positive))
        if founder:
            rates = [t for group in times for t in group]
            record.update(times=rates, met=sum(t is not None and t <= 42 for t in rates))
        details[arm] = record
    primary = details["failure"]["correct"]
    original = details["both"]["correct"]
    margin = primary - original
    if founder:
        ok = 100 * primary >= 98 * 12400 and details["failure"]["met"] == 80
    elif track == "margin":
        ok = margin >= 0
    else:
        ok = margin >= 0 and primary >= details["knn48"]["correct"]
    interaction = original - primary - details["success"]["correct"] + details["neither"]["correct"]
    return dict(arms=details, delta=margin, interaction=interaction, passed=ok)


def make_case(lib, layout, track, world, index, model, data, old):
    x, y, q, target = data
    paths = {key: run_native(model, path, x, y, q) for key, path in lib.items()}
    for k in (48, 64):
        paths[f"knn{k}"] = old["paths"][f"knn{k}"] if old is not None else run_knn(x, y, q, k)
    for name in MODES:
        demand(paths[name]["safe"] == "11" + "0" * 678, "safety")
    if old is not None:
        demand(old["truth"] == digits(y) and old["target"] == digits(target), "source labels")
        demand(all(v == old["paths"][layout][k] for k, v in paths["both"].items()), "original")
    return dict(
        id=[layout, track, world, index],
        input=hashlib.sha256(x.astype("<f8").tobytes() + q.astype("<f8").tobytes()).hexdigest(),
        truth=digits(y),
        target=digits(target),
        paths=paths,
    )


def evaluate(har, capacity, folder):
    prior = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())
    demand(digest(ROOT / "research/SURPRISE_PROTOCOL.md") == DESIGN, "protocol")
    demand(digest(har) == prior["har"] and digest(capacity) == prior["ledger"], "input")
    models, raw, labels = fixture()
    tr, a, _, te, b, _ = hard.load_har(har)
    banks = dict(real=hard.real_bank(tr, a, te, b))
    earlier = {}
    with capacity.open() as f:
        for line in f:
            item = json.loads(line)
            earlier[item["track"], item["world"], item["index"]] = item
    folder.mkdir(parents=True, exist_ok=False)
    full = folder / "surprise.jsonl.gz"
    checks = {}
    verdict = {}
    results = {}
    with full.open("xb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as dest:
        for layout in LAYOUTS:
            libraries, checks[layout] = comparison(layout, folder)
            demand(checks[layout]["both"] == prior["source"][layout], "locked source")
            outcomes = {}
            for track in ("real", "repeat", "third", "margin", "founders"):
                for world, _ in hard.WORLDS:
                    if track == "founders" and world == "fixed":
                        continue
                    batch = []
                    for i, m in enumerate(models):
                        if track == "third":
                            data = hard.founder_pack(
                                "real", i, raw, 200 + i + 25122571, banks, world == "reversing", None
                            )[:4]
                            ref = None
                        else:
                            data = pack(track, world, i, banks, raw, labels)
                            ref = earlier[track, world, i]
                        row = make_case(libraries, layout, track, world, i, m, data, ref)
                        batch.append(row)
                        dest.write(
                            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
                        )
                    outcomes[track + "/" + world] = totals(batch, track)
                    print(layout, track, world, flush=True)
            results[layout] = outcomes
            verdict[layout] = all(row["passed"] for row in outcomes.values()) and any(
                row["delta"] > 0
                for key, row in outcomes.items()
                if key.split("/")[0] in {"real", "repeat", "third"}
            )
    return dict(
        protocol=DESIGN,
        capacity=digest(capacity),
        ledger=digest(full),
        source=checks,
        layouts=results,
        passed=verdict,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("har", "capacity", "folder"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = evaluate(args.har, args.capacity, args.folder)
    write(args.folder / "surprise.json", result)
    print(result["passed"])
