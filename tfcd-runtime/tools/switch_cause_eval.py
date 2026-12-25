"""Factorial switch ablations. The existing actor and compiled package stay untouched."""

import argparse
import gzip
import hashlib
import json
import textwrap
from pathlib import Path

import hard_eval as hard
from capacity_build import build, replace_one, sources
from capacity_eval import pack
from context_lock_eval import ROOT, digits, run_knn, run_native
from fault_eval import demand

from tfcd.artifacts import digest, fixture, write

PLAN = "33aa1e8f8c972bd5b5d77f2e6a61646cf39f98f40a3eef86e151b59704b0de95"
PARENT = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
BASE = {"24": "native", "64": "original64"}
MASKS = ("base", "R", "D", "RD", "F", "RF", "DF", "RDF", "gap", "scale", "still")
DRAWS = {"fresh1": 25122678, "fresh2": 25122679}
ARMS = tuple(size + "-" + rule for size in BASE for rule in MASKS)


def ablate(name):
    demand(name in ARMS, "unknown control")
    size, rule = name.split("-")
    slots = 192 // int(size)
    actor, control = sources(BASE[size])
    if rule == "base":
        return actor, control
    block = f"""            if best <= 0.2 && self.count < {slots} {{
                pick = self.count;
                self.count += 1;
            }}
            self.context = pick;"""
    value = "self.last_votes[a]"
    other = "self.last_votes[1 - a]"
    omit = {
        "R": "reward",
        "D": f"(!reward && 0.5 * ({value} - {other}) <= 0.2)",
        "F": f"(self.count == {slots} && best <= 0.2)",
        "gap": f"!reward && {value} - {other} <= 0.2",
        "scale": f"!reward && {value} <= 0.4",
        "still": "true",
    }
    condition = omit[rule] if rule in omit else " || ".join(omit[x] for x in rule)
    guarded = (
        "            if !(" + condition + ") {\n" + textwrap.indent(block, "    ") + "\n            }"
    )
    return replace_one(actor, block, guarded), control


def variants(out):
    libs = {}
    stamps = {}
    for name in ARMS:
        src = ablate(name)
        root = out / name
        libs[name] = build(root, *src)
        stamps[name] = {p: digest(root / "src" / (p + ".rs")) for p in ("actor", "control")}
    return libs, stamps


def tasks():
    for track in ("real", "repeat", "fresh1", "fresh2", "margin", "founders"):
        for world, _ in hard.WORLDS:
            if track != "founders" or world != "fixed":
                yield track, world


def record(model, x, y, q, target, libs, track, world, i):
    policies = {}
    for name, lib in libs.items():
        result = run_native(model, lib, x, y, q, restart=i == 0)
        demand(result["safe"] == "11" + "0" * 678, "lease")
        result["checked_after_restart"] = 553 if i == 0 else 0
        policies[name] = result
    demand(len({d["local"] for d in policies.values()}) == 1, "local changed")
    for k in (48, 64):
        policies[f"knn{k}"] = run_knn(x, y, q, k)
    return dict(
        index=i,
        track=track,
        world=world,
        truth=digits(y),
        target=digits(target),
        paths=policies,
        input_sha256=hashlib.sha256(x.astype("<f8").tobytes() + q.astype("<f8").tobytes()).hexdigest(),
    )


def capture(har, reference, out):
    root = ROOT / "research"
    prior = root / "evidence/capacity.json"
    demand(digest(root / "SWITCH_CAUSE_PROTOCOL.md") == PLAN and digest(prior) == PARENT, "study")
    saved = json.loads(prior.read_bytes())
    demand(digest(har) == saved["har"] and digest(reference) == saved["ledger"], "files")
    past = {}
    with reference.open() as file:
        for line in file:
            row = json.loads(line)
            past[row["track"], row["world"], row["index"]] = row
    demand(len(past) == 140, "history")
    models, raw, original = fixture()
    tr, a, _, te, b, _ = hard.load_har(har)
    banks = dict(real=hard.real_bank(tr, a, te, b))
    out.mkdir(parents=True, exist_ok=False)
    libs, stamps = variants(out)
    demand(
        all(stamps[size + "-base"] == saved["source"][name] for size, name in BASE.items()), "baseline"
    )
    path = out / "switches.gz"
    with path.open("xb") as data, gzip.GzipFile(fileobj=data, filename="", mode="wb", mtime=0) as f:
        for track, world in tasks():
            print(track, world, flush=True)
            for i, model in enumerate(models):
                if track in DRAWS:
                    sample = hard.founder_pack(
                        "real", i, raw, 200 + i + DRAWS[track], banks, world == "reversing", None
                    )[:4]
                else:
                    sample = pack(track, world, i, banks, raw, original)
                row = record(model, *sample, libs, track, world, i)
                if track not in DRAWS:
                    previous = past[track, world, i]
                    demand(
                        all(row[k] == previous[k] for k in ("input_sha256", "truth", "target")), "replay"
                    )
                    for new, old in (
                        ("24-base", "native"),
                        ("64-base", "original64"),
                        ("knn48", "knn48"),
                        ("knn64", "knn64"),
                    ):
                        demand(row["paths"][new] == previous["paths"][old], "control")
                f.write((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii"))
    write(
        out / "variants.json",
        dict(
            protocol=PLAN, prior=PARENT, har=saved["har"], draws=DRAWS, ledger=digest(path), source=stamps
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "reference", "out"):
        p.add_argument(arg, type=Path)
    capture(**vars(p.parse_args()))
