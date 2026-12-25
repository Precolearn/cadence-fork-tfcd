"""Ablate shared offsets at four existing vote consumers in isolated builds."""

import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path

import hard_eval as hard
from capacity_build import build, replace_one, sources
from capacity_eval import pack
from context_lock_eval import ROOT, run_native
from fault_eval import demand
from switch_cause_eval import record

from tfcd.artifacts import digest, fixture, write

PLAN = "dffc9ffaf80fd37f6754fb46a7b2c63c0eccee8b800d03d7f750cbedadc25224"
PARENT = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
BASE = ("native", "original64", "dual24", "dual64")
SITES = "CAWU"
MASKS = tuple("".join(mask) or "base" for n in range(5) for mask in combinations(SITES, n))
DRAWS = {"fresh1": 25122678, "fresh2": 25122679, "check1": 25122731, "check2": 25122732}
ARMS = tuple(k + "-" + rule for k in BASE for rule in MASKS)


def ablate(name):
    demand(name in ARMS, "variant")
    k, sites = name.split("-")
    actor, control = sources(k)
    if "C" in sites:
        old = "self.last_votes[a]"
        diff = "(0.5 * (self.last_votes[a] - self.last_votes[1 - a]))"
        for suffix in (" < -", " > "):
            actor = replace_one(actor, old + suffix, diff + suffix)
    if "A" in sites:
        head = "                    let rating = if reward {"
        actor = replace_one(
            actor,
            head,
            """                    let half = 0.5 * (v[0] - v[1]);
                    let v = [half, -half];
"""
            + head,
        )
    if "W" in sites:
        needle = "self.votes(self.context, &self.last_key, enabled)[a] < 0.2"
        actor = replace_one(
            actor,
            needle,
            """{
            let votes = self.votes(self.context, &self.last_key, enabled);
            0.5 * (votes[a] - votes[1 - a]) < 0.2
        }""",
        )
    if "U" in sites:
        actor = replace_one(actor, "value[0].max(value[1])", "0.5 * (value[0] - value[1]).abs()")
    return actor, control


def variants(out):
    libs = {}
    stamps = {}
    for name in ARMS:
        root = out / name
        libs[name] = build(root, *ablate(name))
        stamps[name] = {p: digest(root / "src" / (p + ".rs")) for p in ("actor", "control")}
        print("Built", name, flush=True)
    return libs, stamps


def tasks():
    for track in ("real", "repeat", *DRAWS, "margin", "founders"):
        for world, _ in hard.WORLDS:
            if track != "founders" or world != "fixed":
                yield track, world


def capture(har, reference, out):
    root = ROOT / "research"
    prior = root / "evidence/capacity.json"
    demand(digest(root / "VOTE_OFFSET_PROTOCOL.md") == PLAN and digest(prior) == PARENT, "study")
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
    demand(all(stamps[name + "-base"] == saved["source"][name] for name in BASE), "baseline")
    path = out / "offsets.gz"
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
                        *((a + "-base", a) for a in BASE),
                        ("knn48", "knn48"),
                        ("knn64", "knn64"),
                    ):
                        current = row["paths"][new]
                        if old == "dual64" and i != 0:
                            # The older capacity trial also restarted every remaining dual64 path.
                            again = run_native(model, libs[new], *sample[:3], restart=True)
                            demand(dict(**again, checked_after_restart=0) == current, "ordinary replay")
                            current = dict(**again, checked_after_restart=553)
                        demand(current == previous["paths"][old], "control")
                f.write((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii"))
    write(
        out / "variants.json",
        dict(
            protocol=PLAN,
            prior=PARENT,
            har=saved["har"],
            draws=DRAWS,
            ledger=digest(path),
            source=stamps,
            extra_restarts=133,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("har", "reference", "out"):
        p.add_argument(arg, type=Path)
    capture(**vars(p.parse_args()))
