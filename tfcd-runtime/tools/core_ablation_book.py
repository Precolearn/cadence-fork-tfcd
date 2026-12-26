"""A single reconstruction cache per user and protocol. No extra research samples."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from core_ablation_eval import used
from core_ablation_plan import DISK, EVIDENCE, MAX_CPU, MAX_DECISIONS, PLAN
from core_ablation_scores import score
from fault_eval import demand

from tfcd.artifacts import digest

HERE = Path(__file__).resolve().parent
SEALED = EVIDENCE / "core-ablation.json"


def read(path):
    return json.loads(path.read_bytes())


def account(root, reference):
    demand(
        root.is_dir()
        and not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"reservation.json", "first", "second"},
        "expected two builds",
    )
    demand(all(not p.is_symlink() for p in root.rglob("*")), "aliased study artefacts")
    contract = read(root / "reservation.json")
    demand(contract["evidence"] == reference["contract"], "unregistered contract")
    opened = contract["opened"]
    billed = 0.0
    total = 0
    seals = []
    for name in ("first", "second"):
        folder = root / name
        done = read(folder / "completed.json")
        demand(
            type(done["cpu_seconds"]) in (int, float)
            and math.isfinite(done["cpu_seconds"])
            and done["cpu_seconds"] > 0
            and done["previous_cpu"] == billed,
            "invalid usage",
        )
        billed += done["cpu_seconds"]
        manifest = read(folder / "manifest.json")
        demand(
            manifest == reference["manifest"]
            and digest(folder / "history.gz") == manifest["archive"]
            and digest(folder / "routing.json") == manifest["routing"],
            "unverified reconstruction",
        )
        relative = folder / "lab"
        for source, h in manifest["source"].items():
            demand(Path(source).name == source and digest(relative / source) == h, "source seal")
        counts = manifest["counts"]
        slots = counts["streams"] * 728 + counts["forks"] * 126
        demand(
            slots == counts["decisions"] <= MAX_DECISIONS
            and counts["arms"] == 12
            and slots + counts["settle_only"] == counts["with_settlement_calls"] <= 1_632_000,
            "reconstruction budget",
        )
        total += slots
        seals.append([digest(folder / file) for file in ("history.gz", "routing.json", "manifest.json")])
    demand(
        math.isfinite(opened)
        and opened > 0
        and seals[0] == seals[1]
        and total <= 2 * MAX_DECISIONS
        and billed < MAX_CPU
        and used(root) < DISK,
        "ledger mismatch",
    )
    return total, billed


def cache(har):
    # The public replay has one fixed identity. CLI arguments, branch names
    # and data aliases do not provide a way to allocate a fresh set of arms.
    path = Path.home() / "tfcd-work" / "ablation-replay" / PLAN
    if not path.exists():
        path.mkdir(mode=0o700, parents=True)
        for _ in range(2):
            subprocess.run(
                [sys.executable, str(HERE / "core_ablation_eval.py"), str(har), str(path)], check=True
            )
    return path


def validate(har, root):
    reference = read(SEALED)
    counts, cpu = account(root, reference)
    for part in ("first", "second"):
        result = score(har, root / part)
        demand(result == reference, "published scores changed")
    print(
        "Two reconstructions",
        counts,
        "decisions",
        round(cpu, 3),
        "reported CPU seconds",
        used(root),
        "bytes.",
    )
    return root / "second"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("--verify", type=Path, help="Read an existing pair. Never allocate a slot.")
    args = p.parse_args()
    root = args.verify if args.verify is not None else cache(args.har)
    record = validate(args.har, root)
    subprocess.run(
        [sys.executable, str(HERE / "check_core_ablation.py"), str(args.har), str(record), str(SEALED)],
        check=True,
    )
