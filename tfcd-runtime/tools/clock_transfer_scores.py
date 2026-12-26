"""Necessary conditions for a fixed audit rule. Only reads existing evidence and fixture data."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from check_validity import ROOT, require
from clock_transfer_history import RECORD, SOURCES, blind, clean_errors, historical
from core_ablation_ceiling import CUTS, units

from tfcd.artifacts import digest, fixture

HERE = Path(__file__).resolve().parent
PROTOCOL = "a9965eddb9295b5fba9b8ae459c8494dee576cad3289c361346941d26714a699"
C_LIMIT = HERE / "clock_transfer.c"
CAP = 12


def weights(x, y):
    """One integer per potential neighbour, *before* selecting the best three."""
    valid = np.argmax(x[:, :2], axis=1)
    inv = np.zeros(680, dtype=bool)
    for cut in CUTS:
        inv[cut:] ^= True
    require(np.array_equal(y, valid ^ inv), "not an alternating binary fixture")
    u = units(x)
    product = u[:, None, :] * u[None, :, :]
    dot = product[:, :, 0] + product[:, :, 1] + product[:, :, 2] + product[:, :, 3]
    other = valid[:, None] != valid
    require(np.isfinite(dot).all() and np.max(dot[other]) < 0.7 and np.max(dot) < 1.000001, "direction")
    # Strictly favorable rounding. Same-side ties can only help the new rule.
    v = np.floor(np.maximum(0.0, (dot - 0.7) / 0.3) * 1_000_000).astype(np.int32)
    for cut in CUTS:
        window = v[cut : cut + 62, cut - 62 : cut + 57].copy()
        window[:, :62] = np.maximum(window[:, :62] - 1, 0)
        window[:, 62:] += 2
        yield window


def run_limits(matrices):
    require(sys.byteorder == "little", "little endian matrix transfer")
    require(matrices.dtype == np.int32 and matrices.shape[1:] == (62, 119), "matrix shape")
    with tempfile.TemporaryDirectory() as folder:
        binary = Path(folder) / "limits"
        subprocess.run(
            ["gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", str(C_LIMIT), "-o", str(binary)],
            check=True,
        )
        process = subprocess.run(
            [str(binary)], check=True, input=matrices.tobytes(), stdout=subprocess.PIPE
        )
    rows = np.array([list(map(int, s.split())) for s in process.stdout.splitlines()], dtype=np.int64)
    require(
        rows.shape == (len(matrices), 6)
        and np.array_equal(rows[:, 0], np.arange(len(rows)))
        and np.all((rows[:, 1:-1] >= 0) & (rows[:, 1:-1] <= CAP + 1))
        and np.all(rows[:, -1] > 0),
        "reachability table",
    )
    return rows[:, 1:-1], int(rows[:, -1].sum())


def lower_bounds():
    _, x, y = fixture()
    matrices = np.stack([v for a, b in zip(x, y, strict=True) for v in weights(a, b)])
    rows, calls = run_limits(matrices)
    panel = rows.reshape(20, 4, 4)
    cost = panel.sum(axis=1)
    joint = cost[np.arange(20), np.arange(20) % 4]
    groups = np.column_stack([cost, joint, cost.min(axis=1)])
    return dict(
        intervals=panel.tolist(),
        extras=groups.tolist(),
        excluded={str(k): (groups > k).sum(axis=0).tolist() for k in (30, 31)},
        calls=calls,
        matrix=hashlib.sha256(matrices).hexdigest(),
    )


def score(clean):
    require(digest(ROOT / "research/CLOCK_TRANSFER_PROTOCOL.md") == PROTOCOL, "changed scope")
    return dict(
        schema="tfcd.clock-transfer.1",
        protocol=PROTOCOL,
        sources=SOURCES,
        history=RECORD,
        old=clean,
        transfer=historical(clean),
        blind=blind(),
        **lower_bounds(),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--history", type=Path, help="Original SINGLE_FAULT paths.bin.gz, never regenerated here"
    )
    cli.add_argument("--output", type=Path, help="Write a fresh evidence file, refusing replacement")
    args = cli.parse_args()
    sealed = ROOT / "research/evidence/clock-transfer.json"
    if args.output is not None:
        require(args.history is not None, "a new extract needs the original archive")
    mistakes = clean_errors(args.history) if args.history else json.loads(sealed.read_bytes())["old"]
    result = score(mistakes)
    if args.output is None:
        require(result == json.loads(sealed.read_bytes()), "clock transfer mismatch")
    else:
        with args.output.open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            f.write("\n")
    print("Old audit histories", result["transfer"]["matched"])
    print("Necessary extra queries for founder index 1", result["extras"][1][:4])
    print("Excluded at 31 extra questions", result["excluded"]["31"])


if __name__ == "__main__":
    main()
