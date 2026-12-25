"""Recompute local answers in the native library for all steps on every receiver stream."""

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_disjoint import draw
from check_qualified_check import SHA, SOURCE, parse, read_archive, separate, tail
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture


def program(tmp):
    lib = compile_variant(tmp, "native")
    binary = tmp / "reserve"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fno-fast-math",
            "-I",
            ROOT / "native",
            ROOT / "tools/realized_reserve.c",
            lib,
            "-Wl,-rpath," + str(lib.parent),
            "-o",
            binary,
        ],
        check=True,
    )
    return binary


def feed(port, model, x, reported):
    require(x.shape == (680, 4) and reported.shape == (8, 680), "native length")
    port.stdin.write(bytes([model]) + x.astype("<f8").tobytes() + reported.astype("u1").tobytes())
    port.stdin.flush()
    data = port.stdout.read(5440)
    require(len(data) == 5440, "short response")
    return np.frombuffer(data, dtype="u1").reshape(8, 680)


def chapter(port, compressed, pools, first):
    stamp = hashlib.sha256()
    vector = hashlib.sha256()
    n = 0
    with gzip.open(compressed, "rb") as f:
        for side in range(2):
            training = pools[side][0]
            center, scale = training.mean(0), training.std(0)
            for rep in range(first, first + 24):
                for model in range(20):
                    x, y, users = draw(pools[1 - side], 1 - side, rep, model, center, scale)
                    vector.update(x.astype("<f8").tobytes())
                    rng = np.random.default_rng([25122641, side, rep, model])
                    a = int(rng.integers(160, 241))
                    b = int(rng.integers(420, 501))
                    actual = np.tile(y, (8, 1)).astype("u1")
                    actual[4:] ^= 1
                    actual[[2, 3, 6, 7], a:] ^= 1
                    actual[[3, 7], b:] ^= 1
                    observed = actual.copy()
                    observed[[1, 5], a] ^= 1
                    local = feed(port, model, x, observed)
                    wire = f.read(5440)
                    require(len(wire) == 5440, "short block")
                    packet = np.frombuffer(wire, dtype="u1").reshape(8, 680)
                    require(
                        np.all((packet >> 3) == users)
                        and np.all(((packet >> 2) & 1) == actual)
                        and np.all(((packet >> 1) & 1) == observed),
                        "labels",
                    )
                    require(
                        np.array_equal(local, packet & 1), f"fallback mismatch at {side}/{rep}/{model}"
                    )
                    stamp.update(wire)
                    n += len(wire)
        require(not f.read(1), "extra bytes")
    return dict(truth=stamp.hexdigest(), features=vector.hexdigest(), n=n)


def verify(har, wisdm, folder):
    root = ROOT / "research"
    require(sha(har) == SHA and sha(wisdm) == SOURCE, "archives")
    devices = read_archive(wisdm)
    panels = {}
    with (
        TemporaryDirectory() as tmp,
        subprocess.Popen([program(Path(tmp))], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child,
    ):
        child.stdin.write(fixture()[0].astype("<f8").tobytes())
        for tag in ("har-345", "har-369", "phone", "phone-new", "watch", "watch-new"):
            print(tag, flush=True)
            if tag.startswith("har"):
                first = int(tag.split("-")[-1])
                data = list(parse(har))
            else:
                first = 33
                raw = devices[tag.split("-")[0]][0]
                data = list(tail(raw) if tag.endswith("-new") else separate(raw))
            panels[tag] = chapter(child, folder / (tag + ".gz"), data, first)
        child.stdin.close()
        require(child.stdout.read(1) == b"" and child.wait() == 0, "native")
    expect = dict(
        protocol=sha(root / "REALIZED_RESERVE_PROTOCOL.md"),
        parent=sha(root / "evidence/owner-balance.json"),
        log=sha(root / "evidence/qualified-check.json"),
        har=SHA,
        wisdm=SOURCE,
        panels=panels,
    )
    require(expect == json.loads((folder / "meta.json").read_bytes()), "feature digests")
    print("Verified 31,334,400 fallback outputs and their receiver histories.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("har", "wisdm", "folder"):
        p.add_argument(k, type=Path)
    verify(**vars(p.parse_args()))
