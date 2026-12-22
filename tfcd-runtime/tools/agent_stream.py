"""Preserve the three complete live-input runs. No pacing or dropped valid samples."""

import argparse
import hashlib
import json
import lzma
import subprocess
import sys
from pathlib import Path

import listen_clock as clock
import listen_source as source
import numpy as np

from tfcd.artifacts import digest, write
from tfcd.journal import Record, journal
from tfcd.lab import Lab
from tfcd.trace import ensure

MODES = ("reduced", "practice", "json")
SWITCH = {3: "redirect", 10: "reverse"}
PRACTICE = 48
TOOL = [sys.executable, "-m", "tfcd.agent"]
DOMAIN = (
    "agent",
    "imu",
    "cross_room",
    "crossing",
    "light_route",
    "circuit_lesson",
    "circuits",
    "utter_room",
    "utterance",
    "circuit_room",
    "utter_view",
    "chronicle",
    "chronicle_room",
    "chronicle_cli",
    "intake",
    "intervention",
    "continuity",
)


def sources():
    files = [f"src/tfcd/{k}.py" for k in DOMAIN]
    files += [
        "research/AGENT_PROTOCOL.md",
        "tools/agent_stream.py",
        "tools/agent_replay.py",
        "tools/agent_restart.py",
        "tools/agent_offline.py",
        "tools/crossing_reference.py",
        "tools/circuit_reference.py",
        "sensor/tfcd_imu.h",
        "sensor/src/lib.rs",
        "sensor/Cargo.toml",
        "sensor/build.rs",
    ]
    return {**clock.sources(), **{p: digest(source.ROOT / p) for p in files}}


def sha(x):
    return hashlib.sha256(x).hexdigest()


def independent(x, base, masks):
    where = np.flatnonzero(masks != source.UNSEEN)
    data = np.zeros(len(x) * 25, dtype=[("t", "<i8"), ("values", "<i2", 9), ("flags", "<u2")])
    data["t"] = np.repeat((base + where) * 10**9, 25) + np.tile(np.arange(25) * 40_000_000, len(x))
    data["values"] = x.reshape(-1, 9)
    return b"TFCDI001" + data.tobytes()


def call(argv, packet=b""):
    result = subprocess.run(argv, input=packet, capture_output=True, check=True)
    ensure(not result.stderr and result.stdout, "unexpected receiver warning or empty output")
    return result.stdout


def procedure(folder, op):
    with journal(folder) as j:
        lab = Lab(j, 200)
        lab.apply(dict(action="home", op=op, sha256=j.current.digest))
        return j.current


def run(cache, out, mode):
    catalog = source.source(cache)
    out.mkdir(mode=0o700)
    home = out / "private"
    store = ["--store", str(home)]
    init = call([sys.executable, "-m", "tfcd.chronicle_cli", *store, "--on", "--json"])
    state = home / "state"
    before = Record.decode(state.read_bytes())
    ensure(json.loads(init)["sha256"] == before.digest, "missing initial suffix")
    (out / "initial.bin").write_bytes(before.encode())
    receiver = (
        TOOL if mode == "reduced" else [sys.executable, str(Path(__file__).with_name("agent_offline.py"))]
    )
    args = [*receiver, *store]
    if mode != "json":
        args.append("--packed")
    if mode != "reduced":
        args.extend(("--practice", str(PRACTICE)))
    parts = []
    for stage in ("first", "rest"):
        for key, base, mask, x in clock.subjects(stage, cache, catalog):
            folder = out / key
            folder.mkdir(mode=0o700)
            if mode != "reduced" and (operation := SWITCH.get(len(parts))):
                before = procedure(home, operation)
                (folder / "changed.bin").write_bytes(before.encode())
            packed = independent(x, base, mask)
            if mode != "practice":
                lines = b"".join(clock.packets(x, base, mask))
                if mode == "reduced":
                    ensure(call([*TOOL, "--encode"], lines) == packed, "wrong packed bytes")
            given = lines if mode == "json" else packed
            raw = call(args, given)
            after = Record.decode(state.read_bytes())
            ensure(raw.endswith(b"\n"), "incomplete receipt")
            (folder / "state.bin").write_bytes(after.encode())
            (folder / "output.xz").write_bytes(lzma.compress(raw, preset=0))
            parts.append(
                dict(
                    key=key,
                    before=before.digest,
                    after=after.digest,
                    input=sha(given),
                    output=sha(raw),
                    archive=digest(folder / "output.xz"),
                    bytes=len(given),
                )
            )
            print(mode, key, after.generation, after.tick, len(after.data), flush=True)
            before = after
    write(
        out / "record.json",
        dict(
            mode=mode,
            version="tfcd.agent-capture.v1",
            files=sources(),
            input=digest(cache / "input.json"),
            parts=parts,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=MODES)
    a = p.parse_args()
    run(a.cache, a.out, a.mode)
