"""Quantify sensor-to-host traffic and check a second full receiver against the original stream."""

import argparse
import json
import lzma
import sys
from pathlib import Path

import agent_replay as replay
import agent_stream as trial
import listen_source as source
import numpy as np
import timing_eval as study
import timing_stream as timed
from edge_reference import generate

from tfcd.artifacts import digest, write
from tfcd.journal import Record
from tfcd.trace import ensure

SCHEMA = "tfcd.edge.replay.v1"


def files():
    paths = [
        "research/EDGE_PROTOCOL.md",
        "src/tfcd/edge.py",
        "src/tfcd/monitor.py",
        "edge/Cargo.toml",
        "edge/window/Cargo.toml",
        "edge/Cargo.lock",
        "edge/src/lib.rs",
        "edge/src/device.rs",
        "edge/tfcd_edge.h",
        "edge/emit.c",
        "edge/build.rs",
        "tools/edge_offline.py",
        "tools/edge_eval.py",
        "tools/edge_reference.py",
    ]
    return {**study.files(), **{p: digest(source.ROOT / p) for p in paths}}


def capture(cache, out):
    catalog = source.source(cache)
    out.mkdir(mode=0o700)
    home = out / "private"
    store = ["--store", str(home)]
    state = home / "state"
    for cli in ("chronicle_cli", "timing_cli"):
        trial.call([sys.executable, "-m", "tfcd." + cli, *store, "--on", "--json"])
    (out / "initial.bin").write_bytes(state.read_bytes())
    count = 0
    for stage in ("first", "rest"):
        for key, base, masks, x in trial.clock.subjects(stage, cache, catalog):
            folder = out / key
            folder.mkdir(mode=0o700)
            if op := trial.SWITCH.get(count):
                before = trial.procedure(home, op)
                (folder / "changed.bin").write_bytes(before.encode())
            cli = [sys.executable, "-m", "tfcd.edge"]
            seed = trial.call([*cli, "--state", str(home)])
            (folder / "origin.txt").write_bytes(seed)
            binary = trial.independent(x, base, masks)
            wire = trial.call([*cli, "--resume=" + seed.decode().strip()], binary)
            (folder / "edge.bin").write_bytes(wire)
            response = trial.call(
                [
                    sys.executable,
                    str(Path(__file__).with_name("edge_offline.py")),
                    *store,
                    "--pipe",
                    "edge",
                    "--practice",
                    str(trial.PRACTICE),
                ],
                wire,
            )
            (folder / "output.xz").write_bytes(lzma.compress(response, preset=0))
            (folder / "state.bin").write_bytes(state.read_bytes())
            view = trial.call(
                [sys.executable, "-m", "tfcd.timing_cli", *store, "--within", "5", "--json"]
            )
            (folder / "view.json").write_bytes(view)
            print(key, len(x), len(wire), len(response), flush=True)
            count += 1


def inspect(cache, out, previous, base_report):
    parts = []
    catalog = source.source(cache)
    initial = timed.begin().encode()
    ensure(
        initial == (out / "initial.bin").read_bytes() == (previous / "initial.bin").read_bytes(),
        "different initial sensor journal",
    )
    base = 0
    position = (-1, 0, 255, 255)
    last = timed.begin()
    for i, key in enumerate(source.ORDER):
        original = previous / key
        here = out / key
        masks, x = source.read(cache, key, catalog["people"][key], verify=True)
        if op := trial.SWITCH.get(i):
            last = replay._change(last, op)
            ensure(
                last.encode()
                == (here / "changed.bin").read_bytes()
                == (original / "changed.bin").read_bytes(),
                "wrong mechanism change",
            )
        else:
            ensure(not (here / "changed.bin").exists(), "extra mechanism change")
        start = ":".join(str(z) for z in position)
        ensure((here / "origin.txt").read_bytes() == (start + "\n").encode(), "wrong resumption")
        locations = np.flatnonzero(masks != source.UNSEEN)
        wire, position, activity = generate(x, locations, base, position)
        ensure((here / "edge.bin").read_bytes() == wire, "not the expected sensor packet")
        view = (here / "view.json").read_bytes()
        data = (here / "state.bin").read_bytes()
        raw = lzma.decompress((here / "output.xz").read_bytes())
        ensure(
            data == (original / "state.bin").read_bytes()
            and view == (original / "view.json").read_bytes()
            and raw == lzma.decompress((original / "output.xz").read_bytes()),
            "different statements or final journal",
        )
        info = base_report["parts"][i]["sample"]
        after = Record.decode(data)
        packed = trial.independent(x, base, masks)
        ensure(
            (last.digest, after.digest, trial.sha(raw), trial.sha(view), trial.sha(packed))
            == (info["before"], info["after"], info["raw"], info["view"], info["packed"]),
            "original source mismatch",
        )
        rows = [json.loads(v) for v in raw.splitlines()]
        final = rows[-1]
        ensure(
            final["kind"] == "end"
            and final["additions"] == activity["additions"]
            and final["early"] == activity["early"]
            and final["through"] == position[0]
            and final["saved"] == position[1],
            "terminal mismatch",
        )
        parts.append(
            dict(
                key=key,
                seed=start,
                wire=trial.sha(wire),
                sent=len(wire),
                prior=len(packed),
                receipt=trial.sha(raw),
                after=after.digest,
                steps=final["steps"],
                commits=final["commits"],
                **activity,
            )
        )
        last = after
        base += len(masks) + 1
    ensure((out / "private/state").read_bytes() == last.encode(), "last position changed")
    return dict(
        schema=SCHEMA,
        files=files(),
        baseline=study.fingerprint(base_report),
        parts=parts,
        input=digest(cache / "input.json"),
        end=last.digest,
    )


def histogram(a):
    ensure(
        all(type(k) is int and k >= 0 and type(n) is int and n > 0 for k, n in a)
        and a == sorted(a)
        and len(dict(a)) == len(a),
        "invalid sparse histogram",
    )
    return dict(a)


def audit(doc, old, cache=None, out=None, baseline=None):
    parts = doc["parts"]
    ensure(
        doc["schema"] == SCHEMA
        and doc["files"] == files()
        and doc["baseline"] == study.fingerprint(old)
        and doc["input"] == old["input"]
        and doc["end"] == old["end"] == parts[-1]["after"]
        and [p["key"] for p in parts] == list(source.ORDER),
        "different observation run",
    )
    events = 0
    for r, t in zip(parts, old["parts"], strict=True):
        n = r["seconds"]
        h = histogram(r["sizes"])
        age = histogram(r["delay"])
        wall = histogram(r["wall"])
        phases = r["reasons"]
        events += r["changes"]
        ensure(
            r["key"] == t["key"]
            and n == t["seconds"]
            and events == t["events"]
            and r["receipt"] == t["sample"]["raw"]
            and r["after"] == t["sample"]["after"]
            and r["steps"] == t["steps"]
            and r["commits"] == t["commits"]
            and r["commits"] == r["batches"] - h.get(0, 0)
            and r["prior"] == 8 + n * 25 * 28
            and r["sent"] == 8 + n * 13 + r["batches"] * 40
            and r["batches"] == sum(phases) == sum(h.values())
            and phases[:2] == [r["segments"], r["changes"]]
            and phases[3] == 1
            and phases[2] >= 0
            and h.get(0, 0) <= 1
            and max(h) <= 12
            and max(age) <= 11
            and sum(k * v for k, v in h.items()) == sum(age.values()) == sum(wall.values()) == n
            and age == {k: sum(v for lsize, v in h.items() if lsize > k) for k in range(max(h))}
            and sum(k * v for k, v in wall.items()) >= sum(k * v for k, v in age.items())
            and wall[0] == age[0]
            and 0 <= r["early"] <= 3 * n
            and r["early"] <= 75 * n - r["additions"] <= 23 * r["early"]
            and len(bytes.fromhex(r["wire"])) == 32,
            "inconsistent traffic or learning",
        )
    if out:
        ensure(
            replay.read(out / "report.json") == doc and inspect(cache, out, baseline, old) == doc,
            "edge capture mismatch",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("--inspect-only", action="store_true")
    a = p.parse_args()
    if not a.inspect_only:
        capture(a.cache, a.out)
    old = replay.read(a.baseline / "report.json")
    result = inspect(a.cache, a.out, a.baseline, old)
    audit(result, old)
    write(a.out / "report.json", result)
    print("edge verified", result["end"])
