"""Feed the two existing receivers from the same checked public recordings, without pacing."""

import argparse
import hashlib
import json
import lzma
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import listen_clock as trial
import listen_source as data

from tfcd.artifacts import digest, write
from tfcd.journal import Record
from tfcd.life import Mind
from tfcd.trace import ensure

MODES = ("sync", "queued")
PLAN = "research/CHRONICLE_PROTOCOL.md"
TRACK = ("chronicle", "chronicle_cli", "chronicle_room", "recall", "intake")
VERSION = "tfcd.chronicle.stream.v1"


def sources():
    extra = [PLAN, "tools/chronicle_stream.py", "tools/chronicle_eval.py"]
    return {
        **trial.sources(),
        **{p: digest(data.ROOT / p) for p in extra + ["src/tfcd/" + k + ".py" for k in TRACK]},
    }


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def get_record(state):
    r = Record.decode(state.read_bytes())
    restored = Mind.recover(SimpleNamespace(current=r))
    ensure(restored.pack() == r.data and restored.chronicle is not None, "chronology did not survive")
    return r


def run(cache, out, mode):
    catalog = data.source(cache)
    out.mkdir(mode=0o700)
    memory = out / "private"
    state = memory / "state"
    cmd = [sys.executable, "-m"]
    store = ["--store", str(memory)]
    boot = subprocess.run(
        [*cmd, "tfcd.chronicle_cli", *store, "--on", "--json"], check=True, capture_output=True
    )
    initial = get_record(state)
    ensure(json.loads(boot.stdout)["sha256"] == initial.digest, "no active log at start")
    (out / "initial.bin").write_bytes(initial.encode())
    before = initial
    args = ["tfcd.life_feed", "--listen"] if mode == "sync" else ["tfcd.intake"]
    portions = []
    for stage in ("first", "rest"):
        for key, base, masks, x in trial.subjects(stage, cache, catalog):
            folder = out / key
            folder.mkdir(mode=0o700)
            packets = b"".join(trial.packets(x, base, masks))
            result = subprocess.run([*cmd, *args, *store], input=packets, capture_output=True, check=True)
            ensure(not result.stderr, "unexpected receiver warning")
            raw = result.stdout
            ensure(raw.endswith(b"\n"), "incomplete receipt")
            latest = get_record(state)
            ensure(latest.generation == before.generation + len(x), "lost durable receipt")
            (folder / "state.bin").write_bytes(latest.encode())
            (folder / "output.xz").write_bytes(lzma.compress(raw, preset=0))
            portions.append(
                dict(
                    key=key,
                    base=base,
                    valid=len(x),
                    before=before.digest,
                    after=latest.digest,
                    input=sha(packets),
                    output=sha(raw),
                    archive=digest(folder / "output.xz"),
                )
            )
            print(mode, key, latest.generation, latest.tick, len(latest.data), flush=True)
            before = latest
    write(
        out / "record.json",
        dict(
            schema=VERSION,
            mode=mode,
            files=sources(),
            input=digest(cache / "input.json"),
            initial=initial.digest,
            parts=portions,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=MODES)
    a = p.parse_args()
    run(a.cache, a.out, a.mode)
