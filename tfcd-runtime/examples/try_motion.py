"""A local teacher for the real CLI. Synthetic patterns exercise framing, not accuracy."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def sample(i):
    # Two intentionally simple artificial patterns. Neither is a human activity.
    pattern = (i // 500) % 2
    change = (i % 5 - 2) * 0.1
    return dict(
        at_ns=i * 40_000_000,
        torso=[0, 0, 9.8],
        arm=[0, 0, 9.8] if pattern else [change, 9.8, 0],
        leg=[0, 9.8, 0] if pattern else [9.8, 0, change],
    )


def reply(data):
    stamp = data["from_ns"]
    return dict(reply=data["id"], word=("平紋", "斜紋")[(stamp // 20_000_000_000) % 2])


def receive(pipe):
    row = json.loads(pipe.readline())
    if row.get("physical_authority") is not False or row["event"] in ("invalid", "gap"):
        raise ValueError("unexpected motion event")
    return row


def exercise(path, pace=False):
    command = [sys.executable, "-m", "tfcd.motion_stream", "--store", str(path), "--new", "blank"]
    if pace:
        command.append("--queued")
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        first = receive(proc.stdout)
        if first["examples"] or first["event"] != "ready":
            raise ValueError("not a new reader")
        initial = time.perf_counter_ns()
        for i in range(2000):
            if pace:
                wait = initial + i * 40_000_000 - time.perf_counter_ns()
                if wait > 0:
                    time.sleep(wait * 1e-9)
            proc.stdin.write(json.dumps(sample(i)).encode() + b"\n")
            if i % 25 != 24 and not pace:
                continue
            proc.stdin.flush()
            if i % 25 != 24:
                continue
            prediction = receive(proc.stdout)
            if prediction["event"] != "observation" or prediction["through_ns"] != i * 40_000_000:
                raise ValueError("out of order")
            if i % 500 != 499:
                continue
            label = reply(prediction["question"])
            proc.stdin.write(json.dumps(label).encode() + b"\n")
            proc.stdin.flush()
            result = receive(proc.stdout)
            if result["event"] != "learned" or result["word"] != label["word"]:
                raise ValueError("teaching failed")
            print(
                f"{i // 25 + 1:2d} s   before {result['prior'] or '?'}   teacher {result['word']}   replay {result['replayed'] or '?'}",
                flush=True,
            )
        proc.stdin.close()
        if proc.wait(timeout=10):
            raise RuntimeError("motion process failed")
    data = b"".join(json.dumps(sample(i)).encode() + b"\n" for i in range(1000))
    locked = [sys.executable, "-m", "tfcd.glimpse_stream", "--store", str(path), "--changes"]
    replay = subprocess.run(locked, input=data, check=True, capture_output=True, timeout=30)
    state, *events = [json.loads(line) for line in replay.stdout.splitlines()]
    if (
        state["snapshot"] != result["sha256"]
        or [r["guess"] for r in events] != ["平紋", "斜紋"]
        or any(r["physical_authority"] for r in events)
    ):
        raise ValueError("frozen reader differs after restart")
    print("Reloaded all four lessons. Changes:", [(r["seconds"], r["guess"]) for r in events])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pace", action="store_true", help="feed paced observations for eighty seconds")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        exercise(Path(root) / "student", args.pace)
