"""Two processes keep a learned light relation, then retire it after a hidden change."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory


def demo(folder):
    program = [sys.executable, "-m", "tfcd.joint_stream", "--store", str(folder), "--bits"]
    n = 0
    log = []
    for mode in (0, 1):
        with subprocess.Popen(
            [*program, "--min-step", str(n)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as p:
            try:
                latest = json.loads(p.stdout.readline())
                if latest["step"] != n or (log and latest["sha256"] != log[-1]["sha256"]):
                    raise ValueError("wrong resumed state")
                changed = False
                for _ in range(512):
                    fields = latest["next"]["need"]
                    # The sender knows all three values but returns only the requested fields.
                    pattern = (0, 3, 5, 6)[Random(837296 + n).randrange(4)] ^ (4 * mode)
                    sample = {k: pattern >> "abc".index(k) & 1 for k in fields}
                    p.stdin.write(json.dumps({"at": n, **sample}) + "\n")
                    p.stdin.flush()
                    n += 1
                    latest = json.loads(p.stdout.readline())
                    if latest["kind"] != "durable" or latest["physical_authority"] or latest["step"] != n:
                        raise ValueError("unconfirmed observation")
                    log.append(latest)
                    if latest["contradicted"]:
                        print(f"第 {n} 次收到反例。已撤回 {latest['contradicted']}。")
                        changed = True
                    if latest["new"] and "c" in latest["active"]:
                        break
                if "c" not in latest["active"] or (mode and not changed):
                    raise ValueError("no evidence for the changed rule")
                p.stdin.close()
                if json.loads(p.stdout.readline())["kind"] != "end" or p.wait(timeout=30):
                    raise ValueError("unclean termination")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=10)
        query = json.loads(subprocess.check_output([*program, "--given", "01?", "--min-step", str(n)]))
        if query["sha256"] != log[-1]["sha256"] or query["inference"]["under_remaining_rules"] != [
            6 ^ (4 * mode)
        ]:
            raise ValueError("wrong or mutating projection")
        print(f"第 {n} 次。三路同讀 {query['joint']} 次。若 a=0、b=1，推得 c={1 - mode}。")
    return log


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        demo(Path(folder) / "lights")
