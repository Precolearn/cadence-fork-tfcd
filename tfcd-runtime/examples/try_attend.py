"""One request at a time. Supply two simulated sites in the requested order."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def demo(state):
    cmd = [sys.executable, "-m", "tfcd.selective_stream", "--store", str(state)]
    answers = []
    for phase in range(2):
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                last = json.loads(proc.stdout.readline())
                if last["kind"] != "start" or (answers and last["sha256"] != answers[-1]["sha256"]):
                    raise ValueError("not the same commitment")
                for n in range(phase * 9, phase * 9 + 9):
                    needed = last["next"]["need"]
                    for p in range(25):
                        i = 25 * n + p
                        row = {"at_ns": i * 40000000}
                        for name in needed:
                            move = (n + ("torso", "arm", "leg").index(name)) % 8 >= 4
                            row[name] = [7 * (-1) ** p if move else 0, 0, 9]
                        proc.stdin.write(json.dumps(row) + "\n")
                    proc.stdin.flush()
                    last = json.loads(proc.stdout.readline())
                    if last["kind"] != "durable" or last["second"] != n + 1 or last["physical_authority"]:
                        raise ValueError("missing receipt")
                    answers.append(last)
                    print(
                        f"第 {n + 1:2d} 秒　讀取 {' + '.join(needed)}　看到 {last['observed']}　"
                        f"估計 {last['predicted']} 為 {last['bit']}，可能的完整狀態為 {last['possibilities']}"
                    )
                proc.stdin.close()
                if json.loads(proc.stdout.readline())["kind"] != "end" or proc.wait(timeout=20):
                    raise ValueError("incomplete receiver")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
    final = json.loads(subprocess.check_output([*cmd, "--status"]))
    if final["sha256"] != answers[-1]["sha256"]:
        raise ValueError("unrecoverable receipt")
    return answers


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        demo(Path(folder) / "selective")
