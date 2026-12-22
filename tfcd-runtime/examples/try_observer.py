"""A real process, two synthetic lessons, and read-only questions after restart."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def sample(i: int) -> dict:
    """The same source as the '選用練習檔' button. No real actions or labels."""
    mask = (0, 1, 2, 1)[i // 250 % 4]

    def point(bit: int) -> list:
        return [2 * (-1) ** i if mask & bit else 0, 0, 9.8]

    return dict(at_ns=40_000_000 * i, torso=point(1), arm=point(2), leg=point(4))


def packet(data: dict) -> bytes:
    return (json.dumps(data, separators=(",", ":")) + "\n").encode()


def receive(stream):
    msg = json.loads(stream.readline())
    if msg["event"] in ("invalid", "gap") or msg["physical_authority"] is not False:
        raise RuntimeError(msg)
    return msg


def exercise(path: Path) -> None:
    cmd = [sys.executable, "-m", "tfcd.observe", "--store", str(path), "--new", "raw"]
    expected = {60: "起伏", 150: "揮手"}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        if receive(child.stdout)["event"] != "ready":
            raise RuntimeError("not ready")
        for second in range(1, 151):
            child.stdin.write(b"".join(packet(sample(i)) for i in range((second - 1) * 25, second * 25)))
            child.stdin.flush()
            event = receive(child.stdout)
            if event["second"] != second or bool(event.get("question")) != (second in expected):
                raise RuntimeError("unexpected timing")
            if question := event.get("question"):
                # A teacher supplies a name only in response to a specific question.
                child.stdin.write(packet({"reply": question["id"], "word": expected[second]}))
                child.stdin.flush()
                learned = receive(child.stdout)
                if learned["event"] != "learned" or learned["episode"]["word"] != expected[second]:
                    raise RuntimeError("answer was not accepted")
                print(
                    f"第 {second} 秒，原先猜測「{event['guess'] or '無'}」，教它「{expected[second]}」。"
                )
        child.stdin.close()
        saved = receive(child.stdout)
        if (
            saved["event"] != "saved"
            or saved["seconds"] != 150
            or saved["spent"] != 2
            or child.wait(timeout=15)
        ):
            raise RuntimeError("incomplete trial")
    read = [sys.executable, "-m", "tfcd.lab", "--store", str(path)]
    for q in ("我教了什麼", "當時", "為什麼", "如果沒看過那一段呢", "現在呢", "接下來呢", "預測依據"):
        read += ["--ask", "感知 " + q]
    out = subprocess.run(read, check=True, capture_output=True, timeout=30)
    answers = [json.loads(row) for row in out.stdout.splitlines()]
    if len(answers) != 7 or any(
        row["sha256"] != saved["sha256"] or row["physical_authority"] is not False for row in answers
    ):
        raise RuntimeError("evidence changed while answering")
    for row in answers:
        print(row["text"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--export", type=Path, help="create a JSONL practice file without starting a learner"
    )
    mode.add_argument(
        "--store", type=Path, help="save a new practice memory rather than using a temporary directory"
    )
    args = parser.parse_args()
    if args.export:
        with args.export.open("xb") as f:
            for i in range(3750):
                f.write(packet(sample(i)))
        return
    if args.store:
        if args.store.exists():
            parser.error("please use a new directory for the practice memory")
        exercise(args.store)
    else:
        with tempfile.TemporaryDirectory() as folder:
            exercise(Path(folder) / "lesson")


if __name__ == "__main__":
    main()
