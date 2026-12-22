"""Verify uninstrumented QEMU output against the x86 sender and scalar reference."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import brief_reference
import edge_clock as batch
import edge_clock_audit as measure
import numpy as np
import onboard_m4 as board
import serial_m4 as uart

from tfcd.artifacts import digest, write
from tfcd.trace import ensure

SCHEMA = "tfcd.onboard.quiet.v1"


def files():
    return {
        **board.files(),
        **batch.files(),
        "tools/onboard_quiet.py": digest(Path(__file__)),
        "tools/brief_reference.py": digest(Path(brief_reference.__file__)),
    }


def run(cache, out, target, *, firmware=None, binary=None):
    plan = dict(
        schema=SCHEMA,
        files=files(),
        elf=target["elf"],
        qemu=target["qemu"],
        input=digest(cache / "input.json"),
    )
    seed = uart.START
    parts = []
    if firmware:
        out.mkdir(mode=0o700)
        write(out / "plan.json", plan)
    else:
        ensure(measure.load(out / "plan.json") == plan, "wrong quiet plan")
    for _, key, base, tags, values in batch.series(cache, "quick"):
        folder = out / key
        buf = batch.trial.independent(values, base, tags)
        frames = len(values) * 25
        ensure(len(buf) == 8 + frames * 28, "frame count")
        if firmware:
            ensure(digest(firmware) == target["elf"], "different firmware")
            folder.mkdir(mode=0o700)
            command = [binary, ":".join(map(str, seed))]
            (folder / "native.bin").write_bytes(subprocess.check_output(command, input=buf, timeout=45))
            print("start", key, frames, flush=True)
            data = board.stream(firmware, folder / "qemu.log", seed, buf[8:], "normal")
            (folder / "capture.bin").write_bytes(data)
        data = (folder / "capture.bin").read_bytes()
        packet = data[: -uart.DIAGNOSTIC.size]
        device = board.diagnostic(data[-uart.DIAGNOSTIC.size :], frames * 28 + 38)
        ensure(packet == (folder / "native.bin").read_bytes(), "different host and board packets")
        truth, final, work = brief_reference.generate(
            values, np.flatnonzero(tags != batch.source.UNSEEN), base, seed
        )
        restored, where, sizes, score = board.decode(packet, seed)
        ensure(
            restored == truth and len(where) == len(values) and score["events"] == work["changes"],
            "different reconstruction",
        )
        parts.append(
            dict(
                key=key,
                frames=frames,
                seconds=len(values),
                bursts=len(sizes),
                wire_bytes=len(packet),
                trailing=where.count(-1),
                score=score,
                device=device,
                normal_hash=hashlib.sha256(packet).hexdigest(),
                reference=hashlib.sha256(truth).hexdigest(),
                capture=digest(folder / "capture.bin"),
            )
        )
        seed = final
        if firmware:
            print("done", key, len(packet), score["scored"], flush=True)
    return dict(plan=plan, parts=parts, score=board.total([p["score"] for p in parts]))


def audit(doc, target, ref, cache=None, out=None):
    board.audit(target)
    plan = doc["plan"]
    parts = doc["parts"]
    ensure(
        target["mode"] == "normal"
        and plan["schema"] == SCHEMA
        and plan["files"] == files()
        and plan["qemu"] == target["qemu"]
        and plan["elf"] == target["elf"]
        and ref["plan"]["stage"] == "quick"
        and plan["input"] == ref["plan"]["input"]
        and [p["key"] for p in parts] == list(batch.CONFIG["quick"])
        and doc["score"] == board.total([p["score"] for p in parts]),
        "wrong quiet trial",
    )
    for row, prior in zip(parts, ref["parts"], strict=True):
        board.check(row["score"])
        other = prior["entry"]
        d = row["device"]
        ensure(
            row["key"] == other["key"]
            and row["frames"] == other["frames"] == row["seconds"] * 25
            and row["score"]["events"] == other["changes"]
            and row["reference"] == other["files"]["brief.bin"]
            and 0 <= row["trailing"] < 12
            and row["bursts"] > other["changes"]
            and row["wire_bytes"] > 8
            and d["input"] == row["frames"] * 28 + 38
            and 0 < d["device"] < d["stack"] < 16384
            and d["status"] == 0
            and d["requests"] > 0
            and d["device"] == target["checks"]["recording"]["device"],
            "wrong native reference",
        )
    if out:
        ensure(
            doc == measure.load(out / "report.json") == run(cache, out, target),
            "changed uninstrumented data",
        )


def agree(doc, probe):
    ensure(
        probe["plan"]["stage"] in ("quick", "full") and probe["score"] == doc["score"],
        "condition mismatch",
    )
    fields = ("key", "normal_hash", "score", "wire_bytes", "bursts", "frames", "seconds", "trailing")
    for row, p in zip(doc["parts"], probe["parts"], strict=True):
        ensure(all(row[k] == p["entry"][k] for k in fields), "probe modified results")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="folder containing input")
    p.add_argument("board", type=Path)
    p.add_argument("binary", type=Path, help="native tfcd-onboard-send")
    p.add_argument("reference", type=Path, help="brief quick report")
    p.add_argument("out", type=Path)
    p.add_argument("--compare", type=Path, help="verified probe report for an existing run")
    args = p.parse_args()
    target = measure.load(args.board / "report.json")
    board.audit(target, args.board)
    ensure(target["mode"] == "normal", "expected normal firmware")
    cache = args.root / "input"
    ref = measure.load(args.reference)
    if args.compare:
        doc = measure.load(args.out / "report.json")
        audit(doc, target, ref, cache, args.out)
        agree(doc, measure.load(args.compare))
    else:
        ensure(
            subprocess.check_output(["qemu-system-arm", "--version"]).decode().splitlines()[0]
            == target["qemu"],
            "different emulator",
        )
        doc = run(cache, args.out, target, firmware=args.board / "board.elf", binary=args.binary)
        audit(doc, target, ref)
        write(args.out / "report.json", doc)
    print("verified", len(doc["parts"]), doc["score"], flush=True)


if __name__ == "__main__":
    main()
