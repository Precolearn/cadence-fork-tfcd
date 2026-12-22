"""Paired JS tracking windows. The host never receives the underlying images."""

import argparse
import base64
import hashlib
import io
import json
import struct
import subprocess
import time
import zipfile
from pathlib import Path

import host_energy as host
import paired_meter as paired
import vision_eval as vision
from host_energy import check

ROOT = vision.ROOT
REPORT = ROOT / "research/evidence/vision-val.json"
MANIFEST = ROOT / "research/evidence/vision-power-input.json"
ENGINES = ("full", "local")
PERIOD = 40_000_000
N = 1050
LOOPS = {"batch": 64, "pace": 1}


def settings(mode):
    files = (
        *vision.FILES,
        "research/VISION_ENERGY_PROTOCOL.md",
        "tools/host_trial.py",
        "tools/vision_meter.mjs",
        "tools/vision_energy.py",
    )
    return dict(
        task="tfcd.vision.v1",
        mode=mode,
        loops=LOOPS[mode],
        period=PERIOD if mode == "pace" else 0,
        counted=N * LOOPS[mode],
        clock="CLOCK_MONOTONIC_RAW",
        sources={k: host.sha(ROOT / k) for k in files},
        manifest=host.sha(MANIFEST),
        report=host.sha(REPORT),
    )


def trace(folder):
    raw = json.loads((folder / "trace.json").read_bytes())
    vision.audit(json.loads(REPORT.read_bytes()), "val", folder)
    return raw


def expected(raw):
    output = bytearray()
    clips = []
    frames = 0
    for k in sorted(raw):
        data = raw[k]
        n = len(data["frames"]) + 1
        frames += n
        clips.append(dict(sequence=k, count=n, input=data["input"]))
        for row in data["frames"]:
            box, tries = row[2][:2]
            output.extend(struct.pack("<4dI", *(box or [0.0] * 4), tries))
    check(frames == N and len(output) == 36 * (N - 15), "invalid input")
    return dict(
        clips=clips,
        frames=frames,
        prediction=hashlib.sha256(output).hexdigest(),
        repeated=hashlib.sha256(output * LOOPS["batch"]).hexdigest(),
    )


def prepare(src, folder, target, proof):
    from PIL import Image

    raw = trace(folder)
    plan = expected(raw)
    with zipfile.ZipFile(src) as z, target.open("xb") as out:
        clips = vision.clips(z, "val")
        for entry in plan["clips"]:
            name = entry["sequence"]
            payload = bytearray(struct.pack("<I4d", entry["count"], *raw[name]["seed"]))
            for file, _ in clips[name]:
                im = Image.open(io.BytesIO(z.read(file)))
                thumb = im.resize((vision.W, vision.H), Image.Resampling.BOX)
                payload.extend(thumb.convert("RGBA").tobytes())
            check(hashlib.sha256(payload).hexdigest() == entry["input"], "changed input pixels")
            out.write(payload)
    plan["blob"] = host.sha(target)
    if proof.exists():
        check(plan == json.loads(proof.read_bytes()), "input manifest changed")
    else:
        vision.write(proof, plan)


def delays(s):
    data = sorted(struct.unpack(f"<{N}q", base64.b64decode(s, validate=True)))
    check(data[0] >= 0, "early result")
    return dict(
        p50=data[(50 * N - 1) // 100],
        p999=data[(999 * N - 1) // 1000],
        maximum=data[-1],
        late=sum(x > PERIOD for x in data),
    )


def audit(doc, folder=None):
    mode = doc["mode"]
    meta = settings(mode)
    manifest = json.loads(MANIFEST.read_bytes())
    if folder:
        check(
            {k: v for k, v in manifest.items() if k != "blob"} == expected(trace(folder)),
            "different reference",
        )
    ref = json.loads(REPORT.read_bytes())["totals"]["fixed"]
    loops = LOOPS[mode]

    def validate(engine, row, elapsed):
        local = engine == "local"
        tries = ref["tries"] * loops
        area = vision.W * vision.H
        compared = ref["compared"] * loops if local else tries * 121
        pixels = (ref["pixels"] if local else (N - 15 - ref["unchanged"]) * area) * loops
        check(
            row["count"] == loops * N
            and row["tried"] == tries
            and row["compared"] == compared
            and row["pixels"] == pixels,
            "work counters changed",
        )
        check(
            row["predictions"] == manifest["repeated" if mode == "batch" else "prediction"],
            "predictions changed",
        )
        encoded = row["delay_i64"]
        if mode == "pace":
            check(elapsed >= N * PERIOD and delays(encoded) == row["delays"], "wrong timeline")
        else:
            check(row["delays"] is None and encoded == "", "unexpected schedule")

    return paired.analyse(doc, meta, ENGINES, validate)


def worker(data, mode):
    import host_trial as trial

    manifest = json.loads(MANIFEST.read_bytes())
    check(host.sha(data) == manifest["blob"], "input mismatch")
    cmd = [
        "node",
        "--experimental-default-type=module",
        "tools/vision_meter.mjs",
        str(data),
        mode,
        str(LOOPS[mode]),
    ]
    print(json.dumps(settings(mode)), flush=True)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as node:

        def wait(stamp):
            while (left := stamp - trial.raw()) > 0:
                time.sleep(left / 1e9)

        try:
            for i, name in enumerate(paired.sequence(*ENGINES)):
                check(node.stdout.read(1) == b"r", "tracker not ready")
                ns = []
                clocks = trial.boundary(i, name)
                node.stdin.write(b"s")
                if mode == "pace":
                    for j in range(N):
                        slot = clocks[1] + j * PERIOD
                        wait(slot)
                        node.stdin.write(b"n")
                        check(node.stdout.read(1) == b"y", "missing result")
                        ns.append(trial.raw() - slot)
                    wait(clocks[1] + N * PERIOD)
                check(node.stdout.read(1) == b"e", "processing interrupted")
                trial.stop(clocks)
                node.stdin.write(b"a")
                result = json.loads(node.stdout.readline())
                encoded = base64.b64encode(struct.pack(f"<{len(ns)}q", *ns)).decode("ascii")
                result.update(delay_i64=encoded, delays=delays(encoded) if ns else None)
                print(json.dumps(result), flush=True)
            check(node.wait(timeout=20) == 0, "tracker failed")
        finally:
            if node.poll() is None:
                node.terminate()


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="op", required=True)
    group = sub.add_parser("prepare")
    for name in ("dataset", "folder", "data"):
        group.add_argument(name, type=Path)
    group.add_argument("--manifest", type=Path, default=MANIFEST)
    group = sub.add_parser("worker")
    group.add_argument("data", type=Path)
    group.add_argument("mode", choices=list(LOOPS))
    group = sub.add_parser("measure")
    group.add_argument("mode", choices=list(LOOPS))
    group.add_argument("path", type=Path)
    group.add_argument("rest", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.op == "prepare":
        prepare(a.dataset, a.folder, a.data, a.manifest)
    elif a.op == "worker":
        worker(a.data, a.mode)
    else:
        paired.collect(a.path, a.mode, a.rest, settings(a.mode), ENGINES, audit)


if __name__ == "__main__":
    main()
