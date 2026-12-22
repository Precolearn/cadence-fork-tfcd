"""Local DAVIS 2016 replay. Node sees only seed box, frame count and pixels."""

import argparse
import hashlib
import io
import json
import math
import re
import statistics
import struct
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "tools" / "vision_replay.mjs"
FILES = (
    "tools/vision_eval.py",
    "tools/vision_replay.mjs",
    "src/tfcd/lab_ui/tracker.js",
    "research/VISION_PROTOCOL.md",
)
SEAL = ROOT / "research" / "vision-seal.json"
SKIP = set(
    [
        "dog-agility",
        "breakdance",
        "drift-chicane",
        "drift-turn",
        "drift-straight",
        "motocross-bumps",
        "motocross-jump",
        "parkour",
    ]
)
MODES = ("still", "fixed", "online")
W, H = 160, 90
COUNTS = {"train": (27, 1930), "val": (15, 1050)}


def source():
    return {k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in FILES}


def dump(v):
    return (
        json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(dump(data))


def box(mask):
    w, h = mask.size
    extent = mask.getbbox()
    if not extent:
        return None
    x, y, r, b = extent
    return [(x + r) * W / (2 * w), (y + b) * H / (2 * h), (r - x) * W / w, (b - y) * H / h]


def edges(rect):
    x, y, w, h = rect
    if not (0 <= x < W and 0 <= y < H and 0 < w <= W and 0 < h <= H):
        raise ValueError("invalid centre or size")
    return (max(0, x - w / 2), max(0, y - h / 2), min(W, x + w / 2), min(H, y + h / 2))


def overlap(a, b):
    x, y, r, d = edges(a)
    xx, yy, rr, dd = edges(b)
    s = max(0, min(r, rr) - max(x, xx)) * max(0, min(d, dd) - max(y, yy))
    return s / ((r - x) * (d - y) + (rr - xx) * (dd - yy) - s)


def clips(z, split):
    groups = {}
    for line in z.read("DAVIS/ImageSets/480p/" + split + ".txt").decode().splitlines():
        jpg, mask = line.split()
        seq = jpg.split("/")[3]
        if seq not in SKIP:
            rows = groups.setdefault(seq, [])
            key = f"/480p/{seq}/{len(rows):05d}"
            if (
                not re.fullmatch("[a-z-]+", seq)
                or jpg != "/JPEGImages" + key + ".jpg"
                or mask != "/Annotations" + key + ".png"
            ):
                raise ValueError("unexpected order")
            rows.append(("DAVIS" + jpg, "DAVIS" + mask))
    if (len(groups), sum(map(len, groups.values()))) != COUNTS[split]:
        raise ValueError("wrong split")
    return groups


def replay(z, rows):
    from PIL import Image

    readings = {}

    def read(name):
        data = z.read(name)
        readings[name] = hashlib.sha256(data).hexdigest()
        return Image.open(io.BytesIO(data))

    def mask(file):
        source = read(file)
        if source.mode == "LA" and source.getchannel("A").getextrema() == (255, 255):
            source = source.getchannel("L")
        if source.mode not in ("L", "1", "P"):
            raise ValueError(source.mode)
        return (
            source.convert("L")
            if source.mode != "P"
            else Image.frombytes("L", source.size, source.tobytes())
        )

    initial = mask(rows[0][1])
    seed = box(initial)
    if not seed:
        raise ValueError("empty first frame")
    stream = bytearray(struct.pack("<I4d", len(rows), *seed))
    for file, _ in rows:
        im = read(file)
        if im.size != initial.size or im.mode != "RGB":
            raise ValueError("frames must be same sized RGB")
        stream.extend(im.resize((W, H), Image.Resampling.BOX).convert("RGBA").tobytes())
    command = ["node", "--experimental-default-type=module", str(DRIVER)]
    predictions = json.loads(
        subprocess.run(
            command, input=stream, capture_output=False, stdout=subprocess.PIPE, check=True, timeout=60
        ).stdout
    )
    if len(predictions) != len(rows) - 1:
        raise ValueError("wrong number of predictions")
    # Only after the process exits do we read any test masks.
    grade = []
    times = []
    for (_, file), pairs in zip(rows[1:], predictions, strict=True):
        truth = mask(file)
        if truth.size != initial.size:
            raise ValueError("mask dimensions changed")
        times.append([v[2] for v in pairs])
        items = []
        for proposal, tries, _, pixels, compared in [(seed, 0, 0, 0, 0), *pairs]:
            on = False
            if proposal:
                edges(proposal)
                x, y = proposal[:2]
                on = bool(truth.getpixel((int(x * truth.width / W), int(y * truth.height / H))))
            items.append([proposal, tries, on, pixels, compared])
        grade.append([box(truth), *items])
    return dict(
        readings=hashlib.sha256(dump(readings).encode()).hexdigest(),
        seed=seed,
        input=hashlib.sha256(stream).hexdigest(),
        frames=grade,
    ), times


def score(seq):
    results = {}
    for j, method in enumerate(MODES, 1):
        c = Counter(
            dict.fromkeys(
                (
                    "visible",
                    "missing",
                    "quiet",
                    "hit",
                    "near",
                    "foreground",
                    "wrong",
                    "false_alarm",
                    "tries",
                    "pixels",
                    "compared",
                    "unchanged",
                ),
                0,
            )
        )
        ious = []
        for row in seq["frames"]:
            if len(row) != 4:
                raise ValueError("missing mode")
            truth = row[0]
            pred, tries, on, pixels, compared = row[j]
            if (
                (j == 1 and (pred != seq["seed"] or tries))
                or type(tries) is not int
                or tries < 0
                or type(on) is not bool
                or type(pixels) is not int
                or not 0 <= pixels <= W * H
                or type(compared) is not int
                or not 0 <= compared <= 121 * tries
                or (tries == 0 and (pixels or pred is None))
                or (tries > 0 and (not pixels or compared < 121))
            ):
                raise ValueError("malformed proposal")
            if pred is not None:
                edges(pred)
            elif on:
                raise ValueError("phantom hit")
            c["tries"] += tries
            c["pixels"] += pixels
            c["compared"] += compared
            c["unchanged"] += int(j != 1 and tries == 0)
            if truth is None:
                c["missing"] += 1
                c["false_alarm"] += int(pred is not None)
                continue
            edges(truth)
            c["visible"] += 1
            iou = 0 if pred is None else overlap(pred, truth)
            ious.append(iou)
            if pred is None:
                c["quiet"] += 1
                continue
            c["hit" if iou >= 0.50 else "wrong"] += 1
            c["foreground"] += int(on)
            c["near"] += int(math.dist(pred[:2], truth[:2]) <= 0.05 * math.hypot(W, H))
        results[method] = {**c, "iou_sum": round(math.fsum(ious), 9)}
    return results


def total(by_seq, method):
    rows = [v[method] for v in by_seq.values()]
    sums = {k: sum(r[k] for r in rows) for k in rows[0] if k != "iou_sum"}
    ratios = [row["hit"] / row["visible"] for row in rows]
    return {
        **sums,
        "iou": round(math.fsum(r["iou_sum"] for r in rows) / sums["visible"], 7),
        "macro_hit": round(statistics.mean(ratios), 7),
        "macro_iou": round(statistics.mean(row["iou_sum"] / row["visible"] for row in rows), 7),
    }


def summary(split, raw):
    tables = {k: score(r) for k, r in sorted(raw.items())}
    n, m = COUNTS[split]
    if len(tables) != n or sum(len(seq["frames"]) for seq in raw.values()) != m - n:
        raise ValueError("missing records")
    return dict(
        split=split,
        physical_authority=False,
        sources=source(),
        trace_sha256=hashlib.sha256(dump(raw).encode()).hexdigest(),
        totals={k: total(tables, k) for k in MODES},
        sequences=tables,
    )


def audit(report, split, raw=None):
    if report["sources"] != source() or json.loads(SEAL.read_bytes()) != source():
        raise ValueError("changed vision source or protocol")
    if report["split"] != split or report["physical_authority"] is not False:
        raise ValueError("invalid study")
    rows = report["sequences"]
    n, m = COUNTS[split]
    expect = {k: total(rows, k) for k in MODES}
    if report["totals"] != expect or len(rows) != n:
        raise ValueError("wrong totals")
    for v in expect.values():
        if v["visible"] + v["missing"] != m - n or v["hit"] + v["wrong"] + v["quiet"] != v["visible"]:
            raise ValueError("denominator")
    if raw:
        frames = json.loads((raw / "trace.json").read_bytes())
        if summary(split, frames) != report:
            raise ValueError("frame scores changed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("split", choices=list(COUNTS))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if (args.split == "val" or SEAL.exists()) and json.loads(SEAL.read_bytes()) != source():
        raise ValueError("source must be frozen")
    args.output.mkdir()
    frames = {}
    times = {}
    with zipfile.ZipFile(args.dataset) as z:
        for key, rows in clips(z, args.split).items():
            frames[key], times[key] = replay(z, rows)
            tally = score(frames[key])
            print(
                key,
                len(rows) - 1,
                *[v["hit"] for v in tally.values()],
                tally["online"]["quiet"],
                flush=True,
            )
    result = summary(args.split, frames)
    write(args.output / "trace.json", frames)
    write(args.output / "report.json", result)
    write(args.output / "time-ns.json", times)
    print(result["totals"])


if __name__ == "__main__":
    main()
