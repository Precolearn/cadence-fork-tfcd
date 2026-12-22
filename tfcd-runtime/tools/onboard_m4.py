"""Check two versions of bounded on-device prediction on the emulated AN386."""

import argparse
import hashlib
import io
import json
import random
import struct
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import serial_m4 as uart

from tfcd import brief, onboard
from tfcd.artifacts import digest, write
from tfcd.imu import HEADER
from tfcd.trace import ensure

SCHEMA = "tfcd.onboard.m4.v1"
MODES = ("normal", "probe")
COUNTS = (
    "events",
    "starts",
    "scored",
    "common",
    "parent",
    "chosen",
    "switched",
    "gain",
    "loss",
    "active",
    "correct_band",
    "overall_band",
    "short",
    "added",
    "replaced",
    "enabled",
    "disabled",
    "removed",
    "peak",
)


def files():
    paths = (
        "research/ONBOARD_PROTOCOL.md",
        "brief/onboard/lib.rs",
        "brief/onboard/model.rs",
        "brief/onboard/feed.rs",
        "brief/onboard/feed.c",
        "src/tfcd/onboard.py",
        "tools/onboard_m4.sh",
        "tools/onboard_native.sh",
        "tools/onboard_m4.py",
        "tools/replay_onboard.sh",
        "tests/test_onboard.py",
    )
    return {**uart.files(), **{p: digest(uart.ROOT / p) for p in paths}}


def decode(packet, seed):
    """Score the last forecast only when the next event really arrived."""
    start = onboard.position(":".join(map(str, seed)))
    old = None
    counts = Counter(dict.fromkeys(COUNTS, 0))
    restored = bytearray(brief.MAGIC)
    actions = []
    previous = block_id = 0
    sizes = {}
    for block in onboard.decode(io.BytesIO(packet), start):
        restored.extend(block.payload)
        point = block.frames if not block.terminal else -1
        length = packet[8 + block_id]
        ensure(length > 0 and point not in sizes, "repeated output at one time")
        sizes[point] = length
        block_id += length
        actions.extend([point] * block.seconds)
        v = block.forecast
        if not v:
            continue
        ensure(v.second > previous and v.choice != v.mask and v.occupied <= 8, "impossible prediction")
        previous = v.second
        counts["events"] += 1
        counts["peak"] = max(counts["peak"], v.occupied)
        if v.operation != "unchanged":
            counts[v.operation] += 1
        if v.first:
            counts["starts"] += 1
        else:
            ensure(old is not None and v.mask != old.mask, "lacking previous prediction")
            counts["scored"] += 1
            counts["chosen"] += int(old.choice == v.mask)
            counts["parent"] += int(old.parent == v.mask)
            counts["common"] += int(old.frequent == v.mask)
            counts["active"] += int(old.enabled)
            counts["switched"] += int(old.parent != old.choice)
            counts["gain"] += int(old.parent != v.mask and old.choice == v.mask)
            counts["loss"] += int(old.parent == v.mask and old.choice != v.mask)
            distance = v.second - old.second
            band = 0 if distance == 2 else 1 if distance <= 4 else 2 if distance <= 8 else 3
            counts["correct_band"] += int(old.band == band)
            counts["overall_band"] += int(old.usual == band)
            counts["short"] += int(distance == 2)
        old = v
    check(counts)
    ensure(block_id + 8 == len(packet) and -1 in sizes, "unaccounted bytes")
    return bytes(restored), actions, sizes, dict(counts)


def check(c):
    ensure(
        set(c) == set(COUNTS)
        and all(type(x) is int and x >= 0 for x in c.values())
        and c["peak"] <= 8
        and c["events"] == c["starts"] + c["scored"]
        and c["gain"] + c["loss"] <= c["switched"] <= c["active"] <= c["scored"]
        and c["chosen"] == c["parent"] + c["gain"] - c["loss"]
        and c["added"] + c["replaced"] + c["enabled"] + c["disabled"] + c["removed"] <= c["scored"]
        and c["peak"] <= c["added"]
        and c["disabled"] <= c["enabled"]
        and all(
            c[k] <= c["scored"]
            for k in ("parent", "chosen", "common", "correct_band", "overall_band", "short")
        ),
        "invalid branch scores",
    )


def total(rows):
    return {k: (max if k == "peak" else sum)(r[k] for r in rows) for k in COUNTS}


def artificial():
    yield "repeat", [0, 1, 2, 1] * 48
    yield "reverse", [0, 1, 2, 1] * 32 + [0, 1, 0, 2, 1, 2] * 16
    rng = random.Random(10380)
    choices = [0]
    for _ in range(191):
        y = rng.randrange(7)
        choices.append(y + int(y >= choices[-1]))
    yield "shuffle", choices


def waves(order):
    data = bytearray()
    tick = 0
    for m in order:
        for _ in range(2):
            for j in range(25):
                axes = [0] * 9
                for site in range(3):
                    if m >> site & 1:
                        axes[site * 3] = 256 if j % 2 else -256
                data.extend(struct.pack("<q9hH", tick, *axes, 0))
                tick += 40000000
    return bytes(data)


def trials():
    yield from uart.trials()
    for key, order in artificial():
        yield key, uart.START, waves(order), None
    jitter = bytearray()
    for j in range(25 * 12 + 19):
        jitter.extend(struct.pack("<q9hH", j * 33000000, *([0] * 9), 0))
    yield "irregular", uart.START, bytes(jitter), None
    partial = waves([1, 0, 3])[: 28 * 129]
    skipped = bytearray(partial)
    skipped[28 * 34 + 26] = 1
    skipped[28 * 40 + 26] = 1
    yield "fragments", uart.START, bytes(skipped), None


def diagnostic(raw, n, code=0):
    tag, status, used, requests, memory, depth = uart.DIAGNOSTIC.unpack(raw)
    ensure(
        tag == b"TFCDARM1"
        and status == code
        and used == n
        and 0 < memory <= 544
        and 0 < depth < 16384
        and (code != 0 or (memory < depth and requests > 0)),
        "invalid virtual board",
    )
    return dict(status=status, input=used, requests=requests, device=memory, stack=depth)


def start(link, mode, seed, frames):
    link.put(uart.PREFIX.pack(*seed, frames, HEADER))
    magic = onboard.PROBE if mode == "probe" else onboard.MAGIC
    ensure(mode in MODES and link.take(8) == magic, "wrong firmware")


def receive(link):
    lead = link.take(1)
    if lead == b"\0":
        return lead
    ensure(8 <= lead[0] <= onboard.MAX_PACKET, "wrong size from board")
    return lead + link.take(lead[0] - 1)


def normal(link, data):
    """Drain the return pipe concurrently. Never predict a release time."""

    def read():
        packet = bytearray(onboard.MAGIC)
        for _ in range(len(data) // 28 + 1):
            record = receive(link)
            ensure(record[0] != 0, "unexpected acknowledgement")
            packet.extend(record)
            if record[1] & 128:
                return bytes(packet)
        raise ValueError("missing end")

    with ThreadPoolExecutor(max_workers=1) as worker:
        ready = worker.submit(read)
        for i in range(0, len(data), 2800):
            link.put(data[i : i + 2800])
        link.put(uart.STOP)
        return ready.result(timeout=20)


def stream(firmware, log, seed, data, mode):
    frames = len(data) // 28
    with uart.virtual(firmware, log) as link:
        start(link, mode, seed, frames)
        if mode == "normal":
            wire = normal(link, data)
        else:
            collected = bytearray(onboard.PROBE)
            for i in range(0, len(data) + 1, 28):
                link.put(data[i : i + 28] if i < len(data) else uart.STOP)
                item = receive(link)
                ensure(
                    (i == len(data)) == (len(item) > 1 and bool(item[1] & 128)), "incorrect end position"
                )
                collected.extend(item)
            wire = bytes(collected)
        diag = link.take(uart.DIAGNOSTIC.size)
        diagnostic(diag, len(data) + 38)
        return wire + diag


def clean(wire, mode, frames):
    if mode == "normal":
        ensure(wire[:8] == onboard.MAGIC, "bad capture")
        return wire
    ensure(mode == "probe" and wire[:8] == onboard.PROBE, "wrong instrumented file")
    out = bytearray(onboard.MAGIC)
    offset = 8
    for i in range(frames + 1):
        ensure(offset < len(wire), "missing acknowledgement")
        size = wire[offset]
        if size:
            ensure(8 <= size <= onboard.MAX_PACKET and offset + size <= len(wire), "bad diagnostic size")
            block = wire[offset : offset + size]
            ensure(bool(block[1] & 128) == (i == frames), "wrong end position")
            out.extend(block)
        else:
            ensure(i < frames, "missing end record")
        offset += size or 1
    ensure(offset == len(wire), "extra acknowledgements")
    return bytes(out)


def diagnostics(packet, sizes, frames):
    # Build the expected capture on the exact source frames, not just a count.
    raw = bytearray(onboard.PROBE)
    pos = 8
    for i in range(1, frames + 1):
        if n := sizes.get(i, 0):
            raw.extend(packet[pos : pos + n])
            pos += n
        else:
            raw.append(0)
    ensure(pos + sizes[-1] == len(packet), "wrong emission positions")
    raw.extend(packet[pos:])
    return bytes(raw)


def run(dst, native):
    firmware = dst / "board.elf"
    mode = (dst / "mode.txt").read_text().strip()
    (dst / "qemu.txt").write_bytes(subprocess.check_output(["qemu-system-arm", "--version"]))
    for key, seed, data, truth in trials():
        host = uart.native(seed, data)
        ensure(truth is None or truth == host, "different raw reference")
        command = [native, ":".join(map(str, seed))]
        packet = subprocess.check_output(command, input=HEADER + data, timeout=30)
        restored, _, _, _ = decode(packet, seed)
        ensure(restored == host, "native restore failed")
        (dst / (key + ".host")).write_bytes(host)
        (dst / (key + ".native")).write_bytes(packet)
        reply = stream(firmware, dst / (key + ".log"), seed, data, mode)
        (dst / (key + ".out")).write_bytes(reply)
        ensure(clean(reply[: -uart.DIAGNOSTIC.size], mode, len(data) // 28) == packet, "onboard mismatch")
        print(key, len(packet), flush=True)
    for name, (data, _, prefix) in uart.broken().items():
        with uart.virtual(firmware, dst / (name + ".log")) as link:
            link.put(data)
            msg = link.take(len(prefix) + uart.DIAGNOSTIC.size)
        (dst / (name + ".out")).write_bytes(msg)


def inspect(dst):
    target = dst / "board.elf"
    parts = uart.sections(target)
    mode = (dst / "mode.txt").read_text().strip()
    checks = {}
    for key, seed, data, truth in trials():
        wire = (dst / (key + ".out")).read_bytes()
        frames = len(data) // 28
        raw = wire[: -uart.DIAGNOSTIC.size]
        result = diagnostic(wire[-uart.DIAGNOSTIC.size :], len(data) + 38)
        packet = clean(raw, mode, frames)
        restored, actions, sizes, score = decode(packet, seed)
        ensure(
            packet == (dst / (key + ".native")).read_bytes()
            and restored == (dst / (key + ".host")).read_bytes()
            and (truth is None or restored == truth)
            and (mode == "normal" or diagnostics(packet, sizes, frames) == raw),
            "different stream",
        )
        checks[key] = dict(
            **result,
            frames=frames,
            seconds=len(actions),
            blocks=len(sizes),
            extra=len(raw) - len(packet),
            transmitted=len(packet),
            original=len(restored),
            score=score,
            sha256=hashlib.sha256(packet).hexdigest(),
            reference=hashlib.sha256(restored).hexdigest(),
            uart=hashlib.sha256(wire).hexdigest(),
        )
    for k, (data, status, prefix) in uart.broken().items():
        wire = (dst / (k + ".out")).read_bytes()
        header = (onboard.PROBE if mode == "probe" else onboard.MAGIC) if prefix else b""
        ensure(wire[: -uart.DIAGNOSTIC.size] == header, "incorrect malformed response")
        checks[k] = dict(
            **diagnostic(wire[-uart.DIAGNOSTIC.size :], len(data), status),
            uart=hashlib.sha256(wire).hexdigest(),
        )
    return dict(
        schema=SCHEMA,
        files=files(),
        mode=mode,
        elf=digest(target),
        sections=parts,
        code=sum(n for _, n in parts.values()),
        checks=checks,
        qemu=(dst / "qemu.txt").read_text().splitlines()[0],
        rust=(dst / "compiler.txt").read_text().splitlines()[0],
    )


def audit(doc, dst=None):
    t = doc["checks"]
    names = {k for k, *_ in trials()}
    ensure(
        doc["schema"] == SCHEMA
        and doc["files"] == files()
        and doc["mode"] in MODES
        and doc["code"] == sum(n for _, n in doc["sections"].values())
        and doc["sections"][".vectors"] == [0, 68]
        and ".sample" not in doc["sections"]
        and set(t) == names | set(uart.broken()),
        "different onboard trial",
    )
    for k, _, data, truth in trials():
        c = t[k]
        check(c["score"])
        ensure(
            c["status"] == 0
            and c["input"] == len(data) + 38
            and c["frames"] * 28 == len(data)
            and c["requests"] > 0
            and 0 < c["device"] < c["stack"] < 16384
            and c["device"] <= 544
            and c["score"]["events"] <= c["seconds"] <= c["frames"] // 25
            and 1 <= c["blocks"] <= c["seconds"] + 1
            and c["transmitted"] >= 29
            and c["extra"] == (c["frames"] + 1 - c["blocks"] if doc["mode"] == "probe" else 0)
            and (truth is None or c["reference"] == hashlib.sha256(truth).hexdigest()),
            "bad onboard response",
        )
    for k, order in artificial():
        ensure(t[k]["score"]["scored"] == len(order) - 1, "lost test events")
    for name, (data, status, _) in uart.broken().items():
        ensure(t[name]["status"] == status and t[name]["input"] == len(data), "wrong malformed status")
    if dst:
        ensure(
            doc == inspect(dst) == json.loads((dst / "report.json").read_bytes()), "altered onboard tests"
        )


def agree(a, b):
    if a["mode"] == b["mode"]:
        uart.agree(a, b)
    else:

        def relevant(doc):
            return {
                k: {u: v for u, v in c.items() if u not in ("requests", "uart", "extra", "stack")}
                for k, c in doc["checks"].items()
            }

        ensure(
            a["rust"] == b["rust"] and a["qemu"] == b["qemu"] and relevant(a) == relevant(b),
            "instrument altered results",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    path = args.build / "report.json"
    if args.native:
        ensure(not path.exists(), "use a new directory")
        run(args.build, args.native)
        write(path, inspect(args.build))
    result = json.loads(path.read_bytes())
    audit(result, args.build)
    if args.compare:
        agree(json.loads(args.compare.read_bytes()), result)
    print(result["mode"], result["code"], result["checks"]["recording"]["score"])
