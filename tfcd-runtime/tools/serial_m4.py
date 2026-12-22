"""Exercise an unmodified TFCD brief encoder over the virtual AN386 UART."""

import argparse
import hashlib
import json
import os
import select
import struct
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import brief_reference
import numpy as np

from tfcd import brief
from tfcd.artifacts import digest, write
from tfcd.imu import HEADER
from tfcd.inlet import demo_data
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tfcd.serial.m4.v1"
START = (-1, 0, 255, 255)
READY = b"READY001"
STOP = b"FINISH01"
PREFIX = struct.Struct("<qQBBI8s")
DIAGNOSTIC = struct.Struct("<8sIIIII")
TIMEOUT = 15.0


def files():
    names = (
        "research/SERIAL_PROTOCOL.md",
        "tools/serial_m4.sh",
        "tools/serial_m4.py",
        "brief/m4/main.rs",
        "brief/m4/board.ld",
        "sensor/src/lib.rs",
        "edge/src/lib.rs",
        "edge/src/device.rs",
        "brief/src/lib.rs",
        "brief/src/device.rs",
        "tools/brief_reference.py",
        "tools/edge_reference.py",
        "src/tfcd/data/listen.bin",
    )
    return {name: digest(ROOT / name) for name in names}


def sections(exe):
    raw = exe.read_bytes()
    ensure(
        raw[:6] == b"\x7fELF\x01\x01" and struct.unpack_from("<H", raw, 18)[0] == 40,
        "need little endian ELF32 for ARM",
    )
    start = struct.unpack_from("<I", raw, 32)[0]
    width, count, names = struct.unpack_from("<HHH", raw, 46)
    ensure(width == 40 and 0 < names < count < 256 and start + 40 * count <= len(raw), "broken ELF table")
    data = [struct.unpack_from("<10I", raw, start + i * width) for i in range(count)]
    p, n = data[names][4:6]
    table = raw[p : p + n]
    output = {}
    for offset, kind, flags, addr, at, size, *_ in data:
        if flags & 2 and size:
            name = table[offset : table.index(0, offset)].decode("ascii")
            ensure(
                not flags & 1
                and name not in output
                and kind != 8
                and addr + size <= 4194304
                and at + size <= len(raw),
                "unaccounted writable or loadable bytes",
            )
            output[name] = [addr, size]
    ensure(
        output.get(".vectors") == [0, 68] and ".text" in output and ".sample" not in output,
        "wrong input or exception vectors",
    )
    return output


class Port:
    def __init__(self, process):
        self.send = process.stdin.fileno()
        self.receive = process.stdout.fileno()
        os.set_blocking(self.send, False)
        self.bytes = 0

    def put(self, data):
        stop = time.monotonic() + TIMEOUT
        while data:
            try:
                sent = os.write(self.send, data)
                ensure(sent > 0, "UART input closed")
                self.bytes += sent
                data = data[sent:]
            except BlockingIOError:
                if not select.select([], [self.send], [], max(0, stop - time.monotonic()))[1]:
                    raise TimeoutError("UART did not accept input") from None

    def take(self, n, timeout=TIMEOUT):
        stop = time.monotonic() + timeout
        data = bytearray()
        while len(data) < n:
            if not select.select([self.receive], [], [], max(0, stop - time.monotonic()))[0]:
                raise TimeoutError(f"delayed UART response, {len(data)} of {n}")
            piece = os.read(self.receive, n - len(data))
            ensure(piece, "UART ended")
            data.extend(piece)
        return bytes(data)

    def open(self, count, seed=START):
        self.put(PREFIX.pack(*seed, count, HEADER))
        ensure(self.take(8) == brief.MAGIC, "bad UART stream header")

    def record(self):
        tag = self.take(2)
        return tag + self.take(brief.length(int.from_bytes(tag, "little")) - 2)


@contextmanager
def virtual(firmware, log):
    args = [
        "qemu-system-arm",
        "-machine",
        "mps2-an386",
        "-display",
        "none",
        "-monitor",
        "none",
        "-nodefaults",
        "-nic",
        "none",
        "-chardev",
        "stdio,id=wire,mux=off,signal=off",
        "-serial",
        "chardev:wire",
        "-no-reboot",
        "-kernel",
        str(firmware),
    ]
    with (
        log.open("xb") as err,
        subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, bufsize=0
        ) as process,
    ):
        try:
            wire = Port(process)
            ensure(wire.take(8) == READY, "virtual device not ready")
            yield wire
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def diagnostic(data, n, code=0):
    marker, status, consumed, requests, memory, stack = DIAGNOSTIC.unpack(data)
    ensure(
        marker == b"TFCDARM1"
        and status == code
        and n == consumed
        and 0 < memory <= 160
        and 0 < stack < 16384,
        "wrong M4 diagnostic",
    )
    if status == 0:
        ensure(memory < stack and requests > 0, "empty M4 trial")
    return dict(input=consumed, requests=requests, device=memory, stack=stack, status=status)


def reference():
    data = demo_data()
    decoded = np.frombuffer(data, dtype=[("at", "<i8"), ("axes", "<i2", 9), ("flags", "<u2")])
    ensure(
        len(decoded) == 25600
        and np.array_equal(decoded["at"], np.arange(25600) * 40000000)
        and not decoded["flags"].any(),
        "unexpected fixture",
    )
    return brief_reference.generate(decoded["axes"].reshape(-1, 25, 3, 3), np.arange(1024), 0, START)


def trials():
    raw = demo_data()
    # A gap, a short final fragment, an empty recording and a restart
    # exercise the same receiver as the full offline source.
    first, seed, _ = reference()
    yield "recording", START, raw, first
    # One part of a recording can resume with the previous pulse states.
    partial = np.frombuffer(raw[:1400], dtype=[("at", "<i8"), ("axes", "<i2", 9), ("flags", "<u2")])
    _, at, _ = brief_reference.generate(partial["axes"].reshape(-1, 25, 3, 3), np.arange(2), 0, START)
    yield "resume", at, raw[1400:7000], None
    tail = bytearray(raw[1400:2800])
    tail[26:28] = b"\x01\x00"
    yield "gap", START, raw[:700] + tail, None
    yield "truncated", START, raw[: 28 * 33], None
    yield "empty", seed, b"", None


def broken():
    header = PREFIX.pack(*START, 0, HEADER)
    return {
        "header": (header[:-8] + b"invalid!", 4, b""),
        # 16 + tfcd_brief::device::Fault::Frame. A timestamp fault is 19.
        "flags": (PREFIX.pack(*START, 1, HEADER) + demo_data()[:26] + b"\x04\x00", 20, brief.MAGIC),
        "finish": (header + b"invalid!", 5, brief.MAGIC),
        "position": (struct.pack("<qQBB", 0, 0, 0, 0), 3, b""),
    }


def native(seed, data):
    return subprocess.check_output(
        [brief.executable(), ":".join(map(str, seed))], input=HEADER + data, timeout=10
    )


def run(dst):
    firmware = dst / "board.elf"
    (dst / "qemu.txt").write_bytes(subprocess.check_output(["qemu-system-arm", "--version"]))
    for key, seed, data, truth in trials():
        host = native(seed, data)
        ensure(truth is None or host == truth, "host reply differs")
        (dst / (key + ".host")).write_bytes(host)
        with virtual(firmware, dst / (key + ".log")) as link:
            link.open(len(data) // 28, seed)
            # Keep at most one complete second outstanding, regardless of the
            # pipe capacity. Enforce the timeout per exchange, not per dataset.
            message = bytearray(brief.MAGIC)
            for at in range(0, len(data), 700):
                block = data[at : at + 700]
                link.put(block)
                if len(block) == 700:
                    message.extend(link.record())
            ensure(len(message) == len(host) - 19, "unexpected length before finish")
            # A pause alone must not produce an end record.
            ensure(not select.select([link.receive], [], [], 0.1)[0], "premature end")
            link.put(STOP)
            message.extend(link.take(19 + DIAGNOSTIC.size))
        (dst / (key + ".out")).write_bytes(message)
        print("checked", key, len(message), flush=True)
    for key, (data, _, prefix) in broken().items():
        with virtual(firmware, dst / (key + ".log")) as link:
            link.put(data)
            message = link.take(len(prefix) + DIAGNOSTIC.size)
        (dst / (key + ".out")).write_bytes(message)


def inspect(dst):
    firmware = dst / "board.elf"
    parts = sections(firmware)
    checks = {}
    for key, _, data, truth in trials():
        wire = (dst / (key + ".out")).read_bytes()
        body = wire[: -DIAGNOSTIC.size]
        result = diagnostic(wire[-DIAGNOSTIC.size :], len(data) + PREFIX.size + len(STOP))
        ensure(
            body == (dst / (key + ".host")).read_bytes() and (truth is None or body == truth),
            "different UART bytes",
        )
        checks[key] = dict(
            **result,
            frames=len(data) // 28,
            transmitted=len(body),
            sha256=hashlib.sha256(body).hexdigest(),
            uart=hashlib.sha256(wire).hexdigest(),
        )
    for key, (data, status, prefix) in broken().items():
        result = (dst / (key + ".out")).read_bytes()
        ensure(result[: -DIAGNOSTIC.size] == prefix, "incorrect proof of failure")
        checks[key] = dict(
            **diagnostic(result[-DIAGNOSTIC.size :], len(data), status),
            uart=hashlib.sha256(result).hexdigest(),
        )
    expected, final, traffic = reference()
    return dict(
        schema=SCHEMA,
        files=files(),
        elf=digest(firmware),
        code=sum(n for _, n in parts.values()),
        sections=parts,
        checks=checks,
        traffic=traffic,
        final=list(final),
        transmitted=len(expected),
        qemu=(dst / "qemu.txt").read_text().splitlines()[0],
        rust=(dst / "compiler.txt").read_text().splitlines()[0],
    )


def audit(doc, dst=None):
    expected, final, traffic = reference()
    checks = doc["checks"]
    ensure(
        doc["schema"] == SCHEMA
        and doc["files"] == files()
        and doc["final"] == list(final)
        and doc["traffic"] == traffic
        and doc["transmitted"] == len(expected) == checks["recording"]["transmitted"]
        and checks["recording"]["sha256"] == hashlib.sha256(expected).hexdigest()
        and doc["sections"][".vectors"] == [0, 68]
        and doc["code"] == sum(n for _, n in doc["sections"].values())
        and ".sample" not in doc["sections"]
        and set(checks) == ({k for k, *_ in trials()} | set(broken())),
        "different board experiment",
    )
    for name, _, data, _ in trials():
        result = checks[name]
        ensure(
            result["status"] == 0
            and result["input"] == len(data) + 38
            and result["requests"] > 0
            and 0 < result["device"] < result["stack"] < 16384
            and result["frames"] * 28 == len(data)
            and result["transmitted"] >= 27,
            "wrong UART trial",
        )
    for name, (data, code, _) in broken().items():
        ensure(
            checks[name]["status"] == code and checks[name]["input"] == len(data),
            "invalid UART not stopped",
        )
    if dst is not None:
        ensure(
            doc == inspect(dst) == json.loads((dst / "report.json").read_bytes()),
            "different virtual serial archive",
        )


def agree(first, second):
    def stable(d):
        return {
            **d,
            "checks": {
                k: {a: b for a, b in v.items() if a not in ("requests", "uart")}
                for k, v in d["checks"].items()
            },
        }

    ensure(stable(first) == stable(second), "device build or serial data changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    path = args.build / "report.json"
    if not args.audit:
        ensure(not path.exists(), "new build required")
        run(args.build)
        write(path, inspect(args.build))
    doc = json.loads(path.read_bytes())
    audit(doc, args.build)
    if args.compare:
        agree(json.loads(args.compare.read_bytes()), doc)
    print("serial", doc["code"], doc["checks"]["recording"], doc["traffic"])
