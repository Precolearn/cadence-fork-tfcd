"""Run a local no_std virtual M4 with fixed public data and compare its serial output.

No semi-hosting, networking, attached block device, or physical board. The
harness owns the QEMU process and collects a fixed number of UART bytes.
"""

import argparse
import hashlib
import json
import os
import select
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
from edge_reference import generate

from tfcd.artifacts import digest, write
from tfcd.edge import executable
from tfcd.imu import HEADER
from tfcd.inlet import demo_data
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "tfcd.edge.m4.v1"
TRAILER = struct.Struct("<8sIIII")


def parts():
    names = (
        "edge/m4/main.rs",
        "edge/m4/board.ld",
        "sensor/src/lib.rs",
        "edge/src/lib.rs",
        "edge/src/device.rs",
        "tools/edge_m4.sh",
        "tools/edge_m4.py",
        "tools/edge_reference.py",
        "src/tfcd/data/listen.bin",
    )
    return {k: digest(ROOT / k) for k in names}


def independent():
    raw = demo_data()
    block = np.frombuffer(raw, dtype=[("at", "<i8"), ("axes", "<i2", 9), ("flags", "<u2")])
    ensure(
        (block["flags"] == 0).all() and np.array_equal(block["at"], np.arange(len(block)) * 40_000_000),
        "wrong sample timeline",
    )
    return generate(block["axes"].reshape(-1, 25, 3, 3), np.arange(1024), 0, (-1, 0, 255, 255))


def section_sizes(exe):
    # Query the section table in the ELF itself. All loadable bytes outside
    # .sample are reported separately from the embedded public trace.
    e = exe.read_bytes()
    ensure(
        e[:6] == b"\x7fELF\x01\x01" and struct.unpack_from("<H", e, 18)[0] == 40,
        "not ELF32 little-endian ARM",
    )
    offset = struct.unpack_from("<I", e, 32)[0]
    width, count, strings = struct.unpack_from("<HHH", e, 46)
    ensure(
        width == 40 and 0 < strings < count < 256 and offset + width * count <= len(e),
        "invalid ELF header",
    )
    rows = [struct.unpack_from("<10I", e, offset + width * i) for i in range(count)]
    pos, size = rows[strings][4:6]
    table = e[pos : pos + size]
    result = {}
    for at, kind, flags, addr, start, n, *_ in rows:
        if not flags & 2 or n == 0:
            continue
        name = table[at : table.index(0, at)].decode("ascii")
        ensure(
            name not in result and addr + n <= 4 * 1024**2 and kind != 8 and start + n <= len(e),
            "unexpected static storage",
        )
        result[name] = [addr, n]
        if name == ".sample":
            ensure(e[start : start + n] == demo_data(), "sample bytes changed")
    ensure(
        result[".vectors"] == [0, 64] and result[".sample"][1] == 716800 and ".text" in result,
        "missing firmware section",
    )
    return result


def emulate(board, size, dst):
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
        "-serial",
        "stdio",
        "-no-reboot",
        "-kernel",
        str(board),
    ]
    limit = time.monotonic() + 45
    data = bytearray()
    with (
        (dst / "diagnostic.txt").open("xb") as err,
        subprocess.Popen(args, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL) as p,
    ):
        try:
            while len(data) < size:
                if not select.select([p.stdout], [], [], max(0, limit - time.monotonic()))[0]:
                    raise TimeoutError(("M4 UART stalled", len(data), bytes(data[-32:])))
                block = os.read(p.stdout.fileno(), 8192)
                if not block:
                    raise RuntimeError(("QEMU ended before trailer", len(data)))
                data.extend(block)
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
            (dst / "uart.bin").write_bytes(data)
    ensure(len(data) == size, "unexpected data after the trailer")
    return bytes(data)


def inspect(dst):
    fw = dst / "board.elf"
    sections = section_sizes(fw)
    code = sum(value[1] for k, value in sections.items() if k != ".sample")
    raw = (dst / "uart.bin").read_bytes()
    data = raw[: -TRAILER.size]
    ident, ok, depth, storage, source = TRAILER.unpack_from(raw, len(data))
    ensure(
        ident == b"TFCDEND1"
        and ok == 0
        and 0 < storage <= 384
        and storage < depth < 16384
        and source == len(demo_data()),
        "bad target diagnostics",
    )
    expected, final, traffic = independent()
    ensure(
        data == expected == (dst / "host.bin").read_bytes(), "target, host or independent decoder differs"
    )
    return dict(
        schema=SCHEMA,
        files=parts(),
        sections=sections,
        code=code,
        position=list(final),
        traffic=traffic,
        transmitted=len(data),
        digest=hashlib.sha256(data).hexdigest(),
        stack=depth,
        encoder=storage,
        input=source,
        elf=digest(fw),
        serial=digest(dst / "uart.bin"),
        qemu=(dst / "qemu.txt").read_text().splitlines()[0],
        compiler=(dst / "compiler.txt").read_text().splitlines()[0],
    )


def audit(report, dst=None):
    expected, final, stats = independent()
    ensure(
        report["schema"] == SCHEMA
        and report["files"] == parts()
        and report["position"] == list(final)
        and report["traffic"] == stats
        and report["input"] == len(demo_data())
        and report["transmitted"] == len(expected)
        and report["digest"] == hashlib.sha256(expected).hexdigest()
        and report["sections"][".sample"][1] == report["input"]
        and report["sections"][".vectors"] == [0, 64]
        and report["code"] == sum(n for k, (_, n) in report["sections"].items() if k != ".sample")
        and 0 < report["encoder"] <= 384
        and report["encoder"] < report["stack"] < 16384,
        "inconsistent M4 evidence",
    )
    if dst is not None:
        ensure(
            inspect(dst) == report == json.loads((dst / "report.json").read_bytes()),
            "different M4 archive",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    root = args.build
    if args.audit:
        audit(json.loads((root / "report.json").read_bytes()), root)
    else:
        q = subprocess.check_output(["qemu-system-arm", "--version"])
        (root / "qemu.txt").write_bytes(q)
        result = subprocess.check_output([executable()], input=HEADER + demo_data())
        (root / "host.bin").write_bytes(result)
        emulate(root / "board.elf", len(result) + TRAILER.size, root)
        report = inspect(root)
        audit(report)
        write(root / "report.json", report)
        print({k: v for k, v in report.items() if k not in ("files", "traffic")})
