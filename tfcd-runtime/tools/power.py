"""Drive an isolated ext4 guest with no network, host mount, privilege change or physical disk."""

import contextlib
import json
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

from tfcd.journal import MAX_PAYLOAD, MAX_RECORD, Record

TOOLS = Path(__file__).resolve().parent
PHASES = ("partial", "written", "file_sync", "rename", "directory_sync")


def build(root):
    tree = root / "tree"

    def copy(src, dst):
        target = tree / str(dst).lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, target)

    for name in ("disk", "proc", "dev", "sys", "tmp"):
        (tree / name).mkdir(parents=True)
    copy(shutil.which("busybox"), "bin/busybox")
    py = Path(sys.executable).resolve()
    copy(py, "usr/bin/python3")
    std = Path(sysconfig.get_path("stdlib"))
    dest = tree / ("usr/lib/" + std.name)
    shutil.copytree(
        std,
        dest,
        ignore=shutil.ignore_patterns(
            "site-packages",
            "dist-packages",
            "__pycache__",
            "test",
            "tests",
            "tkinter",
            "idlelib",
            "ensurepip",
            "venv",
        ),
    )
    libs = set()
    for binary in (py, tree / "bin/busybox", *dest.glob("lib-dynload/*.so")):
        output = subprocess.run(["ldd", binary], capture_output=True, text=True).stdout
        libs.update(re.findall(r"(/[^\s]+) \(0x", output))
    for lib in libs:
        copy(lib, lib)
    copy(TOOLS / "reset_guest.py", "guest.py")
    copy(TOOLS.parent / "src/tfcd/journal.py", "journal.py")
    init = tree / "init"
    init.write_text("""#!/bin/busybox sh
set -eu
/bin/busybox mount -t proc proc /proc
/bin/busybox mount -t sysfs sys /sys
/bin/busybox mount -t devtmpfs devtmpfs /dev
/bin/busybox mount -t ext4 /dev/vda /disk
export PYTHONHOME=/usr PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 -S -u /guest.py
""")
    init.chmod(0o755)
    with (root / "ramfs").open("xb") as out:
        names = b"".join(os.fsencode(str(p.relative_to(tree))) + b"\0" for p in tree.rglob("*"))
        subprocess.run(
            ["cpio", "--null", "-o", "--quiet", "-H", "newc"],
            cwd=tree,
            input=names,
            stdout=out,
            check=True,
        )
    for name, size in (("volume", 32 << 20), ("mailbox", 2 << 20)):
        with (root / name).open("xb") as f:
            f.truncate(size)
    subprocess.run(
        ["mkfs.ext4", "-q", "-E", "lazy_itable_init=0,lazy_journal_init=0", root / "volume"], check=True
    )


class VM:
    def __init__(self, root, kernel):
        self.root = root
        cmd = [
            "qemu-system-x86_64",
            "-nodefaults",
            "-no-user-config",
            "-machine",
            "pc,accel=tcg",
            "-m",
            "512M",
            "-display",
            "none",
            "-nic",
            "none",
            "-serial",
            "stdio",
            "-qmp",
            f"unix:{root}/qmp,server=on,wait=off",
            "-kernel",
            str(kernel),
            "-initrd",
            str(root / "ramfs"),
            "-append",
            "console=ttyS0 quiet loglevel=3 panic=0 nosmp mitigations=auto tfcd_disposable=1",
        ]
        if os.getenv("QEMU_FIRMWARE"):
            cmd += ["-L", os.environ["QEMU_FIRMWARE"], "-bios", os.environ["QEMU_BIOS"]]
        for name in ("volume", "mailbox"):
            cmd += ["-drive", f"file={root / name},if=virtio,format=raw,cache=none"]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0
        )
        self.offset = b""
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(20)

    def connect(self):
        for _ in range(500):
            if (self.root / "qmp").exists() or self.proc.poll() is not None:
                break
            time.sleep(0.01)
        if self.proc.poll() is not None:
            raise RuntimeError(self.proc.stdout.read())
        self.sock.connect(str(self.root / "qmp"))
        self.qmp = self.sock.makefile("rwb", buffering=0)
        version = json.loads(self.qmp.readline())["QMP"]["version"]["qemu"]
        self.version = ".".join(str(version[k]) for k in ("major", "minor", "micro"))
        self.command("qmp_capabilities")
        self.current = self.receive()
        if self.current != Record(0, 0, 0, bytes(32), b""):
            raise RuntimeError("nonempty guest")

    def command(self, name):
        self.qmp.write(json.dumps(dict(execute=name)).encode() + b"\n")
        while True:
            r = json.loads(self.qmp.readline())
            if "return" in r:
                return
            if "error" in r:
                raise RuntimeError(r)

    def marker(self):
        end = time.monotonic() + 120
        history = []
        while True:
            if b"\n" not in self.offset:
                ready = select.select([self.proc.stdout], [], [], max(0, end - time.monotonic()))[0]
                data = self.proc.stdout.read(4096) if ready else b""
                if not data:
                    raise RuntimeError(("guest stalled", history[-24:], self.offset))
                self.offset += data
                continue
            line, self.offset = self.offset.split(b"\n", 1)
            line = line.decode(errors="replace").strip()
            if "TFCD " in line:
                return line.split("TFCD ", 1)[-1].split()
            history.append(line)
            if "Kernel panic" in line:
                raise RuntimeError(history[-36:])

    def receive(self):
        tag, self.boot, n = self.marker()
        if tag != "READY" or not 0 < int(n) <= MAX_RECORD:
            raise RuntimeError("invalid guest reply")
        with (self.root / "mailbox").open("rb") as f:
            return Record.decode(f.read(int(n)))

    def commit(self, tick, data, reserve=0, *, method="sync", phase="none"):
        if not 0 < len(data) <= MAX_PAYLOAD or method not in ("kill", "reset", "sync"):
            raise ValueError("invalid input")
        if (method == "sync" and phase != "none") or (method != "sync" and phase not in PHASES):
            raise ValueError("invalid cut point")
        prev = self.current
        candidate = Record(
            prev.generation + 1, prev.reserved + reserve, tick, bytes.fromhex(prev.digest), data
        )
        before = self.boot
        with (self.root / "mailbox").open("r+b", buffering=0) as f:
            if f.write(data) != len(data):
                raise RuntimeError("mailbox short write")
            os.fsync(f.fileno())
        self.proc.stdin.write(f"{method} {phase} {tick} {reserve} {len(data)}\n".encode())
        if method == "reset":
            if self.marker() != ["CUT", phase]:
                raise RuntimeError("guest did not reach cut point")
            self.command("system_reset")
        got = self.receive()
        if (self.boot == before) == (method == "reset"):
            raise RuntimeError("unexpected boot identity")
        allowed = (
            (candidate,)
            if phase in ("directory_sync", "none")
            else ((prev, candidate) if phase == "rename" else (prev,))
        )
        if got not in allowed:
            raise RuntimeError("dirty or rolled-back checkpoint")
        self.current = got
        return dict(
            method=method,
            phase=phase,
            tick=got.tick,
            generation=got.generation,
            reserved=got.reserved,
            sha256=got.digest,
            boot=self.boot,
        )

    def close(self):
        self.sock.close()
        if hasattr(self, "qmp"):
            self.qmp.close()
        if self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


@contextlib.contextmanager
def disposable(kernel):
    with tempfile.TemporaryDirectory(prefix="tfcd-guest-") as folder:
        root = Path(folder)
        build(root)
        vm = VM(root, Path(kernel).resolve(strict=True))
        try:
            vm.connect()
            yield vm
        finally:
            vm.close()


if __name__ == "__main__":
    with disposable(sys.argv[1]) as vm:
        print(vm.version, vm.boot, flush=True)
        print(vm.commit(128, b"a" * 40000, 96), flush=True)
        print(vm.commit(129, b"b" * 40000, 96, method="kill", phase="partial"), flush=True)
        print(vm.commit(130, b"c" * 40000, 96, method="reset", phase="directory_sync"), flush=True)
