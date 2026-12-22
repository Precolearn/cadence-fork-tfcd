"""Read the Windows EMI package channel around a preloaded WSL worker. No driver installation."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import itertools
import json
import os
import platform
import queue
import struct
import subprocess
import threading
import time
import uuid
from pathlib import Path

GUID = "45BD8344-7ED6-49CF-A440-C276C933B053"
CHANNEL = "RAPL_Package0_PKG"
SCHEMA = "tfcd.host-energy.v1"
POLICIES = {
    "control": ("calm", "full"),
    "sensor": ("numpy", "native"),
    "sensor-paced": ("numpy", "native"),
    "pen": ("dense", "sparse"),
}
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research/HOST_PROTOCOL.md"
COLUMNS = ["before_ns", "after_ns", "absolute_pwh", "absolute_100ns", "ac", "idle", "kernel", "user"]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order(mode):
    a, b = POLICIES[mode]
    return [a, b, b, a] + ([] if mode == "control" else [b, a, a, b])


def parse_header(data):
    check(68 <= len(data) <= 65536, "invalid EMI metadata")

    def string(part):
        return part.decode("utf-16le").split("\0", 1)[0]

    version, n = struct.unpack_from("<HH", data, 64)
    check(1 <= n <= 128, "invalid channel count")
    channels = []
    pos = 68
    for _ in range(n):
        check(pos + 6 <= len(data), "truncated channel")
        unit, size = struct.unpack_from("<IH", data, pos)
        pos += 6
        check(size > 0 and not size % 2 and pos + size <= len(data), "invalid name length")
        channels.append(dict(name=string(data[pos : pos + size]), unit=unit))
        pos += size
    check(pos == len(data), "trailing meter data")
    return dict(oem=string(data[:32]), model=string(data[32:64]), revision=version, channels=channels)


class Meter:
    """Only the four documented read-only EMI queries from Windows SDK emi.h."""

    def __init__(self):
        from ctypes import wintypes as w

        check(os.name == "nt", "Windows host required")
        self.k = ct.WinDLL("kernel32", use_last_error=True)
        cfg = ct.WinDLL("cfgmgr32", use_last_error=True)
        g = (ct.c_byte * 16).from_buffer_copy(uuid.UUID(GUID).bytes_le)
        length = w.ULONG()
        check(
            cfg.CM_Get_Device_Interface_List_SizeW(ct.byref(length), g, None, 0) == 0, "EMI device list"
        )
        check(1 < length.value <= 65536, "no EMI device")
        names = ct.create_unicode_buffer(length.value)
        check(cfg.CM_Get_Device_Interface_ListW(g, None, names, length.value, 0) == 0, "EMI names")
        self.k.CreateFileW.argtypes = [
            w.LPCWSTR,
            w.DWORD,
            w.DWORD,
            ct.c_void_p,
            w.DWORD,
            w.DWORD,
            w.HANDLE,
        ]
        self.k.CreateFileW.restype = w.HANDLE
        self.k.CloseHandle.argtypes = [w.HANDLE]
        self.k.DeviceIoControl.argtypes = [
            w.HANDLE,
            w.DWORD,
            ct.c_void_p,
            w.DWORD,
            ct.c_void_p,
            w.DWORD,
            ct.POINTER(w.DWORD),
            ct.c_void_p,
        ]
        self.handle = None
        try:
            for item in names[:].split("\0"):
                if not item:
                    continue
                h = self.k.CreateFileW(item, 0x80000000, 3, None, 3, 0, None)
                if h in (None, ct.c_void_p(-1).value):
                    raise ct.WinError(ct.get_last_error())
                try:
                    version = struct.unpack("<H", self.read(h, 0, 2))[0]
                    if version != 2:
                        continue
                    n = struct.unpack("<I", self.read(h, 1, 4))[0]
                    check(68 <= n <= 65536, "unrecognized metadata size")
                    meta = self.read(h, 2, n)
                    parsed = parse_header(meta)
                    for channel, row in enumerate(parsed["channels"]):
                        if row["name"] != CHANNEL:
                            continue
                        check(self.handle is None and row["unit"] == 0, "duplicate or wrong unit")
                        self.index = channel
                        self.handle = h
                        self.size = 16 * len(parsed["channels"])
                        self.info = dict(
                            guid=GUID, version=version, selected=channel, raw=meta.hex(), **parsed
                        )
                finally:
                    if h != self.handle:
                        self.k.CloseHandle(h)
            check(self.handle is not None, "no Intel package energy channel")
        except BaseException:
            self.close()
            raise

    def read(self, h, query, size):
        check(query in (0, 1, 2, 3), "unsupported query")
        buf = ct.create_string_buffer(size)
        returned = ct.c_uint32()
        if not self.k.DeviceIoControl(
            h, 0x224000 + 4 * query, None, 0, buf, size, ct.byref(returned), None
        ):
            raise ct.WinError(ct.get_last_error())
        check(returned.value == size, "short EMI output")
        return buf.raw

    def sample(self):
        line = (ct.c_ubyte * 12)()
        counts = [ct.c_uint64() for _ in range(3)]
        check(self.k.GetSystemPowerStatus(ct.byref(line)), "power source unavailable")
        check(self.k.GetSystemTimes(*(ct.byref(x) for x in counts)), "system times unavailable")
        before = time.perf_counter_ns()
        data = self.read(self.handle, 3, self.size)
        after = time.perf_counter_ns()
        energy, ticks = struct.unpack_from("<QQ", data, 16 * self.index)
        return [before, after, energy, ticks, int(line[0]), *(x.value for x in counts)]

    def close(self):
        if self.handle is not None:
            self.k.CloseHandle(self.handle)
            self.handle = None


def energy(samples, guest_ns, count):
    check(len(samples) >= 2 and count > 0 and guest_ns > 0, "missing window")
    check(
        all(len(row) == len(COLUMNS) and all(type(x) is int and x >= 0 for x in row) for row in samples),
        "invalid sample",
    )
    start, end = samples[0], samples[-1]
    pairs = list(itertools.pairwise(samples))
    check(all(x[0] <= x[1] for x in samples) and all(a[1] <= b[0] for a, b in pairs), "clock order")
    flags = []

    def flag(issue, reason):
        if issue:
            flags.append(reason)

    flag(any(x[4] != 1 for x in samples), "AC")
    io = max(x[1] - x[0] for x in samples)
    gap = max(b[0] - a[0] for a, b in pairs)
    flag(io > 20_000_000, "read latency")
    flag(gap > 500_000_000, "sampling gap")
    flag(any(b[2] < a[2] or b[3] <= a[3] for a, b in pairs), "meter discontinuity")
    d = end[2] - start[2]
    ns = (end[3] - start[3]) * 100
    elapsed = (end[0] + end[1] - start[0] - start[1]) // 2
    flag(d <= 0 or ns <= 0, "no increase")
    flag(abs(ns - elapsed) > 5_000_000 + elapsed // 200, "meter clock")
    flag(abs(guest_ns - elapsed) > 100_000_000 + elapsed // 100, "guest clock")
    total = (end[6] + end[7]) - (start[6] + start[7])
    idle = end[5] - start[5]
    joules = d * 36 / 10_000_000_000 if d > 0 and ns > 0 else None
    return dict(
        samples=len(samples),
        meter_ns=ns,
        host_ns=elapsed,
        call_max_ns=io,
        gap_max_ns=gap,
        delta_pwh=d,
        joules=joules,
        j_per_item=joules / count if joules else None,
        watts=joules * 1e9 / ns if joules else None,
        system_busy_fraction=1 - idle / total if total > 0 else None,
        issues=flags,
    )


def check_header(doc):
    m = doc["meter"]
    parsed = parse_header(bytes.fromhex(m["raw"]))
    check(
        m["guid"] == GUID and m["version"] == 2 and all(m[k] == v for k, v in parsed.items()),
        "changed metadata",
    )
    check(
        0 <= m["selected"] < len(m["channels"])
        and m["channels"][m["selected"]] == dict(name=CHANNEL, unit=0)
        and sum(c["name"] == CHANNEL for c in m["channels"]) == 1,
        "wrong energy channel",
    )
    check(
        doc["schema"] == SCHEMA
        and doc["columns"] == COLUMNS
        and doc["protocol"] == sha(PROTOCOL)
        and not doc["hardware_qualification"]
        and not doc["physical_authority"],
        "wrong schema",
    )


def audit(doc):
    check_header(doc)
    mode = doc["mode"]
    rows = doc["windows"]
    check([row["engine"] for row in rows] == order(mode), "workload order")
    detail = []
    values = {k: [] for k in POLICIES[mode]}
    prev = 0
    for rid, row in enumerate(rows):
        check(row["index"] == rid and row["samples"][0][0] > prev, "overlap")
        prev = row["samples"][-1][1]
        result = row["result"]
        measured = energy(row["samples"], row["guest_ns"], result["count"])
        detail.append(measured)
        values[row["engine"]].append(measured["joules"])
    a, b = POLICIES[mode]
    clean = not any(x["issues"] for x in detail)
    # Contrast is FULL/CALM for the unequal-load test. All other comparisons use A/B.
    slow, fast = (values[b], values[a]) if mode == "control" else (values[a], values[b])
    return dict(
        windows=detail,
        valid=clean,
        equal_task=mode != "control",
        sum_ratio=sum(slow) / sum(fast) if clean else None,
        extreme_ratio=min(slow) / max(fast) if clean else None,
    )


def collect(mode, output, worker):
    check(not output.exists() and bool(worker), "choose a fresh file and a worker")
    output.parent.mkdir(exist_ok=True, parents=True)
    m = Meter()
    path = output.with_suffix(".partial")
    child = None
    try:
        doc = dict(
            schema=SCHEMA,
            mode=mode,
            meter=m.info,
            columns=COLUMNS,
            hardware_qualification=False,
            physical_authority=False,
            protocol=sha(PROTOCOL),
            host=platform.platform(),
            recorder=sha(Path(__file__)),
            windows=[],
        )
        check_header(doc)
        child = subprocess.Popen(
            [*worker, mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
            bufsize=1,
        )
        messages = queue.Queue()

        def receive():
            for line in child.stdout:
                messages.put(line)
            messages.put(None)

        threading.Thread(target=receive, daemon=True).start()

        def get(timeout=420):
            line = messages.get(timeout=timeout)
            check(line, "worker exited")
            return json.loads(line)

        doc["worker"] = get()
        check(doc["worker"]["mode"] == mode, "workload mismatch")
        with path.open("x", encoding="ascii") as log:
            print(json.dumps({k: v for k, v in doc.items() if k != "windows"}), file=log, flush=True)
            for i, name in enumerate(order(mode)):
                ready = get()
                check(ready == dict(index=i, engine=name), "worker not armed")
                print(mode, i, name, "ready", flush=True)
                row = dict(index=i, engine=name, samples=[m.sample()])
                child.stdin.write("start\n")
                child.stdin.flush()
                while True:
                    try:
                        finish = get(0.1)
                        break
                    except queue.Empty:
                        row["samples"].append(m.sample())
                        check(
                            row["samples"][-1][1] - row["samples"][0][0] < 210 * 10**9, "workload timeout"
                        )
                row["samples"].append(m.sample())
                check(finish["event"] == "end", "unexpected boundary")
                row["guest_ns"] = finish["guest_ns"]
                row["adjusted_ns"] = finish["adjusted_ns"]
                child.stdin.write("audit\n")
                child.stdin.flush()
                row["result"] = get()
                print(json.dumps(row), file=log, flush=True)
                doc["windows"].append(row)
                r = energy(row["samples"], row["guest_ns"], row["result"]["count"])
                print(mode, i, name, round(r["joules"] or 0, 4), "J", r["issues"], flush=True)
        check(child.wait(timeout=45) == 0, "worker error")
        doc["analysis"] = audit(doc)
        with output.open("x", encoding="ascii") as f:
            print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
        print("measured ratio", doc["analysis"]["sum_ratio"], "qualification withheld")
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        m.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=list(POLICIES))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker", nargs=argparse.REMAINDER, required=True)
    args = p.parse_args()
    collect(args.mode, args.output, args.worker)


if __name__ == "__main__":
    main()
