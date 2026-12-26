"""Reuse a delayed path only under identical signs on every one of its actual requests.

The clean class determines the allowed fault sites. Each missing receipt has
a second, independent partition inside that class. Score on the new truth.
"""

import gzip
import hashlib
import json
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from context_lock_build import replace_one
from cut_followup_eval import variant
from fault_eval import demand
from independent_cuts_eval import flips, positions
from margin_grid_eval import PROGRAM, ROOT, ROW, make, mask
from switch_confirm_eval import family

from tfcd.artifacts import digest, fixture

COUNT = struct.Struct("<H")
FULL = 65535
RUN_HEADER = b"TFCD-SHIFT-1\n"


def build_batch(root, key, points):
    original = make(root, key, True, variant=partial(variant, points=points))
    home = original.parent
    exe = home / "requests"
    source = PROGRAM.read_text()
    body = replace_one(source, " && fgetc(stdin) == EOF && !ferror(stdin)", "")
    a = body.index("    fault = -1;")
    b = body.index("    release(&branch);", a)
    source = (
        body[:a]
        + """
    uint16_t number, code;
    check(fread(&number, sizeof number, 1, stdin)==1 && number<=HISTORY && number>0,"count");
    for (unsigned j=0;j<number;++j){
        check(fread(&code,sizeof code,1,stdin)==1 && code<=HISTORY,"site");
        fault=(int)code-1;
        classify();
    }
    check(fgetc(stdin)==EOF && !ferror(stdin),"end");
"""
        + body[b:]
    )
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-fno-fast-math",
            "-static",
            "-I",
            str(home),
            "-I",
            str(ROOT / "native"),
            "-I",
            str(ROOT / "tools"),
            "-x",
            "c",
            "-",
            "-x",
            "none",
            str(home / "target/release/libtfcd_s1.a"),
            "-lm",
            "-pthread",
            "-ldl",
            "-o",
            str(exe),
        ],
        input=source.encode(),
        check=True,
    )
    return exe


def batch(exe, packet, sites):
    codes = struct.pack(f"<{len(sites) + 1}H", len(sites), *(j + 1 for j in sites))
    data = subprocess.check_output([exe], input=packet + codes)
    demand(len(data) == ROW * len(sites), "run count")
    return [data[j : j + ROW] for j in range(0, len(data), ROW)]


def ask(row):
    demand(len(row) == ROW, "record")
    return int.from_bytes(row[85:170], "little")


def bits(x):
    return int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little")


def lookup(items, flag):
    for q, mark, row in items:
        if q & flag == mark:
            return row
    return None


class Clean:
    def __init__(self, normal, flags, i, all_flags):
        self.normal = normal
        self.queries = ask(normal)
        self.signs = flags & self.queries
        self.sites = [t for t in range(680) if (self.queries >> t) & 1]
        self.memo = [[] for _ in self.sites]
        self.last = next(k for k in range(len(all_flags) - 1, i - 1, -1) if self.matches(all_flags[k]))

    def matches(self, value):
        return self.queries & value == self.signs


def length(tape):
    raw = tape.read(COUNT.size)
    demand(len(raw) == COUNT.size, "short count")
    return COUNT.unpack(raw)[0]


def expand(pool, exe, packet, need, sites, workers):
    if not need:
        return []
    block = (len(need) + workers - 1) // workers
    jobs = [[sites[j] for j in need[start : start + block]] for start in range(0, len(need), block)]
    return [row for group in pool.map(partial(batch, exe, packet), jobs) for row in group]


def reconstruct(cache, layout, codes, stream, producer):
    flag = codes[layout]
    found = [u for u in cache if u.matches(flag)]
    demand(len(found) <= 1, "clean overlap")
    fresh = not found
    if fresh:
        if producer:
            stream.write(COUNT.pack(FULL))
            normal = producer([0], [-1])[0]
            stream.write(normal)
        else:
            demand(length(stream) == FULL, "clean record")
            normal = stream.read(ROW)
        group = Clean(normal, flag, layout, codes)
        cache.append(group)
    else:
        group = found[0]
    current = [lookup(items, flag) for items in group.memo]
    need = [j for j, v in enumerate(current) if v is None]
    if producer:
        if not fresh:
            stream.write(COUNT.pack(len(need)))
        new = producer(need, group.sites)
    else:
        if not fresh:
            demand(length(stream) == len(need), "patch count")
        new = [stream.read(ROW) for _ in need]
    for j, row in zip(need, new, strict=True):
        if producer:
            stream.write(row)
        q = ask(row)
        demand((q >> group.sites[j]) & 1, "unasked fault")
        group.memo[j].append((q, q & flag, row))
        current[j] = row
    if layout == group.last:
        cache.remove(group)
    return b"".join([group.normal, *current]), int(fresh) + len(need)


def scan(path, key, points, workers, generate):
    demand(1 <= workers <= 8, "workers")
    models, x, y = fixture()
    base = x[:, :, :2].argmax(2)
    layouts = positions()
    signs = flips(layouts)
    codes = [bits(v) for v in signs]
    archives = [[] for _ in range(80)]
    trace = hashlib.sha256()
    visited = trials = distinct = 0
    first = None
    with TemporaryDirectory() as root, ThreadPoolExecutor(max_workers=workers) as pool:
        exe = build_batch(Path(root), key, points) if generate else None
        with (
            path.open("xb" if generate else "rb") as f,
            gzip.GzipFile(
                filename="", fileobj=f, mode="wb" if generate else "rb", compresslevel=4, mtime=0
            ) as stream,
        ):
            if generate:
                stream.write(RUN_HEADER)
            else:
                demand(stream.read(len(RUN_HEADER)) == RUN_HEADER, "archive")
            for step in range(len(layouts) * 80):
                layout, r = divmod(step, 80)
                p, i = divmod(r, 20)
                h = (i + 10) % 20
                truth = base[i] ^ signs[layout]
                create = None
                if generate:
                    packet = b"".join(
                        t.tobytes()
                        for t in [models[i], x[i], truth.astype("<u8"), x[h], y[h], mask("delayed", p, i)]
                    )
                    create = partial(expand, pool, exe, packet, workers=workers)
                raw, created = reconstruct(archives[r], layout, codes, stream, create)
                row = family(raw, layouts[layout], p, i, truth, base[h])
                demand(row["paths"] * ROW == len(raw), "width")
                trace.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
                if first is None:
                    first = row
                visited += 1
                trials += row["paths"]
                distinct += created
                if row["failed"] or visited % 800 == 0 or (visited <= 320 and visited % 20 == 0):
                    print(key, visited, trials, distinct, row["stages"], row["sample"], flush=True)
                if row["failed"]:
                    break
            if not generate:
                demand(not stream.read(1), "extra")
    return dict(
        archive=digest(path),
        paths=trials,
        distinct=distinct,
        visited=visited,
        untested=len(layouts) * 80 - visited,
        first=first,
        last=row,
        trace=trace.hexdigest(),
        passed=not row["failed"],
    )
