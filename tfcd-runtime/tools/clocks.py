"""Clock diagnostics only. Never rescale or replace the qualification clock."""

import argparse
import json
import os
import platform
import resource
import time
from pathlib import Path


def sample(cpu, active, duration_ns):
    os.sched_setaffinity(0, {cpu})
    src = Path("/proc/thread-self/schedstat")

    def account():
        v = resource.getrusage(resource.RUSAGE_THREAD)
        return round((v.ru_utime + v.ru_stime) * 10**9), int(src.read_text().split()[0])

    u0, s0 = account()
    t0 = time.monotonic_ns()
    raw0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    thread0 = time.thread_time_ns()
    loops = 0
    if active:
        while time.monotonic_ns() - t0 < duration_ns:
            loops += 1
    else:
        time.sleep(duration_ns / 1e9)
    used = time.thread_time_ns() - thread0
    tick = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) - raw0
    wall = time.monotonic_ns() - t0
    u1, s1 = account()
    return dict(
        cpu=cpu,
        busy=active,
        iterations=loops,
        monotonic_ns=wall,
        raw_ns=tick,
        thread_ns=used,
        rusage_ns=u1 - u0,
        schedstat_ns=s1 - s0,
        ratio=used / wall,
        consistent=used <= wall,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cores", nargs="+", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    mask = os.sched_getaffinity(0)
    if not set(args.cores) <= mask:
        p.error("unavailable CPU")
    try:
        rows = [
            sample(i, busy, 1000000000 if busy else 100000000)
            for i in args.cores
            for busy in (False, True, True)
        ]
    finally:
        os.sched_setaffinity(0, mask)
    with args.output.open("x") as f:
        json.dump(
            dict(
                schema="tfcd.clock.v1", kernel=platform.release(), samples=rows, correction_applied=False
            ),
            f,
            indent=2,
        )
        f.write("\n")
    print([(r["cpu"], round(r["ratio"], 5)) for r in rows])
