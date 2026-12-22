"""Run the sealed season protocol with a raw clock in a separate process.

Each worker and verifier enters here. Importing this file has no effect on
the default (adjusted-clock) runner, verifier or its sealed experiment.
"""

import argparse
import time
from pathlib import Path

import season_run as session

from tfcd.artifacts import digest, write
from tfcd.trace import ensure

HERE = Path(__file__).resolve()
BASE = session.seal


def clock():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def inputs():
    files = BASE()
    for name in ("tools/season_raw.py", "research/SEASON_RAW_PROTOCOL.md"):
        files[name] = digest(HERE.parents[1] / name)
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--part", type=int)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    p.add_argument("--through", type=int)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--host-clock", action="store_true")
    p.add_argument("--archived", action="store_true")
    a = p.parse_args()
    root = a.root.resolve()
    if a.through is not None and (not a.evaluate or a.through < 1):
        p.error("use --evaluate --through N")
    if a.archived and not a.audit:
        p.error("use --audit REPORT --archived")
    session.CLOCK = clock
    session.seal = inputs
    session.TOOL = HERE
    if a.audit or a.evaluate:
        import season_eval as scorer

        if a.audit:
            r = scorer.read(a.audit)
            scorer.audit(r, a.pilot, root if a.archived else None)
        else:
            r = scorer.analyze(root, a.through, host=a.host_clock)
            if r["complete"]:
                scorer.audit(r, r["contract"]["pilot"])
                if a.through is None:
                    out = root / "report.json"
                    ensure(not out.exists(), "report already present")
                    write(out, r)
        print("Raw season", r["parts"], r["samples"], r["timing"]["finish"])
        print(r["paired"])
        for tag, learner in r["lanes"].items():
            t = learner["total"]
            print(tag, t["tasks"], t["restored"], t["partial"], learner["belief"], learner["offline"])
    elif a.part is not None:
        session.worker(root, a.part)
    else:
        session.run_experiment(root, a.pilot)


if __name__ == "__main__":
    main()
