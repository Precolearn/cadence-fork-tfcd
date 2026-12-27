"""Replay each detector in a fresh interpreter with its own paid tickets only."""

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path


def isolated(arm):
    # Called only from a fresh -I interpreter; never install process-wide hooks on a caller.
    import local_selection as policy
    from detector_audit import canonical

    if not sys.flags.isolated or arm not in policy.ADAPT or "local_selection_eval" in sys.modules:
        raise ValueError("expected isolated worker without the tape service")
    batches = json.load(sys.stdin)

    def reject(*args, **kwargs):
        raise AssertionError("shared service or new forecast")

    def guard(event, args):
        if event == "open":
            raise PermissionError("file access during receipt replay")

    policy.Reference = policy.Memory.answer = reject
    sys.addaudithook(guard)
    try:
        Path(__file__).read_bytes()
    except PermissionError:
        pass
    else:
        raise AssertionError("missing file guard")
    results = []
    for batch in batches:
        model = policy.Memory(arm)
        signals = []
        for j, x, proposal, failed in batch:
            if len(x) != 4 or len(proposal) != 5:
                raise ValueError("unexpected packet width")
            paid = policy.Ticket(j, tuple(x), policy.Proposal(*proposal))
            _, event = model.learn(j + 4, paid, failed)
            signals.append(event)
        results.append([canonical(signals), len(signals), model.g.replayed])
    print(json.dumps(results))


def independent(arm, batches):
    out = subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--own", arm],
        input=json.dumps(batches, allow_nan=False, separators=(",", ":")),
        stdout=subprocess.PIPE,
        check=True,
        timeout=180,
        text=True,
    )
    return json.loads(out.stdout)


def packets(c, raw, width):
    # Explicit allow-list. Nothing from the detector's output or memory fields is serialized.
    result = []
    for j, requested in enumerate(c.requested):
        if requested:
            start = j * width
            status = raw[(j + 4) * width + 8]
            if status not in (1, 2):
                raise ValueError("missing feedback")
            result.append([j, c.x[j].tolist(), list(raw[start : start + 5]), status - 1])
    return result


def verify(har, study):
    from check_local_selection import load
    from check_validity import require
    from local_selection import ADAPT, ARMS
    from local_selection_eval import WIDTH, inputs

    from tfcd.artifacts import digest

    source = study / "independent" / "traces.gz"
    require(digest(source) == load("local-clock")["independent"]["hashes"]["traces.gz"], "inputs")
    payloads = {name: [] for name in ADAPT}
    with gzip.open(source, "rb") as f:
        for c in inputs(har):
            for name in ARMS:
                k, kind, raw, *_ = json.loads(f.readline())
                require(c.name == k and name == kind, "arm order")
                if kind in ADAPT:
                    payloads[name].append(packets(c, bytes.fromhex(raw), WIDTH))
        require(not f.read(1), "extra streams")
    outputs = {arm: independent(arm, payloads[arm]) for arm in ADAPT}
    # Reference signals stay in this process and are only compared after all three exit.
    expected = [[r["events"], r["settled"], r["replay"]] for r in load("local-selection")["events"]]
    for arm in ADAPT:
        require(outputs[arm] == expected, "different isolated detector events: " + arm)
    print(
        "Receipt-only processes:",
        len(outputs),
        "streams each",
        len(expected),
        "receipts each",
        sum(r[1] for r in expected),
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--own":
        tools = Path(__file__).resolve().parent
        sys.path[:0] = [str(tools), str(tools.parent / "src")]
        isolated(sys.argv[2])
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("har", type=Path)
        p.add_argument("study", type=Path)
        args = p.parse_args()
        verify(args.har, args.study)
