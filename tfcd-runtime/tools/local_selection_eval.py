"""Run exactly one of two isolated, pre-registered local-memory reconstructions."""

import argparse
import gzip
import hashlib
import json
import resource
import sys
import time
from array import array
from collections import deque
from pathlib import Path
from time import perf_counter_ns

from check_validity import require
from core_ablation_eval import put
from core_ablation_plan import TRACKS, data
from local_selection import ADAPT, ARMS, Memory, Proposal, Reference, Ticket, settle

from tfcd.artifacts import digest

PROTOCOL = "3958253ee51cf6083063db58b8bffe3db7744737e4314daacedef9c5508bb2b1"
SUPPLEMENT = "40ac68100ca4c9ca6ca846538b8433f37c548e218f0814c94b3148278b504ca8"
INPUTS = "bf57c7ff48836dc2764a0032bb8307f7e699a1a50f0ef7570ce4490b8c4bd978"
PRIOR = "78ff1d45caa7358a1bdd82e20fa7e965e78644ff572cb0e55612e8e277a51420"
HERE = Path(__file__).resolve().parent
BOOK = HERE.parent / "research"
BASELINE = "4356565f1bcae77b8070949b32fe3f9fb365b130023d3c5e7f981bf7c0ee0313"
ANSWERS = "9198e1c85dfa5fe328f2febf4c77ffbcde56214d529c703ab31a166b65f9c83b"
MODES = ("fixed_signal", "independent")
MAX_BYTES = 16 * 1024 * 1024
MAX_CPU = 900
MAX_ISSUED = 436800
REBUILD = 2
WIDTH = 11
BASE = 680
HOLD = 48
VISITS = (160, 300, 420, 560)


def inputs(har):
    full = data(har)
    h = hashlib.sha256()
    cases = []
    for task in TRACKS:
        for i in range(20):
            case = full[f"{task}/4/{i:02}"]
            require(case.requested.sum() == 248 and not case.requested[676:].any(), "schedule")
            for v in (case.x, case.y, case.requested):
                h.update(v.tobytes())
            cases.append(case)
    require(h.hexdigest() == INPUTS, "input identity")
    return cases


def recipe():
    require(digest(BOOK / "LOCAL_SELECTION_PROTOCOL.md") == PROTOCOL, "study protocol")
    require(digest(BOOK / "DETECTOR_CONTROL.md") == SUPPLEMENT, "comparison protocol")
    require(digest(BOOK / "evidence/core-ablation-formal.json") == PRIOR, "old bound")
    require(digest(BOOK / "evidence/core-ablation.json") == BASELINE, "old score")
    return dict(
        protocol=PROTOCOL,
        supplement=SUPPLEMENT,
        inputs=INPUTS,
        baseline=BASELINE,
        baseline_actions=ANSWERS,
        source={
            name: digest(HERE / name)
            for name in (
                "local_selection.py",
                "local_selection_eval.py",
                "core_ablation_plan.py",
                "learned_correction_eval.py",
                "hard_eval.py",
            )
        },
    )


def fixed_service(rows, xs, times):
    """The service gets no target list. Its sole label source is the H24 ledger."""
    detector = Reference()
    signals = []
    for t, row in enumerate(rows):
        if not row[8]:
            continue
        j = t - 4
        require(j >= 0, "early record")
        old = rows[j]
        ticket = Ticket(j, xs[j], Proposal(*old[:5]))
        before = perf_counter_ns()
        p = settle(ticket, t, row[8] - 1)
        event = detector.record(t, p)
        times.append(perf_counter_ns() - before)
        require(row[9] == p.label + 1, "receipt bit")
        signals.append(event)
    return tuple(signals), dict(distance=detector.g.count, replay=detector.g.replayed)


def run(kind, xs, target, requested, times, fixed=None):
    # The offline environment alone holds target. No learner gets a target array.
    model = Memory(kind)
    pending = deque()
    sent = []
    observed = []
    read = iter(fixed) if fixed is not None else None
    require(read is None or kind in ADAPT, "signal injection")
    work = model.g
    forecasts = 0
    peak = 0
    visits = {}
    horizon = len(requested)
    for t, x in enumerate(xs):
        before = (len(model.short), model.visible, len(model.long))
        if t in VISITS:
            visits[str(t)] = [p.j for p in model.long]
        start_count = work.count
        status = code = fire = 0
        s = None
        start = perf_counter_ns()
        answer = model.answer(x)
        issued = perf_counter_ns()
        pred_work = work.count - start_count
        if t < horizon:
            if requested[t]:
                pending.append(Ticket(t, x, answer))
            peak = max(peak, len(pending))
            if pending and pending[0].j + 4 == t:
                old = pending.popleft()
                failed = int(old.answer.issued != target[old.j])
                try:
                    token = next(read) if read is not None else None
                    label, s = model.learn(t, old, failed, token)
                except (StopIteration, ValueError) as err:
                    raise ValueError(
                        f"{kind}: first invalid receipt at t={t}, source={old.j}, {err}"
                    ) from err
                status = failed + 1
                code = label + 1
                fire = int(s is not None and s.triggered)
            elapsed = perf_counter_ns() - start
            times.append(issued - start)
            times.append(elapsed)
        forecasts += pred_work
        if s is not None:
            observed.append(s)
        sent.append((*answer, *before, status, code, fire))
    require(not pending and peak <= 5, "unsettled audit")
    require(read is None or next(read, None) is None, "unused events")
    detail = dict(
        queries=sum(1 for row in sent if row[8]),
        peak=peak,
        cleaned=work.cleaned,
        compressed=work.halvings,
        read_dist=forecasts,
        learn_dist=work.count - forecasts,
        replay=work.replayed,
    )
    return sent, tuple(observed), detail, visits


def emit(out, case, mode, timing, service, old, baseline):
    xs = [tuple(v) for v in case.x.tolist()]
    labels = case.y.tolist()
    mask = case.requested.tolist()
    signals = None
    for kind in ARMS:
        tape = signals if kind in ADAPT else None
        require((tape is not None) == (kind in ADAPT and mode == MODES[0]), "detector placement")
        sent, observed, detail, visits = run(kind, xs, labels, mask, timing, tape)
        if kind == "H24":
            baseline.update(bytes(row[0] for row in sent))
            hit = [int(a[0] == v) for a, v in zip(sent, labels, strict=True)]
            group = old["cells"][case.track + "/4"]["arms"]["H24"]
            require(
                sum(hit[60:680]) == group["rows"][case.i] and sum(hit[680:]) == group["hold"][case.i],
                f"unmatched H24 {case.name}",
            )
            if mode == MODES[0]:
                signals, detail["service"] = fixed_service(sent, xs, service)
        require(len(sent) == BASE + HOLD and detail["queries"] == 248, "trial incomplete")
        require(len(observed) == (248 if kind in ADAPT else 0), "signals")
        raw = b"".join(map(bytes, sent))
        require(len(raw) == WIDTH * (BASE + HOLD), "record layout")
        record = [case.name, kind, raw.hex(), observed, detail, visits]
        out.write(json.dumps(record, allow_nan=False, separators=(",", ":")).encode() + b"\n")


def execute(folder, mode, har):
    require(mode in MODES and sys.byteorder == "little" and array("Q").itemsize == 8, "platform")
    start = time.process_time()
    wall = perf_counter_ns()
    resource.setrlimit(resource.RLIMIT_CPU, (MAX_CPU, MAX_CPU))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_BYTES, MAX_BYTES))
    identity = recipe()
    cases = inputs(har)
    old = json.loads((BOOK / "evidence/core-ablation.json").read_bytes())
    put(folder / "reserved.json", dict(**identity, mode=mode, decisions=MAX_ISSUED))
    baseline = hashlib.sha256()
    timing = array("Q")
    service = array("Q")
    log = folder / "traces.gz"
    with (
        log.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", compresslevel=5, mtime=0) as out,
    ):
        for case in cases:
            try:
                emit(out, case, mode, timing, service, old, baseline)
            except ValueError as err:
                raise ValueError(f"{case.name} {mode}: {err}") from err
    require(baseline.hexdigest() == ANSWERS, "H24 archive")
    require(
        len(timing) == 600 * BASE * 2 and len(service) == (24800 if mode == MODES[0] else 0),
        "recorded time",
    )
    require(len(cases) * len(ARMS) * (BASE + HOLD) == MAX_ISSUED, "trial budget")
    clock = folder / "timing.gz"
    with clock.open("xb") as out:
        out.write(gzip.compress(timing.tobytes() + service.tobytes(), compresslevel=5, mtime=0))
    require(recipe() == identity, "study changed during execution")
    used = sum(p.stat().st_size for p in folder.iterdir())
    elapsed = time.process_time() - start
    require(used + 4096 <= MAX_BYTES and elapsed < MAX_CPU, "study cost")
    put(
        folder / "closed.json",
        dict(
            mode=mode,
            seconds=round(elapsed, 5),
            wall_ns=perf_counter_ns() - wall,
            hashes={p.name: digest(p) for p in (folder / "reserved.json", log, clock)},
        ),
    )
    print(
        mode,
        len(cases),
        "streams",
        MAX_ISSUED,
        "actions",
        round(elapsed, 2),
        "CPU seconds",
        used,
        "bytes before close",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("mode", choices=MODES)
    cli.add_argument("har", type=Path)
    a = cli.parse_args()
    folder = a.directory / a.mode
    folder.mkdir()
    execute(folder, a.mode, a.har)


if __name__ == "__main__":
    main()
