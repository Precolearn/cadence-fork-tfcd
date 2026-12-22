"""Rebuild the two minds and account for delayed beliefs. Uses observations only for scoring."""

import argparse
import json
import lzma
from collections import Counter
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path

import pace_clock
import season_run as session
import station_trace as trace

from tfcd.artifacts import digest, write
from tfcd.materials import explain
from tfcd.recipes import SLOTS
from tfcd.seasons import season
from tfcd.stations import respond
from tfcd.trace import ensure


def read(path):
    return json.loads(path.read_bytes())


def problem_score(work, test):
    name, goal, bad, _ = test
    page = work.pages[name]
    if not page.book.calibrated:
        return "abstain"
    lamp = page.names.index(goal)
    forbidden = page.names.index(bad)
    state = season(work.seed, name, work.shifts[name])
    answer, chain = explain(page.book, lamp, blocked=1 << forbidden)
    required = trace.alternatives(state).get((forbidden, lamp))
    if answer == "unknown":
        return "abstain"
    if answer == "no":
        return "correct" if required is None else "false_no"
    ensure(answer == "yes" and chain and chain.steps[-1] == lamp, "missing steps")
    stock = 0
    for i in chain.steps:
        event = state.sample(page.book.at(i).key, stock)
        if event is None or event.lamp != i or i == forbidden or stock & (1 << i):
            return "false_yes"
        stock |= 1 << i
    ensure(required is not None and len(chain.steps) >= required, "unexpected reference")
    return "correct" if len(chain.steps) == required else "longer"


def split_result(tally):
    return {label: dict(value) for label, value in tally.items()}


def cost(change):
    observed = change["detected"]
    return 1350 if observed is None else min(1350, observed)


def subset(entries, kind):
    if kind == "both":
        return entries
    return [e for e in entries if e["first"] == (kind == "first")]


def treatment(entries):
    result = {}
    for key in ("first", "again", "both"):
        selected = subset(entries, key)
        result[key] = dict(
            n=len(selected),
            restricted=sum(map(cost, selected)),
            unobserved=sum(e["detected"] is None for e in selected),
            unresolved=sum(e["corrected"] is None for e in selected),
            source=dict(Counter(e["cause"] for e in selected if e["cause"])),
            **{
                k: trace.q95([e[k] for e in selected if e[k] is not None])
                for k in ("detected", "corrected", "detect_ns", "correct_ns")
            },
        )
    return result


def difference(lanes):
    a, b = [lanes[k]["changes"] for k in session.LANES]
    for left, right in zip(a, b, strict=True):
        ensure(
            all(left[k] == right[k] for k in ("at", "place", "lamp", "version", "first")),
            "unpaired changes",
        )
    result = {}
    for key in ("first", "again", "both"):
        pairs = list(zip(subset(a, key), subset(b, key), strict=True))
        gaps = [cost(f) - cost(r) for r, f in pairs]
        result[key] = dict(
            n=len(pairs),
            faster=sum(v < 0 for v in gaps),
            slower=sum(v > 0 for v in gaps),
            same=gaps.count(0),
            difference_slots=sum(gaps),
        )
    return result


class Audit(trace.Reader):
    def __init__(self, key, seed, pilot):
        super().__init__(seed, focus=key == "F")
        self.key = key
        self.pilot = pilot
        self.period = session.plan(pilot)["period"]
        self.timeline = []
        self.pending = {}
        self.status = Counter()
        self.asked = Counter()
        self.cross = Counter()
        self.by_state = {k: Counter() for k in ("correct", "uncertain", "stale")}
        self.table = {}
        self.finished = []
        self.problem_log = []

    def new_episode(self, where, n):
        work = self.book
        version = work.shifts[where]
        old = season(work.seed, where, version - 1)
        new = season(work.seed, where, version)
        diff = [i for i in SLOTS if old.wiring[i] != new.wiring[i]]
        ensure(
            len(diff) == 1 and old.sites == new.sites and old.ports == new.ports,
            "unexpected manipulation",
        )
        lamp = diff[0]
        fresh = not any(e["place"] == where and e["lamp"] == lamp for e in self.timeline)
        record = dict(
            at=n,
            place=where,
            lamp=lamp,
            version=version,
            first=fresh,
            detected=None,
            corrected=None,
            cause=None,
            detect_ns=None,
            correct_ns=None,
        )
        self.timeline.append(record)
        self.pending[where] = record

    def label(self, n, finish, event):
        work = self.book
        for name, page in work.pages.items():
            chart = page.book.chart
            actual = season(work.seed, name, work.shifts[name])
            wrong = trace.truth(chart, actual)
            status = "uncertain" if wrong is None else ("stale" if wrong else "correct")
            self.status[status] += 1
            item = self.pending.get(name)
            if item:
                gap = n - item["at"]
                elapsed = finish - (item["at"] - 1) * self.period
                if (
                    item["detected"] is None
                    and event
                    and event.conflict
                    and event.place == name
                    and event.lamp == item["lamp"]
                ):
                    item.update(detected=gap, detect_ns=elapsed, cause=event.kind)
                if item["corrected"] is None and status == "correct":
                    item.update(corrected=gap, correct_ns=elapsed)
            if n % 30 == 0:
                # A unique chart fixes all the answers. Before that, the entire
                # current candidate set matters, so never cache a partial chart.
                key = (actual, chart)
                if chart is None:
                    answers = trace.assess(page, actual)
                else:
                    if key not in self.table:
                        self.table[key] = trace.assess(page, actual)
                    answers = self.table[key]
                self.cross.update(answers)
                self.by_state[status].update(answers)

    def advance(self, row, log):
        n = row["n"]
        data = row["lanes"][self.key]
        self.finished.append(data["finish"] - (n - 1) * self.period)
        rows = trace.extract(log)
        if n == 1:
            self.admin(rows.pop(0))
        effect = session.change(n, self.pilot)
        if effect:
            self.admin(rows.pop(0), effect)
            self.new_episode(effect, n)
        event = self.check(rows, data["cost"], data["credit"], data["live"], strict=n % 120 == 0)
        ensure(
            (event.kind if event else None) == data["kind"]
            and self.book.total == row["counts"][self.key],
            "wrong progress",
        )
        self.label(n, data["finish"], event)
        query = session.question(n)
        if query:
            expected = dict(
                kind="workshop",
                source="工坊觀測",
                sha256=self.last.digest,
                generation=self.last.generation,
                text=respond(self.book, query[3]),
                keys=[],
                path=[],
                physical_authority=False,
            )
            ensure(expected == data["opinion"], "unsubstantiated language")
            verdict = problem_score(self.book, query)
            self.asked[verdict] += 1
            if verdict not in ("correct", "abstain") and len(self.problem_log) < 4:
                self.problem_log.append(
                    dict(slot=n, question=query[3], answer=expected["text"], verdict=verdict)
                )
        else:
            ensure(data["opinion"] is None, "unexpected instruction")

    def report(self):
        return dict(
            total=self.stats(),
            finish=trace.q95(self.finished),
            changes=self.timeline,
            belief=dict(self.status),
            onset=treatment(self.timeline),
            asked=dict(self.asked),
            cases=self.problem_log,
            offline=dict(self.cross),
            conditions=split_result(self.by_state),
        )


def timings(rows, period):
    return dict(**trace.q95(rows), late=sum(t > period for t in rows))


def clock_log(root, messages, duration, end):
    host = root / "clock-windows.log"
    log = root / "seasons.log"
    windows, meta = pace_clock.stamps(host)
    ensure(
        [s for _, s in windows] == log.read_text(encoding="utf-8").splitlines() == messages, "clock text"
    )
    ensure(end <= duration <= meta["windows_ns"], "missing experimental time")
    # Reports are printed following row encoding. Compare successive heartbeat
    # intervals, independently of local start/copy/launch and shutdown delays.
    deltas = []
    for (ta, a), (tb, b) in pairwise(windows[:-1]):
        deltas.append((tb - ta) - (int(b.split()[2]) - int(a.split()[2])))
    return dict(
        **meta,
        host=digest(host),
        console=digest(log),
        beats=len(messages) - 1,
        clockwork_ns=duration,
        overhead_ns=meta["windows_ns"] - duration,
        minimum_ns=min(deltas),
        maximum_ns=max(deltas),
        max_abs_ns=max(map(abs, deltas)),
    )


def analyze(root, parts=None, *, host=False):
    meta = read(root / "schedule.json")
    pilot = meta["pilot"]
    cfg = session.plan(pilot)
    ensure(
        meta["config"] == cfg
        and meta["schema"] == "tfcd.season.v1"
        and meta["sources"] == session.seal(),
        "different season code",
    )
    for path, value in meta["runtime"].items():
        ensure(digest(root / Path(path).name) == value, "runtime copy changed")
    wanted = cfg["parts"] if parts is None else parts
    ensure(0 < wanted <= cfg["parts"], "outside sequence")
    complete = wanted == cfg["parts"]
    agents = {key: Audit(key, cfg["seed"], pilot) for key in session.LANES}
    period = cfg["period"]
    pids = set()
    delays = {k: [] for k in ("entry", "finish", "stored", "cpu")}
    starts = []
    seals = []
    messages = []
    prev = -10 * session.NS
    tail = None
    for index in range(wanted):
        folder = root / f"part-{index:02}"
        opened = read(folder / "opened.json")
        closed = read(folder / "closed.json")
        ensure(
            opened["pid"] not in pids
            and meta["pid"] == opened["ppid"]
            and prev <= opened["started"] <= opened["ready"],
            "invalid process transition",
        )
        pids.add(opened["pid"])
        prev = opened["ready"]
        starts.append(prev - opened["started"])
        for key, agent in agents.items():
            agent.restore(opened["previous"][key])
        proofs = {}
        with ExitStack() as stack:
            streams = {k: stack.enter_context(lzma.open(folder / f"{k}.xz", "rb")) for k in agents}
            data = stack.enter_context((folder / "slots.jsonl").open("rb"))
            first = index * cfg["span"] + 1
            history = []
            for n in range(first, first + cfg["span"]):
                row = json.loads(data.readline())
                history.append(row)
                due = (n - 1) * period
                first_key, other = session.LANES if n % 2 else session.LANES[::-1]
                finish = row["finish"]
                early = row["lanes"][first_key]["finish"]
                ensure(
                    row["n"] == n
                    and row["first"] == first_key
                    and max(prev, due)
                    <= row["entry"]
                    <= early
                    <= row["lanes"][other]["finish"]
                    == finish
                    <= row["stored"]
                    and row["cpu"] >= 0
                    and finish - due == row["elapsed"]
                    and row["late"] is (finish - due > period),
                    "slot clock",
                )
                prev = row["stored"]
                for k, values in delays.items():
                    values.append(row[k] if k == "cpu" else row[k] - due)
                for key, agent in agents.items():
                    agent.advance(row, streams[key])
                if n % cfg["beat"] == 0:
                    messages.append(session.frame(n, history))
                    history.clear()
            ensure(
                not history and not data.read(1) and all(not f.read(1) for f in streams.values()),
                "extra bytes",
            )
            tail = {k: v.last.digest for k, v in agents.items()}
            ensure(tail == closed["tail"] and prev <= closed["end"], "wrong exit state")
            prev = closed["end"]
        for name in ("opened.json", "closed.json", "slots.jsonl", "R.xz", "F.xz"):
            proofs[name] = digest(folder / name)
        seals.append(proofs)
    samples = wanted * cfg["span"]
    end = None
    measured = None
    if complete:
        for key in agents:
            ensure(tail[key] == digest_record(root / key / "state"), "changed live file")
        end = read(root / "end.json")["elapsed"]
        ensure(end >= max(prev, period * cfg["total"]), "ended early")
        messages.append(f"complete {cfg['total']} {end}")
        if host:
            measured = clock_log(root, messages, end, period * cfg["total"])
    lanes = {k: a.report() for k, a in agents.items()}
    return dict(
        schema="tfcd.season.summary.v1",
        contract=meta,
        parts=wanted,
        complete=complete,
        elapsed_ns=end,
        samples=samples,
        clock=measured,
        proofs=seals,
        launch_to_ready=trace.q95(starts),
        timing={k: timings(v, period) for k, v in delays.items()},
        lanes=lanes,
        paired=difference(lanes),
    )


def digest_record(path):
    return trace.Record.decode(path.read_bytes()).digest


def audit(doc, pilot, root=None):
    meta = doc["contract"]
    cfg = session.plan(pilot)
    expected = cfg["total"]
    ensure(
        doc["schema"] == "tfcd.season.summary.v1"
        and meta["pilot"] is pilot
        and meta["config"] == cfg
        and meta["sources"] == session.seal()
        and doc["complete"]
        and len(doc["proofs"]) == doc["parts"] == cfg["parts"]
        and doc["samples"] == expected
        and doc["elapsed_ns"] >= expected * cfg["period"],
        "duration or contract",
    )
    clock = doc["clock"]
    if clock:
        ensure(
            clock["windows_ns"] == clock["overhead_ns"] + doc["elapsed_ns"]
            and clock["max_abs_ns"] == max(abs(clock[k]) for k in ("minimum_ns", "maximum_ns"))
            and clock["beats"] * cfg["beat"] == expected,
            "host chronology",
        )
    for d in doc["timing"].values():
        ensure(
            0 <= d["late"] <= d["n"] == expected
            and 0 <= d["low"] <= d["p50"] <= d["p95"] <= d["p999"] <= d["high"],
            "timing",
        )
    ensure(doc["paired"] == difference(doc["lanes"]), "changed pairs")
    scheduled = [(n, room) for n in range(1, expected + 1) if (room := session.change(n, pilot))]
    for lane in doc["lanes"].values():
        totals = lane["total"]
        ensure(
            totals["decisions"] == totals["turns"] + totals["incomplete"] == expected
            and totals["partial"] <= totals["restored"] == cfg["parts"] - 1
            and totals["tasks"] == sum(totals["delivered"].values())
            and totals["peak"] <= trace.MAX_RECORD
            and totals["reserved"] == totals["orientation"]["n"] * 1800,
            "counts",
        )
        ensure(
            sum(lane["belief"].values()) == 3 * expected
            and sum(lane["asked"].values()) == expected // 15
            and sum(lane["offline"].values()) == 192 * (expected // 30)
            and sum(map(Counter, lane["conditions"].values()), Counter()) == Counter(lane["offline"]),
            "hypothetical counts",
        )
        ensure(
            [(r["at"], r["place"]) for r in lane["changes"]] == scheduled
            and treatment(lane["changes"]) == lane["onset"],
            "shift counts",
        )
    if root:
        ensure(
            doc == analyze(root, host=bool(clock)) == read(root / "report.json"), "season replay differs"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--through", type=int)
    p.add_argument("--host-clock", action="store_true")
    options = p.parse_args()
    result = analyze(options.root, options.through, host=options.host_clock)
    if result["complete"]:
        audit(result, result["contract"]["pilot"])
        if not options.through:
            out = options.root / "report.json"
            ensure(not out.exists(), "report already present")
            write(out, result)
    print("verified", result["parts"], result["samples"], result["timing"]["finish"])
    print(result["paired"])
    for tag, learner in result["lanes"].items():
        t = learner["total"]
        print(tag, t["tasks"], t["restored"], t["partial"], learner["belief"], learner["offline"])
