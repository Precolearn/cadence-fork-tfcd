"""Reopen a durable autonomous learner at fixed points, then check all decisions separately."""

import argparse
import json
import lzma
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import play_eval
import play_oracle
import rest_eval
from analogy_eval import compact

from tfcd.artifacts import digest, write
from tfcd.journal import MAX_PAYLOAD, Record, initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.living import ROOMS, Life
from tfcd.play import Attempt
from tfcd.play_space import Device
from tfcd.trace import ensure

GENESIS = Record(0, 0, 0, bytes(32), b"")
CUTS = (6, 7, 77, 78, 79, *range(336, 10001, 257), 10000)
TRIALS = ("compose", "new", "check")
FILES = ("trace.xz", "state.bin")


def sources():
    return (
        play_eval.sources()
        | rest_eval.sources()
        | {
            s: digest(play_eval.ROOT / s)
            for s in (
                "src/tfcd/living.py",
                "src/tfcd/experience.py",
                "src/tfcd/life_room.py",
                "src/tfcd/living_dialog.py",
                "src/tfcd/journal.py",
                "tools/life_eval.py",
                "research/LIFE_PROTOCOL.md",
            )
        }
    )


def entry(s, r, motive):
    x = s.study
    trial = s.history[-1] if motive in TRIALS else None
    return dict(
        tick=s.clock,
        sha256=r.digest,
        size=len(r.data),
        kind=x.kind,
        at=x.cursor,
        changes=s.changes,
        credit=s.credit,
        spent=s.spent,
        reason=motive,
        active=x.ideas.qualified(),
        trial=trial.pack() if trial else None,
    )


def chunk(root, up_to, previous):
    with journal(root) as j:
        ensure(
            j.current.digest == previous and j.current.tick < up_to, "restart did not follow last receipt"
        )
        lab = Lab(j, 200)
        while j.current.tick < up_to:
            parent = j.current
            a = lab.apply(dict(action="life", op="advance", sha256=parent.digest))
            (reason,) = a["steps"]
            current = j.current
            if reason == "finished":
                ensure(parent == current and a["life"]["done"], "continued after terminal state")
                break
            s = lab.mind.living
            ensure(
                not a["physical_authority"]
                and current.generation == current.tick == parent.tick + 1 == s.clock
                and current.parent.hex() == parent.digest
                and current.reserved == 0
                and a["sha256"] == current.digest
                and a["life"]["clock"] == s.clock,
                "failed journal transition",
            )
            sys.stdout.buffer.write(compact(entry(s, current, reason)))


@lru_cache(maxsize=3)
def oracle(kind):
    return play_oracle.Enumeration(kind)


class Review:
    def __init__(self):
        self.clock = 0
        self.changes = 0
        self.spent = self.credit = 0
        self.peak = 0
        self.modes = Counter()
        self.trials = defaultdict(Counter)
        self.displays = {}
        self.cells = {}
        self.tables = {}
        for i, k in enumerate(ROOMS):
            device = Device.create(k, 829501 + 31 * i)
            self.displays[k] = device.sense()
            self.cells[k] = [None] * 32
            self.tables[k] = play_oracle.edges(device)
        self.first = {}
        self.policy = set()
        self.kind = "movement"
        self.cursor = 0
        self.active = []
        self.done = set()
        self.recent = []
        self.last = 0

    def check(self, row):
        self.clock += 1
        m = row["reason"]
        partial = row["trial"]
        delta = row["changes"] - self.changes
        self.modes[m] += 1
        ensure(row["tick"] == self.clock and 0 < row["size"] <= MAX_PAYLOAD, "wrong prefix")
        self.peak = max(self.peak, row["size"])
        if m == "transfer":
            ensure(
                self.kind == "movement"
                and row["kind"] == "electric"
                and not delta
                and not row["at"]
                and not row["active"]
                and not partial,
                "leak at transition",
            )
            self.kind = "electric"
        elif m == "observe":
            maximum = 300 if self.kind == "movement" else 3600
            ensure(
                not partial
                and row["kind"] == self.kind
                and 0 < row["at"] - self.cursor <= maximum
                and 0 <= delta <= 12,
                "invalid reading",
            )
            self.credit = min(self.credit + delta, 24)
        else:
            ensure(
                m in TRIALS
                and row["kind"] == self.kind
                and not delta
                and self.cursor == row["at"]
                and self.credit >= 16
                and self.active == row["active"],
                "unsupported experiment",
            )
            tick, kind, at, k, autonomous, a = partial
            t = Attempt.read(a)
            goal = t.goal
            w = goal.words
            ensure(
                tick == self.clock
                and kind == self.kind
                and at == self.cursor
                and autonomous is True
                and t.start == self.displays[k]
                and goal.avoid is None
                and set(w) <= set(self.active),
                "unavailable evidence",
            )
            if m == "new":
                ensure(len(w) == 1 and (k, w[0]) not in self.policy, "repeated new intent")
            else:
                ensure(all((k, word) in self.done for word in w), "no prior success")
                if m == "compose":
                    ensure(
                        len(set(w)) == 2 and self.changes - self.last >= 32 and (k, w) not in self.recent,
                        "repeated composition",
                    )
                else:
                    ensure(len(w) == 1 and self.changes - self.last >= 128, "unstated recheck")
                self.last = self.changes
            self.recent = (*self.recent[-11:], (k, w))
            possible = oracle(k).lookup(0, goal) is not None
            play_eval.verify_trial(t, self.tables[k], possible, False)
            n = len(t.steps)
            ensure(n <= self.credit and t.decision != "changed", "cost or world changed")
            cells = self.cells[k]
            for before, step in zip(t.seen[:-1], t.steps, strict=True):
                target = 4 * before + step.key
                ensure(cells[target] == step.expected, "unobserved button")
                cells[target] = step.seen
            self.displays[k] = t.seen[-1]
            ensure(t.decision != "impossible" or None not in cells, "premature rejection")
            if m == "new" and t.decision in ("done", "impossible"):
                self.policy.add((k, w[0]))
                if t.decision == "done":
                    self.done.add((k, w[0]))
            self.first.setdefault(m, partial)
            self.first.setdefault(self.kind, partial)
            self.first.setdefault(t.decision, partial)
            self.credit -= n
            self.spent += n
            for group in (k, m, self.kind, "all"):
                stats = self.trials[group]
                stats["attempts"] += 1
                stats[t.decision] += 1
                stats["possible"] += int(possible)
                stats["cost"] += n
                stats["keys_first_seen"] += sum(step.expected is None for step in t.steps)
        ensure(row["credit"] == self.credit and row["spent"] == self.spent, "silent budget change")
        self.changes = row["changes"]
        self.cursor = row["at"]
        self.active = row["active"]

    def result(self, s):
        ensure(
            s.clock == self.clock
            and self.changes == s.changes
            and self.credit == s.credit
            and s.step() == "finished"
            and self.spent == s.spent,
            "missing end",
        )
        for k in ROOMS:
            g = s.rooms[k]
            ensure(
                g.graph.cells == self.cells[k]
                and g.graph.here == self.displays[k]
                and g.graph.pressed == self.trials[k]["cost"]
                and g.done == self.trials[k]["done"]
                and g.refused == self.trials[k]["impossible"]
                and g.attempts == self.trials[k]["attempts"],
                "different final memory",
            )
        return dict(
            ticks=self.clock,
            changes=self.changes,
            spent=self.spent,
            credit=self.credit,
            peak=self.peak,
            first=self.first,
            activities=self.modes,
            outcomes=dict(self.trials),
            streams={
                k: dict(samples=x.cursor, states=x.ideas.total, stats=asdict(x.stats))
                for k, x in s.streams.items()
            },
            restarts=[x for x in CUTS if x <= self.clock],
        )


def check_final(r, motifs, rest):
    mind = Mind.recover(SimpleNamespace(current=r))
    s = mind.living
    ensure(
        mind.pack() == r.data and r.tick == s.clock == r.generation and not r.reserved,
        "noncanonical last frame",
    )
    for k, x in s.streams.items():
        g = motifs["groups"][k]
        learner = "local" if k == "movement" else "transfer"
        a = g["scores"][learner]
        ensure(
            x.ideas.pack() == g["models"][learner]
            and x.ideas.total == g["events"]
            and x.stats.scored == g["total"]
            and x.stats.asked == a["answered"]
            and x.stats.matched == a["correct"],
            "experiments contaminated the evidence",
        )
    h = rest["result"]["motion_house"]
    score = h["total"]
    ensure(
        s.study.engine.pack() == h["last"]
        and score["n"] == s.study.stats.scored
        and s.study.stats.hits == score["correct"]["rest"]
        and score["correct"]["original"] == s.study.stats.original
        and score["actions"]["skipped"] == s.study.stats.skipped,
        "different scores after autonomy",
    )
    return s


def review(folder, motifs, rest, *, replay):
    check = Review()
    r = GENESIS
    s = Life.create()
    with lzma.open(folder / "trace.xz", "rb") as fp:
        for line in fp:
            row = json.loads(line)
            check.check(row)
            if replay:
                m = s.step()
                data = Mind(clock=s.clock, living=s).pack()
                r = Record(s.clock, 0, s.clock, bytes.fromhex(r.digest), data)
                ensure(compact(entry(s, r, m)) == line, "in-memory trace differs")
    last = Record.decode((folder / "state.bin").read_bytes())
    ensure(row["sha256"] == last.digest and (not replay or r == last), "wrong final hash")
    return check.result(check_final(last, motifs, rest))


def audit(doc, motifs, rest, folder=None, *, replay=False):
    ensure(
        doc["schema"] == "tfcd.life.eval.v1"
        and doc["sources"] == sources()
        and set(doc["files"]) == set(FILES)
        and doc["motifs"] == motifs["raw"]
        and doc["rest"] == rest["files"]["decisions.xz"],
        "wrong experiment",
    )
    z = doc["result"]
    o = z["outcomes"]
    a = Counter(o["all"])
    b = z["activities"]
    ensure(
        0 < z["ticks"] < 10000
        and sum(b.values()) == z["ticks"]
        and b["transfer"] == 1
        and 0 < z["peak"] <= MAX_PAYLOAD
        and z["credit"] <= 24
        and z["restarts"] == [v for v in CUTS if v <= z["ticks"]]
        and z["changes"]
        == sum(g["events"] for k, g in motifs["groups"].items() if k in ("movement", "electric"))
        and sum(b[k] for k in TRIALS) == a["attempts"]
        and a["attempts"] == a["done"] + a["impossible"] + a["unknown"] + a["budget"]
        and 0 < a["done"] <= a["possible"] <= a["attempts"] - a["impossible"]
        and a["cost"] == z["spent"] <= z["changes"] - z["credit"]
        and 0 < a["keys_first_seen"] <= 96,
        "mismatched activity totals",
    )
    for keys in (ROOMS, TRIALS, ("movement", "electric")):
        ensure(sum((Counter(o[k]) for k in keys), Counter()) == a, "wrong subtotals")
    for kind, stream in z["streams"].items():
        prior = motifs["groups"][kind]
        score = stream["stats"]
        ensure(
            stream["states"] == prior["events"]
            and score["scored"] == prior["total"]
            and score["matched"] == prior["scores"]["transfer"]["correct"],
            "different perception",
        )
    if folder:
        ensure(
            doc == json.loads((folder / "report.json").read_bytes())
            and all(digest(folder / k) == v for k, v in doc["files"].items()),
            "changed run",
        )
        if replay:
            ensure(z == review(folder, motifs, rest, replay=True), "different replay results")


def run(a, b, out):
    inputs = []
    for root, trace in ((a, "motifs.xz"), (b, "decisions.xz")):
        d = json.loads((root / "report.json").read_bytes())
        ensure(
            digest(root / trace) == (d["raw"] if root == a else d["files"][trace]),
            "missing original comparison",
        )
        inputs.append(d)
    motifs, rest = inputs
    before = sources()
    out.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory() as w, lzma.open(out / "trace.xz", "xb", preset=1) as fp:
        root = Path(w) / "store"
        initialize(root)
        previous = GENESIS.digest
        for cap in CUTS:
            child = subprocess.run(
                [sys.executable, __file__, "--chunk", str(root), str(cap), previous],
                check=True,
                stdout=subprocess.PIPE,
            )
            fp.write(child.stdout)
            with journal(root) as j:
                previous = j.current.digest
                print(
                    j.current.tick, j.current.generation, len(j.current.data), previous[:10], flush=True
                )
                if j.current.tick < cap:
                    (out / "state.bin").write_bytes(j.current.encode())
                    break
        else:
            raise ValueError("no termination")
    result = review(out, motifs, rest, replay=False)
    doc = dict(
        schema="tfcd.life.eval.v1",
        sources=before,
        files={k: digest(out / k) for k in FILES},
        motifs=motifs["raw"],
        rest=rest["files"]["decisions.xz"],
        result=result,
    )
    write(out / "report.json", doc)
    audit(doc, motifs, rest, out)
    print(result["activities"], result["outcomes"], result["streams"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--chunk"]:
        chunk(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        p = argparse.ArgumentParser()
        p.add_argument("motifs", type=Path)
        p.add_argument("rest", type=Path)
        p.add_argument("output", type=Path)
        opts = p.parse_args()
        run(opts.motifs, opts.rest, opts.output)
