"""Offline, single-process simulation only. Record the nibbles, never a live token."""

import argparse
import json
import lzma
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import utter_eval as u

from tfcd import intervention
from tfcd.artifacts import digest, write
from tfcd.trace import ensure

LIMIT = 4_194_304
SCHEMA = "tfcd.utter.draws.v1"


def sources():
    return u.sources() | {
        str(p.relative_to(u.ROOT)): digest(p)
        for p in [
            u.ROOT / "research/UTTER_REPLAY_PROTOCOL.md",
            u.ROOT / "tools/utter_replay.py",
            u.ROOT / "src/tfcd/intervention.py",
            u.ROOT / "src/tfcd/continuity.py",
            *sorted((u.ROOT / "agency/src").glob("*.rs")),
        ]
    }


@contextmanager
def stream(expected=None):
    if expected is not None:
        ensure(0 < len(expected) <= LIMIT and max(expected) < 16, "invalid simulation draws")
    used = bytearray()
    get = intervention._FRESH

    @intervention._DRAW
    def draw():
        try:
            if len(used) >= LIMIT:
                return 16
            v = get() if expected is None else expected[len(used)]
            if not 0 <= v < 16:
                return 16
            used.append(v)
            return v
        except BaseException:
            return 16

    with patch.object(intervention, "_FRESH", draw):
        yield used
    ensure(used and (expected is None or used == expected), "unconsumed simulation draws")


def inspect(row):
    seed = row["seed"]
    truth = {x: y for _, x, y in u.language(row["signs"])}
    questions = []
    previous = None
    for record in row["trace"]:
        if record[0] == "question":
            page = record[2]
            questions.append(page["sentence"])
            y = truth[page["sentence"]]
            ensure(
                page["source"] == ("tutor" if row["auto"] else "personal")
                and page["observed"] == page["goal"] == y
                and page["world"] == "track"
                and page["tick"] == record[1][1]
                and page["path"]
                == u.path("track", page["path"][0], y)
                == u.check_keys("track", seed, page["path"][0], page["keys"])
                and page["receipt"] == previous[2],
                "invalid practice",
            )
        else:
            ensure(record[0] == "explore", "unexpected event")
        previous = record[1]
    ensure(row["questions"] == questions and u.TRIALS[0] not in questions, "incorrect teaching order")
    for r, (kind, x, y) in zip(row["answers"], u.language(row["signs"]), strict=True):
        ensure(r[:3] == [kind, x, y], "different test set")

    def validate(item, world, q, flipped=False):
        y = truth[q]
        start = item["origin"]
        target = u.path(world, start, y)
        ensure(
            item["world"] == world
            and item["request"] == q
            and item["expected"] == y
            and item["possible"] == bool(target),
            "different evaluation",
        )
        if item["status"] == "held":
            ensure("record" not in item and not item["correct"], "unexpected movement")
            return
        p = item["record"]
        actual = u.check_keys(world, seed, start, p["keys"], flipped)
        ensure(
            p["world"] == world
            and p["sentence"] == q
            and p["path"] == actual
            and p["goal"] == y
            and p["receipt"] == item["before"][2]
            and p["tick"] == item["after"][1]
            and p["tick"] - item["before"][1] == len(p["keys"])
            and item["correct"] == (p["observed"] == y and actual == target),
            "different actions",
        )

    for w in u.WORLDS:
        for i, (r, q) in enumerate(zip(row["tests"][w], u.TRIALS, strict=True)):
            validate(r, w, q)
            if w != "track":
                original = row["tests"]["track"][i].get("record", {}).get("keys")
                ensure(r.get("old") == original, "different copy control")
                if original:
                    copy = u.check_keys(w, seed, r["origin"], original)
                    ensure(
                        copy == r["copy"] and r["copied"] == (copy == u.path(w, r["origin"], truth[q])),
                        "different copied path",
                    )
    for k in ("change", "recover"):
        validate(row[k], "gear", u.TRIALS[0], True)


def historic(doc, folder=None):
    u.audit(doc, folder)
    if folder is not None:
        for seed, _, auto in u.sequence():
            with lzma.open(folder / f"{seed}-{int(auto)}.xz") as f:
                inspect(json.load(f))


def audit(doc, folder=None, *, replay=False):
    ensure(
        doc["schema"] == SCHEMA
        and doc["files"] == sources()
        and 0 < doc["draws"] <= LIMIT
        and len(doc["sha256"]) == 64,
        "wrong study",
    )
    subject = doc["study"]
    historic(subject, folder)
    if folder is None:
        return
    tape = folder / "nibbles.bin"
    ensure(
        tape.stat().st_size == doc["draws"]
        and digest(tape) == doc["sha256"]
        and json.loads((folder / "report.json").read_bytes()) == subject,
        "different draws",
    )
    numbers = tape.read_bytes()
    ensure(max(numbers) < 16, "invalid draw")
    if replay:
        with stream(numbers):
            u.audit(subject, folder, replay=True)


def run(folder, tape):
    expected = None
    if tape is not None:
        ensure(tape.stat().st_size <= LIMIT, "oversize tape")
        expected = tape.read_bytes()
    with stream(expected) as used:
        u.run(folder)
    target = folder / "nibbles.bin"
    target.write_bytes(used)
    doc = dict(
        schema=SCHEMA,
        files=sources(),
        draws=len(used),
        sha256=digest(target),
        study=json.loads((folder / "report.json").read_bytes()),
    )
    audit(doc, folder)
    write(folder / "review.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--tape", type=Path)
    args = p.parse_args()
    run(args.folder, args.tape)
