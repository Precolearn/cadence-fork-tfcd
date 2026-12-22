"""Cost of asking for a second demonstration, including indistinguishable failures."""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import gesture_eval as study
import vision_eval

from tfcd.artifacts import digest
from tfcd.retrace import agree
from tfcd.trace import ensure
from tfcd.viewpoint import motion, unproject

ROOT = study.ROOT
PAIRS = {
    "both_clear": ("clear", "clear"),
    "both_jitter": ("jitter", "jitter"),
    "clear_jitter": ("clear", "jitter"),
    "blank_clear": ("blank", "clear"),
    "clear_blank": ("clear", "blank"),
    "swap_clear": ("swap", "clear"),
    "clear_swap": ("clear", "swap"),
    "both_swapped": ("swap", "swap"),
    "consistent_error": ("clear", "clear"),
}
FILES = (
    "research/RETRACE_PROTOCOL.md",
    "tools/retrace_render.mjs",
    "tools/retrace_eval.py",
    "src/tfcd/retrace.py",
)


def sources():
    return {p: digest(ROOT / p) for p in FILES}


def evaluate(primary, folder):
    initial = json.loads((primary / "frames.json").read_bytes())
    more = json.loads((folder / "return.json").read_bytes())
    rows = {k: {t: Counter() for t in ("repeat", "reverse")} for k in PAIRS}
    for basis, a, b in zip(study.RIGS, initial["readings"], more["views"], strict=True):
        left = {k: motion(v) for k, v in zip(study.TESTS, a["trials"], strict=True)}
        right = {k: motion(v) for k, v in zip(study.TESTS, b, strict=True)}
        for path in study.PATHS:
            for title, (u, v) in PAIRS.items():
                wrong = title == "consistent_error"
                invalid = wrong or u in ("blank", "swap") or v in ("blank", "swap")
                actual = tuple(-d for d in path) if wrong else path
                first = left[(u, actual)]
                for method in ("repeat", "reverse"):
                    if method == "reverse":
                        back = right[(v, tuple(-d for d in reversed(actual)))]
                        approved = agree(first, back)
                    else:
                        duplicate = right[(v, actual)]
                        approved = bool(first.directions) and first.directions == duplicate.directions
                    outcome = tuple(unproject(basis, c) for c in first.directions)
                    if invalid:
                        mark = "unsafe" if approved else "withheld"
                    elif not approved:
                        mark = "quiet"
                    else:
                        mark = "correct" if outcome == path else "wrong"
                    rows[title][method][mark] += 1
    return dict(
        sources=sources(),
        original=digest(primary / "frames.json"),
        second=digest(folder / "return.json"),
        frames=more["frames"],
        input=more["digest"],
        counts=rows,
        physical_authority=False,
    )


def check(report, original, visits=None, folder=None):
    ensure(
        report["original"] == original["observations"] and report["sources"] == sources(),
        "different data",
    )
    ensure(report["physical_authority"] is False and set(report["counts"]) == set(PAIRS), "scope")
    for group in report["counts"].values():
        for name in ("repeat", "reverse"):
            ensure(sum(group[name].values()) == 384, "wrong denominator")
    if folder:
        ensure(evaluate(visits, folder) == report, "different outcomes")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("first", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    a.folder.mkdir()
    with (a.folder / "return.json").open("xb") as f:
        subprocess.run(
            ["node", "--experimental-default-type=module", str(ROOT / FILES[1])],
            input=vision_eval.dump(study.TESTS).encode(),
            stdout=f,
            check=True,
            timeout=180,
        )
    doc = evaluate(a.first, a.folder)
    check(doc, json.loads((a.first / "report.json").read_bytes()))
    vision_eval.write(a.folder / "report.json", doc)
    print(vision_eval.dump(doc["counts"]))


if __name__ == "__main__":
    main()
