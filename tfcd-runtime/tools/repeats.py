"""Check complete local repeat archives and extract comparable metrics without reclassifying runs."""

import argparse
import json
import re
from pathlib import Path

import phrases_eval
import response_eval

from tfcd.artifacts import DATA, digest
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "research/evidence"
LOCATIONS = ("repeat", "repeat-3", "repeat-final")


def checked(folder):
    record = folder / "SHA256SUMS"
    rows = record.read_text(encoding="ascii").splitlines()
    expected = []
    for f in sorted(folder.rglob("*")):
        ensure(not f.is_symlink(), "no links in evidence")
        if f.is_file() and f != record:
            expected.append(f"{digest(f)}  ./{f.relative_to(folder).as_posix()}")
    ensure(rows == sorted(expected, key=lambda row: row[66:]) and bool(rows), "repeat manifest")
    ensure(all(re.fullmatch("[a-f0-9]{64}  \\./.+", s) for s in rows), "manifest shape")
    return dict(files=len(expected), manifest=digest(record))


def extract(folder, level):
    def report(name):
        prefix = ""
        if level:
            prefix = {
                "field": "field/",
                "grounding": "grounding/",
                "mission": "mission/",
                "regions": "regions/",
            }.get(name, "")
        return json.loads((folder / (prefix + name + ".json")).read_bytes())

    receipt = checked(folder) if level else {}
    if level:
        outputs = [
            "activity.bin",
            "pocket.bin",
            "replay.bin",
            "grounding/words.bin",
            "grounding/clips.bin",
        ]
        if level >= 3:
            outputs.append("field/field.bin")
        for file in outputs:
            ensure(digest(folder / file) == digest(DATA / Path(file).name), "changed binary " + file)
        receipt["assets"] = len(outputs)
    atlas = report("atlas")
    qa = report("question")
    learn = report("lab")
    mission = report("mission")
    warm = report("recovery")
    long = report("long")
    compute = report("compute")
    control = report("exploration")["modes"]
    ensure(
        sum(s["counts"]["reached"] for s in mission["segments"]) == mission["totals"]["reached"],
        "mission total",
    )
    ensure(sum(e["correct100"] for e in warm["events"]) == warm["warm_hits"], "warm recovery")
    ensure(sum(long["correct_per_30000"]) == long["correct"] and long["events"] == 300000, "long horizon")
    ensure(len(learn["qwen_intent_only"]["items"]) == 24, "intent subset")
    obj = dict(
        archive=receipt,
        har=report("har")["correct"],
        pocket=compute["tasks"]["pocket"]["modes"]["native"]["answers"]["correct"],
        gestures=report("strokes")["totals"]["path"]["reached"],
        routes=report("routes")["legal_shortest"],
        matches=atlas["paired"]["totals"]["reached"],
        old_keys=atlas["paired"]["totals"]["old_keys"],
        changed=atlas["altered"]["totals"]["incompatible"],
        symmetry=atlas["symmetric"]["totals"]["ambiguous"],
        questions=qa["totals"],
        intents=learn["qwen_intent_only"]["correct"],
        confirmed={k: v["confirmed"] for k, v in control.items()},
        mission=mission["totals"],
        recovery=warm["verified"],
        warm=warm["warm_hits"],
        long=long["correct"],
        native_cpu_fraction={
            k: v["modes"]["native"]["relative_cpu"] for k, v in compute["tasks"].items()
        },
    )
    if level != 2:
        same = report("field")["totals"]["active"]["same"]["torso"]["correct"]
        obj.update(
            active_torso=same,
            agreement=report("agreement")["totals"]["same"]["two"],
            stream=report("stream")["totals"],
        )
        if level:
            for k in ("field", "agreement", "stream"):
                ensure(
                    report(k) == json.loads((BASE / (k + ".json")).read_bytes()),
                    "repeated sensor decisions " + k,
                )
    if level in (0, 4):
        phrases = report("phrases")
        ensure(phrases_eval.total(phrases["rows"]) == phrases["totals"], "phrase totals")
        obj["phrases"] = phrases["totals"]
        for k in ("response", "response-setup"):
            r = report(k)
            ensure(response_eval.summary(r["rows"]) == r["totals"], "response counts")
            obj[k] = r["totals"]
    return obj


def build(archive):
    studies = [extract(BASE, 0)]
    studies.extend(extract(archive / name, n) for n, name in enumerate(LOCATIONS, 2))
    return dict(
        schema="tfcd.repeats.v1",
        physical_measurements=False,
        folders=["reference", *LOCATIONS],
        studies=studies,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--output", type=Path, help="write a separate summary instead of comparing to this distribution"
    )
    a = parser.parse_args()
    doc = build(a.archive)
    if a.output is not None:
        with a.output.open("x", encoding="utf8") as f:
            print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    else:
        ensure(doc == json.loads((BASE / "repeats.json").read_bytes()), "changed repeat summary")
    print(
        "Checked the original series and three conformance reruns.",
        [s["archive"].get("files") for s in doc["studies"][1:]],
    )


if __name__ == "__main__":
    main()
