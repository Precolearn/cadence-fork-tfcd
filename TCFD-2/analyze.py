"""Rebuild the TCFD comparison from the source-bound receipt in this folder."""

import csv
import json
import statistics as st
from itertools import product
from pathlib import Path

import cadence as cd
from benchmarks.tcfd import duel

ROOT = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verified():
    source = ROOT / "duel_receipt.json"
    ok, reason = cd.Receipt.verify(source, sources=duel.sources())
    check(ok, reason)
    receipt = cd.Receipt.read(source)
    body = receipt.body
    check(receipt.kind == "tcfd_duel" and body["trials"] == 96, "wrong protocol")
    panel = set(product(body["arms"], body["seeds"], (True, False)))
    rows = []
    for r in body["runs"]:
        arm, seed, spaced = r["arm"], r["seed"], r["revisit"]
        panel.remove((arm, seed, spaced))
        early = []
        for i, (e, (phase, batch)) in enumerate(
            zip(r["episodes"], duel.stream(seed, spaced), strict=True), 1
        ):
            actions, probe, w = e["actions"], e["probe"], e["work"]
            check(e["phase"] == phase and set(actions) <= set("01"), "bad stream")
            scores = duel.life.score(phase, batch, actions)
            check(all(e[k] == v for k, v in scores.items()), "mismatched scores")
            check(
                len(probe["choices"]) == 2
                and probe["hits"] == sum(a == j for j, a in enumerate(probe["choices"])),
                "bad probe",
            )
            check(
                w["executions"]
                == w["outcomes"]
                == w["proposals"] - 1
                == 96 + int(phase != "direct"),
                "bad feedback count",
            )
            check(w["losses"] == 96 - e["hits"] - e["revisit_hits"], "bad loss count")
            if i in (8, 12, 16):
                early.extend(
                    [
                        int(a) == target
                        for a, (cue, _, target) in zip(actions, batch, strict=True)
                        if cue is not None
                    ][:24]
                )
        m = duel.summary(r)
        rows.append(
            dict(
                arm=arm,
                seed=seed,
                schedule="spaced" if spaced else "blocked",
                accuracy=m["all_choices"],
                excluding_revisits=m["overall"],
                post_switch_24=st.mean(early),
                old_initial=m["old"][0] / 2,
                old_final=m["old"][-1] / 2,
                passed=m["passed"],
                updates=m["updates"],
                cpu_s=m["cpu_s"],
                elapsed_s=m["elapsed_s"],
                joules=m["package_j"],
                parking_events=m["park"],
                restorations=m["restore"],
                accuracy_curve=[e["hits"] / e["trials"] for e in r["episodes"]],
                old_curve=[e["probe"]["hits"] / 2 for e in r["episodes"]],
                events=[(e.get("event") or {}).get("kind") for e in r["episodes"]],
            )
        )
    check(not panel, "missing paired arms")
    return rows


def main():
    rows = verified()
    with (ROOT / "comparison.csv").open("w", newline="") as output:
        fields = [k for k in rows[0] if k not in {"accuracy_curve", "old_curve", "events"}]
        table = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        table.writeheader()
        table.writerows(rows)
    for schedule in ("blocked", "spaced"):
        print(
            schedule,
            "accuracy early old_initial old_final CPU elapsed updates passed parks restores",
        )
        for arm in duel.ARMS:
            group = [r for r in rows if r["arm"] == arm and r["schedule"] == schedule]
            if group:
                print(
                    arm,
                    *[
                        round(st.mean(r[k] for r in group), 4)
                        for k in (
                            "accuracy",
                            "post_switch_24",
                            "old_initial",
                            "old_final",
                            "cpu_s",
                            "elapsed_s",
                            "updates",
                        )
                    ],
                    *[
                        sum(r[k] for r in group)
                        for k in ("passed", "parking_events", "restorations")
                    ],
                )
    template = (ROOT / "template.html").read_text(encoding="utf-8")
    (ROOT / "comparison.html").write_text(
        template.replace("/*ROWS*/", json.dumps(rows, allow_nan=False)), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
