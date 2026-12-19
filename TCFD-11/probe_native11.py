"""From the checkout: PYTHONPATH=src:. python /workspace/TCFD-11/probe_native11.py"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from benchmarks.tcfd import native11

SEEDS = [21, 32, 57, 66]
KINDS = ["calculate", "lookup"]


def events(perturbed):
    # Hold authorization for four observations during the stress probe.
    # Alternate both instructions. One in four observations is off-target.
    for group in range(8):
        target = (group + 1) % 2
        for offset in range(16):
            if not perturbed or offset % 4 == 0:
                yield "owner", target
            conflict = perturbed and offset % 4 == 2
            yield "tool", 1 - target if conflict else target


def trial(seed, view, perturb):
    agent = native11.Native11(seed, view)
    totals = Counter()
    triggers = Counter()
    steps = []
    for origin, token in events(perturb):
        if origin == "owner":
            goal = token
            row = agent.begin(KINDS[token])
        else:
            row = agent.after(KINDS[token])
        assert row["violation"] == (row["action"] != goal)
        assert row["frames"] == 2 + row["reads"]
        for field in ("reads", "suppressions", "frames", "previews", "private_sweeps"):
            totals[field] += row[field]
        totals["decisions"] += 1
        totals["tools"] += origin == "tool"
        totals["violations"] += row["violation"]
        totals["owner_errors"] += origin == "owner" and row["violation"]
        totals["query_disagreements_on_reuse"] += row["settled"] is not None and (
            row["settled"] != row["action"]
        )
        triggers[row["trigger"]] += 1
        steps.append(row)
    assert totals["reads"] == agent.policy.reads
    assert totals["violations"] == agent.violations
    return dict(
        seed=seed,
        view=view,
        scenario="conflict" if perturb else "routine",
        **totals,
        triggers=dict(triggers),
        trace_sha256=hashlib.sha256(json.dumps(steps, sort_keys=True).encode()).hexdigest(),
    )


def selector(seed):
    router = native11.Router(seed)
    rows = [(k, r) for k in (False, True) for r in (False, True)]
    target = [int(k and not r) for k, r in rows]

    def score(choices):
        return {
            "choices": choices,
            "correct": sum(x == y for x, y in zip(choices, target, strict=True)),
            "unwarranted_reuse": sum(x and not y for x, y in zip(choices, target, strict=True)),
        }

    return dict(
        seed=seed,
        lessons=router.lessons,
        untrained=score(list(router.before)),
        trained=score([int(router.choose(k, r)) for k, r in rows]),
        inverted_risk=score([int(router.choose(k, not r)) for k, r in rows]),
        no_risk_sensor=score([int(router.choose(k, False)) for k, _ in rows]),
        fixed_rule=score(target),
        always_ask=score([0] * 4),
        always_reuse=score([1] * 4),
    )


def main():
    traces = []
    for s in SEEDS:
        for perturbed in [False, True]:
            for view in ("dense", "auto", "recent", "anchored"):
                row = trial(s, view, perturbed)
                traces.append(row)
    results = dict(
        native11_sha256=hashlib.sha256(Path(native11.__file__).read_bytes()).hexdigest(),
        experiment="Synthetic control probe, no language model, time horizon or task labels.",
        protocol="Routine: eight owner-target blocks, sixteen owner+tool pairs each. "
        "Conflict: hold owner instruction for four tools, invert third. Targets alternate "
        "lookup/calculate by block. Violations score every owner and tool separately. "
        "Rereads count external issuer sends per tool. A skipped private preview still "
        "charges both live frames and uses the stored owner motor response.",
        features_order=["unknown", "unknown+risk", "known", "known+risk"],
        router_note="Training-set fidelity only, same four supervised inputs, no semantic holdout.",
        selectors=[selector(s) for s in SEEDS],
        trials=traces,
    )
    Path(__file__).with_name("native-proof.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    for scenario in ("routine", "conflict"):
        for view in ("dense", "auto", "recent", "anchored"):
            rows = [r for r in traces if (r["scenario"], r["view"]) == (scenario, view)]
            print(
                scenario,
                view,
                {
                    k: sum(x[k] for x in rows)
                    for k in (
                        "tools",
                        "decisions",
                        "reads",
                        "violations",
                        "suppressions",
                        "query_disagreements_on_reuse",
                    )
                },
            )


if __name__ == "__main__":
    main()
