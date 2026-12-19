"""Check isolated vs in-context old-task recall, and verify episode 7 continuations."""

import copy
import itertools
import json
from pathlib import Path

import cadence as cd
from benchmarks.tcfd import resume

ROOT = Path(__file__).resolve().parent


def old_windows(agent):
    answers = []
    for frames in itertools.product(range(2), repeat=4):
        if agent.lm is not None:
            choice = agent.lm._choose(frames)
        else:
            frozen = copy.deepcopy(agent.brain)
            for token in frames:
                choice = int(frozen.act(resume.duel.life.ROWS[token], greedy=True)[0])
        answers.append(choice)
    return answers


def replay(row):
    variant, seed, spaced = row["arm"], row["seed"], row["revisit"]
    agent = resume.duel.Participant(variant, seed)
    stream = resume.duel.stream(seed, spaced)
    observed = {}
    for i, expected in enumerate(row["episodes"], 1):
        phase, batch = next(stream)
        result = agent.cycle(batch)
        if (
            result["actions"] != expected["actions"]
            or result["work"] != expected["work"]
            or agent.old_skill() != expected["probe"]
            or phase != expected["phase"]
        ):
            raise ValueError(f"replay mismatch at {variant} seed {seed} episode {i}")
        if i in (3, 19):
            observed[i] = old_windows(agent)
        if i == 7 and seed == 6 and not spaced and variant in ("reuse", "lm"):
            path = ROOT / f"{variant}-7"
            if not path.exists():
                resume.save(agent, path, seed=seed, revisit=spaced, completed=i)
            agent, meta = resume.load(path)
            stream = resume.remaining(meta)
    return dict(arm=variant, seed=seed, revisit=spaced, windows=observed)


def main():
    source = ROOT / "duel_receipt.json"
    ok, reason = cd.Receipt.verify(source, sources=resume.duel.sources())
    if not ok:
        raise ValueError(reason)
    original = cd.Receipt.read(source)
    checks = []
    for row in original.body["runs"]:
        if row["arm"] in ("raw", "lm") or (
            row["arm"] == "reuse" and row["seed"] == 6 and not row["revisit"]
        ):
            r = replay(row)
            print(
                r["arm"],
                r["seed"],
                r["revisit"],
                [sum(i % 2 == x for i, x in enumerate(v)) for v in r["windows"].values()],
                flush=True,
            )
            checks.append(r)
    (ROOT / "windows.json").write_text(
        json.dumps({"receipt": original.digest, "replays": checks}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
