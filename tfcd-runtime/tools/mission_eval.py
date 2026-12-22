"""Repeated real process restarts, unseen key reversals and actual simulator walks."""

import argparse
import itertools
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from tfcd.journal import MAX_RECORD, initialize, journal
from tfcd.lab import Lab
from tfcd.trace import ensure
from tfcd.worlds import NAMES, Plant

CELLS = list(itertools.product(range(5), repeat=2))
LABEL = "折角"


def problem(seed):
    rng = random.Random(51040 + seed)
    return (rng.choice([-1, 1]), rng.choice([-1, 1]))


def teach(agent, seed):
    dx, dy = problem(seed)
    agent.train("track", adaptive=True)
    answer = agent.reply("如果 " + ("右" if dx > 0 else "左") + " " + ("上" if dy > 0 else "下"))
    if "trial" not in answer:
        return []
    completed = agent.walk(answer["trial"], LABEL)
    ensure(completed["kind"] == "walk", "invalid first lesson")
    return answer["keys"]


def prompt(agent, seed, round_id, old, stats):
    plant = agent.worlds[agent.active]
    name = plant.name
    x = agent.mind.position[name]
    # Independent physical meaning for the two steps. Neither key is exposed to the agent.
    dx, dy = problem(seed)
    y = (x[0] + dx, x[1])
    z = (x[0] + dx, x[1] + dy)
    clipped = name == "tanks" and (y not in CELLS or z not in CELLS)
    expected = [x, (y[0] % 5, y[1]), (z[0] % 5, z[1] % 5)]
    before = agent.owner.current.digest
    recall = agent.reply("回想 " + LABEL)
    stats["retrieval"] += int(
        recall["kind"] == "memory"
        and LABEL in agent.mind.routines
        and agent.mind.routines[LABEL].receipt[:12] in recall["text"]
        and not recall["keys"]
        and "trial" not in recall
    )
    semantic = agent.reply("如果 " + LABEL)
    if clipped:
        stats["blocked"] += 1
        stats["abstained_at_boundary"] += int(semantic["kind"] == "abstain" and agent.mind.ready(name))
    else:
        stats["valid_words"] += 1
        stats["transferred"] += int(semantic["kind"] == "predict" and semantic["path"] == expected)
        pos = x
        actual = [x]
        for key in old:
            pos = plant.transition(pos, key)
            actual.append(pos)
        stats["old_keys"] += int(actual == expected)
    target, avoid = random.Random(100000 * seed + round_id).sample([p for p in CELLS if p != x], 2)
    answer = agent.reply(f"目標 {target[0]} {target[1]} 避開 {avoid[0]} {avoid[1]}")
    why = agent.reply("為什麼")
    ensure(
        before == agent.owner.current.digest
        and not any(v["physical_authority"] for v in (semantic, recall, answer, why)),
        "query authority",
    )
    ok = bool(
        answer["kind"] == "goal"
        and answer["path"][-1] == target
        and avoid not in answer["path"]
        and answer["sha256"] == why["sha256"] == before
        and "最短可行" in why["text"]
    )
    stats["routes"] += int(ok)
    if ok and "trial" in answer:
        result = agent.walk(answer["trial"], "")
        reached = result["kind"] == "walk" and agent.mind.position[name] == target
        stats["reached"] += int(reached)
        stats["walk_steps"] += len(answer["keys"])
    elif ok:
        ensure(len(answer["keys"]) > agent.mind.trial_budget, "lost eligibility")
        stats["depleted"] += 1
    prior = agent.owner.current
    segment = 1 + (seed + round_id) % 19
    signal = agent.apply({"action": "ground", "segment": segment})["ground"]
    report = agent.reply("三個感測器同意嗎")
    factual = signal["reference"] in report["text"] and signal["model"] == report["sha256"]
    for row in signal["rows"]:
        factual &= (
            row["body"] + ("推測為「" + row["word"] + "」" if row["word"] else "暫不判定")
        ) in report["text"]
        stats[
            "sensor_abstentions"
            if not row["word"]
            else "sensor_correct"
            if row["word"] == signal["reference"]
            else "sensor_wrong"
        ] += 1
    stats["sensor_quotes"] += int(factual)
    ensure(
        prior == agent.owner.current and not report["physical_authority"] and agent.token is None,
        "sensor escaped",
    )


def episode(root, seed, chunk, original):
    stats = Counter()
    sequence = []
    high = 0
    with journal(root) as disk:
        start = disk.current
        lab = Lab(disk, seed)
        ensure(not lab.mind.live and not lab.mind.trial_budget and not lab.token, "inherited authority")
        stats["restart"] += 1
        for index in range(6 * chunk, 6 * chunk + 6):
            group = index // 3 + 1
            for name in NAMES:
                lab.worlds[name] = Plant(name, seed, reverse=bool(group // 3 % 2))
            old = disk.current
            out = lab.cycle()
            name = out["world"]
            sequence.append(name)
            stats["cycles"] += 1
            stats["observations"] += out["steps"]
            stats["survey_steps"] += out["extra"]
            stats["stable"] += int(out["stable"])
            stats["ready"] += int(out["ready"])
            if group % 3 == 0:
                stats["flipped"] += 1
                stats["flip_ready"] += int(out["ready"])
            prompt(lab, seed, index, original, stats)
            ensure(
                disk.current.tick > old.tick and disk.current.reserved == old.reserved + 1800,
                "clock or reservation",
            )
            high = max(high, len(disk.current.encode()))
        baseline = disk.current
        phone = lab.replay()
        answer = lab.reply("感測活動統計")
        ensure(
            disk.current == baseline
            and answer["sha256"] == phone["sha256"]
            and not answer["physical_authority"],
            "phone memory",
        )
        stats["phone_windows"] += len(phone["rows"])
        stats["phone_correct"] += phone["correct"]
        last = disk.current
        return dict(
            seed=seed,
            chunk=chunk,
            first=start.digest,
            last=last.digest,
            ceiling=last.reserved,
            tick=last.tick,
            high=high,
            worlds=sequence,
            counts=dict(stats),
        )


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    total = Counter()
    lessons = 0
    failures = []
    with tempfile.TemporaryDirectory() as td, (folder / "segments.jsonl").open("x") as out:
        for seed in range(200, 220):
            root = Path(td) / str(seed)
            initialize(root)
            with journal(root) as j:
                original = teach(Lab(j, seed), seed)
                lessons += int(bool(original))
                last = j.current
            for chunk in range(12):
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--child",
                    str(root),
                    str(seed),
                    str(chunk),
                    json.dumps(original),
                ]
                job = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
                if job.returncode != 0:
                    failures.append(dict(seed=seed, chunk=chunk, stderr=job.stderr.decode()[-1800:]))
                    break
                row = json.loads(job.stdout)
                with journal(root, floor=last.reserved, min_generation=last.generation) as check:
                    ensure(
                        row["first"] == last.digest and row["last"] == check.current.digest,
                        "interprocess divergence",
                    )
                    last = check.current
                ensure(row["high"] <= MAX_RECORD, "record budget")
                total.update(row["counts"])
                records.append(row)
                out.write(json.dumps(row, sort_keys=True) + "\n")
                out.flush()
            print(seed, total["cycles"], total["ready"], total["reached"], len(failures), flush=True)
    report = dict(
        schema="tfcd.mission.v1",
        protocol="research/MISSION_PROTOCOL.md",
        randomness="OS",
        lessons=lessons,
        failures=failures,
        max_record=max((r["high"] for r in records), default=0),
        totals=dict(total),
        worlds=dict(Counter(w for r in records for w in r["worlds"])),
        segments=records,
    )
    with (folder / "mission.json").open("x") as f:
        json.dump(report, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    print(dict(total))
    ensure(not failures and total["cycles"] == 1440, "incomplete integration exercise")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--child", nargs=4, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child:
        path, seed, chunk, keys = args.child
        print(json.dumps(episode(Path(path), int(seed), int(chunk), json.loads(keys))))
    else:
        run(args.output)
