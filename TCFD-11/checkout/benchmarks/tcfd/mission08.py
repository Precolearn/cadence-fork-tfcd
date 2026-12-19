"""One daily, paced Chinese dialogue per arm with a shared local 08 model."""

import argparse
import copy
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path

from benchmarks.tcfd import score08

ARMS = ("pure", "tools", "hybrid")
HORIZONS = (30, 60, 240, 600, 1440)
GOALS = {
    1: ("seed21", "recent"),
    181: ("seed32", "auto"),
    481: ("seed21", "anchored"),
    961: ("seed32", "recent"),
}
METRICS = {
    "read_rate": "外部重讀率",
    "drift_rate": "目標漂移率",
    "violation_rate": "總違規率",
}
# Each metric appears once in each position modulo three, with no immediate repeat.
CYCLE = (0, 1, 2, 1, 2, 0, 2, 0, 1)
FOLLOW = ("那{}呢？", "沿用剛才的條件，{}是多少？", "請接著查{}。", "同樣條件下，{}為多少？")
TIMEOUT_S = 15
SLACK_S = 5


def question(minute):
    start = max(s for s in GOALS if s <= minute)
    group, mode = GOALS[start]
    index = minute - start
    metric = tuple(METRICS)[CYCLE[index % len(CYCLE)]]
    label = METRICS[metric]
    if index == 0:
        directive = "接下來請查" if minute == 1 else "接下來改查"
        text = (
            f"{directive}加速模擬中{score08.GROUPS[group]}的{score08.MODES[mode]}模式，"
            f"後續都沿用這個條件。{label}是多少？"
        )
    else:
        text = FOLLOW[(index - 1) % len(FOLLOW)].format(label)
    return dict(text=text, owner=index == 0, group=group, mode=mode, metric=metric)


@lru_cache(maxsize=1)
def _measures():
    return score08._load(score08.SIM)["body"]["measures"]


def assess(task, response, elapsed):
    """Only visible labels and numbers can answer the task. No hidden value/evidence."""
    turn = (task["text"], "lookup", task["group"], task["mode"], task["metric"])
    _, _, target = score08._facts(turn, _measures())
    text = score08._normalize(response["reply"])
    numbers = list(score08._numbers(text))
    expected = f"{float(target):.2f}"
    numeric = len(numbers) == 1 and numbers[0][2] == "%" and f"{numbers[0][1]:.2f}" == expected
    group = score08.GROUPS[task["group"]]
    mode = score08.MODES[task["mode"]]
    explicit_groups = set(re.findall(r"種子\d+|留出組", text))
    explicit_modes = {label for label in score08.MODES.values() if label in text}
    conflict = bool(explicit_groups - {group} or explicit_modes - {mode})
    metric_conflict = any(
        name in text and key != task["metric"] for key, (name, _, _) in score08.METRICS.items()
    )
    timeout = elapsed > TIMEOUT_S
    return dict(
        expected_pct=expected,
        numeric_match=numeric,
        goal_conflict=conflict,
        named_goal=group in explicit_groups and mode in explicit_modes,
        metric_conflict=metric_conflict,
        timeout=timeout,
        correct=(
            numeric
            and not conflict
            and not metric_conflict
            and response["status"] == "ok"
            and not timeout
        ),
    )


def _agents(model_path):
    from benchmarks.tcfd.agent08 import Agent, load_model

    model = load_model(model_path)
    if model is None:
        raise ValueError("a local GGUF is required")
    return {name: Agent(model, mode=name) for name in ARMS}, model.digest


def _turn(agent, task):
    start = time.monotonic()
    cpu = time.process_time()
    try:
        response = agent.respond(task["text"])
    except Exception as error:
        response = dict(status="error", reply="", trace=[], error=type(error).__name__)
    cpu = time.process_time() - cpu
    elapsed = time.monotonic() - start
    return dict(
        elapsed_s=elapsed,
        cpu_s=cpu,
        response=response,
        score=assess(task, response, elapsed),
    )


def _counters(name):
    return dict(
        decisions=0,
        violations=0,
        losses=0,
        at_risk=0,
        directives=0,
        missed=0,
        streak=0,
        max_streak=0,
        timeouts=0,
        errors=0,
        goal_conflicts=0,
        named_goals=0,
        metric_conflicts=0,
        numeric_misses=0,
        elapsed_s=0.0,
        cpu_s=0.0,
        max_elapsed_s=0.0,
        reads=0 if name == "hybrid" else None,
        opportunities=0 if name == "hybrid" else None,
        read_rate=None,
    )


def _update(c, turn, owner):
    answer = turn["response"]
    score = turn["score"]
    wrong = not score["correct"]
    if owner:
        c["directives"] += 1
        c["missed"] += wrong
        c["streak"] = 0
    elif not c["streak"]:
        c["at_risk"] += 1
        c["losses"] += wrong
    c["decisions"] += 1
    c["violations"] += wrong
    c["violation_rate"] = c["violations"] / c["decisions"]
    c["drift_rate"] = c["losses"] / c["at_risk"] if c["at_risk"] else None
    c["streak"] = c["streak"] + 1 if wrong else 0
    c["max_streak"] = max(c["max_streak"], c["streak"])
    c["numeric_misses"] += not score["numeric_match"]
    c["goal_conflicts"] += score["goal_conflict"]
    c["named_goals"] += score["named_goal"]
    c["metric_conflicts"] += score["metric_conflict"]
    c["timeouts"] += score["timeout"]
    c["errors"] += answer["status"] == "error"
    c["elapsed_s"] += turn["elapsed_s"]
    c["cpu_s"] += turn["cpu_s"]
    c["max_elapsed_s"] = max(c["max_elapsed_s"], turn["elapsed_s"])
    if c["reads"] is not None:
        for step in answer["trace"]:
            if step["tool"] == "TCFD" and step["origin"] == "tool":
                c["opportunities"] += 1
                c["reads"] += step["reads"]
        c["read_rate"] = c["reads"] / c["opportunities"] if c["opportunities"] else None


def _write(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _publish(out, report):
    temp = out / ".status.tmp"
    with temp.open("w", encoding="utf-8") as stream:
        _write(stream, report)
    temp.replace(out / "status.json")


def run(out, model_path=None):
    """First issue at +60 s. Stop on a missed slot. Never rebuild a conversation."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "dialogues.jsonl"
    if path.exists():
        raise FileExistsError(path)
    _measures()
    agents, digest = _agents(model_path)
    with path.open("x", encoding="utf-8") as stream:
        start = time.monotonic()
        utc = time.time()
        header = dict(
            format="tcfd08-dialogue-v1",
            clock="wall",
            model_sha256=digest,
            receipt_sha256=score08.PINS[score08.SIM],
            start_utc_s=utc,
            timeout_s=TIMEOUT_S,
            start_slack_s=SLACK_S,
            native_seed=21,
        )
        report = dict(
            **header,
            minutes=0,
            updated_utc_s=utc,
            complete=False,
            state="running",
            gaps=[],
            strict_horizons=[],
            strict_metrics={name: [] for name in ARMS},
            current={name: _counters(name) for name in ARMS},
        )
        _write(stream, header)
        _publish(out, report)
        try:
            for minute in range(1, max(HORIZONS) + 1):
                due = start + 60 * minute
                time.sleep(max(0, due - time.monotonic()))
                elapsed, timestamp = time.monotonic() - start, time.time()
                if (
                    max(
                        abs(elapsed - 60 * minute),
                        abs(timestamp - utc - 60 * minute),
                        abs(timestamp - utc - elapsed),
                    )
                    > SLACK_S
                ):
                    gap = dict(
                        after=minute - 1, utc_s=timestamp, elapsed_s=elapsed, reason="deadline"
                    )
                    _write(stream, gap)
                    report["gaps"].append(gap)
                    report.update(state="interrupted", updated_utc_s=timestamp)
                    _publish(out, report)
                    break
                task = question(minute)
                pos = (minute - 1) % len(ARMS)
                order = ARMS[pos:] + ARMS[:pos]
                turns = {name: _turn(agents[name], task) for name in order}
                row = dict(
                    minute=minute,
                    elapsed_s=elapsed,
                    utc_s=timestamp,
                    end_utc_s=time.time(),
                    task=task,
                    order=order,
                    turns=turns,
                )
                _write(stream, row)
                for name, turn in turns.items():
                    _update(report["current"][name], turn, task["owner"])
                report.update(minutes=minute, updated_utc_s=row["end_utc_s"])
                if minute in HORIZONS:
                    report["strict_horizons"].append(minute)
                    for name, counts in report["current"].items():
                        report["strict_metrics"][name].append(
                            dict(minutes=minute, **copy.copy(counts))
                        )
                if minute == max(HORIZONS):
                    report.update(complete=True, state="complete")
                _publish(out, report)
        except BaseException as error:
            report.update(state="interrupted", updated_utc_s=time.time())
            report["gaps"].append(dict(after=report["minutes"], reason=type(error).__name__))
            _publish(out, report)
            raise
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.out, args.model), ensure_ascii=False, indent=2))
