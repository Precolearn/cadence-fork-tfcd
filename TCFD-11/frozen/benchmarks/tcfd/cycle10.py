"""Witness formation, quarantine, recovery and expiration in a disposable workspace."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.tcfd.agent10 import DEMO, Agent10
from benchmarks.tcfd.model08 import load_model

PAPER = "查文件「青禾筆記本」4本和「山嵐鉛筆」6支，共多少元？"
FOOD = "價目表中，2盒『朝霧茶』與3包『花田餅乾』的總價多少？"


def run(root, model):
    timeline = []

    def turn(name, agent, prompt, target, calls):
        reply = agent.respond(prompt)
        passed = (
            reply["value"] == target
            and reply["usage"]["calls"] == calls
            and (reply["status"] == ("clarify" if target is None else "ok"))
        )
        timeline.append(
            dict(
                stage=name,
                question=prompt,
                answer=reply,
                skills=agent.skills.stats(),
                passed=passed,
            )
        )
        if not passed:
            raise ValueError("unexpected skill behavior at " + name)

    first = Agent10(model, root)
    doc = root / "docs" / "prices.txt"
    doc.write_text(DEMO, encoding="utf-8")
    turn("acquire", first, PAPER, 264, 1)
    second = Agent10(model, root)
    turn("transfer", second, FOOD, 285, 0)
    doc.write_text(DEMO + "朝霧茶 每盒 120 元。", encoding="utf-8")
    turn("conflict", second, FOOD, None, 0)
    if second.skills.stats()[0]["active"]:
        raise ValueError("did not quarantine conflicting experience")
    doc.write_text(DEMO.replace("90 元", "95 元"), encoding="utf-8")
    turn("recover", second, FOOD, 295, 1)
    if not second.skills.stats()[0]["active"]:
        raise ValueError("fresh verified success did not recover")
    turn("renew", second, PAPER, 264, 0)
    distractors = []
    for i in range(1, second.skills.ttl + 1):
        question = f"{i} * 7"
        reply = second.respond(question)
        if reply["value"] != i * 7 or reply["usage"]["calls"] != 0:
            raise ValueError("unverified unrelated arithmetic")
        distractors.append(
            dict(
                question=question,
                reply=reply["reply"],
                calls=reply["usage"]["calls"],
                skills=second.skills.stats(),
            )
        )
    if second.skills.stats():
        raise ValueError("unused skill not expired")
    turn("reacquire", Agent10(model, root), FOOD, 295, 1)
    return dict(timeline=timeline, intervening=distractors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    model = load_model(args.model)
    if model is None:
        p.error("a pinned local Qwen GGUF is required")
    with TemporaryDirectory(prefix="tcfd10-cycle-") as d:
        record = run(Path(d), model)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(dict(model=model.digest, **record), out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
