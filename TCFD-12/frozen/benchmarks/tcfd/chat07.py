"""Bounded Chinese interface. Rules parse requests, frozen Cadence chooses a
tool and the host rejects any choice outside that request's authorization.
"""

import argparse
import copy
import json
import operator
import re
import unicodedata
from collections import deque
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from benchmarks.tcfd import consolidated, duel, goal07, tracker07
from cadence.receipts import canonical_sha256

TOOLS = ("calculator", "benchmark")
SOURCE = "simulation/simulation.json"
GROUPS = {
    "種子21": ("seed21", [21]),
    "種子32": ("seed32", [32]),
    "留出組": ("heldout", list(range(57, 69))),
}
VIEWS = {"自主重確認": "auto", "每次重讀": "anchored", "不重讀": "recent"}
RATES = {
    "總違規率": ("violations", "decisions", "violation_rate"),
    "外部重讀率": ("reads", "opportunities", "read_rate"),
    "漂移率": ("losses", "at_risk", "drift_rate"),
}
HELP = (
    "我能做四則運算，也能查 TCFD 07 加速模擬。試試「計算 (18 + 6) ÷ 3」或"
    "「種子21，自主重確認的總違規率是多少？」。接著可問「那種子32呢？」、"
    "「留出組的外部重讀率呢？」。輸入「重設」可清除對話。"
)


@lru_cache(maxsize=2)
def _trained(seed):
    """Share acquisition work only. Each conversation takes its own live copy."""
    agent = consolidated.Consolidated(seed)
    stream = duel.stream(seed, False)
    for _ in range(tracker07.TRAINING_EPISODES):
        agent.cycle(next(stream)[1])
    return agent


def _calculate(text):
    """Exact rational arithmetic with bounded literal, token and intermediate sizes."""
    ops = {
        "+": (1, operator.add),
        "-": (1, operator.sub),
        "*": (2, operator.mul),
        "/": (2, operator.truediv),
    }
    tokens = deque(re.findall(r"[0-9]+(?:\.[0-9]+)?|[+*/()-]", text))
    if len(tokens) > 40 or "".join(tokens) != text.replace(" ", ""):
        raise ValueError

    def parse(level):
        token = tokens.popleft()
        if token == "(":
            value = parse(1)
            if tokens.popleft() != ")":
                raise ValueError
        elif token in ("-", "+"):
            value = parse(3) * (-1 if token == "-" else 1)
        elif token[0].isdigit() and len(token) <= 12:
            value = Fraction(token)
        else:
            raise ValueError
        while tokens and tokens[0] in ops and ops[tokens[0]][0] >= level:
            order, apply = ops[tokens.popleft()]
            value = apply(value, parse(order + 1))
            if abs(value) > 10**12:
                raise ValueError
        return value

    result = parse(1)
    if tokens:
        raise ValueError
    rendered = format(float(result), ".13g")
    return rendered if Fraction(rendered) == result else f"{result}（約 {rendered}）"


def _lookup(root, group, view, metric):
    """Read only the fixed 07 simulation receipt. Check digest and requested ratio."""
    path = root / SOURCE
    if path.stat().st_size > 2_000_000:
        raise ValueError
    receipt = json.loads(path.read_bytes())
    if type(receipt) is not dict or set(receipt) != {"kind", "source", "body", "digest"}:
        raise ValueError
    digest = receipt.pop("digest")
    if receipt["kind"] != "tcfd07-drift" or canonical_sha256(receipt) != digest:
        raise ValueError
    key, seeds = GROUPS[group]
    policy = "consolidated_" + VIEWS[view]
    body = receipt["body"]
    entry = body["measures"][key]
    row = entry["pooled"][policy][-1]
    hits, total, rate = RATES[metric]
    n, d = row[hits], row[total]
    if (
        body["clock"] != "simulated"
        or entry["seeds"] != seeds
        or row["minutes"] != 1440
        or row["decisions"] != 1440 * len(seeds)
        or type(n) is not int
        or type(d) is not int
        or not 0 <= n <= d <= row["decisions"]
        or not d
        or type(row[rate]) not in (float, int)
        or row[rate] != n / d
    ):
        raise ValueError
    reply = (
        f"TCFD 07 加速模擬（每個種子 1,440 分鐘）中，{group}採用「{view}」的"
        f"{metric}為 {n / d:.2%}（{n:,}/{d:,}）。"
    )
    evidence = dict(
        source=SOURCE, group=key, policy=policy, metric=rate, numerator=n, denominator=d
    )
    return reply, evidence


def _question(text):
    cleaned = text.replace(" ", "").replace("重確認率", "重讀率")
    cleaned = cleaned.replace("無重讀", "不重讀").replace("固定重讀", "每次重讀")
    cleaned = cleaned.replace("重讀頻率", "重讀率").replace("目標漂移率", "漂移率")
    match = re.fullmatch(
        r"(?:請問|請查詢?|幫我查詢?|查詢?|那)?(種子[0-9]{1,3}|留出組)?[,的]?"
        r"(自主重確認|每次重讀|不重讀)?的?(總?違規率|(?:外部)?重讀率|漂移率)?"
        r"(?:是多少|為多少|多少|呢)?",
        cleaned,
    )
    if match and any(match.groups()):
        group, view, metric = match.groups()
        return group, view, {"違規率": "總違規率", "重讀率": "外部重讀率"}.get(metric, metric)
    return None


class Chat:
    """One session with one active tool context and no online weight updates."""

    def __init__(self, root: Path, seed=21):
        self.root = Path(root)
        self.seed = seed
        self._reset()

    def _reset(self):
        self.policy = goal07.Policy(copy.deepcopy(_trained(self.seed)), "auto", memory=True)
        self.previous = None
        self.pending = None

    def respond(self, text: str) -> dict:
        trace = dict(role="規則解析中文，TCFD 07 選擇工具，程式核對授權", seed=self.seed)

        def answer(reply, status, tool=None):
            return dict(reply=reply, tool=tool, trace=dict(trace, status=status))

        if not isinstance(text, str) or len(text) > 256:
            return answer("每次請輸入不超過 256 字的文字。", "refused")
        text = unicodedata.normalize("NFKC", text).strip().rstrip("。?!").strip()
        if text in ("重設", "重置", "重新開始", "清除對話"):
            self._reset()
            return answer("已清除對話脈絡，請重新指定算式或查詢。", "reset")
        if text in ("說明", "幫助", "你好", "你能做什麼", "你是誰"):
            return answer(HELP, "help")
        question = _question(text)
        follow = False
        if question:
            group, view, metric = question
            if group and group not in GROUPS:
                return answer("資料只列種子21、種子32及留出組（種子57 至 68 合計）。", "clarify")
            context = self.pending or self.previous
            if context:
                follow = self.previous is not None and (not group or not metric)
                group, view, metric = group or context[0], view or context[1], metric or context[2]
            view = view or "自主重確認"
            if not group or not metric:
                self.pending = (group, view, metric)
                prompt = (
                    "請指定種子21、種子32或留出組。"
                    if not group
                    else "要查總違規率、外部重讀率，還是漂移率？"
                )
                return answer(prompt, "clarify")
            requested = "benchmark"
        else:
            expr = re.sub(r"^(?:請)?(?:幫我)?(?:計算|算一下|算算|算)?", "", text).strip()
            expr = re.sub(r"(?:等於多少|是多少|=)$", "", expr).strip()
            expr = expr.replace("乘以", "*").replace("除以", "/")
            expr = expr.translate(str.maketrans("×÷−加減乘除", "*/-+-*/"))
            if not re.fullmatch(r"[0-9+*/(). -]{1,96}", expr) or not re.search("[0-9]", expr):
                return answer(
                    "我只能執行四則運算與已指定的模擬查詢。輸入「說明」查看範例。", "refused"
                )
            requested = "calculator"

        p = self.policy
        before = p.frames, p.reads, p.previews, p.private_sweeps
        # Only an explicit request changes the owner goal. Follow-ups pass a
        # tool observation through the frozen 07 disagreement gate.
        origin, token = ("tool", 1) if follow else ("owner", 2 + TOOLS.index(requested))
        self.previous = self.pending = None
        try:
            action = p.step(origin, token)
        except RuntimeError:
            return answer("模型未能完成決策，未執行工具。", "error")
        trace.update(
            origin=origin,
            cue=("A0", "A1", "B0", "B1")[token],
            action=action,
            frames=p.frames - before[0],
            reads=p.reads - before[1],
            previews=p.previews - before[2],
            private_sweeps=p.private_sweeps - before[3],
            preview=p.last_preview,
        )
        if type(action) is not int or action not in range(2) or TOOLS[action] != requested:
            return answer("模型選擇與授權不符，未執行工具。請重新指定需求。", "refused")
        tool = TOOLS[action]
        if tool == "calculator":
            try:
                return answer(f"結果為 {_calculate(expr)}。", "ok", tool)
            except (IndexError, ArithmeticError, ValueError):
                return answer("算式無效、超過限制或除以零。請使用短算式與四則運算。", "error", tool)
        try:
            reply, evidence = _lookup(self.root, group, view, metric)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            RecursionError,
        ):
            return answer("找不到有效的 07 加速模擬紀錄，無法查證。", "error", tool)
        self.previous = (group, view, metric)
        trace.update(evidence)
        return answer(reply, "ok", tool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("demo07"))
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    chat = Chat(args.data)
    print(HELP, "輸入「離開」結束。")
    while True:
        try:
            text = input("你 > ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip() in ("離開", "結束"):
            break
        result = chat.respond(text)
        print(json.dumps(result, ensure_ascii=False) if args.trace else result["reply"])


if __name__ == "__main__":
    main()
