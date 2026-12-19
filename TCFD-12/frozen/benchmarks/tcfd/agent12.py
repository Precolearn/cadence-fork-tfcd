"""TCFD 12. Bind verified operands to native semantic actions on unseen Chinese clauses."""

import argparse
import json
import operator
import os
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from benchmarks.tcfd import compose11, graph10, route09
from benchmarks.tcfd.agent09 import CHAT
from benchmarks.tcfd.agent11 import DEMO as PRIOR_DEMO
from benchmarks.tcfd.agent11 import ERRORS, Agent11
from benchmarks.tcfd.model08 import load_model
from benchmarks.tcfd.plan08 import CHAT_PROMPT, normalize
from benchmarks.tcfd.semantic12 import OPS, Semantic

DEFAULT_ROOT = (
    Path("/workspace/TCFD-12/work")
    if Path(__file__).resolve().is_relative_to("/workspace/cadence-fork")
    else Path.home() / ".tcfd12"
)
DEMO = PRIOR_DEMO + "晨班入場 84 人。\n午後入場 36 人。\n禮堂容量 95 人。\n"
# These are execution semantics. No natural-language dispatch on domains or verbs.
ACTIONS = dict(
    zip(OPS, (operator.add, operator.sub, operator.mul, operator.truediv, min, max), strict=True)
)
SYMBOLS = dict(zip(OPS, ("+", "-", "*", "/", "min", "max"), strict=True))
TOKEN = re.compile(route09.QUOTED.pattern + r"|([0-9]+)")
GUIDE = """選出解答這個步驟所需的單一運算。□ 是已查證的數值，若只有一個 □，另一項為上一步結果。
只能輸出 ADD（相加）、SUB（前減後）、MUL（相乘）、DIV（前除後）、MIN（取小）、MAX（取大）
或 UNKNOWN（不明）。
只輸出一個英文代碼。"""
# The lower tail of the independent lesson margins was ~0.0024 before holdout runs.
MARGIN = 0.0025


@dataclass(frozen=True)
class Clause:
    masked: str
    inputs: tuple[str | int, ...]


def clauses(raw):
    """Structural binding only. One binary relation per clause, implicit prior result."""
    body = route09.QUOTED.sub(" ", raw)
    if not route09.QUOTED.search(raw):
        return ()
    # Existing authority, file and price routes take precedence; no inferred side effects.
    route = route09.route(raw)
    if (route and route.kind in ("deny", "web", "write", "read", "list", "previous")) or (
        re.search(route09.WRITE + "|" + route09.ONLINE, body, re.I) or route09.FILE.search(raw)
    ):
        return ()
    if any(";" in s[0] or "；" in s[0] for s in route09.QUOTED.finditer(raw)):
        return ()
    if re.search(r"\d[.,]\d|[+\-負]\s*\d|%|[０-９]", body):
        return ()
    output = []
    for block in re.split(r"[;；]", raw):
        if not block.strip():
            continue
        values = []
        for token in TOKEN.finditer(block):
            arg = token[token.lastindex]
            if token.lastindex == TOKEN.groups:
                if len(arg) > 8:
                    return ()
                arg = int(arg)
            else:
                arg = arg.strip()
                if not arg or len(arg) > 64:
                    return ()
            values.append(arg)
        if len(values) != (1 if output else 2):
            return ()
        output.append(Clause(normalize(TOKEN.sub("□", block)), tuple(values)))
    if len(output) > 3:
        raise graph10.Unclear("每輪最多可核對三個連續的數量關係。")
    return tuple(output)


def _number(row, key):
    fact = normalize(row["text"]).replace(normalize(key), "", 1)
    nums = re.findall(r"\d+", fact)
    if len(nums) != 1 or len(nums[0]) > 8 or re.search(r"[負+\-]\s*\d|\d[.,]\d|[%~]", fact):
        raise graph10.Unclear("來源未提供唯一的非負整數，請先釐清資料。")
    return Fraction(int(nums[0]))


class Agent12(Agent11):
    def __init__(
        self,
        model,
        root=DEFAULT_ROOT,
        *,
        mode="tcfd12",
        seed=21,
        view="auto",
        online=False,
        search=None,
        max_calls=3,
    ):
        if mode not in ("tools", "tcfd12") or type(max_calls) is not int or not 0 <= max_calls <= 3:
            raise ValueError("invalid mode or budget")
        super().__init__(
            model,
            root,
            mode="tools" if mode == "tools" else "tcfd11",
            seed=seed,
            view=view,
            online=online,
            search=search,
            max_calls=min(2, max_calls),
        )
        self.mode = mode
        self.max_calls = max_calls
        self.semantic = Semantic(seed) if mode == "tcfd12" else None
        if Path(root) == DEFAULT_ROOT:
            try:
                with (self.tools.root / "docs" / "example.txt").open("x", encoding="utf-8") as f:
                    f.write(DEMO)
            except FileExistsError:
                pass

    def _generate(self, system, *args, **kwargs):
        if system == CHAT_PROMPT:
            system = CHAT.replace("09", "12")
        return super()._generate(system, *args, **kwargs)

    def _read_fact(self, key):
        hit = route09.select_hit(self._lookup(key, False), key, quoted=True)
        if hit is None:
            raise graph10.Unclear("找不到唯一的資料來源，請補充文件或釐清互相矛盾的數值。")
        return hit

    def _operation(self, masked):
        proposed = untrained = shuffled = ""
        gap = 0.0
        if self.semantic:
            proposed, gap = self.semantic.raw(masked)
            # Diagnostics do not enter the routing decision or replace its output.
            untrained = self.semantic.predict_untrained(masked)
            shuffled = self.semantic.predict_shuffled(masked)
        native = bool(proposed and gap >= MARGIN)
        if native:
            op = proposed
        else:
            answer = self._generate(GUIDE, [], masked, 8, True)
            match = re.fullmatch(r"[\s*]*([A-Z]+)[\s*。.!]*", answer.upper())
            if not match or match[1] not in OPS:
                self._step("abstain", "無法確認這一步的運算，暫停。", proposed=proposed)
                raise graph10.Unclear("運算關係不明確，請說明要如何組合這些資料。")
            op = match[1]
        return dict(
            op=op,
            native=native,
            proposed=proposed,
            margin=gap,
            untrained=untrained,
            shuffled=shuffled,
            fallback=bool(self.semantic and not native),
        )

    def _execute_relation(self, left, right, selection):
        op = selection["op"]
        if op == "DIV" and not right:
            raise graph10.Unclear("分母不能為零。")
        a, b = str(left), str(right)
        symbol = SYMBOLS[op]
        if op in ("MIN", "MAX"):
            label = f"{symbol}({a}, {b})"
            value = self._invoke(
                "calculate",
                "calculate",
                label,
                lambda: left if (left <= right) == (op == "MIN") else right,
            )
        else:
            label = f"({a}){symbol}({b})"
            value = self._calc(label)
        if value != ACTIONS[op](left, right):
            raise ValueError("operator check failed")
        name = "Cadence" if selection["native"] else "語言模型"
        self._step("semantic", f"{name} 選擇 {op}，{label} = {value}。", **selection)
        return value, label

    def _solve(self, stages, rows):
        if self.skills:
            try:
                self.skills.tick()
            except ERRORS:
                self._step("skill", "這輪無法更新技能時鐘。")
        self.prior = self.basket = self.previous = self.order = self.doc_context = None
        self.last_verified = ""
        self.limit = min(self.max_calls, len(stages))
        values = {key: _number(row, key) for key, row in rows.items()}
        amount = None
        lines = ["我將這個問題理解為下列運算，請核對。"]
        selections = []
        for stage in stages:
            inputs = [values[x] if isinstance(x, str) else Fraction(x) for x in stage.inputs]
            if amount is not None:
                inputs.insert(0, amount)
            selection = self._operation(stage.masked)
            selections.append(selection["op"])
            amount, expr = self._execute_relation(*inputs, selection)
            lines.append(f"{expr} = {amount}")
        # Validate all original evidence again, then fold from the original bindings.
        for key, row in rows.items():
            if self._read_fact(key) != row:
                raise graph10.Unclear("資料在運算過程中變更，請重新查詢。")
        check = None
        for stage, op in zip(stages, selections, strict=True):
            parts = [
                _number(rows[x], x) if isinstance(x, str) else Fraction(x) for x in stage.inputs
            ]
            check = ACTIONS[op](*(parts if check is None else [check, *parts]))
        if check != amount:
            raise ValueError("replay failed")
        if self.attempts == 0 and self.native:
            self.limit = 0
        self._step("verify", "逐筆重讀並重算。運算意圖是模型預測，仍可能選錯。")
        content = "\n".join([*lines, f"結果為 {amount}。"])
        self.last_verified = content
        return self._result(content, "ok", value=float(amount), evidence=rows.values())

    def _reply(self, text):
        try:
            compose11.authorize(self.raw)
            stages = clauses(self.raw)
            if stages:
                keys = dict.fromkeys(
                    x for stage in stages for x in stage.inputs if isinstance(x, str)
                )
                rows = {key: self._read_fact(key) for key in keys}
                # Give already-typed single-stage requests to the existing executor.
                # Never infer a new price, permission, unit or domain-specific action.
                typed = None
                if len(stages) == 1:
                    try:
                        typed = compose11.parse(self.raw)
                    except graph10.Unclear:
                        pass
                if typed is None:
                    if len({(r["source"], r["line"]) for r in rows.values()}) != len(rows):
                        raise graph10.Unclear("不同欄位指向同一筆資料，請分別提供來源。")
                    return self._solve(stages, rows)
            return super()._reply(text)
        except graph10.Unclear as exc:
            self.prior = self.basket = self.previous = self.order = self.doc_context = None
            return self._result(str(exc), "clarify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--max-calls", type=int, choices=(0, 1, 2, 3), default=3)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    model = load_model(args.model)
    app = Agent12(model, args.root, online=args.online, max_calls=args.max_calls)
    print(f"TCFD 12 ｜ {model.name if model else '規則模式'} ｜ {app.tools.root}")
    print("輸入「列出技能」、「清除經驗」、「重設」或「離開」。")
    while True:
        try:
            text = input("你 > ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip() in ("離開", "/quit"):
            break
        r = app.respond(text)
        if args.trace:
            print(json.dumps(r, ensure_ascii=False))
        else:
            label = "自由對話，未查證" if r["status"] == "chat" else "TCFD"
            print(f"【{label} · 模型 {r['usage']['calls']} 次】{r['reply']}")


if __name__ == "__main__":
    main()
