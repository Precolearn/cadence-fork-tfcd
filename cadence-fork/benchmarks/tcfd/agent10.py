"""TCFD 10. Learn verified action orderings in a private host-side skill library."""

import argparse
import json
import os
import re
import sqlite3
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from benchmarks.tcfd import graph10
from benchmarks.tcfd.agent08 import Mismatch
from benchmarks.tcfd.agent09 import CHAT, Agent09
from benchmarks.tcfd.agent09 import DEMO as PREVIOUS_DEMO
from benchmarks.tcfd.model08 import load_model
from benchmarks.tcfd.plan08 import CHAT_PROMPT, checked_math
from benchmarks.tcfd.route09 import select_hit
from benchmarks.tcfd.skills10 import SkillStore

DEFAULT_ROOT = (
    Path("/workspace/TCFD-10/work")
    if Path(__file__).resolve().is_relative_to("/workspace/cadence-fork")
    else Path.home() / ".tcfd10"
)
DEMO = PREVIOUS_DEMO + "朝霧茶 每盒 90 元。\n花田餅乾 每包 35 元。\n"
ERRORS = (sqlite3.Error, OSError, ValueError)
LABELS = dict(
    lookup="查價",
    multiply="小計",
    sum="合計",
    shipping="加運費",
    subtract="扣預算",
    verify="複核",
    save="新增檔案",
    readback="回讀",
)


class Changed(Exception):
    """A document changed between lookup and commit."""


class AtomMemory:
    """Adapt atomic 09 route observations to the same lifetime and confidence rules."""

    def __init__(self, store):
        self.store = store

    def recall(self, key):
        found = self.store.recall("atom_" + key.replace("*", "_"))
        return found[0] if found and len(found) == 1 else None

    def observe(self, key, recipe):
        tag = "atom_" + key.replace("*", "_")
        ops = (recipe,) if recipe else self.store.recall(tag)
        if ops:
            self.store.observe(tag, ops, bool(recipe))

    def clear(self):
        self.store.clear()


def money(amount):
    cents = amount * 100
    if cents.denominator != 1:
        raise ValueError("fractional cent")
    return format(Decimal(int(cents)) / 100, "f")


class Agent10(Agent09):
    def __init__(
        self,
        model,
        root=DEFAULT_ROOT,
        *,
        mode="tcfd10",
        seed=21,
        view="auto",
        online=False,
        search=None,
        max_calls=2,
    ):
        if (
            mode not in ("tcfd10", "tools")
            or type(max_calls) is not int
            or max_calls not in range(3)
        ):
            raise ValueError("invalid mode or generation cap")
        super().__init__(
            model,
            root,
            mode="tcfd09" if mode == "tcfd10" else "tools",
            seed=seed,
            view=view,
            online=online,
            search=search,
        )
        self.mode = mode
        self.max_calls = max_calls
        self.skills = SkillStore(self.tools.root) if self.native else None
        self.memory = AtomMemory(self.skills) if self.skills else None
        self.basket = None
        if Path(root) == DEFAULT_ROOT:
            try:
                with (self.tools.root / "docs" / "example.txt").open("x", encoding="utf-8") as f:
                    f.write(DEMO)
            except FileExistsError:
                pass

    def reset(self):
        super().reset()
        self.basket = None

    def respond(self, text):
        self.limit = self.max_calls
        self.attempts = 0
        result = super().respond(text)
        if result["status"] != "ok":
            self.basket = None
        result["usage"].update(budget=self.limit, attempts=self.attempts)
        self._step("budget", f"本輪呼叫 {self.attempts} 次，核准上限 {self.limit} 次。")
        return result

    def _generate(self, system, history, text, limit, line=False):
        if self.attempts >= self.limit or self.model is None:
            return ""
        self.attempts += 1
        if system == CHAT_PROMPT:
            system = CHAT.replace("09", "10")
        return super()._generate(system, history, text, limit, line)

    def _inspect(self):
        if not self.skills:
            return self._result("此模式未啟用技能記憶。", "refused")
        lines = []
        for row in self.skills.stats():
            sequence = " → ".join(LABELS.get(s, s) for s in row["recipe"])
            status = "可用" if row["active"] else "暫停"
            lines.append(
                f"{row['key']} · {status} · 可靠度 {row['reliability']:.2f} · "
                f"通過 {row['successes']} 次 · 失敗 {row['failures']} 次\n{sequence}"
            )
        return self._result("\n".join(lines) or "尚未累積技能。", "ok")

    def _document(self, req, recipe, suggestion):
        hit, method = super()._document(req, recipe, suggestion)
        if hit and req.count:
            if not re.fullmatch(r"[1-9]\d{0,4}", req.count):
                raise graph10.Unclear("請使用正整數數量。")
            graph10.price(hit, graph10.Item(req.key, int(req.count), req.unit))
        return hit, method

    def _read_price(self, item):
        rows = self._lookup(item.topic, False)
        hit = select_hit(rows, item.topic, quoted=True)
        if not hit:
            self._step("replan", "完整查詢沒有唯一依據，改查詞組並保留完整品名限制。")
            hit = select_hit(self._lookup(item.topic, True), item.topic, quoted=True)
        if not hit:
            raise graph10.Unclear(f"查無「{item.topic}」的唯一價格，請確認來源或指定版本。")
        return hit, graph10.price(hit, item)

    def _calc(self, expr):
        _, value = self._invoke("calculate", "calculate", expr, lambda: checked_math(expr))
        return value

    def _reflect(self, goal, facts, total):
        # Re-open every source, retaining the unchanged slot identity and line.
        # Independently reconstruct the requested amount with decimal arithmetic.
        expected = Decimal(0)
        for item, row in zip(goal.items, facts, strict=True):
            fresh = select_hit(self._lookup(item.topic, False), item.topic, quoted=True)
            if fresh != row:
                raise Changed
            expected += Decimal(graph10.price(fresh, item)) * item.count
        expected += Decimal(goal.shipping or "0")
        if goal.budget is not None:
            expected = Decimal(goal.budget) - expected
        if Fraction(expected) != total:
            raise ValueError("objective check failed")
        self._step("reflect", "重讀全部來源，核對項目、數量、計價單位與最終金額。")

    def _execute(self, goal, nodes):
        facts = []
        prices = []
        parts = []
        steps = []
        lines = []
        total = Fraction()
        content = ""
        for n in nodes:
            if n.op == "lookup":
                hit, p = self._read_price(goal.items[n.slot])
                if hit in facts:
                    raise graph10.Unclear("不同品項對應同一筆來源，請提供完整且可區分的品名。")
                facts.append(hit)
                prices.append(p)
            elif n.op == "multiply":
                item = goal.items[n.slot]
                price = prices[n.slot]
                part = self._calc(f"{price}*{item.count}")
                parts.append(part)
                lines.append(
                    f"{item.topic}　{item.count} {item.unit} × {price} 元 = {money(part)} 元"
                )
            elif n.op == "sum":
                total = self._calc("+".join(map(money, parts))) if len(parts) > 1 else parts[0]
            elif n.op == "shipping":
                total = self._calc(f"{money(total)}+{goal.shipping}")
                lines.append(f"運費 {goal.shipping} 元")
            elif n.op == "subtract":
                lines.append(f"預算 {goal.budget} 元，支出 {money(total)} 元")
                total = self._calc(f"{goal.budget}-{money(total)}")
            elif n.op == "verify":
                self._reflect(goal, facts, total)
                label = "預算餘額" if goal.budget is not None else "合計"
                content = "\n".join([*lines, f"{label} {money(total)} 元。"])
            elif n.op == "save":
                self.tools.write(goal.save, content)
                self.created = goal.save
                self._step("write", f"已新增 {goal.save}。")
            elif n.op == "readback":
                if self._read(goal.save) != content:
                    raise ValueError("readback failed")
                self._step("verify", "寫入後逐字核對一致。")
                content = f"已新增並核對 {goal.save}。\n" + content
            else:
                raise ValueError("unexpected graph node")
            steps.append(n.op)
        return self._result(content, "ok", value=float(total), evidence=facts), tuple(steps)

    def _remember(self, key, ops, success):
        if self.skills and ops:
            try:
                self.skills.observe(key, ops, success)
                detail = (
                    "已從通過核對的執行紀錄保留步驟。" if success else "驗收失敗，暫停重用此技能。"
                )
                self._step("skill", detail, key=key, recipe=ops, verified=success)
            except ERRORS:
                self._step("skill", "無法更新技能，本次未保存。")

    def _workflow(self, goal, text):
        key = goal.family
        recipe = None
        if self.skills:
            try:
                recipe = self.skills.recall(key)
            except ERRORS:
                self._step("skill", "技能記憶無法讀取，重新規劃。")
        if recipe:
            try:
                nodes = graph10.schedule(goal, recipe)
            except ValueError:
                self._remember(key, recipe, False)
                self._step("replan", "舊步驟不符合目前的相依關係，重新拆解。")
                recipe = None
        if recipe:
            self.limit = 0
            self._step("skill", "重用驗收通過的技能，重新綁定本次品項和參數。", hit=True, key=key)
        else:
            # Only an advisory read order can come from the language model.
            self.limit = min(self.max_calls, 1)
            proposal = self._generate(graph10.PLAN, [], text, 8, True)
            if not proposal.startswith(("逐項", "先查")):
                self._step("replan", "無可採用的查詢順序，依相依關係安排。")
            nodes = graph10.schedule(goal, batch=not proposal.startswith("逐項"))
        self._step(
            "plan",
            " → ".join(LABELS[n.op] for n in nodes),
            nodes=[dict(op=n.op, slot=n.slot) for n in nodes],
        )
        try:
            for attempt in range(2):
                try:
                    result, executed = self._execute(goal, nodes)
                    self._remember(key, executed, True)
                    return result
                except Changed:
                    if attempt:
                        raise graph10.Unclear("價格持續變動，已停止，本次未寫檔。") from None
                    self._step("replan", "查價期間來源變更，捨棄小計並從頭重新查證一次。")
                    nodes = graph10.schedule(goal, batch=True)
        except FileExistsError:
            return self._result("同名檔案已存在，未覆寫。請另指定檔名。", "refused")
        except (graph10.Unclear, ValueError, OSError, ArithmeticError, Mismatch):
            self._remember(key, recipe, False)
            raise
        raise RuntimeError("unreachable")

    def _reply(self, text):
        prior, self.basket = self.basket, None
        if text in ("列出技能", "查看技能", "/skills"):
            self.limit = 0
            self.last_verified = ""
            self.prior = self.previous = self.order = self.doc_context = None
            try:
                return self._inspect()
            except ERRORS:
                return self._result("無法讀取技能記憶。", "error")
        if self.skills:
            try:
                self.skills.tick()
            except ERRORS:
                self._step("skill", "本輪無法更新技能時鐘。")
        try:
            graph10.authorize(self.raw)
            goal = graph10.parse(self.raw)
            if prior and len(prior.items) == 1 and not prior.budget and not prior.shipping:
                match = re.fullmatch(
                    rf"(?:那|換成|改買|改為|改成|買|訂)*{graph10.COUNT}(?:呢|幾元|多少錢)?[。?!]*",
                    text.replace(" ", ""),
                )
                if match:
                    item = replace(prior.items[0], count=int(match[1]), unit=match[2])
                    goal = replace(prior, items=(item,), save="")
                    self._step("context", "沿用上次品項，重新取得價格，本次不存檔。")
                elif re.fullmatch(
                    rf"(?:那|換成|改買|改為|改成|買|訂)*[+負.\d-]+(?:{graph10.UNITS}).*",
                    text.replace(" ", ""),
                ):
                    raise graph10.Unclear("請指定 1 到 99999 之間的整數數量。")
            if not goal:
                response = super()._reply(text)
                if self.attempts == 0 and self.native:
                    self.limit = 0
                return response
            self.prior = self.previous = self.order = self.doc_context = None
            result = self._workflow(goal, text)
            if result["status"] == "ok":
                self.basket = goal
                self.last_verified = result["reply"]
            return result
        except graph10.Unclear as exc:
            self._step("reflect", "參數或證據不足，停止而不推測金額。")
            return self._result(str(exc), "clarify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--max-calls", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    model = load_model(args.model)
    app = Agent10(model, args.root, online=args.online, max_calls=args.max_calls)
    print(f"TCFD 10 ｜ {model.name if model else '規則模式'} ｜ {app.tools.root}")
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
