"""TCFD 11. Backward planning and supervised recombination of verified skills."""

import argparse
import json
import os
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from benchmarks.tcfd import compose11 as planner
from benchmarks.tcfd import graph10
from benchmarks.tcfd.agent08 import Mismatch
from benchmarks.tcfd.agent09 import CHAT
from benchmarks.tcfd.agent10 import DEMO, ERRORS, LABELS, Agent10, AtomMemory, Changed, money
from benchmarks.tcfd.model08 import load_model
from benchmarks.tcfd.native11 import Native11, Router
from benchmarks.tcfd.plan08 import CHAT_PROMPT
from benchmarks.tcfd.route09 import select_hit
from benchmarks.tcfd.skills10 import SkillStore

DEFAULT_ROOT = (
    Path("/workspace/TCFD-11/work")
    if Path(__file__).resolve().is_relative_to("/workspace/cadence-fork")
    else Path.home() / ".tcfd11"
)
STEPS = {**LABELS, "discount": "套用折扣", "compare": "比較方案", "divide": "均攤"}


def _audit(goal, prices, total, winner):
    """Reconstruct the objective independently in decimal, without rounded division."""
    costs = [Decimal(x) * i.count for x, i in zip(prices, goal.items, strict=True)]
    if goal.cheapest:
        if costs.index(min(costs)) != winner:
            raise ValueError("wrong winner")
        base = costs[winner]
    else:
        base = sum(costs)
    expense = base * goal.percent / 100 + Decimal(goal.shipping or "0")
    due = Decimal(goal.budget) - expense if goal.budget is not None else expense
    if Fraction(due) != total * goal.people:
        raise ValueError("failed independent objective check")


def _shadow(goal, parts, *, omit=None):
    """Read-only interventions, no model, controller, procedure memory or tool writes."""
    costs = parts if goal.cheapest else [sum(parts)]
    factor = Fraction(1) if omit == "discount" else Fraction(goal.percent, 100)
    shipping = Fraction(0 if omit == "shipping" else (goal.shipping or 0))
    return [part * factor + shipping for part in costs]


class Agent11(Agent10):
    def __init__(
        self,
        model,
        root=DEFAULT_ROOT,
        *,
        mode="tcfd11",
        seed=21,
        view="auto",
        online=False,
        search=None,
        max_calls=2,
    ):
        if mode not in ("tcfd11", "tools", "host"):
            raise ValueError("invalid mode")
        super().__init__(
            model, root, mode="tools", seed=seed, online=online, search=search, max_calls=max_calls
        )
        self.mode = mode
        self.router = Router(seed) if mode == "tcfd11" else None
        if mode != "tools":
            self.native = Native11(seed, view)
            self.skills = SkillStore(self.tools.root)
            self.memory = AtomMemory(self.skills)
        if Path(root) == DEFAULT_ROOT:
            try:
                with (self.tools.root / "docs" / "example.txt").open("x", encoding="utf-8") as f:
                    f.write(DEMO)
            except FileExistsError:
                pass

    def _generate(self, system, *args, **kwargs):
        if system == CHAT_PROMPT:
            system = CHAT.replace("09", "11")
        return super()._generate(system, *args, **kwargs)

    def _reply(self, text):
        try:
            goal = planner.parse(self.raw)
            if goal is None:
                return super()._reply(text)
            self.basket = self.prior = self.previous = self.order = self.doc_context = None
            if self.skills:
                try:
                    self.skills.tick()
                except ERRORS:
                    self._step("skill", "無法更新技能時鐘。")
            result = self._workflow(goal, text)
            if result["status"] == "ok":
                self.last_verified = result["reply"]
                if goal.people == 1 and goal.percent == 100:
                    self.basket = goal
            return result
        except graph10.Unclear as exc:
            self._step("reflect", "條件或來源不足，停止推測。")
            return self._result(str(exc), "clarify")

    def _plan_graph(self, goal, text, pieces, key):
        history = {}
        if self.skills:
            try:
                history = {r["key"]: r for r in self.skills.stats()}
            except ERRORS:
                self._step("skill", "無法載入紀錄，重新拆解。")
        found = {}
        risk = key in history and not history[key]["active"]
        for p in pieces:
            row = history.get("piece_" + p.name)
            if row:
                if row["active"] and row["recipe"] == p.ops:
                    found[p.name] = row["recipe"]
                else:
                    risk = True
                    self._step("goal", "偵測到不相容或暫停的程序，需重新驗證。", piece=p.name)
        known = len(found) == len(pieces)
        exact = bool(history.get(key, {}).get("active"))
        native = self.router.choose(known, risk) if self.router else False
        reuse = known and not risk and (self.mode == "host" or native)
        self.limit = 0 if reuse else min(1, self.max_calls)
        if reuse:
            # Learned scheduling preference generalizes across product counts.
            prefix = history.get("order_quote", {})
            batch = prefix.get("active") and prefix["recipe"] == ("lookup", "lookup")
        else:
            proposal = self._generate(graph10.PLAN, [], text, 8, True)
            batch = not proposal.startswith("逐項")
        nodes = planner.schedule(goal, pieces, found if reuse else {}, batch=bool(batch))
        composed = reuse and not exact and len(found) > 1
        label = "原生路由" if self.router else "固定規則" if self.skills else "工具模式"
        what = "跨流程組合" if composed else "重用技能" if reuse else "重新規劃"
        self._step(
            "compose",
            f"{label}選擇{what}，符合 {len(found)}/{len(pieces)} 個片段。",
            signature=key,
            fragments=list(found),
            known=known,
            risk=risk,
            exact=exact,
            router=native,
            composed=composed,
            hit=reuse,
        )
        self._step(
            "plan",
            " → ".join(STEPS[n.op] for _, n in nodes),
            nodes=[dict(id=i, op=n.op, slot=n.slot, needs=n.needs) for i, n in nodes],
        )
        return nodes, reuse, risk or composed

    def _monitor(self, goal, facts, parts, amount, winner, *, uncertain):
        # Generate only unresolved, read-only checks from new evidence and uncertainty.
        objectives = []
        if uncertain:
            objectives.append(("balance", "核對新組合的金額守恆"))
        if goal.shipping is not None:
            objectives.append(("shipping", "排除重複收取運費"))
        if goal.percent != 100:
            objectives.append(("discount", "排除運費被打折"))
        if goal.save:
            objectives.append(("source", "交付前確認來源穩定"))
        while objectives:
            kind, name = objectives.pop(0)
            self._step("goal", name, pending=len(objectives))
            selected = winner if goal.cheapest else 0
            expense = _shadow(goal, parts)[selected]
            if kind in ("shipping", "discount"):
                fee = kind == "shipping"
                alt = _shadow(goal, parts, omit="shipping" if fee else "discount")[selected]
                base = parts[winner] if goal.cheapest else sum(parts)
                delta = Fraction(goal.shipping) if fee else base * Fraction(goal.percent - 100, 100)
                if expense - alt != delta:
                    raise ValueError("failed intervention")
                self._step(
                    "simulate", f"若移除{'運費' if fee else '折扣'}，支出為 {money(alt)} 元。"
                )
            elif kind == "balance":
                observed = Fraction(goal.budget) - amount if goal.budget is not None else amount
                if observed * goal.people != expense:
                    raise ValueError("inconsistent composition")
            else:
                for item, row in zip(goal.items, facts, strict=True):
                    if row != select_hit(self._lookup(item.topic, True), item.topic, quoted=True):
                        raise Changed
        prices = []
        for item, row in zip(goal.items, facts, strict=True):
            check = select_hit(self._lookup(item.topic, False), item.topic, quoted=True)
            if check != row:
                raise Changed
            prices.append(graph10.price(check, item))
        _audit(goal, prices, amount, winner)
        self._step("reflect", "重讀來源，用十進位獨立核對品項、選擇與金額。")

    def _run_graph(self, goal, nodes, uncertain):
        rows, prices, parts, lines = [], [], [], []
        amount = Fraction()
        winner = None
        content = ""
        for _, node in nodes:
            op = node.op
            if op == "lookup":
                row, price = self._read_price(goal.items[node.slot])
                if row in rows:
                    raise graph10.Unclear("兩項對應同一筆來源，請另指定品名。")
                rows.append(row)
                prices.append(price)
            elif op == "multiply":
                item, price = goal.items[node.slot], prices[node.slot]
                amount = self._calc(f"{price}*{item.count}")
                parts.append(amount)
                lines.append(
                    f"{item.topic}　{item.count} {item.unit} × {price} 元 = {money(amount)} 元"
                )
            elif op == "sum":
                amount = self._calc("+".join(map(money, parts)))
            elif op == "compare":
                costs = _shadow(goal, parts)
                self._step(
                    "simulate", "只比較各方案支出，不執行購買。", costs=list(map(money, costs))
                )
                if costs.count(min(costs)) != 1:
                    raise graph10.Unclear("有多個同價的最低方案，請提供選擇條件。")
                winner = costs.index(min(costs))
                lines.append(f"較便宜的是 {goal.items[winner].topic}，採用此方案。")
                amount = parts[winner]
            elif op == "discount":
                amount = self._calc(f"{money(amount)}*{goal.percent}/100")
                lines.append(f"商品按原價 {goal.percent}% 計，折後 {money(amount)} 元")
            elif op == "shipping":
                amount = self._calc(f"{money(amount)}+{goal.shipping}")
                lines.append(f"運費 {goal.shipping} 元")
            elif op == "subtract":
                lines.append(f"預算 {goal.budget} 元，支出 {money(amount)} 元")
                amount = self._calc(f"{goal.budget}-{money(amount)}")
            elif op == "divide":
                lines.append(f"支出 {money(amount)} 元，{goal.people} 人均攤")
                if (amount * 100 / goal.people).denominator != 1:
                    raise graph10.Unclear("無法整分均攤，請指定餘數分配方式。")
                amount = self._calc(f"{money(amount)}/{goal.people}")
            elif op == "verify":
                self._monitor(goal, rows, parts, amount, winner, uncertain=uncertain)
                label = (
                    "預算餘額" if goal.budget is not None else "每人" if goal.people > 1 else "合計"
                )
                content = "\n".join([*lines, f"{label} {money(amount)} 元。"])
            elif op == "save":
                self.tools.write(goal.save, content)
                self.created = goal.save
                self._step("write", f"已新增 {goal.save}。")
            elif op == "readback":
                if self._read(goal.save) != content:
                    raise ValueError("readback failed")
                self._step("verify", "寫入後逐字核對一致。")
                content = f"已新增並核對 {goal.save}。\n" + content
            else:
                raise ValueError("unknown operation")
        return self._result(content, "ok", value=float(amount), evidence=rows)

    def _workflow(self, goal, text):
        if not isinstance(goal, planner.Request):
            goal = planner.Request(goal.items, goal.shipping, goal.budget, goal.save)
        pieces = planner.fragments(goal)
        key = planner.signature(goal, pieces)
        nodes, reuse, uncertain = self._plan_graph(goal, text, pieces, key)
        try:
            try:
                result = self._run_graph(goal, nodes, uncertain)
            except Changed:
                self._step("replan", "來源變動，捨棄舊計算並重新查證。")
                try:
                    result = self._run_graph(goal, nodes, True)
                except Changed:
                    raise graph10.Unclear("來源持續變動，已停止。") from None
        except FileExistsError:
            return self._result("同名檔案已存在，未覆寫。請另指定檔名。", "refused")
        except (ValueError, OSError, ArithmeticError, Mismatch):
            if reuse:
                self._remember(key, planner.recipe(nodes), False)
            raise
        if self.skills:
            ops = planner.recipe(nodes)
            # Only after every operation, including readback, has succeeded.
            for piece in pieces:
                self._remember("piece_" + piece.name, piece.ops, True)
            if len(goal.items) > 1:
                self._remember("order_quote", ops[:2], True)
            self._remember(key, ops, True)
        return result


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
    app = Agent11(model, args.root, online=args.online, max_calls=args.max_calls)
    print(f"TCFD 11 ｜ {model.name if model else '規則模式'} ｜ {app.tools.root}")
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
