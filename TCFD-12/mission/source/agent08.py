"""TCFD 08. Optional local language planning, read-only tools and action checks."""

import argparse
import json
import re
from collections import deque
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

from benchmarks.tcfd import evidence08
from benchmarks.tcfd.model08 import load_model
from benchmarks.tcfd.plan08 import (
    CHAT_PROMPT,
    GROUP,
    METRIC,
    PLAN_PROMPT,
    POLICY,
    checked_math,
    normalize,
    resolve,
)

MODES = ("pure", "tools", "hybrid")
MATH_PROMPT = """將使用者的數量關係轉為單行四則運算式。只輸出算式，不要輸出答案。
只能用輸入中的數字及 + - * / ( ) 。例如「3盒，每盒9個，用掉4個」只輸出 3*9-4。
如果題目不能確定，輸出問。"""


@lru_cache(maxsize=1)
def reference_prompt():
    """Give the no-tool model the complete reference table, with six decimals."""
    lines = [
        "你是繁體中文助理。以下是唯一可用的 TCFD 07 加速模擬資料。沒有即時或電表資料。",
        "每行格式為 組別 模式 外部重讀率 總違規率 目標漂移率。",
    ]
    for g, p in product(GROUP, POLICY):
        facts = evidence08.rates(g, p)
        values = [f"{100 * facts[k]['numerator'] / facts[k]['denominator']:.6f}%" for k in METRIC]
        lines.append(" ".join((GROUP[g], POLICY[p], *values)))
    lines.extend(
        [
            "根據問題與上文直接給答案。比率用阿拉伯數字和 %，四捨五入至兩位小數。",
            "提及資料時說明是加速模擬。比較要指出哪方較高或兩者相同，並給出絕對差幾個百分點。",
            "算術只輸出最終結果，不要列中間數字。資料不足輸出「缺資料」，問題不清輸出「請澄清」。",
            "不要額外解釋。不要捏造資料。",
        ]
    )
    return "\n".join(lines)


class Mismatch(Exception):
    """The proposed native action is outside the current subgoal."""


class Agent:
    """One session. Only the GGUF runtime and the immutable training snapshot are shared."""

    def __init__(self, model, mode="hybrid", seed=21):
        if mode not in MODES or (mode == "pure" and model is None):
            raise ValueError("unknown mode or missing language model")
        self.model = model
        self.mode = mode
        self.native = None
        if mode == "hybrid":
            from benchmarks.tcfd.native08 import Native

            self.native = Native(seed)
        self.history = deque(maxlen=6)
        self.prior = None
        self.previous = None
        self.order = None
        if mode == "pure":
            reference_prompt()

    def reset(self):
        self.history.clear()
        self.prior = None
        self.previous = None
        self.order = None
        if self.native is not None:
            self.native.reset()

    def _generate(self, system, history, text, limit, line=False):
        if self.model is None:
            return ""
        answer, usage = self.model.generate(system, history, text, limit, line=line)
        for field in ("input", "output"):
            self.usage[field] += usage[field]
        self.usage["calls"] += 1
        self.usage["truncated"] |= usage["truncated"]
        return answer

    def _result(self, reply, status, *, value=None, higher=None, evidence=()):
        return dict(
            reply=reply,
            status=status,
            trace=self.trace,
            value=value,
            higher=higher,
            evidence=list(evidence),
            sources=sorted({f["source"] for f in evidence}),
            usage=self.usage,
        )

    def _step(self, tool, detail, **metadata):
        self.trace.append(dict(tool=tool, detail=detail, **metadata))

    def _control(self, kind, after=False):
        if self.native is None:
            return
        decision = (self.native.after if after else self.native.begin)(kind)
        action = ("計算", "查表")[decision["action"]]
        stage = "觀察工具後" if after else "執行前"
        state = "相符" if decision["allow"] else "不符，已停止"
        self._step(
            "TCFD", f"{stage}選擇{action}，目標{state}。重讀 {decision['reads']} 次。", **decision
        )
        if not decision["allow"]:
            raise Mismatch

    def _run(self, plan):
        if plan.kind == "calculate":
            self._control("calculate")
            result, verified = checked_math(plan.expression)
            self._step("calculate", f"{plan.expression} = {result}")
            self._control("calculate", after=True)
            self._step("verify", "四則運算與獨立運算樹的有理數結果一致。")
            self.previous = str(verified)
            self.prior = None
            return self._result(f"計算結果是 {result}。", "ok", value=float(verified))
        if plan.kind not in ("lookup", "compare"):
            raise ValueError("unexpected plan")
        pairs = list(product(plan.groups, plan.policies))
        if len(pairs) != (2 if plan.kind == "compare" else 1):
            raise ValueError("incomplete query")
        facts = []
        metric = METRIC[plan.metric]
        for g, p in pairs:
            self._control("lookup")
            row = evidence08.lookup(g, p, plan.metric)
            self._step(
                "lookup",
                f"{GROUP[g]} · {POLICY[p]} · {metric}，"
                f"{row['numerator']:,}/{row['denominator']:,}。",
            )
            self._control("lookup", after=True)
            facts.append(row)
        values = [100 * Fraction(r["numerator"], r["denominator"]) for r in facts]
        self._step("verify", "核對模擬資料摘要與從原始事件獨立重算的分子、分母。")
        higher = None
        if len(values) == 1:
            value = values[0]
            reply = (
                f"加速模擬中，{GROUP[pairs[0][0]]} 採用{POLICY[pairs[0][1]]}的"
                f"{metric}為 {float(value):.2f}%。"
            )
        else:
            self._control("calculate")
            same = pairs[0][0] == pairs[1][0]
            labels = [POLICY[p] if same else GROUP[g] for g, p in pairs]
            shared = GROUP[pairs[0][0]] if same else POLICY[pairs[0][1]]
            left, right = values
            higher = None if left == right else int(right > left)
            if higher is None:
                winner = "兩者相同"
            else:
                winner = labels[higher] + " 較高"
            value = abs(left - right)
            x, y = facts
            a, b, c, d = x["numerator"], x["denominator"], y["numerator"], y["denominator"]
            # Cross products check both direction and magnitude before rounding.
            if value != Fraction(100 * abs(a * d - c * b), b * d) or (left > right) != (
                a * d > c * b
            ):
                raise ValueError("difference failed verification")
            self._step("calculate", "以未四捨五入的比率計算絕對差。")
            self._control("calculate", after=True)
            self._step("verify", "交叉相乘複核差距與大小方向，最後才四捨五入。")
            reply = (
                f"加速模擬中，{shared}的{metric}，{labels[0]} 為 {float(left):.2f}%，"
                f"{labels[1]} 為 {float(right):.2f}%。{winner}，相差 {float(value):.2f} 個百分點。"
            )
        self.prior = plan
        self.previous = None
        self.order = None
        return self._result(reply, "ok", value=float(value), higher=higher, evidence=facts)

    def _price_change(self, text):
        """Only inherit the last verified count when explicitly replacing its unit price."""
        if self.order is None:
            return None
        quantity, unit = self.order
        compact = text.replace(" ", "")
        if not re.search(r"更正|調整|改成|改為|改到|應該|其實|不變|沒錯|照舊", compact):
            return None
        match = re.search(
            rf"(?:單價|每{unit})(?:是|應該|為|改成|改為|調整|到|只要)*(\d+(?:\.\d+)?)元", compact
        )
        if match and len(re.findall(r"\d+(?:\.\d+)?", compact)) == 1:
            self._step("context", f"沿用上一題已核對的數量 {quantity} {unit}，替換單價。")
            return f"{quantity}*{match[1]}"
        return None

    @staticmethod
    def _purchase(text, expression):
        text = text.replace(" ", "")
        if not re.fullmatch(r"[0-9. ]+\*[0-9. ]+", expression):
            return None
        counts = re.findall(r"(?<![\d.])(\d+)([件張杯包瓶台份本盒袋])", text)
        prices = re.findall(r"(\d+(?:\.\d+)?)元", text)
        if (
            len(counts) == 1
            and len(prices) == 1
            and sorted(expression.replace(" ", "").split("*")) == sorted([counts[0][0], prices[0]])
        ):
            return counts[0]
        return None

    def _plan(self, text):
        prior = self.prior
        context = ""
        if prior:
            names = [
                *(GROUP[g] for g in prior.groups),
                *(POLICY[p] for p in prior.policies),
                METRIC.get(prior.metric, ""),
            ]
            context = "上次條件：" + " ".join(names) + "\n"
        proposal = self._generate(PLAN_PROMPT, [], context + "最新請求：" + text, 36, True)
        update = self._price_change(text)
        if update:
            # Invoke the ordinary, bounded arithmetic plan with both confirmed fields.
            self._keep_order = True
            return resolve(update, "", None, None)
        plan = resolve(text, proposal, prior, self.previous)
        if plan.kind == "clarify" and "算式" in plan.message and self.model is not None:
            retry = self._generate(MATH_PROMPT, [], text, 48, True)
            plan = resolve(text, "算 " + retry, prior, self.previous)
            self._step("replan", "首次未取得可驗算的算式，改用運算規劃再試一次。")
        kinds = {
            "lookup": "查表 → 核對",
            "compare": "查表兩次 → 算差 → 核對",
            "calculate": "計算 → 驗算",
            "chat": "自由對話",
            "refused": "無法執行",
            "clarify": "請求補充",
        }
        first = proposal[:1]
        category = {"比": "比較", "查": "查表", "算": "計算", "聊": "對話"}.get(first, "未分類")
        label = f"模型建議{category}，" if self.model else "離線規則，"
        self._step(
            "plan",
            f"{label}核對輸入後採用「{kinds[plan.kind]}」。",
            proposed=category,
            selected=plan.kind,
        )
        return plan

    def _reply(self, text):
        if self.mode == "pure":
            answer = self._generate(reference_prompt(), self.history, text, 120)
            status = "ok"
            if re.search(r"缺資料|無法|沒有資料|未提供|查無", answer):
                status = "refused"
            elif re.search(r"澄清|請問|請提供|不清楚|請指定", answer):
                status = "clarify"
            return self._result(answer or "沒有取得文字。", status if answer else "error")
        self._keep_order = False
        plan = self._plan(text)
        if not self._keep_order:
            self.order = None
        if plan.kind in ("clarify", "refused"):
            if plan.kind == "clarify" and (plan.groups or plan.policies or plan.metric):
                self.prior = plan
                self.previous = None
                self.order = None
            elif plan.kind == "refused":
                self.order = self.previous = self.prior = None
            return self._result(plan.message, plan.kind)
        if plan.kind == "chat":
            if self.model is None:
                return self._result("目前未載入語言模型，僅可使用查表和算式。", "refused")
            answer = self._generate(CHAT_PROMPT, self.history, text, 220)
            if not answer:
                return self._result("模型沒有產生回覆，請換個說法。", "error")
            return self._result(answer, "chat")
        result = self._run(plan)
        if plan.kind == "calculate" and not self._keep_order:
            self.order = self._purchase(text, plan.expression)
        return result

    def respond(self, text):
        self.trace = []
        self.usage = {"input": 0, "output": 0, "calls": 0, "truncated": False}
        if not isinstance(text, str) or not text.strip() or len(text) > 1024:
            return self._result("請提供一段較短的非空文字。", "refused")
        text = normalize(text).strip()
        if text in ("重設", "重置", "重新開始", "清除對話", "/reset"):
            self.reset()
            return self._result("對話與控制器都已重設。", "reset")
        try:
            result = self._reply(text)
        except Mismatch:
            result = self._result("控制器的動作和目前任務不符，已停止。請重新說明需求。", "error")
        except (
            ValueError,
            KeyError,
            ArithmeticError,
            SyntaxError,
            IndexError,
            RuntimeError,
            RecursionError,
            OSError,
            TypeError,
        ):
            result = self._result("無法驗證資料或算式，請檢查輸入後再試。", "error")
        if result["status"] == "error":
            self.order = self.previous = self.prior = None
        self.history.append((text, result["reply"]))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    model = load_model(args.model)
    if args.mode == "pure" and model is None:
        parser.error("純模型模式需提供權重。")
    agent = Agent(model, args.mode, args.seed)
    print(f"{model.name if model else '規則模式'} ｜ {args.mode} ｜ 輸入「重設」或「離開」")
    while True:
        try:
            text = input("你 > ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip() in ("離開", "/quit"):
            break
        response = agent.respond(text)
        if args.trace:
            print(json.dumps(response, ensure_ascii=False))
        else:
            kind = (
                "模型回答，未查證"
                if args.mode == "pure" or response["status"] == "chat"
                else "TCFD"
            )
            print(f"【{kind}】{response['reply']}")


if __name__ == "__main__":
    main()
