"""Typed, bounded price workflows. Derive tool dependencies from the latest request."""

import re
from dataclasses import dataclass

from benchmarks.tcfd.plan08 import normalize
from benchmarks.tcfd.route09 import DOC, FILE, ONLINE, QUOTED, UNIT, WRITE, _file, route

UNITS = UNIT + "|束|台份|座|晚|桌|位|盞|隻|罐|株|顆|組|幅|雙|盤|台班|箱|米|公里|批|份額|尾|把|盆|張"
NUMBER = r"(?:0|[1-9]\d{0,7})(?:\.\d{1,2})?"
COUNT = rf"(?<!\d,)(?<![\d.+負\-])([1-9]\d{{0,4}})({UNITS})"
DELIVERY = r"運費|配送費|外送費|寄送費|郵資|郵費|快遞費|物流費|宅配費|運送費"
BUDGET = r"預算|經費|預備金|可用金額|現金|餘款|餘額|找回|找零|結餘|剩|餘下"
PLAN = """為文件報價選擇執行順序，只輸出「先查」或「逐項」。
多個商品或含運費先查完全部價格再計算。單一商品可逐項查價和計算。禁止自行提供價格或檔名。"""


class Unclear(ValueError):
    """The user needs to supply a missing constraint."""


@dataclass(frozen=True)
class Item:
    topic: str
    count: int
    unit: str


@dataclass(frozen=True)
class Goal:
    items: tuple[Item, ...]
    shipping: str | None
    budget: str | None
    save: str

    @property
    def family(self):
        return (
            f"basket_{len(self.items)}"
            + ("_ship" if self.shipping is not None else "")
            + ("_balance" if self.budget is not None else "")
            + ("_save" if self.save else "")
        )


def authorize(raw):
    """Question, conditions and deferred action are not write authority."""
    surface = normalize(QUOTED.sub(" ", raw)).lower()
    if re.search(WRITE + "|" + ONLINE, surface) and re.search(
        r"若|倘|必須|除非|符合|條件|還沒|未說|未同意|才能|才可|才要|才寫|才存|"
        r"等到|之後|明天|稍後|再說|下次|改天|以後|待確認|等.{0,14}才|會.{0,8}(?:寫|搜|存|建)|"
        r"等候|等待|會否|能不能|能否|怎樣|會嗎|先別|可否|可不可以|教學|詢問|可以嗎|可以么|[嗎么]\s*[?。!]*$",
        surface,
    ):
        raise Unclear("這項操作有條件或尚待確認，請明確指定現在要執行的動作。")


def parse(raw):
    """Keep the file authorization boundary of 09. No prompt from the planner is parsed."""
    body = QUOTED.sub(" ", raw)
    if not re.search(DOC, body) or re.search(ONLINE, body, re.I):
        return None
    req = route(raw)
    if req is not None and req.kind in ("deny", "write"):
        return None
    quotes = [m[m.lastindex] for m in QUOTED.finditer(raw)]
    name = _file(raw, quotes) if FILE.search(raw) else ""
    topics = tuple(q.strip() for q in quotes if q != name)
    text = normalize(FILE.sub("", body)).replace(" ", "")
    if re.search("免運|已含|含運價|價格含運|單價含運|包郵|打.{0,3}折|折扣|優惠", text):
        raise Unclear("折扣或運費條件未確定，請提供最終單價。")
    if re.search(DELIVERY, text) and re.search(
        rf"每(?:一)?(?:{UNITS})[^。?]{{0,8}}(?:{DELIVERY})|(?:{DELIVERY})[^。?]{{0,8}}每|按件", text
    ):
        raise Unclear("目前只接受單筆固定運費，請先指定運費總額。")
    if not topics or not re.search(r"\d", text):
        if re.search(DELIVERY + "|" + BUDGET, text) and re.search("總|買|付|結餘|剩", text):
            raise Unclear("請用引號標明品項，並列出數量、單位與費用。")
        return None
    counts = list(re.finditer(COUNT, text))
    if not counts and not re.search(r"購|買|訂|合計|總價|總共|費用|預算|剩|運費", text):
        return None
    # A single delivery batch followed directly by an explicit quantity is
    # a grouping phrase, unlike a second independently quantified product.
    counted = re.sub(r"一批(?:共|含|合計)?(?=\d)", "", text)
    if re.search(
        rf"[零一二三四五六七八九十百千萬兩](?:{UNITS})",
        counted.replace("只收一次", "").replace("一次性", ""),
    ):
        raise Unclear("請為所有品項使用阿拉伯數字標明數量。")
    if not 1 <= len(topics) <= 5 or len(counts) != len(topics):
        raise Unclear("請為每個加引號的品項分別指定一個正整數數量和單位。")
    if len(set(topics)) != len(topics) or any(not t or len(t) > 64 for t in topics):
        raise Unclear("請合併重複品項並給出簡短、完整的名稱。")
    if re.search(
        r"折|優惠|百分|%|折價|稅|退貨|折讓|手續費|每件加|分攤|平分|分別|不要買|取消|未購|除外",
        text,
    ):
        raise Unclear("這個計算流程僅支援合計、單筆運費和預算餘額。")
    if name and not re.search(WRITE, body):
        raise Unclear("請明確說明是否需要建立文字檔。")
    if re.search(WRITE, body) and not name:
        raise Unclear("如需存檔請指定一個新的 .txt 或 .md 檔名。")
    # Enforce alternating product and count slots, in either natural order.
    markers = QUOTED.sub(lambda m: "" if m[m.lastindex] == name else "§", raw)
    sequence = "".join(
        "T" if m[0] == "§" else "N"
        for m in re.finditer("§|" + COUNT, normalize(FILE.sub("", markers)).replace(" ", ""))
    )
    if sequence not in ("TN" * len(topics), "NT" * len(topics)):
        raise Unclear("請把每個品項和它的數量放在一起。")
    items = tuple(Item(t, int(m[1]), m[2]) for t, m in zip(topics, counts, strict=True))
    remainder = re.sub(COUNT, " ", text)
    amount = re.compile(rf"(?<!\d,)(?<![\d.+負\-])({NUMBER})(?:元|塊)")
    amounts = list(amount.finditer(remainder))
    if re.search(r"\d", amount.sub("", remainder)):
        raise Unclear("有未能配對的數量或金額，請確認各欄位。")
    ship = bool(re.search(DELIVERY, text))
    budget = bool(re.search(BUDGET, text))
    if len(amounts) != int(ship) + int(budget):
        raise Unclear("請為運費或預算各提供一筆明確的元金額。")
    shipping = balance = None
    if ship:
        if len(amounts) == 1:
            shipping = amounts[0][1]
        else:
            shipping_slots = [
                m
                for m in amounts
                if re.search(rf"(?:{DELIVERY})[^0-9,。]{{0,6}}$", remainder[: m.start()])
                or re.match(rf"^(?:的)?(?:{DELIVERY})", remainder[m.end() :])
            ]
            if len(shipping_slots) != 1:
                raise Unclear("請明確標示哪一筆金額是運費。")
            shipping = shipping_slots[0][1]
            amounts.remove(shipping_slots[0])
    if budget:
        if not re.search(r"餘|剩|差|找|還有|還能|還可|夠|超支|結餘", text):
            raise Unclear("請說明要計算總價或預算餘額。")
        balance = amounts[0][1]
    return Goal(items, shipping, balance, name)


@dataclass(frozen=True)
class Node:
    op: str
    slot: int
    needs: tuple[int, ...]


def decompose(goal):
    """Edges connect concrete subgoals. A stored procedure only orders ready nodes."""
    nodes = []
    totals = []
    for i in range(len(goal.items)):
        lookup = len(nodes)
        nodes.extend((Node("lookup", i, ()), Node("multiply", i, (lookup,))))
        totals.append(lookup + 1)
    nodes.append(Node("sum", -1, tuple(totals)))
    for op, needed in (
        ("shipping", goal.shipping is not None),
        ("subtract", goal.budget is not None),
        ("verify", True),
        ("save", bool(goal.save)),
        ("readback", bool(goal.save)),
    ):
        if needed:
            nodes.append(Node(op, -1, (len(nodes) - 1,)))
    return tuple(nodes)


def schedule(goal, recipe=None, *, batch=False):
    """Resolve and preflight the entire order before any side effect."""
    nodes = decompose(goal)
    done = set()
    result = []
    if recipe is not None and len(recipe) != len(nodes):
        raise ValueError("invalid skill length")
    while len(done) < len(nodes):
        ready = [i for i, n in enumerate(nodes) if i not in done and done.issuperset(n.needs)]
        if recipe is not None:
            ready = [i for i in ready if nodes[i].op == recipe[len(done)]]
        elif batch:
            ready.sort(key=lambda i: nodes[i].op != "lookup")
        if not ready:
            raise ValueError("skill violates a dependency")
        chosen = ready[0]
        result.append(nodes[chosen])
        done.add(chosen)
    return result


def price(row, item):
    statement = "".join(normalize(row["text"]).split())
    if re.search(
        r"折|起價|運費|另加|另收|稅|[~負%]|\d,\d|約\d|[至到]\d|"
        r"[-–—+]\d|\d元起|\d元(?:以上|以下)|起跳|視情況",
        statement,
    ):
        raise Unclear("價格另有條件，請確認適用單價。")
    units = set(re.findall(rf"(?:每|/)\s*({UNITS})", statement))
    costs = re.findall(rf"(?<!\d,)(?<![\d.+\-])({NUMBER})\s*元", statement)
    if units and units != {item.unit}:
        raise Unclear("計價單位不一致，請指定文件中的單位。")
    if len(costs) != 1 or not (units or "單價" in statement):
        raise Unclear("請提供明確的單價及計價單位。")
    return costs[0]
