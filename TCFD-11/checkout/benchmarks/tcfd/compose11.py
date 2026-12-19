"""Compose constrained, independently verified operators, never executable model text."""

import re
from dataclasses import dataclass

from benchmarks.tcfd import graph10
from benchmarks.tcfd.plan08 import normalize
from benchmarks.tcfd.route09 import DOC, FILE, ONLINE, QUOTED, WRITE, _file, route

Unclear = graph10.Unclear
SPLIT = r"均分|均攤|平分|分攤|平均(?:分|給|由|負擔|付)|每人|各付|各出|各自支付|均付|分給"
CHOICE = r"(?:較|更|最|比較)?(?:便宜|划算|省錢|省下|低價)|較低|最低|哪個省|最省|較省"
PERCENT = re.compile(
    r"(?:打)?([一二三四五六七八九1-9][零一二三四五六七八九0-9]?|[1-9]\.[0-9])折(?!扣)"
    r"|(?:折扣|折抵|折減|減免|折去|減價|優惠)(?:為|了)?([1-9][0-9]?)%"
    r"|(?<![\d.])([1-9][0-9]?)%(?:的)?(?:折扣|優惠|折抵)"
)
DIGITS = str.maketrans("零一二三四五六七八九", "0123456789")
PROMO = r"買.{1,5}(?:送|贈)[一二三四五六七八九十兩\d]|滿額|加購|贈品|半價|第二件|會員價|任選|限購"
PERMISSION = r"確認|同意|批准|允許|許可|授權|點頭|答應|核准|核可|說好|回覆"


def authorize(raw):
    """Block deferred, hypothetical and historical instructions before any fallback."""
    graph10.authorize(raw)
    surface = "".join(normalize(QUOTED.sub(" ", raw)).lower().split())
    operation = rf"(?:{WRITE}|{ONLINE})"
    if FILE.search(raw):
        operation = rf"(?:{operation}|讀取|開啟|檢視|查看|打開)"
    if not re.search(operation, surface):
        return
    pending = (
        rf"(?:待|等|經|獲|得到|收到|取得|要|先|請|徵).{{0,12}}(?:{PERMISSION})"
        rf"|(?:{PERMISSION})(?:後|完|再|才|之前|以前|之後|以後)"
        r"|徵得|徵求|前先|先問|未經|未獲|尚待|等一等|晚點|稍等|稍候|暫緩|改日"
    )
    history = (
        rf"(?:昨日|昨天|前天|上次我|我曾|曾經|先前|早已|已經|當時).{{0,50}}{operation}"
        rf"|{operation}(?:過|了)|已(?:經)?{operation}|(?:搜尋|查詢)過"
    )
    if re.search(
        rf"{pending}|{history}|該不該|應該|我該|是否|可行|還是|假設|假如|假使|倘若|能否|"
        r"只需(?:回答|說明)|建議我|怎麼|如何|舉例|範例|示例|描述|解釋|教我",
        surface,
    ):
        raise Unclear("沒有明確的即時操作指示。請先確認要現在執行的動作。")


def price(row, item):
    """Only consume unconditional, per-unit prices. Reject bundles and promotions."""
    terms = "".join(normalize(row["text"]).split()).replace(normalize(item.topic), "", 1)
    if re.search(
        rf"{PROMO}|(?:每|/)(?:\d|[一二兩三四五六七八九十半])|起售|另計|限時|階梯價|組合價",
        terms,
    ):
        raise Unclear("文件含組合或優惠條件，請提供每單位的固定價格。")
    return graph10.price(row, item)


def _whole_cart_discount(line, rate, quotes, name):
    """Never silently apply a discount on one named item to the whole cart."""
    topics = [q for q in quotes if q != name]
    if len(topics) < 2:
        return True
    prefix = line[: rate.start()]
    if re.search(r"前者|後者|前項|後項|其中|個別|第[一二三四五1-5]|部分商品", line):
        return False
    if re.search(r"整單|全單|整筆|全部商品|所有商品|一律|全品項", prefix):
        return True
    if any(q != name for q in quotes[prefix.count("\0") :]):
        return False
    # A repeated short product name (such as 筆記本) scopes the rate to that item.
    return not any(prefix.endswith(normalize(q)[-2:]) for q in topics if len(normalize(q)) >= 2)


@dataclass(frozen=True)
class Request(graph10.Goal):
    percent: int = 100
    people: int = 1
    cheapest: bool = False


def parse(raw):
    """Extract operators outside quotes. Authorization always uses the original turn."""
    authorize(raw)
    body = QUOTED.sub(" ", raw)
    if not re.search(DOC, body) or re.search(ONLINE, body, re.I):
        return None
    original = route(raw)
    if original and original.kind in ("deny", "write"):
        return None
    # Protect literal names from normalization, including Latin and full-width text.
    values = []

    def protect(match):
        values.append(match[0])
        return "\0"

    if "\0" in raw:
        raise Unclear("請移除控制字元。")
    quotes = [m[m.lastindex] for m in QUOTED.finditer(raw)]
    name = _file(raw, quotes) if FILE.search(raw) else ""
    masked = QUOTED.sub(protect, raw)
    if name and name not in quotes:
        # Remove only the authorized basename, then bind exactly the original spelling.
        masked = masked.replace(name, "「tcfd_slot.txt」", 1)
    line = re.sub(r"\s+", "", normalize(masked))
    if re.search(
        rf"{PROMO}|\d+(?:{graph10.UNITS})(?:半|多(?!少))"
        rf"|(?:免算|免收|免付|取消)(?:{graph10.DELIVERY})"
        rf"|(?:{graph10.DELIVERY}).{{0,8}}(?:已免|免收|免付|減免|免除)",
        line,
    ):
        raise Unclear("請確認整數數量、單價與實際運費，暫不支援額外促銷條件。")
    if not values or not re.search(r"\d", line):
        return None
    discount, people = 100, 1
    rates = list(PERCENT.finditer(line))
    if rates:
        if (
            len(rates) != 1
            or not _whole_cart_discount(line, rates[0], quotes, name)
            or re.search(
                r"不打|不折|不適用|未打|(?:只有|僅有)|(?:折扣|打)不|未折|沒打|取消|含運.{0,4}(?:打|折)|運費也|只對|僅限|滿\d|原價和"
                rf"|(?:{graph10.DELIVERY}).{{0,10}}(?:再打|才打|也打|一起打|一併打|都打|均打|皆打)"
                r"|免折|折扣前|折前|(?<!\d)\.\d+折|[負+\-]\d+折",
                line,
            )
        ):
            raise Unclear("請指定單一商品小計折扣，運費另計。")
        rate = rates[0]
        if rate[1]:
            digits = rate[1].translate(DIGITS).replace(".", "")
            discount = int(digits.ljust(2, "0"))
        else:
            discount = 100 - int(rate[2] or rate[3])
        line = PERCENT.sub("", line).replace("折後", "")
    # 一次 describes the charge, not a product sold by the occurrence.
    line = re.sub(rf"一次(?!性)(?=(?:的)?(?:{graph10.DELIVERY}))", "", line)
    if re.search(SPLIT, line):
        shares = list(re.finditer(r"(?<!\d,)(?<![\d.負+\-])([1-9]\d{0,3})(?:個人|人|位)", line))
        if (
            len(shares) != 1
            or int(shares[0][1]) < 2
            or re.search(
                rf"(?:不|無需|無須|免|勿|別|禁止).{{0,4}}(?:{SPLIT})|餘款|餘額|預算|各自不同|"
                r"不含運|只分商品|運費另付|各付各的|按比例",
                line,
            )
        ):
            raise Unclear("請指定單一分攤人數與總支出，不要混用預算餘額。")
        share = shares[0]
        people = int(share[1])
        line = re.sub(SPLIT, "", line[: share.start()] + line[share.end() :])
    cheapest = bool(re.search(CHOICE, line))
    if re.search(r"相差|差多少|省下多少|每件折|不買|略過|改成|改買|不計|不含|暫不|未含|排除", line):
        raise Unclear("請明確指定要合計的品項，或指定選出總價較低的一項。")
    if cheapest:
        if re.search(r"都買|全買|都要買|全部購買|同時買|兩樣都|兩項都", line):
            raise Unclear("請選擇合計全部品項或比較各方案總價。")
        line = line.replace("分別", "")
    elif re.search(r"二選一|擇一|或是|或買|哪個|比較|較貴|最貴", line):
        raise Unclear("目前可比較總價並選出較便宜的一項。")
    names = iter(values)
    # Preserve word boundaries around unquoted filenames.
    cleaned = re.sub("\0", lambda _: next(names), line)
    goal = graph10.parse(cleaned)
    if goal is None:
        if rates or people > 1 or cheapest:
            raise Unclear("請分別列出品名、數量與計價單位。")
        return None
    if cheapest and len(goal.items) < 2:
        raise Unclear("比價至少需要兩個選項。")
    if (
        cheapest
        and re.search(r"單價(?!表)|單位價格", line)
        and any(item.count != 1 for item in goal.items)
    ):
        raise Unclear("目前僅比較各方案總價。比較單價時，請把各項數量指定為 1。")
    if goal.save != (name if name in quotes else "tcfd_slot.txt" if name else ""):
        raise Unclear("無法核對檔名。")
    if goal.save and (not original or original.kind not in ("doc", "clarify")):
        raise Unclear("請重新指定寫檔要求。")
    return Request(goal.items, goal.shipping, goal.budget, name, discount, people, cheapest)


@dataclass(frozen=True)
class Piece:
    """A reusable transformation with input and output ports."""

    name: str
    source: str
    target: str
    ops: tuple[str, ...]


def fragments(g):
    # Quote has one instance per product. All other operators are unary
    # except the variadic join. Keep operand values out of the skill library.
    parts = [Piece("quote", "item", "line", ("lookup", "multiply"))]
    if len(g.items) > 1:
        if g.cheapest:
            parts.append(Piece("minimum", "line", "amount", ("compare",)))
        else:
            parts.append(Piece("sum", "line", "amount", ("sum",)))
    tail = parts[-1].target
    for needed, name, ops in (
        (g.percent != 100, "discount", ("multiply",)),
        (g.shipping is not None, "shipping", ("shipping",)),
        (g.budget is not None, "balance", ("subtract",)),
        (g.people > 1, "share", ("divide",)),
        (bool(g.save), "file", ("save", "readback")),
    ):
        if needed:
            parts.append(Piece(name, tail, name, ops))
            tail = name
    return tuple(parts)


def signature(g, pieces):
    return "plan_" + str(len(g.items)) + "_" + "_".join(p.name for p in pieces)


def schedule(g, pieces, retrieved, *, batch=False):
    """Backchain from requested output. Only instantiate dependencies reachable from it."""
    if pieces != fragments(g):
        raise ValueError("unauthorized transformations")
    by_target = {p.target: p for p in pieces}
    nodes = []

    def expand(target, slot=-1):
        part = by_target[target]
        ops = retrieved.get(part.name, part.ops)
        if ops != part.ops:
            raise ValueError("incompatible fragment")
        parents = ()
        if part.source == "line" and part.name in ("minimum", "sum"):
            parents = tuple(expand("line", i) for i in range(len(g.items)))
        elif part.source != "item":
            parents = (expand(part.source, 0),)
        if part.name == "file":
            nodes.append(graph10.Node("verify", -1, parents))
            parents = (len(nodes) - 1,)
        for op in ops:
            nodes.append(graph10.Node("discount" if part.name == "discount" else op, slot, parents))
            parents = (len(nodes) - 1,)
        return parents[0]

    root = expand(pieces[-1].target, 0)
    if not g.save:
        nodes.append(graph10.Node("verify", -1, (root,)))
    pending = set(range(len(nodes)))
    ordered = []
    while pending:
        ready = [i for i in pending if not pending.intersection(nodes[i].needs)]
        i = min(ready, key=lambda j: (batch and nodes[j].op != "lookup", j))
        pending.remove(i)
        ordered.append((i, nodes[i]))
    return tuple(ordered)


def recipe(nodes):
    return tuple("multiply" if n.op == "discount" else n.op for _, n in nodes)
