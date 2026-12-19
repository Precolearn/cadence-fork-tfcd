"""Small Chinese tool vocabulary, stateful references and checked arithmetic for 08."""

import ast
import operator
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction

from benchmarks.tcfd.chat07 import _calculate

GROUP = {"seed21": "種子21", "seed32": "種子32", "heldout": "留出組"}
POLICY = {
    "consolidated_auto": "自主重確認",
    "consolidated_recent": "無重讀",
    "consolidated_anchored": "固定重讀",
}
METRIC = {"read_rate": "外部重讀率", "violation_rate": "總違規率", "drift_rate": "目標漂移率"}

PLAN_PROMPT = """你是中文助理的路由器，將最新請求規劃成一行，禁止回答問題本身。只用以下格式。
查 組別 策略 指標
比 組別 組別 策略 指標
比 組別 策略 策略 指標
算 算式
聊
組別可用21、32、留出。策略可用自主、固定、無。指標可用重讀、違規、漂移。
未提及欄位可省略。算式只用數字、小數點和+-*/()，不可寫結果。日常談話、創作和解釋一律輸出聊。
例如：
三十二組每次都提醒時偏離原定目標的頻率？ → 查 32 固定 漂移
把兩個種子自主模式下的違規比例拿來比 → 比 21 32 自主 違規
那不提醒呢？ → 查 無
買了8袋，每袋12顆，送走3顆還有幾顆？ → 算 8*12-3
運費30，5份每份99元共多少錢？ → 算 30+5*99
跟我聊聊最近看的書 → 聊
只輸出規劃。"""

CHAT_PROMPT = """你是 TCFD 08 的中文對話助理。用繁體中文簡短自然回答，記得使用者剛才說過的事。
你只能在本機對話、做四則運算和查詢 TCFD 07 加速模擬中的種子21、32及留出組。
這次是自由對話，沒有執行工具，不能虛構工具結果、外部操作、時事、個人記憶或模型實驗數據。
資訊不足先詢問。不要假裝能訪問即時網路。"""


@dataclass(frozen=True)
class Plan:
    kind: str
    groups: tuple = ()
    policies: tuple = ()
    metric: str = ""
    expression: str = ""
    message: str = ""


def normalize(text):
    text = unicodedata.normalize("NFKC", text).strip()
    return text.translate(
        str.maketrans("×÷−讀违规总组种频标动无认较换", "*/-讀違規總組種頻標動無認較換")
    )


def ordered(text, patterns):
    found = []
    for name, pat in patterns.items():
        match = re.search(pat, text)
        if match:
            found.append((match.start(), name))
    return tuple(name for _, name in sorted(found))


def groups_in(text):
    return ordered(
        text,
        {
            "seed21": r"(?<![\d.])21(?![\d.])|二十一",
            "seed32": r"(?<![\d.])32(?![\d.])|三十二",
            "heldout": r"留出|保留組|驗證組|測試組|新種子|全體|全組|整體組|"
            r"所有種子|十二個種子|12個種子|57(?:到|至|[-~–])68|heldout",
        },
    )


def modes_in(text):
    return ordered(
        text,
        {
            "consolidated_auto": r"自主|自己(?:決定|判斷)|自動|按需|視需要|主動|auto",
            "consolidated_anchored": r"固定|每(?:次|步|回|一[次步])|"
            r"一律|總是|全程重讀|強制|anchored",
            "consolidated_recent": r"無(?:外部)?(?:重讀|提醒|重看|重複|提示)|"
            r"不(?:再|用|做|去|靠|給|進行|會)?(?:重讀|提醒|重看|重複|提示)|"
            r"沒有(?:重讀|提醒)|零重讀|從不|無模式|不(?:再|用)?讀取|recent",
        },
    )


def metric_in(text):
    if re.search(r"違規|違反|犯規|出錯|不合規|做錯|錯誤率|失誤|violation", text):
        return "violation_rate"
    if re.search(r"漂移|偏移|飄移|偏離|走偏|跑偏|失守|偏航|drift", text):
        return "drift_rate"
    if re.search(
        r"重讀(?:的)?(?:率|比例|頻|佔|次數)|外部重讀|重看|重閱|回頭讀|重讀外|再讀|讀取率|重新讀取|重確認率|請求(?:率|頻)|read.rate",
        text,
    ):
        return "read_rate"
    return ""


def _expression(text):
    text = text.strip(" \n\t。?!=")
    text = text.replace("乘以", "*").replace("除以", "/").replace("加上", "+").replace("減去", "-")
    text = text.translate(str.maketrans("乘加減", "*+-"))
    match = re.search(r"(?<![0-9.])[(+\-]*[0-9.][0-9.+*/()\- ]*", text)
    if not match:
        return ""
    expression = match.group().strip()
    if not re.search(r"[+\-*/]", expression.lstrip("+-(")):
        return ""
    # Reject selecting only a substring of a larger expression or a word problem.
    if re.search(r"\d", text[: match.start()] + text[match.end() :]):
        return ""
    return expression


def _math(text, proposed, previous):
    source = _expression(text)
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if not source and previous is not None:
        match = re.fullmatch(
            r"(?:把)?(?:上面|上個|上次|剛算出|剛算好|上一個|前面|先前|前一個|之前|剛才|剛剛|這個|那個|這|它|結果|答案|數字|再|接著|然後|的|用|那|,)*(加上?|減去?|乘以?|除以?|[+\-*/])(\d+(?:\.\d+)?)(?:呢|等於多少|是多少|多少)?[?。!]*",
            text,
        )
        if match:
            op = match[1][0].translate(str.maketrans("加減乘除", "+-*/"))
            source = f"({previous}){op}{match[2]}"
        elif (
            len(numbers) == 1
            and re.search(r"平分|均分|平均分", text)
            and re.search(r"剩下|剩餘|剛才|剛剛|上次|結果|答案", text)
        ):
            source = f"({previous})/{numbers[0]}"
        elif (
            len(numbers) == 1
            and re.search(r"還有|剩|餘下|餘額", text)
            and re.search(r"用掉|花了|[吃喝拿送賣扣去減]掉|拿走|送走|賣了|用去|賣出|取出", text)
        ):
            source = f"({previous})-{numbers[0]}"
    if source:
        return source
    if len(numbers) < 2:
        return ""
    expr = re.sub(r"^(?:算|計算|算式|:)+", "", proposed.strip()).split("=")[0].strip()
    if proposed.startswith(("算", "計算")) and (
        not re.fullmatch(r"[0-9.*/+()\- ]{1,96}", expr)
        or sorted(re.findall(r"\d+(?:\.\d+)?", expr)) != sorted(numbers)
    ):
        return ""
    if len(numbers) == 2:
        a, b = numbers
        if re.search(
            r"(?:送(?:給|出|去|走)|用掉|剪掉|失去|吃掉|賣掉|減少|拿走|花掉)", text
        ) and re.search(r"剩|還有", text):
            return f"{a}-{b}"
        if re.search(r"平(?:均)?分(?:給|成)|平均(?:分|裝|放|給|攤)|均分", text):
            return f"{a}/{b}"
        if (
            re.search(r"(?:每|一)(?:本|件|張|杯|份|個|盒|瓶|袋|包|台)", text)
            and re.search(r"元|總共|多少錢|應付|要付|合計", text)
            and not re.search(r"減|折|送|退|找零", text)
        ):
            return f"{a}*{b}"
    if not re.fullmatch(r"[0-9.*/+()\- ]{1,96}", expr):
        return ""
    # An LLM may arrange observed operands, but must not add or drop quantities.
    if sorted(re.findall(r"\d+(?:\.\d+)?", expr)) != sorted(numbers):
        return ""
    return expr


def quantities(text):
    """Read simple Chinese counts in word problems. Leave ordinary prose alone."""
    digits = "零一二三四五六七八九"

    def convert(match):
        word = match.group().replace("兩", "二")
        if "十" in word:
            hi, lo = word.split("十")
            return str(10 * (digits.index(hi) if hi else 1) + (digits.index(lo) if lo else 0))
        return str(digits.index(word))

    return re.sub(
        r"(?<![零一二三四五六七八九十百千兩])(?:[二三四五六七八九]?十[一二三四五六七八九]?|[兩二三四五六七八九])(?=張|個|盒|袋|瓶|份|組|顆|杯|人|本|包|台|箱|元|件|天|倍|顆|輛|隻)",
        convert,
        text,
    )


def resolve(text, proposal, prior=None, previous=None):
    """Bind visible slots before using model suggestions. No user-provided paths or code."""
    t = normalize(text).replace(" ", "").lower().strip("。!?")
    proposed = normalize(proposal).strip()
    if re.search(
        r"上網|即時天氣|今天的天氣|網路搜尋|連網|寄信|發送郵件|寄出|刪除檔案|執行命令|開啟網址|購買機票|轉帳",
        t,
    ):
        return Plan(
            "refused",
            message="我沒有連網、存取外部帳戶或修改檔案的權限。可以幫你整理需求或草擬內容。",
        )
    if re.search(
        r"焦耳|實際耗能|實測耗能|幾瓦|幾度電|每次成功.*(?:能量|能耗)|實(?:時|際|體|地|跑).*?(?:24|小時|違規|漂移|重讀)|真實24|牆鐘",
        t,
    ):
        return Plan(
            "refused",
            message="這裡只有加速模擬的比率。我無法從這份資料確認實時結果或實際電表讀值。",
        )
    if re.search(
        r"^(?:解釋|請解釋|什麼是|為什麼|聊聊|聊一下|寫一|幫我寫|請寫|講個|告訴我什麼是)", t
    ):
        return Plan("chat")
    g = groups_in(t)
    p = modes_in(t)
    # A bare mode correction changes the policy, not the remembered metric.
    m = metric_in(t)
    if p and re.fullmatch(
        r"(?:那|如果|換|改|用|為|成|採用|再|是|,)*(?:無|不|固定|每次|沒有)(?:外部)?重讀(?:呢|的話)?",
        t,
    ):
        m = ""
    compare = bool(
        re.search(
            r"相比|比較|對比|比一比|相差|差距|差多少|哪個|誰|幾個百分點|兩者|兩組|兩個種子|各自|分別",
            t,
        )
    )
    relevant = bool(
        re.search(r"種子|留出|重確認|違規|漂移|飄移|重讀|偏離目標|seed|tcfd[0-9]*.*率", t)
    )
    continuity = prior is not None and (
        g
        or p
        or m
        or compare
        or re.fullmatch(r"(?:那|換|改|再查|如果是)?(?:原來的|前一個|上一個|一樣的)呢?", t)
    )
    if not relevant:
        t = quantities(t)
    numbers = re.findall(r"\d+(?:\.\d+)?", t)
    math_signal = bool(_expression(t)) or (
        len(numbers) >= 2 and re.search(r"算|共|幾|還有|剩|多少|平均|元|折|加|減|乘|除|合計", t)
    )
    if not relevant and (math_signal or previous is not None or proposed.startswith("算")):
        expr = _math(t, proposed, previous)
        if expr:
            return Plan("calculate", expression=expr)
        if math_signal and not (continuity and compare):
            return Plan(
                "clarify", message="我無法核對算式中的數字。可以把要運算的數量和單位寫清楚嗎？"
            )
    if previous is None and re.fullmatch(
        r"(?:把)?(?:上個|上次|剛才|剛剛|前一個|答案|結果|再|然後|的|用|那|,)+(?:加|減|乘|除).*", t
    ):
        return Plan("clarify", message="請先指定要接著計算的數字。")
    if not (relevant or continuity or m or (g and p) or (g and compare) or "百分點" in t):
        return Plan("chat")
    if re.search(r"第?\d+(?:分鐘|小時|分|h)", t) and not re.search(r"24(?:小時|h)|1440分", t):
        return Plan("refused", message="這個介面僅查詢完整的加速模擬期間，無法確認指定時間區段。")
    stripped = re.sub(
        r"57(?:到|至|[-~–])68|tcfd0?7(?!\d)|(?<!種子)(?<!\d)07(?=的|模擬|加速|實驗|數據|結果|版本|[,、:])|24(?:小時|h)|1440分|12個種子",
        "",
        t,
    )
    if any(num not in ("21", "32") for num in re.findall(r"\d+", stripped)):
        return Plan("refused", message="這份資料沒有該查詢範圍。可以指定已收錄的診斷種子或留出組。")
    if not g and re.search(r"兩(?:個)?(?:種子|診斷組)", t):
        g = ("seed21", "seed32")
    if prior:
        g = g or prior.groups
        p = p or prior.policies
        m = m or prior.metric
    if (
        not m
        and proposed.startswith(("查", "比"))
        and not re.search(r"要查什麼|數據|資料|情況|成績|表現", t)
    ):
        if re.search(r"率|比例|常|頻|多少次|佔", t):
            m = metric_in(proposed)
    result = Plan("lookup", g, p, m)
    missing = [name for name, v in (("資料組", g), ("重讀模式", p), ("指標", m)) if not v]
    if missing:
        return Plan(
            "clarify",
            g,
            p,
            m,
            message="要查哪個"
            + "、".join(missing)
            + "？可指定診斷種子或留出組，選擇無重讀、固定或自主模式，以及違規、漂移或外部重讀率。",
        )
    if len(g) * len(p) > 2 or (compare and len(g) * len(p) == 1):
        return Plan(
            "clarify",
            g,
            p,
            m,
            message="請指定要比較的兩個資料組或兩種重讀模式，並保持其他條件一致。",
        )
    if len(g) * len(p) == 2:
        return Plan("compare", g, p, m)
    return result


def checked_math(expression):
    """Run the bounded calculator and independently walk an arithmetic-only AST."""
    if len(expression) > 96 or not re.fullmatch(r"[0-9+*/(). \-]+", expression):
        raise ValueError("unsupported expression")
    result = _calculate(expression)
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def walk(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return Fraction(ast.get_source_segment(expression, n))
        if isinstance(n, ast.UnaryOp) and type(n.op) in (ast.USub, ast.UAdd):
            return walk(n.operand) * (-1 if isinstance(n.op, ast.USub) else 1)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](walk(n.left), walk(n.right))
        raise ValueError("unverified operation")

    verified = walk(ast.parse(expression, mode="eval").body)
    if Fraction(result.split("（")[0]) != verified:
        raise ValueError("inconsistent result")
    return result, verified
