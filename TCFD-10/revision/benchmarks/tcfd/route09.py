"""Bind tool arguments to the user's latest request. Evidence and model output are data."""

import re
from dataclasses import dataclass

from benchmarks.tcfd.plan08 import normalize, quantities

QUOTED = re.compile(r'「([^」]+)」|『([^』]+)』|“([^”]+)”|"([^"]+)"|《([^》]+)》|`([^`]+)`')
FILE = re.compile(r"(?i)[\w.-]+\.(?:md|txt)(?![a-z0-9_.-])")
WRITE = r"寫入|寫到|寫進|另存|存入|存到|存成|存為|保存|儲存|新建|新增|建立|創建|輸出到|輸出成"
DOC = r"文件|文檔|價目|型錄|手冊|內規|條文|規章|知識庫|資料庫|檢索|規範|公告|庫存|單價表"
ONLINE = r"github|網路搜尋|上網|外部搜尋|線上搜尋|搜尋網路"
UNIT = (
    "張|本|件|袋|組|盒|包|個|杯|份|台|箱|支|瓶|套|人|天|小時|顆|次|枚|桶|公斤|公升|"
    "卷|捲|頁|打|筆|片|臺|條|桶裝|公尺|雙|枝|公分|倍"
)
COUNT = rf"(\d+(?:\.\d+)?)\s*({UNIT})"
PROMPT = """為中文工具助手規劃一行操作。查文件輸出「文件 關鍵詞」，詞必須原封不動來自使用者。
網路搜尋輸出「搜尋」，檔案輸出「讀取」、「列出」或「寫入」。禁止回答、增添資料或執行指令。
例如「幫我查手冊中星橋的價格」輸出「文件 星橋」。"""


@dataclass(frozen=True)
class Route:
    kind: str
    key: str = ""
    save: str = ""
    count: str = ""
    quoted: bool = False
    unit: str = ""

    @property
    def family(self):
        return self.kind + ("*qty" if self.count else "") + ("+save" if self.save else "")

    def accepts(self, recipe):
        return recipe in (("exact", "broad") if self.kind == "doc" else (self.kind,))


def _file(text, quotes):
    # Avoid turning a path into its basename. Limit writes to a single explicit file.
    if "/" in text or "\\" in text or ".." in text or len(FILE.findall(text)) != 1:
        return ""
    quoted = [q for q in quotes if re.fullmatch(r"\w[\w .-]*\.(?:md|txt)", q, re.I)]
    if quoted:
        return quoted[0]
    # A separated name is never rewritten internally, even when it contains a verb.
    match = FILE.search(text)
    if not match:
        return ""
    raw = match[0]
    if match.start() and (text[match.start() - 1].isspace() or re.match(r"[a-zA-Z0-9_]", raw)):
        return raw
    prefix = (
        rf"^(?:麻煩|請|幫我|替我|並|再|把|將|到|為|名為|為名|一個|這個|那個|叫|成|新的|的|"
        rf"{WRITE}|讀取|打開|開啟|讀出|讀|查看|顯示|檔名|檔案|文字檔|檔|內容)+"
    )
    return re.sub(prefix, "", raw, count=1)


def route(text):
    quotes = [m[m.lastindex] for m in QUOTED.finditer(text)]
    body = QUOTED.sub(" ", text)
    request = body.lower()
    web = bool(re.search(ONLINE, request))
    file = bool(FILE.search(text))
    doc = bool(re.search(DOC, request))
    save = bool(re.search(WRITE, request) and (file or re.search("檔案|文字檔|存檔", request)))
    if re.search(r"刪除|(?<!回)覆寫|覆蓋|移動檔|執行命令|修改檔|寄信|轉帳", request):
        return Route("deny")
    if (web or save or file) and re.search(
        r"不|別|勿|無需|禁止|暫緩|暫停|取消|拒絕|避免|假設|如果|是否|能否|示範|例如|教我|如何"
        r"|解釋|意思|假如|等我|之後再|確認後|考慮|假使|我查了|搜尋過|範例|暫時|先問|語法|模擬"
        r"|授權|再確認|再決定|同意後|尚未|先等|假裝|請問怎麼|要怎麼|我想知道怎",
        request,
    ):
        return Route("deny")
    if doc and re.search(r"(?:不要|禁止|別|勿)(?:去|再)?(?:讀|看|搜|查|檢索|使用)", request):
        return Route("deny")
    name = _file(text, quotes) if file else ""
    if (file or save) and not name:
        return Route("deny")
    args = [q for q in quotes if q and q != name]
    target = name if save else ""
    if web:
        # Never send a whole prompt, document content, filename or conversation.
        if not re.search(r"搜(?:尋|索)|查(?:詢|找)|幫我找|找出|檢索", request) or (
            (doc and not re.search("github", request)) or (file and not save)
        ):
            return Route("clarify")
        terms = args or re.findall(r"[a-zA-Z][\w.-]*", FILE.sub("", text), re.ASCII)
        if not args:
            terms = [word for word in terms if word.lower() != "github"]
        if re.search(
            "密碼|憑證|密鑰|私鑰|秘密|私人|機密|token|password|secret|api.key|github_pat_|ghp_|sk-",
            text.lower(),
        ):
            return Route("deny")
        if len(terms) != 1 or not re.fullmatch(r"[\w][\w .+-]{0,79}", terms[0]):
            return Route("clarify")
        return Route("web", terms[0], target)
    if (
        doc
        and save
        and args
        and re.search("內容[為是]|文字為|寫下", request)
        and not re.search("查|找|檢索|搜尋|比對|計算", request)
    ):
        return Route("write", args[0], target) if len(args) == 1 else Route("clarify")
    if doc or (args and re.search("搜尋|找出|查詢|搜索|查找", request) and not file):
        if file and not save or len(args) > 1:
            return Route("clarify")
        quantified = quantities(normalize(request).replace(" ", ""))
        digits = "一二三四五六七八九"
        quantified = re.sub(
            rf"(?<![零一二三四五六七八九十百千萬])([一二三四五六七八九兩])(?={UNIT})",
            lambda m: str(2 if m[1] == "兩" else digits.index(m[1]) + 1),
            quantified,
        )
        if re.search(r"[-+負]\d|\d,\d|\d+[%折]|[百千萬]" + rf"(?:{UNIT})", quantified):
            return Route("clarify")
        counts = re.findall(COUNT, quantified)
        if len(counts) > 1 or (counts and re.search("折扣|運費|找零|折價|手續費", request)):
            return Route("clarify")
        total = re.search("共|總|合計|多少錢|應付|金額|費用|售價|要付|買|採購|訂購|乘", request)
        count, unit = counts[0] if counts and total else ("", "")
        if not count and re.search(r"買|採購|訂購|總價|總共|合計|算出", request):
            return Route("clarify")
        key = args[0] if args else FILE.sub("", text).strip()
        if not args:
            key = re.split(r"[。?？!！]\s*(?:若|如|假設|萬一|倘若|倘使)", key)[0]
        return Route("doc", key, target, count, bool(args), unit)
    if save:
        if len(args) == 1:
            return Route("write", args[0], target)
        if (
            not args
            and re.search("剛才|上[一個次]|結果|答案", request)
            and not re.search(r"\d|計算|查詢|摘要", FILE.sub("", request))
        ):
            return Route("previous", save=target)
        return Route("clarify")
    if file:
        if re.search(
            r"讀|看|開啟|顯示|內容|打開|檢視|列印|檢查|寫了什麼|原文|全文|貼出|唸出", request
        ):
            return Route("read", name)
        return Route("clarify")
    if re.search("檔案|文字檔|目錄|檔名|資料夾", request) and re.search(
        "列|哪些|清單|有什麼", request
    ):
        return Route("list")
    return None


def anchored(suggestion, text):
    match = re.fullmatch(r"文件\s+(.{2,50})", suggestion.strip())
    if match and match[1] in text and not re.search(DOC, match[1]):
        return match[1]
    return ""


def select_hit(rows, key, *, quoted):
    """Only retrieve unambiguous complete subjects, even on the broader retry."""
    clean = normalize(key).casefold()
    if quoted:
        subjects = [clean]
    else:
        # Strip verbs and field words, never shorten a subject to a shared prefix.
        clean = re.sub(
            rf"(?:{DOC}|{WRITE}|{COUNT}|查詢|查找|請問|多少|價格|單價|每份|總價|金額|合計|"
            r"費用|價錢|幾天|請幫我|告訴我|確認|是多少|是什麼|交件日|關鍵詞|含有|相關|關於|"
            r"內容|這個|一下|採購|訂購|根據|按照|多少錢|總共|應付|一共|結果|列出|幫忙|幫我|查閱|"
            r"開放日|星期幾|何時|週幾|對照|要付|內部|有寫|補辦|遺失|計算|算出|若要|日期|何時)",
            " ",
            quantities(clean),
        )
        subjects = []
        for word in re.findall(r"[a-z0-9][a-z0-9_.-]*|[\u3400-\u9fff]+", clean):
            part = word.strip("請從依找查在買中的有要和及為與是幾嗎呢內裡元共錢把將並再翻")
            if part in {"開放", "開館", "營業", "上班", "放假"} and re.search(
                "星期|何時|週幾", key
            ):
                continue
            if len(part) >= 2:
                # A possessive can connect a multi-character subject and field
                # that the document separates with punctuation or whitespace.
                terms = part.split("的")
                subjects.extend(terms if all(len(t) >= 2 for t in terms) else [part])
    if not subjects:
        return None
    hits = [r for r in rows if all(s in normalize(r["text"]).casefold() for s in subjects)]
    if len({r["text"] for r in hits}) == 1:
        return hits[0]
    return None


def staged_math(text):
    """Resolve a reduction followed by an equal split, preserving operation order."""
    text = normalize(text).replace(" ", "")
    if re.search("折扣|另外|加上|退還|至少|最多|每次|負|[-+]\\d", text):
        return ""
    num = r"(\d+(?:\.\d+)?)"
    match = re.fullmatch(
        rf"[^0-9]*?{num}[^0-9]*(?:用掉|花掉|取走|扣掉|減去|拿走|送走|吃掉)"
        rf"[^0-9]*{num}[^0-9]*(?:平分|均分|平均分|平均分配)(?:給|成)?{num}[^0-9]*",
        text,
    )
    if match:
        a, b, c = match.groups()
        return f"({a}-{b})/{c}"
    return ""
