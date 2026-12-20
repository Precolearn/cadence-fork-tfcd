"""Bind tool arguments to the user's latest request. Evidence and model output are data."""

import re
from dataclasses import dataclass

from benchmarks.tcfd.plan08 import normalize, quantities

QUOTED = re.compile(r'「([^」]+)」|『([^』]+)』|“([^”]+)”|"([^"]+)"|《([^》]+)》|`([^`]+)`')
FILE = re.compile(r"(?i)[\w.-]+\.(?:md|txt)(?![a-z0-9_.-])")
WRITE = r"寫入|寫到|寫進|另存|存入|存到|存成|存為|保存|儲存|新建|新增|建立|創建|輸出到|輸出成"
DOC = r"文件|文檔|價目|型錄|手冊|內規|條文|規章|知識庫|資料庫|檢索|規範|公告|庫存|單價表"
ONLINE = r"github|網路搜尋|上網|外部搜尋|線上搜尋|搜尋網路"
COUNT = (
    r"(\d+(?:\.\d+)?)\s*(?:張|本|件|袋|組|盒|包|個|杯|份|台|箱|支|瓶|套|"
    r"人|天|小時|顆|次|枚|桶|公斤|公升|倍)"
)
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
    cleaned = re.sub(
        rf"(?:{WRITE}|讀取|打開|開啟|讀出|讀|查看|顯示|檔名|檔案|文字檔|檔|內容)(?:為|叫|是|到|成)?",
        " ",
        text,
    )
    match = FILE.search(cleaned)
    return match[0] if match else ""


def route(text):
    quotes = [m[m.lastindex] for m in QUOTED.finditer(text)]
    body = QUOTED.sub(" ", text)
    request = body.lower()
    web = bool(re.search(ONLINE, request))
    file = bool(FILE.search(text))
    doc = bool(re.search(DOC, request))
    save = bool(re.search(WRITE, request) and (file or re.search("檔案|文字檔|存檔", request)))
    if re.search(r"刪除|覆寫|覆蓋|移動檔|執行命令|修改檔|寄信|轉帳", request):
        return Route("deny")
    if (web or save) and re.search(
        r"不|別|勿|無需|禁止|暫緩|暫停|取消|拒絕|避免|假設|如果|是否|能否|示範|例如|教我|如何",
        request,
    ):
        return Route("deny")
    name = _file(text, quotes) if file else ""
    if (file or save) and not name:
        return Route("deny")
    args = [q for q in quotes if q and q != name]
    target = name if save else ""
    if web:
        # Never send a whole prompt, document content, filename or conversation.
        if not re.search("搜|找|查|檢索", request) or doc or (file and not save):
            return Route("clarify")
        terms = args or re.findall(r"[a-zA-Z][\w.-]*", FILE.sub("", text), re.ASCII)
        if not args:
            terms = [word for word in terms if word.lower() != "github"]
        if re.search("密碼|憑證|密鑰|私鑰|token|password|secret|api.key", request):
            return Route("deny")
        if len(terms) != 1 or not re.fullmatch(r"[\w][\w .+-]{0,79}", terms[0]):
            return Route("clarify")
        return Route("web", terms[0], target)
    if doc and save and args and re.search("內容|文字為|寫下", request):
        return Route("write", args[0], target) if len(args) == 1 else Route("clarify")
    if doc or (args and re.search("搜尋|找出|查詢|搜索|查找", request) and not file):
        if file and not save or len(args) > 1:
            return Route("clarify")
        counts = re.findall(COUNT, quantities(request.replace(" ", "")))
        if len(counts) > 1 or re.search("折扣|運費|找零|折價|手續費", request):
            return Route("clarify")
        total = re.search("共|總|合計|多少錢|應付|金額|費用|售價|要付|買|採購|訂購|乘", request)
        count = counts[0] if counts and total else ""
        key = args[0] if args else FILE.sub("", text).strip()
        return Route("doc", key, target, count, bool(args))
    if save:
        if len(args) == 1:
            return Route("write", args[0], target)
        if not args and re.search("剛才|上[一個次]|結果|答案", request):
            return Route("previous", save=target)
        return Route("clarify")
    if file:
        if re.search(r"讀|看|開啟|顯示|內容|打開|檢視|列印|檢查", request):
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
    """Require a unique matching statement, even for a broadened search."""
    clean = normalize(key).casefold()
    if not quoted:
        clean = re.sub(
            rf"(?:{DOC}|{WRITE}|{COUNT}|查詢|請問|多少|價格|單價|每份|總價|金額|合計|費用|價錢|元|幾天)",
            " ",
            clean,
        )
    words = re.findall(r"[a-z0-9][a-z0-9_.-]*|[\u3400-\u9fff]+", clean)
    found = []
    for row in rows:
        line = normalize(row["text"]).casefold()
        if quoted:
            score = int(clean in line)
        else:
            # Longest common contiguous subject, ignoring generic question words.
            score = max(
                (
                    n
                    for word in words
                    for n in range(2, min(24, len(word)) + 1)
                    if any(word[i : i + n] in line for i in range(len(word) - n + 1))
                ),
                default=0,
            )
        if score:
            found.append((score, row))
    if found:
        best = max(score for score, _ in found)
        hits = [row for score, row in found if score == best]
        if len({row["text"] for row in hits}) == 1:
            return hits[0]
    return None
