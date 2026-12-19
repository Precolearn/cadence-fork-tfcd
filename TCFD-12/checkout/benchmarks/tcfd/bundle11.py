"""Join independent local requests without granting any subtask write authority."""

import re
from dataclasses import dataclass

from benchmarks.tcfd import compose11, graph10
from benchmarks.tcfd.plan08 import resolve
from benchmarks.tcfd.route09 import DOC, FILE, ONLINE, QUOTED, WRITE, _file, route

_ACTION = (
    rf"(?:{DOC}|查|從|讀|開啟|打開|列出(?=.*(?:檔案|目錄|清單))|計算|算出|算一下|算\s*\d|比較)"
)
_PREFIX = r"(?:(?:麻煩|請|幫我|先|接著|然後|另外|最後|之後|再來|也|並|再|同時|還要|分別)\s*)*"
_START = rf"{_PREFIX}{_ACTION}"
_JOIN = (
    rf"{_PREFIX}(?:把|將)?(?:上面|以上|所有|全部|這些|各項|兩項|三項|兩個|三個"
    r"|兩段|兩者|三者|兩筆|三筆|前述|的|結果|內容|答案|一起|彙整|整理|合併|一併|統一|都|並"
    rf"|報告|資訊|文字|\s)*(?:{WRITE})"
)
_SEPARATOR = re.compile(rf"[，,；;。！？!?\n、]+\s*(?=(?:{_START}|{_JOIN}))")


@dataclass(frozen=True)
class Job:
    kind: str
    request: object
    text: str


def parse(raw):
    """Only split outside quoted literals. Validate all clauses before the first tool."""
    if "\0" in raw:
        raise graph10.Unclear("請移除控制字元。")
    values = iter([m[0] for m in QUOTED.finditer(raw)])
    plain = QUOTED.sub("\0", raw)
    parts = _SEPARATOR.split(plain.strip(" 。!?！？"))
    if sum(bool(re.match(_START, p)) for p in parts) < 2:
        return None
    compose11.authorize(raw)
    if re.search(
        ONLINE + r"|不|別|勿|取消|假設|如果|條件|未經|稍後|等我|先問|可否|是否|再決定|禁止|不要"
        r"|覆寫|覆蓋|修改|刪除|教我|如何|示範|例如|範例|暫緩|改天"
        r"|拒絕|待命|尚未|等到|等你|等確認|假如|需確認|除非|暫停|避免|無需|先等|擬定|能否",
        plain,
        re.I,
    ):
        raise graph10.Unclear("請分開指定獨立、無條件的本機操作。")
    clauses = [re.sub("\0", lambda _: next(values), p) for p in parts]
    target = ""
    if re.search(WRITE, plain):
        if not re.match(_JOIN, parts[-1]) or len(re.findall(WRITE, plain)) != 1:
            raise graph10.Unclear("只允許在最後指定一個新的彙整檔。")
        end = clauses.pop()
        q = [m[m.lastindex] for m in QUOTED.finditer(end)]
        target = _file(end, q)
        if (
            not target
            or any(x != target for x in q)
            or not re.fullmatch(
                _JOIN + r"(?:為|到|成|一個|新的|檔案|名為|文字檔|\s)*",
                end.split(target)[0].rstrip('「『“"'),
            )
            or end.split(target)[-1].strip(' 」』”"')
        ):
            raise graph10.Unclear("請在最後寫明「把以上結果存成 report.txt」。")
    if not 2 <= len(clauses) <= 5:
        raise graph10.Unclear("請每次提供二到五件獨立任務。")
    jobs = []
    for clause in clauses:
        request = route(clause)
        if request and request.kind in ("deny", "write", "web", "previous"):
            raise graph10.Unclear("子任務僅能查詢本機資料或做運算。")
        goal = compose11.parse(clause)
        if goal and not goal.save:
            jobs.append(Job("price", goal, clause))
        elif request and request.kind in ("doc", "list", "read") and not request.save:
            jobs.append(Job(request.kind, request, clause))
        elif not request and not FILE.search(clause):
            plan = resolve(re.sub(r"^" + _PREFIX, "", clause), "")
            if plan.kind in ("calculate", "lookup", "compare"):
                jobs.append(Job(plan.kind, plan, clause))
                continue
            raise graph10.Unclear("無法核對每個子任務，請提供獨立、完整的算式或查詢。")
        else:
            raise graph10.Unclear("請分別列出每件工作的完整條件。")
    return jobs, target
