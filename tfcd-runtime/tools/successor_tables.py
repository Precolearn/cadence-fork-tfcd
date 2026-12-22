"""Show matched room seeds, attempted transformations and errors, including the null conditions."""

import argparse
import json
from pathlib import Path

import successor_eval as trial
from receiver_tables import table

METHOD = dict(fresh="重學", whole="整組", parts="重組", remember="保留", project="外推", adaptive="調節")
ROUTE = dict(
    stable="不變", links="語序", alternate="交替", regular="循環", irregular="重排", mixed="分開"
)
REPORT = dict(clean="正確", single="零星", burst="連錯")


def ratio(right, total):
    return f"{right:,}/{total:,}" if total else "—"


def pair(d, x, y):
    return ratio(d[x], d[y])


def number(x):
    return f"{x:+,}" if x else "0"


def matched(doc, lines):
    lines.append("## 新規則的逐組配對")
    lines.append("")
    lines.append(
        "循環、重排各看第 2 至 5 段。累計每套 78 回合，其中四段各前八次共 32 回合。表內差數都以保留為基準。動作增加記正數，減少記負數。"
    )
    matches = {(r, g, m): items for r, g, m, items in doc["paired"]}
    counts = []
    for r in ("regular", "irregular"):
        for g in trial.NOISE:
            base = matches[r, g, "remember"]
            for m in ("project", "adaptive"):
                cases = matches[r, g, m]
                xs = [x[0] - y[0] for x, y in zip(cases, base, strict=True)]
                delta = [sum(a[b] - v[b] for a, v in zip(cases, base, strict=True)) for b in range(3)]
                counts.append(
                    [
                        ROUTE[r],
                        REPORT[g],
                        METHOD[m],
                        sum(x[0] for x in cases),
                        *[number(d) for d in delta],
                        sum(x > 0 for x in xs),
                        xs.count(0),
                        sum(x < 0 for x in xs),
                    ]
                )
    table(lines, ["排程", "回饋", "做法", "成功", "差", "前八差", "動作差", "增", "平", "減"], counts)
    for r in ("regular", "irregular"):
        lines.append("### " + ROUTE[r] + "逐套結果")
        rows = []
        for g in trial.NOISE:
            triples = zip(*(matches[r, g, m] for m in trial.DELAY), strict=True)
            for h, (base, fixed, auto) in enumerate(triples):
                rows.append(
                    [
                        REPORT[g],
                        h,
                        base[0],
                        fixed[0],
                        auto[0],
                        number(auto[0] - base[0]),
                        base[1],
                        fixed[1],
                        auto[1],
                        number(auto[1] - base[1]),
                        base[2],
                        fixed[2],
                        auto[2],
                    ]
                )
        table(
            lines,
            [
                "回饋",
                "編號",
                "保留",
                "外推",
                "調節",
                "調節差",
                "保留前八",
                "外推前八",
                "調節前八",
                "前八差",
                "保留步",
                "外推步",
                "調節步",
            ],
            rows,
        )


def report(doc, lines, g):
    lines.append("## " + REPORT[g] + "回饋")
    lines.append("")
    lines.append(
        "初學和首次變動只在下表列一次。初學 38 回合為六種排程共用，首次同時改變的 19 回合為交替、循環及重排共用。"
    )
    common = []
    primary = []
    changes = []
    costs = []
    for r in trial.STEPS:
        for m in trial.METHODS:
            blocks = doc["totals"][r][g][m]
            a, b, c, d, e = (blocks[k] for k in trial.PERIODS)
            if r == "regular":
                common.append(
                    [
                        METHOD[m],
                        pair(a, "hits", "episodes"),
                        pair(a, "hit8", "first8"),
                        a["flipped"],
                        a["changes"],
                        pair(e, "hits", "episodes"),
                        pair(e, "hit8", "first8"),
                        e["flipped"],
                        e["changes"],
                    ]
                )
            tag = [ROUTE[r], METHOD[m]]
            primary.append(
                [
                    *tag,
                    pair(b, "hits", "episodes"),
                    pair(b, "hit8", "first8"),
                    pair(e, "hits", "episodes"),
                    pair(c, "hits", "episodes"),
                    pair(c, "hit8", "first8"),
                    pair(d, "hits", "episodes"),
                    pair(d, "hit8", "first8"),
                ]
            )
            changes.append(
                [
                    *tag,
                    b["switched"],
                    b["changes"],
                    pair(b, "agreed", "checked"),
                    pair(b, "spent", "proposals"),
                    b["suppressed"],
                    pair(b, "false_start", "settled"),
                    b["at_risk"],
                    b["flipped"],
                ]
            )
            costs.append(
                [
                    *tag,
                    b["steps"],
                    b["scans"],
                    b["plans"],
                    b["attempts"],
                    b["miss"],
                    b["episodes"] - b["hits"] - b["miss"],
                    b["peak"],
                    max(a["peak"], b["peak"]),
                    a["steps"] + b["steps"],
                ]
            )
    table(lines, ["做法", "初學", "初學前八", "錯報", "記錄", "初次同改", "前八", "錯報", "記錄"], common)
    lines.append("### 成功次數與總題數")
    lines.append("")
    lines.append(
        "運作涵蓋第 1 至 7 段。前八以每段開頭為準。第 1 段、中段與重訪是互有重疊的切法，請勿相加。重訪的判斷以環境實際規則為準。"
    )
    table(
        lines,
        ["排程", "做法", "運作", "前八", "第 1 段", "中段", "中段前八", "重訪", "重訪前八"],
        primary,
    )
    lines.append("### 運作時修正和出錯")
    lines.append("")
    lines.append(
        "換組指相鄰兩次最佳集合無交集。記錄指前三種遇矛盾而重學的次數，後三種為寫入穩定解釋的次數，含首筆。自檢為外推符合自己下一次穩定解釋的次數及檢查次數。採用為外推用來選行動後成功的次數及選用次數。停用記錄有合格外推但分數過低的次數。唯一失敗為行動前已只剩一個最佳卻未成功及當時唯一的總次數。偏好失敗包括偏好選完後只剩一個卻未成功的情況。錯報只計已收到且被反轉的位元。"
    )
    table(
        lines,
        ["排程", "做法", "換組", "記錄", "自檢", "採用", "停用", "唯一失敗", "偏好失敗", "錯報"],
        changes,
    )
    lines.append("### 動作與保存")
    lines.append("")
    lines.append(
        "前三個動作欄及回饋、失敗、其他和運作峰值只計 146 回合。掃視包含在步數內。失敗指環境判定失敗，其他涵蓋其餘沒有成功的狀況。最後兩欄含初學。峰值為學習狀態存檔位元組，不計整個程式與感知字典。"
    )
    table(
        lines,
        [
            "排程",
            "做法",
            "步數",
            "掃視",
            "計畫",
            "回饋",
            "失敗",
            "其他",
            "運作峰值",
            "整程峰值",
            "整程步數",
        ],
        costs,
    )


def compose(folder):
    doc = json.loads((folder / "successor-full-1.json").read_bytes())
    lines = [
        "# 變動規律及回饋誤差的逐組結果",
        "",
        "[結論與限制](SUCCESSOR.md) ｜ [事先方案](SUCCESSOR_PROTOCOL.md) ｜ [第一次編碼](evidence/successor-full-1.json) ｜ [第二次編碼](evidence/successor-full-2.json) ｜ [製表程式](../tools/successor_tables.py)",
        "",
        "只計正式組的第一套編碼。重學、整組、重組沿用上一輪。保留、外推、調節分別是不採用外推、允許外推、依分數決定的延緩變更組。斜線的前項是符合該欄條件的次數，後項是對應的總次數。沒有分母以「—」表示。",
        "",
    ]
    matched(doc, lines)
    for g in trial.NOISE:
        report(doc, lines, g)
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(compose(parser.parse_args().evidence), end="")
