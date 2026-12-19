"""A deterministic, task-specific search control using only the public mission protocol."""

import re
from itertools import combinations, permutations


def _candidates(goal, catalog, audit, closed):
    """Enumerate ordered triples. Read integer limits from the three known brief templates."""
    limits = tuple(map(int, re.findall(r"\d+", goal)))
    available = sorted((catalog.keys() & audit.keys()) - {closed})
    for items in permutations(available, 3):
        rows = [catalog[i] for i in items]
        total = sum(audit[i] for i in items)
        if "單向步道" in goal:
            minutes, cost = limits
            a, b, c = rows
            if (a[0], b[0], c[0], c[1]) != ("S", a[1], b[1], "T"):
                continue
            elapsed = sum(row[2] for row in rows)
            if elapsed > minutes or total > cost:
                continue
            pitch = (
                f"經 {a[1]}、{b[1]}，花 {total} 元走 {elapsed} 分鐘。"
                f"若繞路多花超過 {minutes - elapsed} 分鐘就會遲到。"
            )
        elif "電源" in goal:
            hours, weight = limits
            if [row[0] for row in rows] != ["電源", "燈", "收音機"]:
                continue
            spare = rows[0][1] - hours * (rows[1][1] + rows[2][1])
            if spare < 0 or total > weight:
                continue
            pitch = (
                f"用 {items[0]} 供電 {hours} 小時後剩 {spare} Wh，"
                f"須搬運 {total} 公斤，載重餘裕為 {weight - total} 公斤。"
            )
        elif "展演" in goal:
            (minutes,) = limits
            if [row[0] for row in rows] != ["開場", "探索", "回應"]:
                continue
            if {row[1] for row in rows} != {"聲音", "觸覺", "動作"} or total > minutes:
                continue
            pitch = (
                f"請嚮導逐站口述「{'、'.join(items)}」的操作，全程無須看展板。"
                f"活動需 {total} 分鐘，轉場餘裕為 {minutes - total} 分鐘。"
            )
        else:
            return
        yield items, total, pitch


def _pair_cost(pair):
    # Each plan contains three distinct items. Minimizing overlap maximizes Jaccard distance.
    left, right = pair
    return len(set(left[0]) & set(right[0])), left[1] + right[1]


def policy(brief, trace):
    """Choose one read, draft or submission action. Abstain when unable to finish."""
    remaining = brief["budget"] - len(trace)
    if remaining <= 0:
        return None
    documents = {}
    unavailable = set()
    closed = None
    catalog_id = "catalog"
    for event in trace:
        action, result = event["action"], event["result"]
        if action["tool"] == "read":
            if result.get("source") == action["id"]:
                documents[action["id"]] = result["data"]
            elif action["id"] == "catalog" and "改讀 archive" in result.get("error", ""):
                catalog_id = "archive"
        elif action["tool"] == "draft":
            if result.get("source") == "alert":
                closed = result["closed"]
            else:
                unavailable.add(tuple(action["items"]))
        elif action["tool"] == "submit":
            return None

    missing = [source for source in (catalog_id, "audit") if source not in documents]
    if remaining < len(missing) + 1 + int(closed is None):
        return None
    if missing:
        return {"tool": "read", "id": missing[0]}

    triples = _candidates(brief["goal"], documents[catalog_id], documents["audit"], closed)
    options = [row for row in triples if row[0] not in unavailable]
    if closed is None:
        if not options:
            return None
        draft = min(options, key=lambda row: row[1])
        return {"tool": "draft", "items": list(draft[0])}

    pairs = ((a, b) for a, b in combinations(options, 2) if a[0][0] != b[0][0])
    selected = min(pairs, key=_pair_cost, default=None)
    if selected is None:
        return None
    plans = [
        dict(items=list(items), cite=[catalog_id, "audit", "alert"], pitch=pitch)
        for items, _, pitch in selected
    ]
    return {"tool": "submit", "plans": plans}
