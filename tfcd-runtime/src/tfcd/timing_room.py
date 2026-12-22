"""Read-only forecasts and explicit activation of predictive timing for a live learner."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .duration import BINS, FEATURES, UNIT, gates
from .living import LIVE, Life
from .rhythm import number
from .timing import Timing

if TYPE_CHECKING:
    from .lab import Lab

CLEAR = "清除時間預測"
MODELS = ("歷史整體頻率", "依等待長度", "依狀態與等待長度", "分支", "分支與當前狀態")
HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128)


def inspect_timing(state: Life | None, t: Timing | None, horizon: int = 5) -> dict[str, Any]:
    if not number(horizon, 512):
        raise ValueError("expected positive horizon")
    active = bool(state and state.study.kind != LIVE)
    result: dict[str, Any] = dict(
        enabled=t is not None,
        public=active,
        unit=UNIT,
        horizon=horizon,
        forecast=None,
        metrics=None,
        source="live" if not active else "public",
    )
    if not t or not state:
        result["text"] = (
            "這份記憶正在使用公開紀錄，請另開私人目錄。"
            if active
            else "時間預測尚未開啟。開啟後會從下一個確認狀態開始學。"
        )
        return result
    stats = t.table.metrics
    metrics = [
        dict(name=name, loss=loss, mean=loss / (stats.at_risk * UNIT * UNIT) if stats.at_risk else None)
        for name, loss in zip(MODELS, stats.errors, strict=True)
    ]
    result.update(
        cursor=t.cursor,
        waiting=t.age,
        completed=stats.seen,
        censored=t.table.rounds - stats.seen,
        started=t.since,
        skipped=t.skipped,
        used=len(t.table.history),
        added=t.table.added,
        retired=t.table.retired,
        branches=len(gates(t.table.tree)),
        metrics=metrics,
        risk=stats.at_risk,
    )
    if not t.current:
        result["text"] = "等待同段連續兩次相同的新狀態。分段及缺測不計為活動改變。"
        return result
    state_id = t.current.mask
    pulse = state.study.pulse
    ready = pulse.seen is not None and pulse.seen != pulse.stable
    possible = 1 if ready else 2
    result.update(state=state_id, age=t.age, since=t.start, earliest=possible)
    if stats.seen < 4:
        result["text"] = f"已確認狀態 {state_id}，目前有 {stats.seen} 個完整間隔。累積四個後再顯示估計。"
        return result
    prior = t.table.predict(t.current)
    # If the pending observation is the current stable state, it cannot
    # become a new confirmation on the immediately following tick.
    skip = int(not ready and t.age > 0)

    def within(k: int) -> int:
        return prior.chance(t.age + skip, k - skip) if k > skip else 0

    values = [dict(seconds=k, chance=within(k)) for k in HORIZONS]
    mid = prior.median(t.age + skip)
    if mid is not None:
        mid += skip
        if mid > 512:
            mid = None
    prob = within(horizon)
    timing = f"還要約 {mid} 個感測秒" if mid is not None else "往後 512 個感測秒內仍未達一半"
    if horizon < possible:
        sentence = "還沒有一筆相異的候選值，下一個感測秒無法確認改變。"
    else:
        sentence = f"狀態 {state_id} 已維持 {t.age} 個感測秒。估計在接下來 {horizon} 個感測秒內再次確認改變的機率約 {100 * prob / UNIT:.1f}%。"
    detail = []
    for j, lo in enumerate(BINS):
        detail.append(
            dict(
                first=lo,
                last=BINS[j + 1] - 1 if j + 1 < len(BINS) else None,
                exposure=prior.exact.risk[j],
                ends=prior.exact.hits[j],
                hazard=prior.conditional[j],
                all_exposure=prior.counts.risk[j],
                all_ends=prior.counts.hits[j],
            )
        )
    tests = [dict(index=k, label=FEATURES[k], yes=yes) for k, yes in prior.path]
    items = [("符合" if x["yes"] else "不符合") + "「" + str(x["label"]) + "」" for x in tests]
    basis = "，".join(items) if items else "目前沒有通過後段檢查的適用分支"
    why = f"先按已等多久估計，{basis}。同為狀態 {state_id} 的資料有 {sum(prior.exact.hits)} 個完整間隔。"
    why += f"再次確認至少要再收 {possible} 個完整秒。"
    result.update(
        text=sentence + "按累積機率達到一半估算，" + timing + "。",
        why=why,
        forecast=dict(
            probability=prob,
            median=mid,
            points=values,
            path=tests,
            intervals=detail,
            matching=sum(prior.exact.hits),
            pending=ready,
        ),
    )
    return result


def answer(t: dict[str, Any], q: str) -> str:
    if not t["metrics"]:
        return str(t["text"])
    if q in ("準嗎", "誤差"):
        if not t["risk"]:
            return "還沒有已結束的有效等待可以評分。"
        names = "，".join(f"{v['name']} {v['mean']:.5f}" for v in t["metrics"])
        return f"在 {t['risk']} 個可變化的位置逐次評分，均方誤差愈小愈好。" + names + "。"
    if q in ("為什麼", "依據") and t.get("why"):
        return str(t["why"])
    return str(t["text"])


def reply(lab: Lab, q: str) -> dict[str, Any]:
    text = q[2:].strip().rstrip("？?")
    m = re.fullmatch("([1-9][0-9]{0,2}) *秒(?:內)?", text)
    horizon = int(m[1]) if m else 5
    info = inspect_timing(lab.mind.living, lab.mind.timing, min(512, horizon))
    recognized = text in ("", "下一次", "多久", "還要多久", "準嗎", "誤差", "為什麼", "依據") or (
        m and horizon <= 512
    )
    s = (
        answer(info, text)
        if recognized
        else "可問「等待 還要多久」「等待 5秒」「等待 為什麼」或「等待 準嗎」。範圍 1 到 512 個感測秒。"
    )
    return dict(
        kind="timing",
        word="",
        source="時間預測",
        text=s,
        path=[],
        keys=[],
        sha256=lab.owner.current.digest,
        physical_authority=False,
    )


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    if lab.revoked:
        raise RuntimeError("reopen failed transaction")
    cmd = request["op"]
    owner = lab.owner
    mind = lab.mind
    current = owner.current
    keys = {"action", "op", "sha256"}
    if request.get("sha256") != current.digest or mind.clock != current.tick:
        raise ValueError("stale request")
    t = mind.timing
    state = mind.living
    horizon = 5
    if cmd == "show" and set(request) == keys | {"horizon"}:
        horizon = request["horizon"]
    elif cmd == "enable" and set(request) == keys:
        if not t:
            state = state or Life.create(live=True)
            t = Timing.attach(state)
    elif cmd == "disable" and set(request) == keys | {"confirm"} and request["confirm"] == CLEAR:
        t = None
    else:
        raise ValueError("unknown timing command")
    if t is not mind.timing:
        new = replace(mind, clock=number(mind.clock + 1), living=state, timing=t)
        data = new.pack()
        lab.revoked = True
        owner.publish(new.clock, data)
        lab.mind = new
        lab.token = None
        lab.dialogue.previous = None
        lab.diary_focus = lab.sense_focus = None
        lab.sampling = None
        lab.revoked = False
    return dict(
        timing=inspect_timing(state, t, horizon), sha256=owner.current.digest, physical_authority=False
    )
