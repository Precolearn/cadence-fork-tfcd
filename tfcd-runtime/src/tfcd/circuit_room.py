"""Teach and test relations without treating passive association as a causal direction."""

from __future__ import annotations

import secrets
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

from .circuit_lesson import CAPACITY, KINDS, SIM, Fieldbook, Goal, Page, Result
from .circuits import CLASSES, Experiment
from .joint_rules import POSSIBLE
from .joint_stream import ask, catalogue, hypothetical
from .rhythm import number

if TYPE_CHECKING:
    from .lab import Lab

CHANNELS = {
    SIM: ("A", "B", "C"),
    "movement": ("軀幹", "手臂", "腿部"),
    "electric": ("廚房", "洗衣區", "熱水與空調"),
}
SOURCES = {SIM: "三燈實驗", "movement": "穿戴紀錄", "electric": "家庭分電表"}
CLEAR = "清除這組觀測"
CONCLUSIONS = {
    "learning": "還沒從四組輸入各取得兩次相符的完整實測。",
    "ambiguous": "有些接線做得到，有些做不到。先用一次辨別試驗找出差異。",
    "blocked": "在仍相容的接線中，沒有不碰目標燈又能達成的單次操作。",
    "no_start": "目前沒有一個觀測到的起點符合要求。",
}


class Offer(NamedTuple):
    digest: str
    token: str
    goal: Goal | None
    experiment: Experiment


def bits(n: int) -> str:
    return "".join(str(n >> j & 1) for j in range(3))


def lamp_ids(options: tuple[int, ...]) -> list[str]:
    return [CHANNELS[SIM][r // 16] for r in options]


def report(test: Result) -> dict[str, Any]:
    step = test.trial
    return dict(
        at=test.at,
        base=step.base,
        site=step.site,
        before=step.before,
        after=step.after,
        previous=lamp_ids(test.options),
        remaining=lamp_ids(test.updated),
        effect=test.effect,
        success=test.success,
        goal=test.goal,
    )


def status(p: Page) -> str:
    s = p.joint.schedule
    slots = 2 * s.rounds - int(s.pending)
    return f"{SOURCES[p.kind]}已看 {s.rounds:,} 次，讀了 {slots:,} 個位元，完整抽驗 {s.joint:,} 次。未讀的 {3 * s.rounds - slots:,} 個位元中猜錯 {p.errors:,} 個。"


def projection(p: Page, question: str) -> dict[str, Any]:
    info = hypothetical(p.joint.rules, question, CHANNELS[p.kind])
    options = info["under_remaining_rules"]
    if info["contradicted"]:
        head = "假設與部分規律相衝突，只列其餘規律仍允許的答案。"
    elif info["implied"]:
        head = "若目前的規律仍成立，可以推測" + "、".join(info["implied"]) + "。"
    elif "?" not in question:
        head = "已指定三個值。"
    else:
        head = "目前不足以判定未指定的值。"
    return dict(
        **info, text=head + "相容狀態為 " + "、".join(map(bits, options)) + "。這次查詢不會更新記憶。"
    )


def comparisons(book: Fieldbook, page: Page) -> list[dict[str, Any]]:
    out = []
    for name, word in sorted(book.words.items()):
        accepted = POSSIBLE[word.domain]
        observed = page.observations
        tested = sum(observed)
        agreed = sum(observed[k] for k in accepted)
        example = next((k for k, n in enumerate(observed) if n and k not in accepted), None)
        out.append(
            dict(
                name=name,
                source=word.kind,
                site=word.site,
                code=word.table.code,
                evidence=word.table.pack()[2],
                matching=agreed,
                tested=tested,
                compatible=accepted,
                conflicts=tested - agreed,
                example=example,
                covered=sum(observed[k] > 0 for k in accepted),
            )
        )
    return out


def view(book: Fieldbook, kind: str) -> dict[str, Any]:
    p = book.view(kind)
    s = p.joint.schedule
    channels = CHANNELS[kind]
    b = book.bench
    bench = None
    if kind == SIM:
        arm = b.reasoning
        bench = dict(
            possible=lamp_ids(CLASSES[arm.domain]),
            remaining=lamp_ids(arm.options()),
            after=arm.after,
            controls=b.controls,
            trials=b.trials,
            presses=b.presses,
            verified=3 * (b.trials + b.presses),
            revised=b.revised,
            revisions=[dict(trial=j, **report(test)) for j, test in reversed(b.contrary)],
            latest=report(b.latest) if b.latest else None,
        )
    return dict(
        source=kind,
        label=SOURCES[kind],
        channels=channels,
        steps=p.rounds,
        cursor=p.cursor,
        end=p.end,
        next=None if p.end else ask(p.joint.request(), channels),
        counts=[s.seen(i) for i in range(3)],
        total=s.joint,
        errors=p.errors,
        baseline=p.baseline,
        whole=p.whole,
        log=[a._asdict() for a in p.recent],
        rules=catalogue(p.joint.rules, channels),
        bench=bench,
        words=comparisons(book, p),
        limit=CAPACITY,
        summary=status(p),
    )


def submit(lab: Lab, b: Fieldbook) -> None:
    prior = lab.mind
    if lab.revoked or prior.clock != lab.owner.current.tick:
        raise ValueError("stale lesson")
    Fieldbook.read(b.pack())
    current = b if b.pages or b.words or b.bench.controls else None
    future = replace(prior, clock=number(prior.clock + 1), fieldbook=current)
    encoded = future.pack()
    lab.revoked = True
    lab.owner.publish(future.clock, encoded)
    lab.mind = future
    lab.diary_focus = lab.sense_focus = None
    lab.sampling = None
    lab.revoked = False


def projection_of_action(lab: Lab, b: Fieldbook, goal: Goal | None) -> dict[str, Any]:
    code, proposal = b.bench.plan(goal)
    if not proposal:
        return dict(status=code, text=CONCLUSIONS[code])
    lab.circuit_offer = Offer(lab.owner.current.digest, secrets.token_hex(16), goal, proposal)
    return dict(
        status=code,
        goal=goal,
        token=lab.circuit_offer.token,
        start=proposal.base,
        press=proposal.site,
        outcomes=proposal.outcomes,
        worst=proposal.worst,
        hypotheses=lamp_ids(b.bench.reasoning.options()),
    )


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    previous = lab.circuit_offer
    lab.circuit_offer = None
    lab.token = lab.dialogue.previous = None
    op = request["op"]
    kind = request["source"]
    if kind not in KINDS:
        raise ValueError("unsupported source")
    old = lab.mind.fieldbook or Fieldbook()
    keys = {"action", "op", "source"}
    question = plan = None
    elapsed = 0
    if op == "open" and set(request) == keys:
        b = old
    else:
        if request.get("sha256") != lab.owner.current.digest:
            raise ValueError("reload this page")
        keys.add("sha256")
        b = deepcopy(old)
        save = True
        if op == "read" and set(request) == keys | {"steps", "stop"}:
            elapsed = b.advance(kind, request["steps"], request["stop"])
            save = elapsed > 0
        elif op == "if" and set(request) == keys | {"question"}:
            if not isinstance(request["question"], str):
                raise ValueError("invalid pattern")
            question = projection(b.view(kind), request["question"])
            save = False
        elif op == "name" and set(request) == keys | {"site", "word"}:
            b.remember(kind, request["site"], request["word"])
        elif op == "forget" and set(request) == keys | {"word"}:
            del b.words[request["word"]]
        elif op == "clear" and set(request) == keys | {"confirm"} and request["confirm"] == CLEAR:
            b.forget(kind)
        elif kind == SIM and op in ("reverse", "redirect") and set(request) == keys:
            b.bench.change(op)
        elif kind == SIM and op == "prepare" and set(request) == keys | {"goal"}:
            g = request["goal"]
            if g is not None and (not isinstance(g, list) or len(g) != 2):
                raise ValueError("bad goal")
            plan = projection_of_action(lab, b, None if g is None else Goal.read(*g))
            save = False
        elif kind == SIM and op == "test" and set(request) == keys | {"token"}:
            if (
                previous is None
                or previous.digest != request["sha256"]
                or not isinstance(request["token"], str)
                or not secrets.compare_digest(previous.token, request["token"])
                or b.bench.plan(previous.goal)[1] != previous.experiment
            ):
                raise ValueError("expired experiment")
            b.bench.attempt(previous.goal, b.view(kind).rounds)
        elif op == "cancel" and set(request) == keys:
            save = False
        else:
            raise ValueError("unsupported observation")
        if save:
            submit(lab, b)
    return dict(
        field=view(b, kind),
        question=question,
        plan=plan,
        elapsed=elapsed,
        physical_authority=False,
        sha256=lab.owner.current.digest,
    )


def reply(lab: Lab, q: str) -> dict[str, Any]:
    b = lab.mind.fieldbook or Fieldbook()
    name = q.removeprefix("主動感知").strip()
    kind = next((k for k, v in SOURCES.items() if name.startswith(v)), SIM)
    name = name.removeprefix(SOURCES[kind]).strip()
    p = b.view(kind)
    key = name.removeprefix("名稱 ").strip()
    if name in ("", "進度"):
        text = status(p)
    elif name == "因果" and kind == SIM:
        possible = lamp_ids(b.bench.reasoning.options())
        text = (
            "相容的輸出燈為 " + "、".join(possible) + "。接線改變時這個結論可能過期。"
            if possible
            else "還需要更多完整觀測。"
        )
    elif name == "反例" and kind == SIM:
        if not b.bench.contrary:
            text = "還沒有讓我修正接線判斷的試驗。"
        else:
            j, case = b.bench.contrary[-1]
            step = case.trial
            result = (
                f"想還原 {bits(step.base)}，卻讀到 {bits(step.before)}，我沒有試按。"
                if step.after is None
                else f"從 {bits(step.before)} 改 {CHANNELS[SIM][step.site]}，得到 {bits(step.after)}。"
            )
            rest = lamp_ids(case.updated)
            text = (
                f"第 {j} 次試驗，"
                + result
                + ("當時改判可能的輸出為 " + "、".join(rest) + "。" if rest else "當時暫停了接線判斷。")
            )
    elif name.startswith("如果"):
        try:
            text = projection(p, name[2:].strip())["text"]
        except ValueError:
            text = "請用三個 0、1 或 ?。例如「主動感知 如果 01?」。"
    elif key in b.words:
        name = key
        info = next(r for r in comparisons(b, p) if r["name"] == name)
        text = f"「{name}」曾在{SOURCES[b.words[name].kind]}學過。在{SOURCES[kind]}完整讀取的 {info['tested']:,} 次裡，有 {info['matching']:,} 次相符，{info['conflicts']:,} 次不符。"
    else:
        text = "可以查「主動感知 進度」「主動感知 因果」「主動感知 反例」「主動感知 如果 01?」或「主動感知 穿戴紀錄 名稱 異色」。"
    return dict(
        kind="joint",
        text=text,
        sha256=lab.owner.current.digest,
        physical_authority=False,
        path=[],
        keys=[],
        source="主動感知",
        word="",
    )
