"""An integrated lesson: observe, ask for examples, identify effects, make a plan, compare."""

from __future__ import annotations

import secrets
from copy import deepcopy
from dataclasses import replace
from itertools import islice
from typing import TYPE_CHECKING, Any, NamedTuple

from . import utter_room
from .circuit_lesson import SIM, Fieldbook
from .circuit_room import bits, lamp_ids
from .circuit_room import submit as save_field
from .circuits import CLASSES
from .crossing import Attempt, Interpreter, Job, Reading, Trace, origin, work
from .life import Mind
from .life_room import commit as save_life
from .light_route import ANY, Boundary, Sequence
from .living import HOUSE, LIVE, Life
from .living_dialog import NAMES, PURPOSES
from .living_dialog import status as live_status
from .motifs import concrete
from .recall import Index, observed
from .recollection import ISSUE
from .rhythm import number
from .utter_view import course, surface

if TYPE_CHECKING:
    from .lab import Lab

LETTERS = ("A", "B", "C")
COST = 32
COMMANDS = ("進度", "為什麼", "上次", "反例", "代價")
WHY = {
    "observe": "先找有後續實例支持的順序，才有可以帶到燈上的意思。",
    "practice": "在原本的模擬器核對剛發現的順序，記住成功或失敗。",
    "lesson": "要把學過的說法用在新順序，先向模擬教師索取一個還不確定的例子。",
    "sense": "需要四種輸入各兩次一致的完整觀察，才能提出接線假設。",
    "identify": "有幾種接線能解釋同一批讀值。先做一次能縮小範圍的試按。",
    "recheck": "先前試走和預測不同，暫停舊方案。先重新辨別接線。",
    "run": "有了順序、句型和相容的按鍵。接下來在模擬器逐步核對。",
    "wait": "正等新的外部輸入。此處不代填缺少的個人觀測。",
    "conflict": "目前句子示範中有互相矛盾的地方。先核對示範，暫停套用句型。",
    "personal": "已有個人示範，暫停自動加課。可以在「從示範學語」增加例子，或直接用已學名稱。",
    "rest": "目前沒有新的可行組合。可以指定起點、終點，或再教一句。",
    "limit": "超出可檢查的句型組合數，暫停遷移。",
}
STEP = {
    "observe": "找下一段順序",
    "practice": "試走原來的順序",
    "lesson": "向模擬教師學一句",
    "sense": "觀察三盞燈",
    "identify": "辨別輸出燈",
    "recheck": "複查接線",
    "run": "把句子搬到燈上",
    "wait": "等待觀測",
    "conflict": "核對示範",
    "personal": "等待新示範",
    "rest": "暫時休息",
    "limit": "暫停組合",
}
STOP = {"rest", "personal", "conflict", "limit", "wait"}
DECISION = {
    "budget": "這個順序需要更多按鍵，沒有執行。",
    "learning": "還沒有足夠的三燈證據。",
    "identify": "部分接線有解，目前沒有各種接線都能同意的路徑。",
    "impossible": "在現有假設下，沒有符合全部條件的路徑。",
    "stale": "上次結果和預期不符，必須先複查接線。",
    "ready": "已有符合所有條件的按法，還沒執行。",
}
RESULT = {"start": "起點不符，沒有試按", "changed": "實測與預測不同，已停手", "done": "每一步都符合預測"}


class Offer(NamedTuple):
    token: str
    digest: str
    job: Job


class Choice(NamedTuple):
    action: str
    job: Job | None = None
    extra: str = ""


class Context:
    """Derive a bounded first-person view from the committed state, without its hidden mechanism."""

    def __init__(self, a: Mind):
        self.mind = a
        self.living = a.living or Life.create()
        self.field = a.fieldbook or Fieldbook()
        self.book = a.writing
        self.reader = Interpreter(self.book, self.living)
        self.trace = a.retained()
        self.blocked = self.trace.pending is not None

    def choose(self) -> Choice:
        s = self.living
        g = self.reader.grammar
        no_input = s.study.kind == LIVE and s.choose() is None
        ended = s.study.kind == HOUSE and s.study.ended and s.choose() is None
        next_read = "wait" if no_input else "rest" if ended else "observe"
        if not self.reader.known:
            return Choice(next_read)
        if not s.history and s.choose() is not None:
            return Choice("practice")
        if g.contradict:
            return Choice("conflict")
        if g.excess:
            return Choice("limit")
        arm = self.field.bench.reasoning
        if self.blocked:
            return Choice("recheck" if arm.options() else "sense")
        old = self.trace.episodes
        if (
            next_read == "observe"
            and len(old) >= 3
            and all(e.automatic for e in old[-3:])
            and old[-3].tick == self.mind.clock - 2
        ):
            return Choice("observe")
        tried = (
            set(self.trace.covered) if old and old[-1].evidence.arm.options() == arm.options() else set()
        )
        offered = set()
        for phrase in self.reader.candidates():
            if phrase.words in offered or phrase.words in tried:
                continue
            offered.add(phrase.words)
            job = work(phrase, self.field, Boundary())
            status = job.proposal.decision
            if status in ("ready", "learning", "identify"):
                return Choice({"ready": "run", "learning": "sense", "identify": "identify"}[status], job)
        # The opt-in teacher chooses based on unresolved demonstrations, never on a desired answer.
        example = course(self.book, self.book.taught())
        if example:
            return Choice("lesson", None, example)
        if not g.rules and any(p.role != "tutor" for p in self.book.lessons):
            return Choice("personal")
        return Choice(next_read)

    def occurrences(self, phrase: Reading) -> list[dict[str, Any]]:
        rows = []
        for name, x in self.living.streams.items():
            log = self.mind.chronicle
            data = log.events() if name == LIVE and log else observed(x)
            index = Index.build(data)
            matches = index.locate(phrase.words)
            rows.append(
                dict(
                    source=NAMES[name],
                    kind=name,
                    unit=unit(name),
                    through=x.cursor,
                    scope=len(index.events),
                    count=matches.total,
                    separate=matches.separate,
                    limited=name == LIVE,
                    first=matches.first._asdict() if matches.first else None,
                    last=matches.last._asdict() if matches.last else None,
                )
            )
        return rows

    def examine(self, q: str, edge: Boundary) -> tuple[dict[str, Any], Job | None]:
        phrase, answer = self.reader.understand(q)
        if not phrase.words:
            return dict(
                status=phrase.status, text=ISSUE.get(phrase.status, ISSUE["unknown"]), query=phrase.text
            ), None
        job = work(phrase, self.field, edge)
        status = "stale" if self.blocked else job.proposal.decision
        data = dict(
            status=status,
            text=DECISION[status],
            query=phrase.text,
            names=phrase.names,
            words=phrase.words,
            required=job.proposal.cost,
            choices=job.proposal.common.total,
            eligible=lamp_ids(job.proposal.feasible),
            readings=self.occurrences(phrase),
            edge=list(edge),
            actors=lamp_ids(job.actors),
            examples=origin(phrase, answer, self.reader.grammar, self.book),
            path=moves(job.proposal.common.first) if status == "ready" else None,
        )
        return data, job if status == "ready" else None


def unit(kind: str) -> str:
    return "分鐘" if kind == HOUSE else "秒"


def moves(path: Sequence | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return dict(keys=[LETTERS[k] for k in path.keys], states=list(map(bits, path.states)))


def summary(e: Attempt) -> str:
    result = e.actual
    text = f"「{e.phrase.text}」從 {bits(e.path.states[0])} 開始，{RESULT[result.status]}。"
    if result.status != "done":
        text += f"第 {result.pressed} 步預期 {bits(e.path.states[result.pressed])}，實際 {bits(result.states[-1])}。"
    else:
        text += f"按了 {result.pressed} 次，停在 {bits(result.states[-1])}。"
    return text


def recorded(e: Attempt) -> dict[str, Any]:
    return dict(
        at=e.tick,
        automatic=e.automatic,
        query=e.phrase.text,
        names=e.phrase.names,
        words=e.phrase.words,
        edge=list(e.edge),
        actors=lamp_ids(e.evidence.arm.options()),
        rounds=e.evidence.rounds,
        diagnoses=e.evidence.tests,
        expected=moves(e.path),
        actual=list(map(bits, e.actual.states)),
        presses=e.actual.pressed,
        reads=e.actual.observed,
        result=e.actual.status,
        text=summary(e),
    )


def spending(a: Mind) -> str:
    b = a.fieldbook or Fieldbook()
    s = b.view(SIM).joint.schedule
    seen = sum(s.seen(i) for i in range(3))
    arm = b.bench
    diagnostics = 3 * (arm.trials + arm.presses)
    log = a.retained().episodes
    keys = sum(e.actual.pressed for e in log)
    tested = sum(e.actual.observed for e in log)
    return (
        f"三燈觀察讀了 {seen:,} 個值。辨別或間接控制另讀 {diagnostics:,} 個值、按 {arm.presses:,} 次。"
        f"保留的 {len(log)} 次句子試走另讀 {tested:,} 個值、按 {keys:,} 次。這些次數不能換算成焦耳。"
    )


def notice(choice: Choice) -> dict[str, Any]:
    more = choice.job.phrase.text if choice.job else choice.extra
    return dict(
        action=choice.action,
        title=STEP[choice.action],
        why=WHY[choice.action],
        terminal=choice.action in STOP,
        focus=more,
        allowed=choice.action != "run" or choice.job is not None,
    )


def snapshot(c: Context) -> dict[str, Any]:
    living = c.living
    arm = c.field.bench
    lamp = c.field.view(SIM)
    sch = lamp.joint.schedule
    mem = []
    for label, b in c.reader.known.items():
        proof = b.proof
        mem.append(
            dict(
                label=label,
                personal=b.personal,
                source=proof.kind,
                rule=proof.rule,
                at=proof.at,
                unit=unit(proof.kind),
                place=NAMES[proof.kind],
                values=concrete(proof.samples[-1], len(proof.rule)),
                samples=len(proof.samples),
                active=proof.kind == living.study.kind and proof.rule in living.study.ideas.qualified(),
            )
        )
    samples = tuple(living.study.history)
    grammar = c.reader.grammar
    notes = c.book.lessons
    preview = lamp.recent[-1] if lamp.recent else None
    measured = (
        "".join(str(preview.truth >> j & 1) if preview.mask >> j & 1 else "?" for j in range(3))
        if preview
        else ANY
    )
    return dict(
        clock=c.mind.clock,
        next=notice(c.choose()),
        lexicon=mem,
        phrases=[p.text for p in islice(c.reader.candidates(), 6)],
        material=dict(
            label=NAMES[living.study.kind],
            at=living.study.cursor,
            unit=unit(living.study.kind),
            changes=living.study.ideas.total,
            examples=[dict(at=r.at, value=r.value) for r in samples[-12:]],
            latest=live_status(living, living.history[-1]) if living.history else "",
        ),
        language=dict(
            lessons=len(notes),
            terms=len(c.reader.spoken),
            rules=[surface(k) for k in grammar.rules],
            items=[
                dict(text=p.text, actual=p.actual, tick=p.tick, kind=p.role) for p in reversed(notes[-8:])
            ],
            personal=any(p.role != "tutor" for p in notes),
        ),
        light=dict(
            phase=lamp.rounds,
            measured=measured,
            reads=sum(sch.seen(j) for j in range(3)),
            complete=sch.joint,
            errors=lamp.errors,
            options=lamp_ids(arm.reasoning.options()),
            possible=lamp_ids(CLASSES[arm.reasoning.domain]),
            trials=arm.trials,
            presses=arm.presses,
            controls=arm.controls,
            blocked=c.blocked,
            probe=probe(c.field),
        ),
        history=[recorded(e) for e in reversed(c.trace.episodes)],
        covered=len(c.trace.covered)
        if c.trace.episodes and c.trace.episodes[-1].evidence.arm.options() == arm.reasoning.options()
        else 0,
        spending=spending(c.mind),
    )


def probe(field: Fieldbook) -> dict[str, Any] | None:
    test = field.bench.latest
    if not test:
        return None
    p = test.trial
    return dict(
        start=bits(p.base),
        before=bits(p.before),
        key=LETTERS[p.site],
        after=bits(p.after) if p.after is not None else None,
        remaining=lamp_ids(test.updated),
        effect=test.effect,
    )


def enquire(c: Context, q: str) -> str:
    if not isinstance(q, str) or not 1 <= len(q.strip()) <= 128:
        raise ValueError("question too long")
    text = q.strip().removeprefix("自主").strip().strip("！？?!。 ")
    episodes = c.trace.episodes
    if text in ("為什麼", "接下來", "為什麼這樣做", "下一步", "你想做什麼"):
        choice = c.choose()
        return "下一步想" + STEP[choice.action] + "。" + WHY[choice.action]
    if text in ("代價", "能耗", "花多少", "花多少能量", "用了多少電"):
        return spending(c.mind)
    if text in ("上次", "上次做了什麼", "你剛才做了什麼", "剛才做了什麼", "最近"):
        return summary(episodes[-1]) if episodes else "還沒有把句子帶到三燈試走的紀錄。"
    if text in ("失敗", "有沒有猜錯", "反例", "有沒有錯", "有失敗嗎"):
        last = next((e for e in reversed(episodes) if e.actual.status != "done"), None)
        return summary(last) if last else "目前保留的句子試走裡還沒有失敗紀錄。"
    if text in ("", "進度", "你會什麼", "你學會了什麼", "你學到什麼"):
        s = c.living.study
        stats = c.field.view(SIM)
        return (
            f"{NAMES[s.kind]}到第 {s.cursor:,} {unit(s.kind)}，可以引用 {len(c.reader.known)} 種順序。"
            f"保留 {len(c.book.lessons)} 個示範，整理出 {len(c.reader.grammar.rules)} 種句型。"
            f"三燈觀察 {stats.rounds:,} 次，保留 {len(episodes)} 次句子試走。"
        )
    if text.startswith(("如果", "回想", "推演")):
        try:
            ans, _ = c.examine(text[2:].strip(), Boundary())
        except ValueError:
            return "請在問題後加上已學名稱或句子。"
        if "required" not in ans:
            return str(ans["text"])
        where = "".join(
            f"{v['source']}可查的 {v['scope']:,} 個確認狀態中找到 {v['count']:,} 段。"
            for v in ans["readings"]
        )
        return f"「{ans['query']}」共需 {ans['required']} 次按鍵。" + where + str(ans["text"])
    return "可問我「進度」「為什麼」「上次」「反例」「代價」，或在「如果」後輸入一句已學的說法。"


def reply(lab: Lab, q: str) -> dict[str, Any]:
    return dict(
        kind="crossing",
        text=enquire(Context(lab.mind), q),
        source="自主學習",
        path=[],
        keys=[],
        word="",
        physical_authority=False,
        sha256=lab.owner.current.digest,
    )


def perform(lab: Lab, job: Job, *, auto: bool) -> Attempt:
    a = lab.mind
    b = a.fieldbook
    live = a.living
    if live is None or b is None or lab.owner.current.tick != a.clock:
        raise ValueError("missing current evidence")
    t = number(a.clock + 1)
    trace = a.retained().attempt(job, t, a.writing, live, b, auto=auto)
    Trace.read(trace.pack(), t, a.writing, live, b)
    updated = replace(a, clock=t, crossings=trace)
    data = updated.pack()
    lab.revoked = True
    lab.owner.publish(t, data)
    lab.mind = updated
    lab.revoked = False
    return trace.episodes[-1]


def step(lab: Lab, c: Context, choice: Choice) -> dict[str, Any]:
    op = choice.action
    stop = op in STOP
    msg = WHY[op]
    feedback = None
    label = STEP[op]
    if op in ("practice", "observe"):
        s = deepcopy(c.living)
        reason = s.step()
        if reason in ("finished", "wait"):
            return dict(
                action=op, title=label, text=WHY["wait" if reason == "wait" else "rest"], stop=True
            )
        save_life(lab, s)
        if reason in PURPOSES:
            last = s.history[-1]
            label = PURPOSES[reason]
            msg = live_status(s, last)
            stop = last.attempt.decision == "changed"
        else:
            msg = f"讀到{NAMES[s.study.kind]}第 {s.study.cursor:,} {unit(s.study.kind)}，已確認 {s.study.ideas.total:,} 個狀態。"
            if len(s.pages) > len(c.living.pages):
                msg += f"新發現 {s.pages[-1].rule}。"
    elif op == "lesson":
        event, page = utter_room.step(lab)
        if page is not None:
            msg = f"模擬教師示範「{page.text}」，實走得到「{page.actual}」。"
            if page.role == "miss":
                msg += "和預期不符，停止這次自學。"
                stop = True
        elif event == "calibrated":
            msg = "先在環形軌道重新探索按鍵，才能核對老師的示範。"
            label = "探索軌道"
        else:
            msg = "目前沒有可請教的新例子。"
            stop = True
    elif op == "sense":
        field = deepcopy(c.field)
        n = field.advance(SIM, COST, True)
        save_field(lab, field)
        p = field.pages[SIM]
        msg = f"再觀察 {n} 次，三燈累計 {p.rounds} 次，完整抽驗 {p.joint.schedule.joint} 次。"
        if p.recent[-1].lost:
            msg += "偵測到矛盾，已撤回舊表。"
    elif op in ("identify", "recheck"):
        field = deepcopy(c.field)
        r = field.bench.attempt(None, field.pages[SIM].rounds)
        save_field(lab, field)
        t = r.trial
        if t.after is None:
            msg = f"原訂 {bits(t.base)}，讀到 {bits(t.before)}，沒有試按。需要補看。"
            stop = True
        else:
            left = "、".join(lamp_ids(r.updated)) or "待重新觀察"
            msg = f"從 {bits(t.before)} 改 {LETTERS[t.site]}，實測 {bits(t.after)}。輸出判斷為 {left}。"
            stop = not bool(r.updated)
    elif op == "run" and choice.job:
        feedback = c.examine(choice.job.phrase.text, choice.job.edge)[0]
        latest = perform(lab, choice.job, auto=True)
        msg = summary(latest)
        stop = True
    elif op not in STOP:
        raise ValueError("unknown action")
    return dict(action=op, title=label, text=msg, stop=stop, report=feedback)


def exchange(lab: Lab, request: dict[str, Any]) -> dict[str, Any]:
    op = request["op"]
    previous = lab.cross_offer
    lab.cross_offer = None
    lab.dialogue.previous = lab.token = None
    lab.diary_focus = lab.sense_focus = None
    lab.sampling = None
    c = Context(lab.mind)
    current = lab.owner.current.digest
    only = {"action", "op"}
    change = only | {"sha256"}
    event: dict[str, Any] | None = None
    report = None
    answer = ""
    if op == "open" and set(request) == only:
        pass
    elif request.get("sha256") != current:
        raise ValueError("stale request")
    elif op == "say" and set(request) == change | {"q"}:
        answer = enquire(c, request["q"])
    elif op == "step" and set(request) == change:
        event = step(lab, c, c.choose())
        report = event.pop("report", None)
    elif op == "plan" and set(request) == change | {"text", "edge"} and type(request["edge"]) is list:
        report, job = c.examine(request["text"], Boundary.read(request["edge"]))
        if job:
            key = secrets.token_hex(16)
            report["token"] = key
            lab.cross_offer = Offer(key, current, job)
    elif op == "test" and set(request) == change | {"token"}:
        token = request["token"]
        if (
            previous is None
            or previous.digest != current
            or not isinstance(token, str)
            or not secrets.compare_digest(previous.token, token)
        ):
            raise ValueError("no current experiment")
        latest = perform(lab, previous.job, auto=False)
        event = dict(action="run", title="按指定條件試走", text=summary(latest), stop=True)
        report = c.examine(previous.job.phrase.text, previous.job.edge)[0]
    elif op == "cancel" and set(request) == change:
        pass
    elif op == "name" and set(request) == change | {"rule", "name"}:
        state = deepcopy(c.living)
        state.remember(request["name"], request["rule"])
        save_life(lab, state)
        event = dict(
            action="name",
            title="命名",
            text=f"已把 {request['rule']} 記為「{request['name']}」。",
            stop=True,
        )
    elif op in ("reverse", "redirect") and set(request) == change:
        b = deepcopy(c.field)
        b.bench.change(op)
        save_field(lab, b)
        message = "輸出已改接，觀察分布沒變。" if op == "redirect" else "三燈規律已反轉。"
        event = dict(
            action=op,
            title="環境變動",
            text=message + "學習器沒有收到通知，舊判斷可能已過期。",
            stop=True,
        )
    elif op == "verify" and set(request) == change:
        if not c.field.bench.reasoning.options():
            raise ValueError("not ready")
        event = step(lab, c, Choice("recheck" if c.blocked else "identify"))
    else:
        raise ValueError("invalid learning command")
    if report and event and event["action"] == "run":
        report["text"] = event["text"]
        report["status"] = "completed"
    return dict(
        home=snapshot(Context(lab.mind)),
        event=event,
        report=report,
        answer=answer,
        physical_authority=False,
        sha256=lab.owner.current.digest,
    )
