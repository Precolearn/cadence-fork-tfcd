"""Present the evidence for a literal expression. No methods of a simulator are used here."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import utter_tutor as tutor
from .constructions import Answer, Rule, Syntax, Text, Tree
from .grammar_revision import Revision
from .utterance import CAP, LIMIT, Page, Workbook, spelling
from .worlds import NAMES

if TYPE_CHECKING:
    from .lab import Lab


def surface(frame: Text) -> str:
    args = iter(("〈甲〉", "〈乙〉"))
    return "".join(k or next(args) for k in frame)


def form(rule: Rule) -> dict[str, Any]:
    return dict(
        name=surface(rule.frame),
        orders=["".join("甲乙"[j] for j in seq) for seq in rule.options[:6]],
        count=len(rule.options),
        support=rule.bindings,
        witness=["".join(k) for k in rule.examples[:4]],
    )


def breakdown(g: Syntax, a: Answer, t: Tree) -> dict[str, Any]:
    if not t.children:
        atom = a.units[t.indices[0]]
        return dict(text="".join(atom.word), moves="".join(atom.result), parts=[])
    children = iter(breakdown(g, a, child) for child in t.children)
    parts = list(children)
    slots = iter(parts)
    return dict(
        text="".join(v or next(slots)["text"] for v in t.frame),
        moves="".join(t.apply(a.units)),
        parts=parts,
        rule=form(g.rules[t.frame]),
    )


def outcome(g: Syntax, text: str) -> Answer:
    return g.interpret(tuple(spelling(text)))


def translated(g: Syntax, text: str) -> dict[str, Any]:
    q = spelling(text)
    result = outcome(g, q)
    status = result.status
    choice = "".join(result.output)
    hypothesis = ""
    if not choice and status in ("unknown", "ambiguous"):
        tentative = Revision(g, repair=False).read(tuple(q))
        if tentative.output:
            hypothesis = "".join(tentative.output)
    options = ["".join(v) for v in result.options[:4]]
    if choice:
        basis = "這句已有完整示範" if status == "seen" else "用學過的句型組合"
        msg = f"{basis}，我把「{q}」讀成 {choice}，共 {len(choice)} 步。"
        if len(choice) > LIMIT:
            msg += f"超出單次 {LIMIT} 步的限制，只顯示意思。"
    elif status == "conflict":
        msg = "同一句留下了不同示範。請核對紀錄，移除不用的那一筆。"
    elif status == "ambiguous":
        msg = "「" + q + "」有多種讀法，例如 " + " 或 ".join(options[:2]) + "。請再給我一個能分辨的例子。"
    elif status == "overlap":
        msg = "已學過的詞在這裡重疊了。我還不能確定怎麼分。"
    elif status == "limit":
        msg = "候選太多或結果太長，請用短一點的句子。"
    else:
        msg = "還不會拆這句。可以先教單獨的詞，再用不同動作示範同一句型。"
    if hypothesis:
        msg += f"類似的句型讓我猜是 {hypothesis}。這個猜測不能拿來試走。"
    return dict(
        sentence=q,
        status=status,
        text=msg,
        moves=choice,
        alternatives=options,
        total=len(result.options),
        hypothesis=hypothesis,
        tree=breakdown(g, result, result.trees[0]) if result.trees and choice else None,
        can_plan=bool(choice) and len(choice) <= LIMIT,
    )


def summary(page: Page) -> dict[str, Any]:
    return dict(
        tick=page.tick,
        source=page.role,
        world=page.world,
        world_name=NAMES[page.world],
        sentence=page.text,
        keys=[k + 1 for k in page.keys],
        path=page.path,
        goal=page.goal,
        observed=page.actual,
        label=page.label,
        receipt=page.parent,
    )


def course(book: Workbook, g: Syntax) -> str | None:
    if len(book.lessons) >= CAP or any(q.role != "tutor" for q in book.lessons):
        return None
    return tutor.choose(g)


def view(lab: Lab) -> dict[str, Any]:
    a = lab.mind
    book = a.writing
    g = book.taught()
    world = lab.active
    suspended = bool(g.contradict)
    return dict(
        active=world,
        worlds=NAMES,
        clock=a.clock,
        position=a.position.get(world),
        ready=a.ready(world),
        budget=a.trial_budget if a.ready(world) else 0,
        target=tutor.TARGET,
        next=course(book, g),
        limit=CAP,
        personal=any(p.role != "tutor" for p in book.lessons),
        lessons=[summary(p) for p in reversed(book.lessons)],
        log=[summary(p) for p in reversed(book.recent)],
        atoms=[]
        if suspended
        else [dict(word="".join(k), moves="".join(unit.result)) for k, unit in g.atoms.items()],
        frames=[] if suspended else [form(r) for r in g.rules.values()],
        waiting=[]
        if suspended
        else [form(r) for r in g.reserved.values() if r.options and r.bindings < 2],
        scope=[] if suspended else [[surface(x), surface(y)] for x, y in sorted(g.before)],
        conflicts=sorted("".join(q) for q in g.contradict),
        borrowed=[
            dict(name=k, world=NAMES[p.source], path=p.path, tick=p.end_tick)
            for k, p in sorted(a.routines.items())
        ],
    )


def reply(lab: Lab, text: str) -> dict[str, Any]:
    q = text.strip()[2:].strip().rstrip("？?。")
    g = lab.mind.writing.taught()
    if g.contradict:
        message = "示範互相矛盾，暫停解讀。請先到「從示範學語」核對紀錄。"
    elif not q:
        message = (
            f"已留下 {len(g.atoms)} 個詞和 {len(g.rules)} 個句型。可輸入「句意 {tutor.TARGET}」查詢。"
        )
    else:
        message = translated(g, q)["text"]
    return dict(
        kind="utter",
        word="",
        source="從示範學語",
        text=message,
        path=[],
        keys=[],
        physical_authority=False,
        sha256=lab.owner.current.digest,
    )
