"""Connect workroom requests to the existing motor learner, trusted journal and read-only replies."""

from __future__ import annotations

import copy
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .materials import explain
from .recipes import COUNT, SLOTS, integer, members
from .relations import Parallels, recipe
from .seasons import season
from .workrooms import ROOMS, room
from .workshop import Entry, Intent, Page, Workshop
from .worlds import NAMES

if TYPE_CHECKING:
    from .lab import Lab


def active(lab: Lab) -> Workshop:
    if lab.revoked or lab.owner.current.tick != lab.mind.clock:
        raise RuntimeError("reopen after interrupted publish")
    return lab.mind.workshop or Workshop(lab.seed)


def publish(lab: Lab, book: Workshop) -> None:
    lab.revoked = True
    lab.token = None
    lab.dialogue.previous = None
    new = replace(lab.mind, workshop=book, clock=lab.mind.clock + 1)
    data = new.pack()
    lab.owner.publish(new.clock, data)
    lab.mind = new
    lab.revoked = False


def step(lab: Lab, *, batch: int = 3, exact: bool = True) -> tuple[Entry | None, int]:
    """Advance once. The two internal knobs only support controlled comparisons."""
    if batch not in (1, 3) or type(batch) is not int or type(exact) is not bool:
        raise ValueError("unknown routing policy")
    record = copy.deepcopy(active(lab))
    order = record.choose()
    place = record.place
    site = season(record.seed, place, record.shifts[place])
    start = lab.mind.clock
    if order.kind == "make":
        # A shorter verified route need not discard a live budget of fewer than
        # eight steps. Never reactivate a stored route after a restart.
        before_walk = lab.mind.route(place, site.sites[order.key]) if exact else None
        needed = 8 if before_walk is None else max(1, len(before_walk))
        if not lab.mind.ready(place) or lab.mind.trial_budget < needed:
            lab.train(place, adaptive=True)
            if not lab.mind.ready(place):
                return None, lab.mind.clock - start
    oriented = lab.mind.clock - start
    receipt = lab.owner.current.digest
    keys: list[int] = []
    path = []
    outcome = order.kind
    # The private fixture cannot put a result into the actual inventory.
    seen = site.sample(order.key, order.mask)
    lab.revoked = True
    if order.kind == "make":
        lab.active = place
        if seen is None:
            outcome = "blocked"
        else:
            station = site.sites[order.key]
            trajectory = lab.mind.route(place, station)
            if trajectory is None or len(trajectory) > 8:
                raise RuntimeError("unavailable station route")
            keys = trajectory
            path = [lab.mind.position[place]]
            for move in keys:
                path.append(lab.mind.models[place].infer(path[-1], move))
            if path[-1] != station:
                raise RuntimeError("station prediction failed")
            at = lab.mind.clock
            before = path[0]
            if keys and not lab.mind.demonstrate(lab.worlds[place], keys, path, "", receipt):
                outcome = "navigation"
                # Store actual movement on an invalid route, never the predicted suffix.
                used = lab.mind.clock - at
                keys = keys[:used]
                path = [before, *(tuple(row[4]) for row in lab.mind.history[-used:])]
            else:
                seen = site.operate(order.key, order.mask, lab.mind.position[place])
                if seen is None:
                    outcome = "changed"
    item = record.notice(
        order,
        seen,
        lab.mind.clock + 1,
        receipt,
        outcome=outcome,
        keys=tuple(keys),
        path=tuple(path),
        batch=batch,
    )
    publish(lab, record)
    return item, oriented


def string_steps(page: Page, steps: tuple[int, ...]) -> str:
    labels = page.names
    return " → ".join(labels[i] for i in steps)


def describe(event: Entry, work: Workshop) -> str:
    page = work.pages[event.place]
    names = page.names
    name = names[event.lamp]
    title = f"{ROOMS[event.place]}的 {event.key + 1} 號站"
    if event.kind == "name":
        mark = page.book.at(event.lamp).identity.mark
        extra = f"，共同標記是「{mark}」" if mark else ""
        return f"我試了{title}，亮起「{name}」{extra}。"
    context = "、".join(names[k] for k in members(event.mask)) or "空白"
    if event.conflict:
        label = (
            "出發前" if event.kind == "blocked" else ("抵達時" if event.kind == "changed" else "回訪時")
        )
        outcome = "亮起" if event.success else "沒亮"
        return (
            f"{label}，{title}在「{context}」下{outcome}，和舊規則相反。"
            f"我已撤回「{name}」的舊解釋，停用 {event.removed} 條相依的做法。"
        )
    if event.kind == "navigation":
        return "途中位置和預測不符。我已停下，重新確認路徑後才會再試。"
    if event.kind == "make":
        source = "沿用記下的步驟" if event.recall else "按學到的條件組合"
        suffix = (
            f"完成「{names[event.route[-1]]}」。"
            if event.delivered
            else f"目標是「{names[event.route[-1]]}」。"
        )
        return f"我{source}，走 {len(event.keys)} 步，在{title}取得「{name}」。" + suffix
    if event.kind == "revisit":
        return f"我用「{context}」重查曾經改變的「{name}」。這次仍符合最近的記錄。"
    if event.kind == "review":
        return f"我再試了「{name}」的一個條件，這次仍符合記憶。"
    action = "亮起" if event.success else "沒有亮"
    start = "借用光學室的經驗挑選試驗" if event.kind == "split" else "用本室的觀測挑選試驗"
    return f"我{start}。給「{context}」時，「{name}」{action}，候選從 {event.before} 種縮到 {event.after} 種。"


def forecast(work: Workshop, plan: Intent) -> str:
    page = work.page
    lamp = page.book.switches.get(plan.key)
    label = f"{plan.key + 1} 號站"
    if lamp is None:
        return f"向{label}提供全部輸入，先看它會點亮哪盞燈。"
    if plan.kind == "make":
        return (
            ("重走以前成功的步驟" if plan.recall else "準備依序取得")
            + "「"
            + string_steps(page, plan.route)
            + "」。"
        )
    inputs = "、".join(page.names[i] for i in members(plan.mask))
    what = inputs if inputs else "不放材料"
    if plan.kind == "revisit":
        return f"「{lamp.identity.name}」以前改變過。用「{what}」可區分新舊條件。"
    if plan.kind == "review":
        return f"檢查「{lamp.identity.name}」的舊規則，這次用「{what}」。"
    if plan.options and plan.kind == "split":
        return f"試「{what}」能否點亮「{lamp.identity.name}」，核對其他工坊的經驗。"
    return f"試「{what}」能否點亮「{lamp.identity.name}」，區分本地規則。"


def aligned(work: Workshop, source: str, index: int, dest: str) -> str:
    first, last = work.pages[source], work.pages[dest]
    if not first.book.chart or not last.book.chart:
        return "兩邊都需要完成本地驗證，再比對整張關係圖。"
    mapping = Parallels.find(first.book, last.book)
    names = mapping.meanings(index)
    if not names:
        return "找不到保留全部已學關係的配對。我不把舊名稱套到新環境。"
    if len(names) > 1:
        labels = "、".join(last.names[j] for j in names)
        return f"「{first.names[index]}」可能對應{labels}，目前無法分開。"
    return f"「{first.names[index]}」在{ROOMS[dest]}對應「{last.names[names[0]]}」。這是已觀測的操作關係，沒有驗證詞典上的同義。"


def respond(work: Workshop, text: str) -> str:
    """Derive a bounded answer. Never call a simulator, train, issue a token or mutate a page."""
    if not isinstance(text, str) or len(text) > 96:
        raise ValueError("short question required")
    q = "".join(text.strip().rstrip("？?。").split()).removeprefix("工坊")
    if q in ("", "狀態", "目標", "下一步", "接下來做什麼", "你在做什麼"):
        return f"下一步在{ROOMS[work.place]}。" + forecast(work, work.choose())
    if q in ("記憶", "上一次", "做過什麼", "剛才做了什麼"):
        return describe(work.events[-1], work) if work.events else "還沒有工坊觀測。"
    if q in ("學到什麼", "你學到什麼", "會什麼"):
        rows = []
        for place, page in work.pages.items():
            known = sum(s.known is not None for s in page.book.switches.values())
            rows.append(
                f"{ROOMS[place]}確認 {known} 條規則，走完 {page.completed} 次，記得 {len(page.skills)} 套做法"
            )
        return "。".join(rows) + "。"
    if q in ("為何改變", "為什麼改變", "上次失敗", "反例"):
        event = next((event for event in reversed(work.events) if event.conflict), None)
        return (
            f"第 {event.when} 步。" + describe(event, work)
            if event
            else "最近保留的觀測裡沒有推翻規則的例子。"
        )
    if q in ("為什麼", "怎麼選", "怎麼選目標"):
        if work.choose().kind == "revisit":
            return "這個站的規則曾經失效。我用每四次複查中的一次，比較目前的規則和上次撤回的規則。"
        if work.request is not None:
            return f"你指定了「{work.page.names[work.request]}」。我會先檢查取得它需要的材料。"
        return (
            "我先辨認按鈕和條件。輪到選目標時，優先做完成次數最少的項目。"
            "次數相同，就選最短做法仍要最多步的那個。"
        )
    if q in ("能耗", "用了多少電", "成本"):
        return (
            f"我做了 {sum(p.questions + p.inspections for p in work.pages.values())} 次獨立試驗，"
            f"另有 {work.checks} 次出發前檢查、{work.attempts} 次到站操作，送出 {work.distance} 步移動。"
            "這些次數不能換算成焦耳。"
        )
    slots = {
        slot.identity.name: (place, slot.lamp)
        for place, page in work.pages.items()
        for slot in page.book.switches.values()
    }
    how = re.fullmatch(r"(?:怎麼做|如何取得|製作|做法)([一-鿿]{1,10})", q)
    lack = re.fullmatch(
        r"(?:如果)?(?:沒有|拿掉)([一-鿿]{1,10}?)(?:還)?能(?:做|取得)([一-鿿]{1,10}?)(?:嗎)?", q
    )
    translate = re.fullmatch(r"([一-鿿]{1,10}?)(?:在|對應)(光學室|水庭|聲音室)(?:叫什麼|對應什麼)?", q)
    need = re.fullmatch(r"([一-鿿]{1,10}?)(?:需要什麼|的依據|怎麼驗證)", q)
    if translate and translate[1] in slots:
        place, lamp = slots[translate[1]]
        dest = next(n for n, v in ROOMS.items() if v == translate[2])
        return aligned(work, place, lamp, dest)
    if need and need[1] in slots:
        place, lamp = slots[need[1]]
        page = work.pages[place]
        slot = page.book.at(lamp)
        refs = "、".join(str(test.tick) for test in slot.evidence)
        base = f"「{need[1]}」的條件是{recipe(slot.choices, page.names)}。"
        return base + (f"改變候選的觀測步號為 {refs}。" if refs else "目前只有名稱，還沒驗出成立條件。")
    target = how[1] if how else (lack[2] if lack else "")
    if target in slots:
        place, lamp = slots[target]
        page = work.pages[place]
        blocked = 0
        if lack:
            if lack[1] not in slots or slots[lack[1]][0] != place:
                return "我需要在同一室觀測過的兩個名稱。"
            blocked = 1 << slots[lack[1]][1]
        verdict, chain = explain(page.book, lamp, blocked=blocked)
        if verdict == "no":
            return f"依已記錄的條件，在這個限制下，從空白開始無法取得「{target}」。"
        if verdict == "unknown" or chain is None:
            return "還有不同解釋會影響結果，暫時無法確認做法。"
        return f"依{ROOMS[place]}的記錄，可按「{string_steps(page, chain.steps)}」取得。操作前還要核對當下條件。"
    return "找不到相符的觀測。可以問「學到什麼」、「為什麼改變」或用已學到的名稱問「如何取得…」。"


def reply(lab: Lab, q: str) -> dict[str, Any]:
    return dict(
        kind="workshop",
        text=respond(active(lab), q),
        source="工坊觀測",
        path=[],
        keys=[],
        physical_authority=False,
        sha256=lab.owner.current.digest,
        generation=lab.owner.current.generation,
    )


def view(lab: Lab) -> dict[str, Any]:
    record = active(lab)
    current = record.page
    name = record.place
    plan = record.choose()
    links = record.transfer()
    sites = room(record.seed, name).sites
    nodes = []
    for k in SLOTS:
        item = current.book.switches.get(k)
        if item is None:
            nodes.append(dict(key=k, point=sites[k], lamp=None))
        else:
            label = item.identity.name
            events = [dict(tick=v.tick, inputs=members(v.mask), yes=v.ok) for v in item.evidence]
            nodes.append(
                dict(
                    key=k,
                    point=sites[k],
                    lamp=item.lamp,
                    name=label,
                    mark=item.identity.mark,
                    candidates=item.choices.bit_count(),
                    epoch=item.epoch,
                    evidence=events,
                    condition=recipe(item.choices, current.names),
                    trips=current.trips[item.lamp],
                    skill=current.skills[item.lamp].steps if item.lamp in current.skills else [],
                    latest=None if not item.recent else item.recent.tick,
                )
            )
    rooms = [
        dict(
            place=key,
            label=ROOMS[key],
            world=NAMES[key],
            completed=p.completed,
            learned=sum(s.known is not None for s in p.book.switches.values()),
            questions=p.questions,
            borrowed=p.transfers,
            checked=p.inspections,
            recalled=p.recalled,
            removed=p.withdrawals,
            skills=len(p.skills),
            revision=sum(s.epoch for s in p.book.switches.values()),
        )
        for key, p in record.pages.items()
    ]
    history = [
        dict(
            tick=e.when,
            room=e.place,
            kind=e.kind,
            station=e.key,
            success=e.success,
            name=record.pages[e.place].names[e.lamp],
            text=describe(e, record),
            delivered=e.delivered,
            conflict=e.conflict,
            previous=e.receipt,
            keys=e.keys,
            path=e.path,
            mask=e.mask,
            before=e.before,
            after=e.after,
        )
        for e in reversed(record.events)
    ]
    return dict(
        place=name,
        world=NAMES[name],
        rooms=rooms,
        labels=current.names,
        history=history,
        ports=nodes,
        turn=record.turns,
        task=record.total,
        stock=members(record.stock),
        requested=record.request,
        order=plan.route,
        offset=plan.offset,
        recall=plan.recall,
        phase=plan.kind,
        next=plan.key,
        expected=forecast(record, plan),
        argument=plan.mask,
        matches=len(links.matches)
        if name != "track" and record.pages["track"].book.chart and current.book.calibrated
        else None,
        measurements=sum(p.questions + p.inspections for p in record.pages.values()),
        checks=record.checks,
        operations=record.attempts,
        steps=record.distance,
        movement=lab.mind.position.get(name),
        ready=lab.mind.ready(name),
        changeable=not record.plan and record.request is None,
        focus=record.focus,
        learned=bool(current.book.chart),
        generation=lab.owner.current.generation,
        sha256=lab.owner.current.digest,
        bytes=len(lab.owner.current.data),
        physical_authority=False,
    )


def exchange(lab: Lab, r: dict[str, Any]) -> dict[str, Any]:
    op = r["op"]
    static = {"action", "op"}
    response = None
    oriented = 0
    pending = False
    if op == "open" and set(r) == static:
        pass
    elif op == "ask" and set(r) == static | {"q"}:
        response = reply(lab, r["q"])
    else:
        static.add("sha256")
        current = active(lab)
        if r.get("sha256") != lab.owner.current.digest:
            raise ValueError("stale workroom")
        if op == "advance" and set(r) == static:
            recent, oriented = step(lab)
            pending = recent is None
        else:
            update = copy.deepcopy(current)
            if op == "change" and set(r) == static:
                update.shifts[update.place] += 1
            elif op == "focus" and set(r) == static | {"enabled"} and type(r["enabled"]) is bool:
                update.focus = r["enabled"]
            elif op == "select" and set(r) == static | {"place"}:
                update.visit(r["place"])
            elif op == "goal" and set(r) == static | {"lamp"}:
                update.issue(integer(r["lamp"], COUNT - 1))
            else:
                raise ValueError("unknown workshop request")
            publish(lab, update)
    return dict(workshop=view(lab), answer=response, oriented=oriented, pending=pending)
