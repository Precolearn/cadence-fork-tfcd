"""From selected positions to a checked, revocable simulator preview."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .induction import delta
from .viewpoint import AXES, SOURCES, Motion, Pair, Viewpoint, motion, names, project, unproject

if TYPE_CHECKING:
    from .lab import Lab

ARROWS = {1: "→", -1: "←", 2: "↓", -2: "↑"}


def describe(app: Lab, source: str) -> dict[str, Any]:
    v = app.mind.viewpoints.get(source, Viewpoint())
    inference = v.fit()
    candidate = inference.live
    aliases = names(app.mind.lexicon.words())
    t = inference.request(aliases)
    ask: dict[str, Any] | None = None if t is None else dict(word=aliases[t], effect=t)
    pairs = [dict(word=p.word, clock=p.tick, arrow=ARROWS[p.observed]) for p in v.history]
    caption = []
    if candidate is not None:
        caption = [
            dict(word=aliases[x], arrow=ARROWS[project(candidate, x)]) for x in AXES if x in aliases
        ]
    if not ask:
        text = "尚未學到方向詞，請先探索環形軌道。"
    elif candidate is not None:
        text = "已確認兩條軸。" + "　".join(k["word"] + " " + k["arrow"] for k in caption)
    elif len(inference.possible) == 1:
        text = "還要再查一次。請示範「" + ask["word"] + "」。"
    else:
        text = f"還有 {len(inference.possible)} 種對應。請示範「" + ask["word"] + "」。"
    return dict(
        source=source,
        ready=candidate is not None,
        learned=caption,
        ask=ask,
        history=pairs,
        kept=len(inference.recent),
        possible=len(inference.possible),
        text=text,
    )


def explain(app: Lab, source: str) -> dict[str, Any]:
    app.token = None
    app.dialogue.previous = None
    detail = describe(app, source)
    label = "桌面" if source == "desk" else "鏡頭"
    return dict(
        kind="alignment",
        text=f"{label}有 {len(detail['history'])} 筆方向示範，其中使用最近 {detail['kept']} 筆。"
        + detail["text"],
        sha256=app.owner.current.digest,
        physical_authority=False,
        keys=[],
        path=[],
        alignment=detail,
    )


def _hold(text: str) -> dict[str, Any]:
    return dict(kind="abstain", text=text, keys=[], path=[], physical_authority=False)


def observe(app: Lab, source: str, path: Motion, word: object) -> dict[str, Any]:
    question = describe(app, source)["ask"]
    if not question or word != question["word"]:
        raise ValueError("different alignment question")
    if len(path.directions) != 1:
        return _hold(path.reason or "一次只教一個方向，請直線移動。")
    v = app.mind.viewpoints.get(source, Viewpoint())
    old = v.fit().live
    pair = Pair(app.mind.clock + 1, question["word"], question["effect"], path.directions[0])
    updated = v.add(pair)
    candidate = replace(app.mind, clock=pair.tick, viewpoints={**app.mind.viewpoints, source: updated})
    payload = candidate.pack()
    app.revoked = True
    app.owner.publish(candidate.clock, payload)
    app.mind = candidate
    app.revoked = False
    changed = old is not None and not pair.agrees(old)
    text = f"已記下「{pair.word}」與畫面的 {ARROWS[pair.observed]}。"
    if changed:
        text += "與先前經驗衝突，暫停沿用舊對應。"
    return dict(kind="observed", text=text, changed=changed, keys=[], path=[], physical_authority=False)


def interpret(app: Lab, source: str, path: Motion) -> dict[str, Any]:
    if not path.directions:
        return _hold(path.reason)
    current = app.mind.viewpoints.get(source, Viewpoint()).fit()
    basis = current.live
    if basis is None:
        return _hold("還沒有可靠的畫面方向，請先完成校正。")
    aliases = names(app.mind.lexicon.words())
    codes = [unproject(basis, d) for d in path.directions]
    if any(c not in aliases for c in codes):
        return _hold("缺少相應的方向詞，請先探索環形軌道。")
    words = [aliases[c] for c in codes]
    effects = [delta(c) for c in codes]
    known = sorted(w for w, task in app.mind.routines.items() if task.moves() == effects)
    intent = app.mind.imagine_effects(app.active, effects)
    if intent is None:
        verdict = _hold("規則證據不足或遇到邊界，請更換環境或重新探索。")
    else:
        # The same independent simulator check and one-use ticket as a typed request.
        verdict = app.reply("如果 " + " ".join(words))
        if not verdict.get("simulator_checked") or (verdict["keys"], verdict["path"]) != intent:
            app.token = None
            app.dialogue.previous = None
            verdict = _hold("推演與核對結果不同，已撤回這段預測。")
    verdict.update(
        words=words,
        known=known,
        seen=[ARROWS[e] for e in path.directions],
        basis_count=len(current.recent),
    )
    return verdict


def exchange(app: Lab, request: dict[str, Any]) -> dict[str, Any]:
    sensor = request.get("source")
    if request.get("action") != "vision" or sensor not in SOURCES or app.revoked:
        raise ValueError("invalid sensor")
    op = request.get("op")
    fields = {"action", "op", "source"}
    if op == "read" and set(request) == fields:
        return dict(view=app.view(), alignment=describe(app, sensor), answer=None)
    expected = fields | {"sha256", "line"}
    if op == "teach":
        expected.add("word")
    if (
        op not in ("teach", "interpret")
        or set(request) != expected
        or request["sha256"] != app.owner.current.digest
    ):
        raise ValueError("stale or invalid trajectory")
    app.token = None
    app.dialogue.previous = None
    path = motion(request["line"])
    if op == "teach":
        result = observe(app, sensor, path, request["word"])
    else:
        result = interpret(app, sensor, path)
    return dict(view=app.view(), alignment=describe(app, sensor), answer=result)
