"""Bridge isolated acoustic tokens to learned effects. Answering never creates a movement ticket."""

from __future__ import annotations

import base64
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .acoustic import OTHER, SLOTS, TEMPLATE, Guess, Sounds, encode
from .listening import ask_fresh, repeated
from .worlds import NAMES

if TYPE_CHECKING:
    from .lab import Lab


def pcm(text: object) -> bytes:
    if not isinstance(text, str) or not 1 <= len(text) <= 64000:
        raise ValueError("bad audio size")
    data = base64.b64decode(text, validate=True)
    if len(data) % 2:
        raise ValueError("truncated mono PCM16")
    return encode(np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768)


def _save(app: Lab, book: Sounds) -> None:
    candidate = replace(app.mind, sounds=book, clock=app.mind.clock + 1)
    payload = candidate.pack()
    app.revoked = True
    app.owner.publish(candidate.clock, payload)
    app.mind = candidate
    app.revoked = False


def interpret(app: Lab, decisions: list[Guess], mode: str) -> dict[str, Any]:
    """Only pass confident, already bound words to the normal counterfactual verifier."""
    if (
        not 1 <= len(decisions) <= 3
        or mode not in ("path", "language")
        or (mode == "language" and len(decisions) != 3)
    ):
        raise ValueError("unsupported sound sequence")
    app.token = None
    app.dialogue.previous = None
    response: dict[str, Any] = dict(
        kind="abstain",
        physical_authority=False,
        heard=[v.details() for v in decisions],
        keys=[],
        path=[],
        simulator_checked=False,
        text="有聲音不熟悉，或太像兩個詞。這次先不推演。",
    )
    names = [v.word for v in decisions if v.word is not None]
    if len(names) != len(decisions):
        return response
    if any(w not in app.mind.audible() for w in names):
        response["text"] = "有聲音對應的詞已經失去依據，請重新觀察。"
        return response
    question = ("新語 " if mode == "language" else "如果 ") + " ".join(names)
    try:
        verdict = app.reply(question)
        for key in ("kind", "path", "keys", "text", "simulator_checked"):
            if key in verdict:
                response[key] = verdict[key]
    finally:
        app.token = None
        app.dialogue.previous = None
    return response


def exchange(app: Lab, message: dict[str, Any]) -> dict[str, Any]:
    op = message.get("op")
    fields = {"action", "op"}
    if message.get("action") != "sound" or app.revoked:
        raise ValueError("wrong request")
    note = ""
    response = None
    selected = None
    if op == "view":
        if set(message) != fields:
            raise ValueError("unexpected arguments")
    else:
        fields.add("sha256")
        if message.get("sha256") != app.owner.current.digest:
            raise ValueError("memory changed")
        app.token = None
        app.dialogue.previous = None
        if op == "place" and set(message) == fields | {"world"}:
            name = message["world"]
            if not isinstance(name, str) or name not in NAMES:
                raise ValueError("unknown environment")
            app.train(name, adaptive=True)
            note = f"已重新觀察{NAMES[name]}。"
        elif op == "forget" and set(message) == fields | {"label"}:
            old = app.mind.sounds
            word = message["label"]
            if word not in old.words:
                raise ValueError("no such acoustic label")
            _save(app, Sounds(tuple((w, v) for w, v in old.items if w != word)))
            note = f"已移除「{word}」的聲音示範，仍保留動作和路徑。"
        elif op == "teach" and set(message) == fields | {"label", "audio"}:
            old = app.mind.sounds
            word = message["label"]
            revised = old.teach(word, pcm(message["audio"]), app.mind.audible() | {OTHER})
            if revised is old:
                note = "已經記過這一段，沒有重複計數。"
            else:
                _save(app, revised)
                note = (
                    f"記住了「{word}」的新聲音。"
                    if len(old.items) < len(revised.items)
                    else f"「{word}」已滿 {SLOTS} 份，已用新示範替換一份相近的舊示範。"
                )
        elif op in ("ask", "repeat") and set(message) == fields | {"clips"}:
            inputs = message["clips"]
            if not isinstance(inputs, list) or not 1 <= len(inputs) <= 3:
                raise ValueError("audio request")
            features = tuple(pcm(s) for s in inputs)
            book = app.mind.sounds
            if op == "ask":
                selected = ask_fresh(book, features)
                note = (
                    "這些片段都已教過。"
                    if selected is None
                    else f"請教我第 {selected + 1} 段的意思。選一個詞或「其他」，再按記住。"
                )
            elif len(features) != 2 or features[0] == features[1]:
                raise ValueError("need two different recordings")
            else:
                first, second = book.classify(features)
                response = interpret(app, [repeated(first, second)], "path")
                response["attempts"] = [first.details(), second.details()]
        elif op == "hear" and set(message) == fields | {"mode", "clips"}:
            clips = message["clips"]
            if not isinstance(clips, list) or not 1 <= len(clips) <= 3:
                raise ValueError("need a sequence")
            if not app.mind.sounds.items:
                note = "還沒學過聲音，先選一個詞示範。"
            else:
                guesses = app.mind.sounds.classify(tuple(pcm(s) for s in clips))
                response = interpret(app, guesses, message["mode"])
        else:
            raise ValueError("bad sound operation")
    mind = app.mind
    return dict(
        words=sorted(mind.audible()),
        memory=dict(Counter(w for w, _ in mind.sounds.items)),
        syntax=[a for a, _ in mind.sentences],
        bytes=len(mind.sounds.items) * TEMPLATE,
        sha256=app.owner.current.digest,
        position=mind.position.get(app.active),
        world=app.active,
        ready=mind.ready(app.active),
        title=NAMES[app.active],
        selected=selected,
        answer=response,
        message=note.replace(OTHER, "其他"),
        physical_authority=False,
    )
