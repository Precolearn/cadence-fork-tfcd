"""Bounded local imports, checked before the lab accepts any frame from a request."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .field import read_frame
from .motion_stream import decode
from .movement import CHANNELS
from .observe import Observer
from .rhythm import number
from .senses import Senses
from .signal_words import exchange as talk
from .signal_words import inspect

if TYPE_CHECKING:
    from .lab import Lab


def parse(batch: str, after: int) -> list[dict[str, Any]]:
    if not isinstance(batch, str) or len(batch) > 260000:
        raise ValueError("not a sample segment")
    lines = batch.splitlines()
    if len(lines) not in (25, 50, 75, 100, 125):
        raise ValueError("send one to five complete seconds")
    packets = []
    for j, line in enumerate(lines):
        frame = decode(line.encode())
        timestamp, _, gap = read_frame(frame, CHANNELS, after)
        if gap and j % 25:
            raise ValueError("split an interrupted recording at a second boundary")
        after = timestamp
        packets.append(frame)
    return packets


def save(lab: Lab, m: Senses | None) -> None:
    state = replace(lab.mind, clock=lab.mind.clock + 1, senses=m)
    data = state.pack()
    lab.revoked = True
    lab.owner.publish(state.clock, data)
    lab.mind = state
    lab.sampling = None
    lab.revoked = False


def stream(lab: Lab) -> Observer:
    recorder = lab.sampling
    if recorder is None or recorder.saved is not lab.owner.current:
        recorder = Observer(lab.owner)
        # Retain the lab's live simulator handles. Disk recovery has no live authority.
        recorder.mind = lab.mind
        lab.sampling = recorder
    return recorder


def ingest(lab: Lab, r: dict[str, Any]) -> None:
    current = lab.mind.senses
    if type(r["start"]) is not bool or (not r["start"] and current is None):
        raise ValueError("choose a recording")
    if current is not None:
        if current.pending or current.scale != r["scale"]:
            raise ValueError("pending question or wrong units")
    elif r["scale"] not in ("raw", "public"):
        raise ValueError("a personal calibration must be measured first")
    prior = -1 if current is None or r["start"] else current.through
    chunk = parse(r["lines"], prior)
    if current is None:
        current = Senses(scale=r["scale"])
        save(lab, current)
    source = stream(lab)
    if r["start"] and current.through >= 0:
        source.segment()
    for packet in chunk:
        source.accept(packet)
    if source.collector.rows:
        raise RuntimeError("unsettled samples")
    if source.changed:
        source.commit(source.memory)
    lab.mind = source.mind


def exchange(lab: Lab, r: dict[str, Any]) -> dict[str, Any]:
    op = r["op"]
    keys = set(r)
    if r.get("action") == "sensor" and op == "open" and keys == {"action", "op"}:
        return inspect(lab)
    if r["sha256"] != lab.owner.current.digest or lab.mind.clock != lab.owner.current.tick:
        raise ValueError("a different observation is active")
    common = {"action", "op", "sha256"}
    if r.get("action") == "sensor" and op in ("read", "say"):
        if keys != common | ({"tick", "text"} if op == "say" else {"tick"}):
            raise ValueError("unexpected query")
        tick = None if r["tick"] is None else number(r["tick"])
        if op == "read":
            return inspect(lab, tick)
        if tick is not None and (
            not lab.mind.senses or not any(p.tick == tick for p in lab.mind.senses.pages)
        ):
            raise ValueError("expired question")
        response, page = talk(lab.mind.senses, r["text"], tick)
        return inspect(lab, page.tick if page else None, response)
    old = lab.owner.current
    m = lab.mind.senses
    try:
        if (
            r.get("action") == "samples"
            and op == "input"
            and keys == common | {"start", "scale", "lines"}
        ):
            ingest(lab, r)
        elif m is not None and r.get("action") == "sensor":
            if op == "answer" and keys == common | {"tick", "word"}:
                if not m.pending or number(r["tick"]) != m.pending.tick or not m.ticket:
                    raise ValueError("stale lesson")
                teacher = stream(lab)
                teacher.answer(m.ticket, r["word"])
                lab.mind = teacher.mind
            elif op == "forget" and keys == common | {"word"}:
                teacher = stream(lab)
                teacher.forget(r["word"])
                lab.mind = teacher.mind
            elif (
                op == "clear"
                and keys == common | {"confirmation"}
                and r["confirmation"] == "清除我的觀測"
            ):
                save(lab, None)
            else:
                raise ValueError("unknown memory operation")
        else:
            raise ValueError("unknown observation")
    except Exception:
        if old is not lab.owner.current or (lab.sampling is not None and lab.sampling.failed):
            lab.revoked = True
        elif lab.sampling is not None and lab.sampling.changed:
            lab.sampling = None
        raise
    lab.dialogue.previous = None
    lab.sense_focus = None
    lab.diary_focus = None
    lab.token = None
    return inspect(lab)
