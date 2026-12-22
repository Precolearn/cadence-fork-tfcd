"""Opt-in notification filters for grounded one-second votes.

A quiet period can only block a notification. Evidence from before a gap or
lesson cannot be reused to produce an action. Time is the input clock.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .field import CAP, word_ok

if TYPE_CHECKING:
    from .response import Listener

POLICIES = ("usual", "quiet", "quorum", "cautious")
WINDOW = 7
HOLD_NS = 30_000_000_000


@dataclass(frozen=True)
class Vote:
    index: int
    stamp: int
    source: str
    word: str | None
    strength: int
    agreement: str | None

    def message(self) -> dict[str, Any]:
        return dict(
            event="observation",
            clip=self.index,
            at_ns=self.stamp,
            sha256=self.source,
            observed=self.word,
            strength=self.strength,
            agreement=self.agreement,
            physical_authority=False,
        )


class Notices:
    """Choose when to notify, without changing the recognizer or its memory."""

    def __init__(self, policy: str):
        if policy not in POLICIES:
            raise ValueError("unknown notification policy")
        self.policy = policy
        self.quorum = policy in ("quorum", "cautious")
        self.quiet = policy in ("quiet", "cautious")
        self.votes: deque[Vote] = deque(maxlen=WINDOW)
        self.last_seen: dict[str, int] = {}
        self.latched: str | None = None
        self.last_stamp = -1
        self.latest: Vote | None = None
        self.total = 0

    def reset(self, *, gap: bool) -> None:
        self.votes.clear()
        if gap:
            self.latched = None

    def report(self) -> dict[str, Any]:
        v = self.latest
        text = (
            f"共通知 {self.total} 次。上次在第 {v.index} 個完整秒，通知「{v.word}」。"
            if v
            else "本次連線尚未發出活動通知。"
        )
        return dict(
            event="answer",
            text=text,
            source=v.source if v else None,
            at_ns=v.stamp if v else None,
            policy=self.policy,
            physical_authority=False,
        )

    def _read(self, item: dict[str, Any]) -> Vote:
        i = item["clip"]
        ns = item["at_ns"]
        source = item["sha256"]
        word = item["observed"]
        strength = item["strength"]
        if (
            type(i) is not int
            or i < 1
            or type(ns) is not int
            or not self.last_stamp < ns < 2**63
            or not isinstance(source, str)
            or len(source) != 64
            or type(strength) is not int
            or not ((word is None and strength == 0) or (word_ok(word) and strength in (1, 2)))
            or item.get("physical_authority") is not False
        ):
            raise ValueError("invalid notification input")
        if self.votes:
            previous = self.votes[-1]
            if i != previous.index + 1:
                raise ValueError("missing notification input")
            if source != previous.source:
                self.reset(gap=False)
        agreement = word if strength == 2 or (self.votes and self.votes[-1].word == word) else None
        if agreement != item["agreement"]:
            raise ValueError("incorrect underlying agreement")
        self.last_stamp = ns
        return Vote(i, ns, source, word, strength, agreement)

    def apply(self, item: dict[str, Any], listener: Listener | None = None) -> dict[str, Any]:
        event = item["event"]
        if event in ("gap", "taught"):
            self.reset(gap=event == "gap")
            if listener:
                listener.reset()
        if event != "observation":
            return item
        vote = self._read(item)
        prior = self.votes[-1] if self.votes else None
        self.votes.append(vote)
        word = vote.word
        matches = [v for v in self.votes if word and v.word == word]
        strong = sum(v.strength == 2 for v in matches)
        if self.quiet:
            self.last_seen = {k: t for k, t in self.last_seen.items() if vote.stamp - t < HOLD_NS}
            if word is not None and word in self.last_seen:
                self.last_seen[word] = vote.stamp
        out = dict(
            item,
            notice=None,
            support=len(matches),
            strong_support=strong,
            policy=self.policy,
            delivery="pending",
        )
        if not word or vote.agreement != word or prior is None or prior.agreement != word:
            return out
        if self.quorum and (len(matches) < 4 or not strong):
            out["delivery"] = "gather"
            return out
        if self.latched == word:
            out["delivery"] = "unchanged"
            return out
        self.latched = word
        if word == "其他":
            out["delivery"] = "other"
            return out
        if self.quiet:
            if word in self.last_seen:
                out["delivery"] = "quiet"
                return out
            if len(self.last_seen) >= CAP:
                raise ValueError("more notification names than the recognizer can store")
            self.last_seen[word] = vote.stamp
        self.total += 1
        self.latest = vote
        out.update(notice=word, delivery="issued")
        if listener is not None:
            # No invented confirmations. Present the original two same-book
            # votes to the ordinary simulation gate, including its quota.
            listener.reset()
            if listener.feed(prior.message()) is not None:
                raise RuntimeError("single vote triggered an action")
            out["response"] = listener.feed(vote.message())
        return out
