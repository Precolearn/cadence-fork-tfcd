"""Consecutive grounded observations may select only a known, simulator-only routine."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

from .worlds import NAMES

if TYPE_CHECKING:
    from .lab import Lab


class Listener:
    """One wake per sustained sign. No cue carries commands, buttons or authorization."""

    def __init__(
        self,
        lab: Lab,
        limit: int,
        *,
        choose: bool = True,
        allow_setup: bool = False,
        require_all: bool = False,
    ):
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("expected 1-128 reactions")
        self.lab = lab
        self.remaining = limit
        self.choose = choose
        self.allow_setup = allow_setup and choose
        self.require_all = require_all
        self.reset()

    def reset(self) -> None:
        self.previous: tuple[int, str, str] | None = None
        self.latched: str | None = None

    def needs_arm(self, i: int, word: str | None, digest: str) -> bool:
        """Pay for the last site only on a potential new, actionable wake."""
        if not self.require_all or not word or not self.remaining:
            return False
        key = word.lower()
        return (
            self.previous == (i - 1, key, digest)
            and self.latched != key
            and key in self.lab.mind.routines
        )

    def _position(self, key: str) -> list[int]:
        """Only in the opt-in simulator. Validate both plans within the existing budget."""
        lab = self.lab
        m = lab.mind
        name = lab.active
        moves = m.routines[key].moves()
        if not m.ready(name) or len(moves) >= m.trial_budget:
            return []
        candidates = []
        for start in itertools.product(range(m.models[name].size), repeat=2):
            origin = start[0], start[1]
            target = m.imagine_effects(name, moves, start=origin)
            if target is None:
                continue
            prefix = m.route(name, origin)
            if prefix and len(prefix) + len(moves) <= m.trial_budget:
                candidates.append((len(prefix), origin, prefix, target))
        if not candidates:
            return []
        _, pos, path, (keys, points) = min(candidates)
        if any(
            lab.worlds[name].transition(x, k) != y
            for x, k, y in zip(points[:-1], keys, points[1:], strict=True)
        ):
            m.live = None
            m.trial_budget = 0
            return []
        ready = lab.reply(f"目標 {pos[0]} {pos[1]}")
        if not ready.get("trial") or ready["keys"] != path:
            return []
        result = lab.walk(ready["trial"], "")
        return path if result["kind"] == "walk" else []

    def feed(self, event: dict[str, Any]) -> dict[str, Any] | None:
        if event["event"] in ("gap", "taught"):
            self.reset()
            return None
        if event["event"] != "observation":
            return None
        word = event.get("agreement")
        if not word:
            self.previous = None
            return None
        # A changed book, skipped window or contradictory class cannot be a second vote.
        key = word.lower()
        i, digest = event["clip"], event["sha256"]
        stable = self.previous == (i - 1, key, digest)
        confirm = self.needs_arm(i, word, digest)
        self.previous = (i, key, digest)
        if not stable or self.latched == key:
            return None
        if confirm and any(
            event.get("observations", {}).get(site, {}).get("word") != word
            for site in ("torso", "leg", "arm")
        ):
            return None
        self.latched = key
        response: dict[str, Any] = dict(
            kind="response",
            word=key,
            clip=i,
            triggered=False,
            moved=False,
            keys=[],
            path=[],
            sensor=digest,
            physical_authority=False,
        )
        lab = self.lab

        def result(status: str, text: str) -> dict[str, Any]:
            response.update(
                status=status, text=text, sha256=lab.owner.current.digest, remaining=self.remaining
            )
            return response

        if key not in lab.mind.routines:
            return result("unmapped", f"連續兩段判為「{key}」。未曾示範同名路徑，沒有移動。")
        if self.remaining == 0:
            return result("limit", "本次回應額度已用完。")
        # Debit before autonomous study. Training may end without enough evidence for a trial.
        self.remaining -= 1
        response["triggered"] = True
        if self.choose:
            survey = lab.cycle()
            response.update(observed=survey["steps"], extra=survey["extra"])
        response["world"] = lab.active
        if not lab.mind.ready(lab.active):
            return result("not_ready", "還沒有適用規則和本輪介入證據。")
        forecast = lab.reply("如果 " + key)
        preparation = []
        if self.allow_setup and not forecast["path"]:
            preparation = self._position(key)
            if preparation:
                response["setup"] = preparation
                forecast = lab.reply("如果 " + key)
        if not forecast.get("trial"):
            if not forecast["path"]:
                return result("unavailable", f"連續兩段判為「{key}」，目前無法完整重現位移。")
            return result("budget", "這一輪的模擬步數不足。")
        walked = lab.walk(forecast["trial"], "", cue=(key, digest, i))
        if walked["kind"] != "walk":
            return result("conflict", walked["text"])
        response.update(moved=True, keys=forecast["keys"], executed=forecast["path"])
        destination = forecast["path"][-1]
        prefix = f"先另走 {len(preparation)} 步調整模擬起點。" if preparation else ""
        return result(
            "performed",
            f"連續兩段判為「{key}」。{prefix}依同名示範，在{NAMES[lab.active]}模擬走完 {len(forecast['keys'])} 步，到達 {destination}。",
        )
