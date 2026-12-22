"""TFCD local causal learning lab. Only in-process simulators are controllable."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, RLock, Thread
from typing import Any

from .activity import LABELS, Activity, demo, excerpts
from .circuit_room import Offer as CircuitOffer
from .circuit_room import exchange as circuit_exchange
from .circuit_room import reply as circuit_reply
from .compare_lab import answer as compare_reply
from .compare_lab import exchange as compare_exchange
from .cross_room import Offer as CrossOffer
from .cross_room import exchange as cross_exchange
from .cross_room import reply as cross_reply
from .curiosity import coverage, select_world, survey
from .daybook import exchange as diary_exchange
from .daybook import reply as diary_reply
from .field_stream import paired_clips
from .field_stream import replay as field_replay
from .grounding import demonstrate
from .induction import Model
from .ink import inspect_ink
from .inlet import Inlet
from .inlet import exchange as inlet_exchange
from .interview import ask as choose_sentence
from .journal import Journal, initialize, journal
from .life import Mind, Routine, explore, routine_name
from .life_room import exchange as life_exchange
from .life_room import reply as life_reply
from .maps import compare
from .motion_room import exchange as motion_exchange
from .motion_room import explain as motion_explain
from .observe import Observer
from .page_room import exchange as chronicle_exchange
from .pattern_room import exchange as pattern_exchange
from .pattern_words import reply as pattern_reply
from .percepts import Percepts
from .phrases import clause
from .physics import next_lesson
from .probes import STEPS
from .recollection import Offer
from .recollection import exchange as recall_exchange
from .recollection import reply as recall_reply
from .reconsider import exchange as workshop_exchange
from .reconsider import reply as workshop_reply
from .relay_room import Ticket
from .relay_room import exchange as relay_exchange
from .response import Listener
from .retrace import exchange as retrace_exchange
from .settlement import answer as forage_reply
from .settlement import exchange as forage_exchange
from .signal_room import exchange as sensor_exchange
from .signal_words import reply as sensor_reply
from .speech import Dialogue, local_model
from .stations import active as active_workshop
from .stations import describe as describe_work
from .stations import step as workshop_step
from .timing_room import exchange as timing_exchange
from .timing_room import reply as timing_reply
from .utter_room import Preview
from .utter_room import exchange as utter_exchange
from .utter_view import reply as utter_reply
from .vision import exchange as vision_exchange
from .vision import explain as vision_explain
from .voice import exchange as sound_exchange
from .worlds import NAMES, Plant

STATIC = Path(__file__).with_name("lab_ui")
MIME = {"/": "text/html", "/lab.js": "text/javascript", "/lab.css": "text/css"}
MIME.update({"/physics.html": "text/html", "/physics.js": "text/javascript", "/physics.css": "text/css"})
MIME.update({"/sound.html": "text/html", "/sound.js": "text/javascript", "/sound.css": "text/css"})
MIME.update({"/compare.html": "text/html", "/compare.js": "text/javascript", "/compare.css": "text/css"})
MIME.update({"/habitat.html": "text/html", "/habitat.js": "text/javascript", "/habitat.css": "text/css"})
MIME.update({"/motion.html": "text/html", "/motion.js": "text/javascript", "/motion.css": "text/css"})
MIME.update({"/day.html": "text/html", "/day.js": "text/javascript", "/day.css": "text/css"})
MIME.update({"/signals.html": "text/html", "/signals.js": "text/javascript", "/signals.css": "text/css"})
MIME.update({"/roam.html": "text/html", "/roam.js": "text/javascript", "/roam.css": "text/css"})
MIME.update({"/life.html": "text/html", "/life.js": "text/javascript", "/life.css": "text/css"})
MIME.update({"/joint.html": "text/html", "/joint.js": "text/javascript", "/joint.css": "text/css"})
MIME.update({"/home.html": "text/html", "/home.js": "text/javascript", "/home.css": "text/css"})
MIME.update({"/listen.html": "text/html", "/listen.js": "text/javascript", "/listen.css": "text/css"})
MIME.update({"/relay.html": "text/html", "/relay.js": "text/javascript", "/relay.css": "text/css"})
MIME.update({"/utter.html": "text/html", "/utter.js": "text/javascript", "/utter.css": "text/css"})
MIME.update(
    {"/workshop.html": "text/html", "/workshop.js": "text/javascript", "/workshop.css": "text/css"}
)
MIME.update(
    {
        "/vision.html": "text/html",
        "/vision.js": "text/javascript",
        "/vision.css": "text/css",
        "/tracker.js": "text/javascript",
        "/marker.js": "text/javascript",
        "/camera.js": "text/javascript",
    }
)


class Lab:
    def __init__(self, owner: Journal, seed: int, model: Path | None = None):
        self.owner = owner
        self.seed = seed
        self.mind = Mind.recover(owner)
        self.dialogue = Dialogue(local_model(model) if model else None)
        self.worlds = {w: Plant(w, seed) for w in NAMES}
        self.active = "track"
        self.revoked = False
        self.token: str | None = None
        self.utter_plan: Preview | None = None
        self.recall_plan: Offer | None = None
        self.relay_plan: Ticket | None = None
        self.circuit_offer: CircuitOffer | None = None
        self.cross_offer: CrossOffer | None = None
        # A foreground sample block can request a bounded home rehearsal.
        # Keep both operations serialized under the same writer.
        self.lock = RLock()
        self.inlet: Inlet | None = None
        self.example = False
        self.monitor: dict[str, Any] | None = None
        self.updated = Condition(self.lock)
        self.watchers = 0
        self.observations: Percepts | None = None
        self.body: dict[str, Any] | None = None
        self.diary_focus: tuple[str, int] | None = None
        self.sense_focus: tuple[str, int] | None = None
        self.sampling: Observer | None = None

    def replay(self) -> dict[str, Any]:
        """Run only the six packaged data clips. No file paths come from the browser."""
        book = Percepts("waist", LABELS)
        rows = list(demo(Activity(native=True), book))
        self.observations = book
        return dict(
            rows=rows,
            series=excerpts().round(4).tolist(),
            correct=sum(r["reference"] == r["activity"] for r in rows),
            sha256=hashlib.sha256(book.pack()).hexdigest(),
            physical_authority=False,
        )

    def train(
        self, name: str, *, reverse: bool = False, steps: int = 1800, adaptive: bool = False
    ) -> None:
        if name not in NAMES:
            raise ValueError("unknown world")
        if self.revoked:
            raise RuntimeError("restart after failed commit")
        self.revoked = True
        self.token = None
        self.dialogue.previous = None
        if reverse:
            self.worlds[name] = Plant(name, self.seed, reverse=not self.worlds[name].reverse)
        self.active = name
        explore(self.mind, self.owner, self.worlds[name], steps, adaptive=adaptive)
        self.revoked = False

    def cycle(self) -> dict[str, Any]:
        """Choose a world without querying its hidden transition map. No physical outputs."""
        name = select_world(self.mind)
        unseen = name not in self.mind.models
        previous = self.mind.clock
        self.train(name, adaptive=True)
        agent = self.mind
        elapsed = agent.clock - previous
        # The exhaustive single-obstacle test gives a longest legal shortest path of eight.
        # Keep that many of the existing sixteen steps for a goal, even in a new world.
        plan = survey(agent, name, reserve=8)
        reason = "還沒學過" if unseen else "距離上次觀測最久"
        summary = f"選擇{NAMES[name]}，因為{reason}。已觀測 {elapsed:,} 步。"
        if agent.stats.stable:
            summary += f"四鍵預測已連續命中 {agent.stats.verified_run} 次。"
        else:
            summary += "已達本輪觀測上限。"
        n = new = repeated = 0
        if plan is not None:
            self.revoked = True
            before = coverage(agent.models[name])
            ok = agent.demonstrate(self.worlds[name], plan.keys, plan.path, "", self.owner.current.digest)
            self.owner.publish(agent.clock, agent.pack())
            self.revoked = False
            n = agent.clock - previous - elapsed
            if ok:
                after = coverage(agent.models[name])
                new, repeated = after[0] - before[0], after[1] - before[1]
                summary += f"自主補查 {n} 步，新見 {new} 種轉移，複驗 {repeated} 種。"
            else:
                summary += "觀測與預測不符，已停止探路。"
        elif agent.ready(name):
            summary += "本次補查額度內沒有待查轉移，暫停探路。"
        else:
            summary += "規則或本輪介入證據不足，未追加探路。"
        return dict(
            kind="survey",
            text=summary,
            world=name,
            steps=elapsed,
            extra=n,
            new=new,
            repeated=repeated,
            stable=agent.stats.stable,
            ready=agent.ready(name),
            path=[],
            keys=[],
            sha256=self.owner.current.digest,
            physical_authority=False,
        )

    def reply(self, q: str) -> dict[str, Any]:
        if self.revoked:
            raise RuntimeError("restart after failed commit")
        self.relay_plan = None
        self.recall_plan = None
        self.circuit_offer = None
        self.cross_offer = None
        if isinstance(q, str) and q.strip().startswith("等待"):
            self.dialogue.previous = None
            self.diary_focus = self.sense_focus = None
            self.utter_plan = None
            self.token = None
            return timing_reply(self, q.strip())
        if isinstance(q, str) and q.strip().startswith("自主"):
            self.dialogue.previous = None
            self.diary_focus = self.sense_focus = None
            self.utter_plan = None
            self.token = None
            return cross_reply(self, q.strip())
        if isinstance(q, str) and q.strip().startswith("主動感知"):
            self.dialogue.previous = None
            self.diary_focus = self.sense_focus = None
            self.utter_plan = None
            self.token = None
            return circuit_reply(self, q.strip())
        if (
            isinstance(q, str)
            and q.strip().startswith("研習")
            and q.strip()[2:].lstrip().startswith("回想")
        ):
            self.dialogue.previous = None
            self.diary_focus = self.sense_focus = None
            self.utter_plan = None
            self.token = None
            answer = recall_reply(self, q.strip()[2:].lstrip())
            if "sentence" not in answer["recall"]:
                answer["text"] = answer["recall"]["text"] = "可輸入「研習 回想 交替兩次」查已取名的順序。"
            return answer
        if isinstance(q, str) and q.strip().startswith("句意"):
            self.dialogue.previous = None
            self.diary_focus = None
            self.sense_focus = None
            self.token = None
            return utter_reply(self, q)
        if isinstance(q, str) and q.strip().startswith("研習"):
            self.dialogue.previous = None
            self.diary_focus = None
            self.sense_focus = None
            self.token = None
            return life_reply(self, q)
        if isinstance(q, str) and q.strip().startswith("順序"):
            self.dialogue.previous = None
            self.diary_focus = None
            self.sense_focus = None
            self.token = None
            return pattern_reply(self, q.strip())
        if isinstance(q, str) and q.strip().startswith("感知"):
            self.dialogue.previous = None
            self.diary_focus = None
            self.token = None
            return sensor_reply(self, q.strip())
        self.sense_focus = None
        if isinstance(q, str) and q.strip().startswith("日誌"):
            self.dialogue.previous = None
            self.token = None
            return diary_reply(self, q.strip())
        self.diary_focus = None
        if isinstance(q, str) and q.strip().rstrip("？?") in ("畫面方向", "鏡頭方向"):
            return vision_explain(self, "camera" if q.strip().startswith("鏡頭") else "desk")
        if isinstance(q, str) and q.strip().startswith("動作詞"):
            self.dialogue.previous = None
            self.token = None
            return motion_explain(self, q)
        if isinstance(q, str) and q.strip().startswith("工坊"):
            self.dialogue.previous = None
            self.token = None
            return workshop_reply(self, q)
        if isinstance(q, str) and q.strip().startswith("棲地"):
            return forage_reply(self, q)
        if isinstance(q, str) and q.strip().startswith(("比較詞", "比較訊號")):
            return compare_reply(self, q)
        if isinstance(q, str) and q.strip().startswith("物理"):
            if len(q) > 128:
                raise ValueError("question")
            self.dialogue.previous = None
            self.token = None
            notes = self.mind.physics
            text = notes.explain(q.strip()) if notes else "請先到「物理實驗」觀察滑車。"
            return dict(
                kind="physics",
                text=text,
                source="模擬量測",
                path=[],
                keys=[],
                physical_authority=False,
                sha256=self.owner.current.digest,
            )
        if isinstance(q, str) and q.strip().rstrip("？?") in (
            "三個感測器同意嗎",
            "右臂看到了什麼",
            "右腿看到了什麼",
            "軀幹看到了什麼",
            "活動名稱怎麼學的",
        ):
            self.dialogue.previous = None
            self.token = None
            if q.strip().startswith("活動名稱"):
                text = "用 3 人的軀幹示範綁定 19 個詞，再用另外 3 人的同步訊號，讓右臂和右腿模仿軀幹的分類分數。每個位置都只看自己的訊號。"
            elif not self.body:
                text = "還沒有讀取同步片段。請先在「從動作學會名稱」選取一段。"
            else:
                rows = self.body["rows"]
                relevant = [r for r in rows if q.strip().startswith(r["body"])] or rows
                guesses = [r["word"] for r in relevant]
                text = (
                    "、".join(
                        r["body"] + "推測為「" + r["word"] + "」" if r["word"] else r["body"] + "暫不判定"
                        for r in relevant
                    )
                    + "。"
                )
                if len(relevant) > 1:
                    text += (
                        "三處一致。"
                        if len(set(guesses)) == 1 and guesses[0]
                        else "尚未得到三處一致的判定。"
                    )
                text += f"第 {self.body['segment']} 段的資料集標記為「{self.body['reference']}」。"
            return dict(
                kind="ground",
                text=text,
                source="UCI DSADS",
                path=[],
                keys=[],
                physical_authority=False,
                sha256=self.body["model"] if self.body else None,
            )
        if isinstance(q, str) and q.strip().startswith("感測"):
            self.token = None
            self.dialogue.previous = None
            if len(q) > 128:
                raise ValueError("question")
            book = self.observations
            return dict(
                kind="sensor",
                text=book.answer(q) if book else "請先在下方按「回放真實訊號」讀取 UCI 公開加速度片段。",
                source="UCI HAR",
                keys=[],
                path=[],
                physical_authority=False,
                sha256=hashlib.sha256(book.pack()).hexdigest() if book else None,
            )
        a = self.dialogue.query(self.mind, self.active, self.owner.current, q)
        if a.kind != "why":
            self.token = None
        result = asdict(a)
        if a.path:
            # Counterfactual check in a copy. No simulator observation enters the planner.
            x = a.path[0]
            if a.blocked in a.path:
                raise RuntimeError("prohibited state")
            for key, forecast in zip(a.keys, a.path[1:], strict=True):
                x = self.worlds[self.active].transition(x, key)
                if x != forecast:
                    self.mind.live = None
                    self.dialogue.previous = None
                    return {
                        "kind": "abstain",
                        "text": "獨立模擬發現規則失效，已撤回預測。請重新探索。",
                        "keys": [],
                        "path": [],
                        "physical_authority": False,
                    }
            result["simulator_checked"] = True
            if 0 < len(a.keys) <= self.mind.trial_budget:
                self.token = secrets.token_hex(16)
                result["trial"] = self.token
        return result

    def walk(
        self, token: str, label: str, sentence: str = "", *, cue: tuple[str, str, int] | None = None
    ) -> dict[str, Any]:
        """The client may approve a plan, never upload actions, state or rule code."""
        a = self.dialogue.previous
        r = self.owner.current
        if (
            self.revoked
            or not self.token
            or not isinstance(token, str)
            or token != self.token
            or not a
            or not self.mind.ready(self.active)
            or a.world != self.active
            or a.sha256 != r.digest
            or self.mind.pack() != r.data
        ):
            raise ValueError("stale trial")
        if not isinstance(label, str) or not isinstance(sentence, str):
            raise ValueError("bad label")
        label = label.strip().lower()
        if label and (
            routine_name(label) in self.mind.lexicon.counts
            or label in self.mind.routines
            or len(self.mind.routines) >= 16
        ):
            raise ValueError("unavailable label")
        phrase = " ".join(clause(sentence)) if sentence.strip() else ""
        if cue:
            word, signature, index = cue
            if (
                word not in self.mind.routines
                or len(signature) != 64
                or set(signature) - set("0123456789abcdef")
                or type(index) is not int
                or index < 2
                or phrase
                or label
                or self.mind.imagine(self.active, [word]) != (a.keys, a.path)
            ):
                raise ValueError("unverified association")
        if phrase:
            # Check compatibility before spending a step. Store only the actual observations below.
            planned = Routine(self.active, self.mind.clock + len(a.keys), tuple(a.path), r.digest)
            self.mind.preview_sentence(phrase, planned)
        self.revoked = True
        self.token = None
        self.dialogue.previous = None
        ok = self.mind.demonstrate(self.worlds[self.active], a.keys, a.path, label, r.digest)
        if ok and (phrase or cue):
            recent = self.mind.history[-len(a.keys) :]
            actual = [recent[0][2], *(row[4] for row in recent)]
            task = Routine.read([self.active, self.mind.clock, actual, r.digest], self.mind.clock)
            if cue:
                self.mind.responses.append((*cue, task))
                self.mind.responses = self.mind.responses[-24:]
            else:
                self.mind.grammar = self.mind.preview_sentence(phrase, task)
                self.mind.sentences.append((phrase, task))
        self.owner.publish(self.mind.clock, self.mind.pack())
        self.revoked = False
        msg = f"模擬中走完 {len(a.keys)} 步，實際到達 {a.path[-1]}。"
        if label:
            msg += f"已記住「{label}」的位移。換環境後可問「如果 {label}」。"
        if phrase and ok:
            msg += f"已將「{phrase}」和這段經驗配對。只計示範過的詞，還有 {len(self.mind.grammar.models)} 種相容解釋。"
        return dict(
            kind="walk" if ok else "abstain",
            text=msg if ok else "實際轉移偏離預測，已保存觀測、停止移動，沒有新增詞彙。請重新探索。",
            keys=[],
            path=[],
            physical_authority=False,
        )

    def stroke(self, line: object, teach: str, sha256: str) -> dict[str, Any]:
        if self.revoked or not isinstance(teach, str) or sha256 != self.owner.current.digest:
            raise ValueError("stale or invalid stroke")
        m = self.mind
        result: dict[str, Any] = dict(
            kind="stroke", word=None, keys=[], path=[], physical_authority=False
        )
        if teach:
            status = m.signs.teach(teach, line, m.vocabulary())
            result["operation"] = status
            if status in ("created", "updated"):
                self.revoked = True
                # Count the external demonstration exactly once. No simulation credit.
                m.clock += 1
                self.owner.publish(m.clock, m.pack())
                self.revoked = False
                result["word"] = teach
                result["text"] = f"記住了「{teach}」的筆畫。再畫一次，我會試著辨認。"
            elif status == "outlier":
                result["text"] = "這個詞已有四種筆形，新示範相差太大，本次沒有寫入。"
            else:
                result["text"] = "已達 16 個手勢詞，本次沒有寫入。"
        else:
            guess = m.signs.match(line)
            if guess is not None:
                result.update(distance=guess.distance, gap=guess.gap, word=guess.word)
            if guess is None:
                result["text"] = "還沒學過筆畫。選一個動作名稱，再按「教它這一筆」。"
            elif not guess.word:
                result["text"] = "筆形陌生或太像多個詞，暫不判定。"
            else:
                result["text"] = f"這一筆像「{guess.word}」。"
                imagined = m.imagine(self.active, [guess.word])
                if imagined is None:
                    result["text"] += "目前證據或可行空間不足，無法推演。"
                else:
                    keys, path = imagined
                    if all(
                        self.worlds[self.active].transition(x, k) == y
                        for x, k, y in zip(path[:-1], keys, path[1:], strict=True)
                    ):
                        result.update(keys=keys, path=path, simulator_checked=True)
                        result["text"] += f"在{NAMES[self.active]}會走到 {path[-1]}。僅推演，沒有移動。"
                    else:
                        m.live = None
                        m.trial_budget = 0
                        result["text"] += "模擬核對失敗，已撤回預測。"
        self.token = None
        self.dialogue.previous = None
        result["sha256"] = self.owner.current.digest
        return result

    def view(self) -> dict[str, Any]:
        a = self.mind
        # A read-only --ask or a different lesson can precede any training of the track.
        m = a.models.get(self.active) or Model(self.worlds[self.active].size)
        r = self.owner.current
        settled = []
        for key, rule in sorted(m.rules.items()):
            train, held = m.examples(key)
            settled.append(
                dict(
                    key=key,
                    rule=rule.describe(),
                    held=len(held),
                    train=len(train),
                    nodes=rule.nodes,
                    active=not m.doubts[key],
                )
            )
        rows = [row for row in a.history if row[1] == self.active]
        return dict(
            name=self.active,
            title=NAMES[self.active],
            tick=a.clock,
            position=a.starting_point(self.active),
            ready=a.ready(self.active),
            live=a.live == self.active,
            stats=asdict(a.stats),
            evidence_sha256=r.digest,
            generation=r.generation,
            reserved=r.reserved,
            entries=sum(len(c) for c in m.cells),
            memory_bytes=len(r.data),
            words=a.lexicon.words(),
            sentences=[s for s, _ in a.sentences],
            interpretations=len(a.grammar.models) if a.sentences else 0,
            signs={w: len(g) for w, g in a.signs.entries.items()},
            routines={
                w: dict(
                    world=NAMES[task.source],
                    steps=len(task.moves()),
                    receipt=task.receipt,
                    tick=task.end_tick,
                    path=task.path,
                )
                for w, task in a.routines.items()
            },
            trial_budget=a.trial_budget,
            rules=settled,
            withdrawals=m.withdrawals,
            history=rows[-12:],
            model=self.dialogue.classifier is not None,
            physical_authority=False,
            joules=None,
        )

    def experiment(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        fields = {"action", "op"}
        saved = self.mind.physics
        preview = None
        if op == "view":
            if set(request) != fields:
                raise ValueError("unexpected fields")
        else:
            fields.add("sha256")
            if request.get("sha256") != self.owner.current.digest:
                raise ValueError("stale experiment")
            if op == "predict" and saved and set(request) == fields | {"words"}:
                preview = saved.preview(request["words"])
            else:
                if op == "next" and set(request) == fields:
                    saved, steps = next_lesson(saved, self.seed)
                elif op == "check" and saved and set(request) == fields | {"words", "ticket", "setting"}:
                    saved = saved.test(request["words"], request["ticket"], request["setting"])
                    steps = STEPS
                else:
                    raise ValueError("unsupported experiment")
                self.revoked = True
                self.token = None
                self.dialogue.previous = None
                self.mind.clock += steps
                self.mind.physics = saved
                self.owner.publish(self.mind.clock, self.mind.pack())
                self.revoked = False
        return dict(
            physics=saved.details() if saved else {"stage": 0},
            preview=preview,
            sha256=self.owner.current.digest,
            physical_authority=False,
        )

    def apply(self, request: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.revoked:
                raise RuntimeError("failed transaction")
            action = request.get("action")
            answer = None
            if action == "home":
                self.circuit_offer = self.relay_plan = self.recall_plan = self.utter_plan = None
                return cross_exchange(self, request)
            self.cross_offer = None
            if action == "joint":
                self.relay_plan = self.recall_plan = self.utter_plan = None
                return circuit_exchange(self, request)
            self.circuit_offer = None
            if action == "relay":
                return relay_exchange(self, request)
            self.relay_plan = None
            if action == "recall":
                self.token = None
                self.utter_plan = None
                return recall_exchange(self, request)
            self.recall_plan = None
            if action == "utter":
                return utter_exchange(self, request)
            self.utter_plan = None
            if action == "inertial":
                return inlet_exchange(self, request)
            if action == "timing":
                return timing_exchange(self, request)
            if action == "chronicle":
                return chronicle_exchange(self, request)
            if action == "life":
                return life_exchange(self, request)
            if action == "diary":
                return diary_exchange(self, request)
            if action == "pattern":
                return pattern_exchange(self, request)
            if action in ("sensor", "samples"):
                return sensor_exchange(self, request)
            if action == "motion":
                return motion_exchange(self, request)
            if action == "workshop":
                return workshop_exchange(self, request)
            if action == "habitat":
                return forage_exchange(self, request)
            if action == "compare":
                return compare_exchange(self, request)
            if action == "sound":
                return sound_exchange(self, request)
            if action == "vision":
                return vision_exchange(self, request)
            if action == "retrace":
                return retrace_exchange(self, request)
            if action == "physics":
                return self.experiment(request)
            if action == "interview":
                if set(request) != {"action", "nouns", "joins"}:
                    raise ValueError("only the spelling and roles are needed")
                selected = choose_sentence(self.mind.grammar, request["nouns"], request["joins"])
                return dict(view=self.view(), interview=selected.summary(), answer=None)
            if action == "mesh":
                if set(request) != {"action", "line", "mode"}:
                    raise ValueError("inspection only")
                data = inspect_ink(request["line"], request["mode"])
                return dict(view=self.view(), mesh=data, answer=None)
            if action == "field":
                if set(request) != {"action", "lessons"}:
                    raise ValueError("only packaged naming trials allowed")
                return dict(view=self.view(), field=field_replay(request["lessons"]), answer=None)
            if action == "replay":
                return dict(view=self.view(), replay=self.replay(), answer=None)
            if action == "ground":
                if set(request) != {"action", "segment"}:
                    raise ValueError("only packaged observations allowed")
                self.body = demonstrate(request["segment"], native=True)
                return dict(view=self.view(), ground=self.body, answer=None)
            if action == "respond":
                if (
                    set(request) != {"action", "pair", "sha256"}
                    or request["sha256"] != self.owner.current.digest
                ):
                    raise ValueError("unchanged state and one supplied pair required")
                self.dialogue.previous = None
                self.token = None
                events, reference = paired_clips(request["pair"])
                listener = Listener(self, 1, choose=False)
                listener.feed(events[0])
                answer = listener.feed(events[1]) or dict(
                    kind="response",
                    text="兩段的判斷不一致或證據不足，沒有移動。",
                    keys=[],
                    path=[],
                    physical_authority=False,
                    moved=False,
                )
                answer["text"] += f"兩段的資料集標記為「{reference}」。"
            elif action == "devices":
                if (
                    set(request) != {"action", "kind", "ask"}
                    or request["kind"] not in ("paired", "altered", "symmetric")
                    or type(request["ask"]) is not bool
                ):
                    raise ValueError("invalid simulation")
                self.token = None
                self.dialogue.previous = None
                self.revoked = True
                answer = compare(self.owner, self.seed, request["kind"], request["ask"])
                self.revoked = False
            elif action == "stroke":
                if set(request) != {"action", "line", "teach", "sha256"}:
                    raise ValueError("invalid stroke fields")
                answer = self.stroke(request["line"], request["teach"], request["sha256"])
            elif action == "ask":
                answer = self.reply(request["text"])
            elif action == "cycle":
                if set(request) != {"action"}:
                    raise ValueError("only autonomous scheduling allowed")
                answer = self.cycle()
            elif action == "walk":
                if set(request) not in (
                    {"action", "trial", "label"},
                    {"action", "trial", "label", "sentence"},
                ):
                    raise ValueError("unexpected fields")
                answer = self.walk(request["trial"], request["label"], request.get("sentence", ""))
            elif action == "train":
                name = request["name"]
                if not isinstance(name, str) or type(request["reverse"]) is not bool:
                    raise ValueError("world")
                self.train(name, reverse=request["reverse"])
            elif action != "view":
                raise ValueError("unknown operation")
            return dict(view=self.view(), answer=answer)


def server(lab: Lab, port: int) -> ThreadingHTTPServer:
    nonce = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(8)

        def _host(self) -> bool:
            return self.headers.get_all("Host") in (
                [f"127.0.0.1:{app.server_port}"],
                [f"localhost:{app.server_port}"],
            )

        def _send(self, mime: str, data: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            camera = "(self)" if self.path == "/vision.html" else "()"
            mic = "(self)" if self.path == "/sound.html" else "()"
            self.send_header("Permissions-Policy", f"camera={camera}, microphone={mic}")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path not in MIME or not self._host():
                self.send_error(404)
                return
            doc = (STATIC / ("index.html" if self.path == "/" else self.path[1:])).read_bytes()
            self._send(MIME[self.path], doc.replace(b"__NONCE__", nonce.encode()))

        def do_POST(self) -> None:
            if (
                not self._host()
                or self.path not in ("/api", "/sound", "/samples", "/inertial")
                or self.headers.get_all("X-Lab") != [nonce]
                or self.headers.get_all("Content-Type") != ["application/json"]
                or self.headers.get("Transfer-Encoding") is not None
            ):
                self.send_error(403)
                return
            try:
                if len(self.headers.get_all("Content-Length", [])) != 1:
                    raise ValueError("ambiguous length")
                n = int(self.headers.get("Content-Length", "0"))
                voice = self.path == "/sound"
                samples = self.path == "/samples"
                inertial = self.path == "/inertial"
                if (
                    not 0
                    < n
                    <= (265216 if inertial else 327680 if samples else 193024 if voice else 4096)
                ):
                    raise ValueError("length")
                raw = self.rfile.read(n)
                if len(raw) != n:
                    raise ValueError("truncated request")
                value = json.loads(raw)
                if (
                    not isinstance(value, dict)
                    or voice != (value.get("action") == "sound")
                    or samples != (value.get("action") == "samples")
                    or inertial != (value.get("action") == "inertial")
                    or (
                        not voice
                        and not samples
                        and not inertial
                        and n > 2048
                        and value.get("action") not in ("stroke", "mesh", "vision", "retrace")
                    )
                ):
                    raise ValueError("object")
                with lab.lock:
                    if (
                        lab.monitor
                        and lab.monitor["active"]
                        and not (inertial and value.get("op") in ("open", "watch"))
                    ):
                        raise ValueError("read-only display during an active pipe")
                    response = lab.apply(value)
                self._send(
                    "application/json", json.dumps(response, ensure_ascii=False, allow_nan=False).encode()
                )
            except (KeyError, ValueError, TypeError, RecursionError):
                self.send_error(400)
            except (OSError, RuntimeError, ArithmeticError):
                self.send_error(503)

    app = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    app.daemon_threads = False
    return app


def default_store() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "tfcd" / "lab"


def launch_address(port: int, home: bool = False, listen: bool = False) -> str:
    return f"http://127.0.0.1:{port}/" + ("listen.html" if listen else "home.html" if home else "")


def show_local(port: int, home: bool = False, listen: bool = False) -> None:
    address = launch_address(port, home, listen)
    try:
        if os.environ.get("WSL_DISTRO_NAME") and shutil.which("explorer.exe"):
            subprocess.run(["explorer.exe", address], check=False, timeout=10, stdin=subprocess.DEVNULL)
        else:
            webbrowser.open(address)
    except (OSError, subprocess.SubprocessError, webbrowser.Error):
        print(f"請在瀏覽器開啟 {address}", file=sys.stderr)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, help="journal directory, separate defaults per input mode")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--world", choices=list(NAMES), default="track")
    mode.add_argument(
        "--pipe",
        choices=("jsonl", "packed", "edge"),
        help="read one foreground accelerometer stream on standard input",
    )
    mode.add_argument("--cycles", type=int, help="1 to 128 autonomous simulator sessions")
    mode.add_argument(
        "--learn",
        type=int,
        help="take up to 128 integrated learning steps, stopping after a transfer or a mismatch",
    )
    mode.add_argument("--forage", type=int, help="1 to 4096 simulated foraging or rest steps")
    mode.add_argument("--workshop", type=int, help="1 to 4096 simulated workshop decisions")
    mode.add_argument("--diary", type=int, help="take up to N steps on the public motion timeline")
    mode.add_argument(
        "--rehearse",
        nargs=2,
        metavar=("ROOM", "TEXT"),
        help="try a learned sequence in a simulator (dial, lights or tank), at most 24 known actions",
    )
    p.add_argument("--seed", type=int, default=200, choices=range(200, 220))
    p.add_argument("--model", type=Path, help="optional local, pinned Qwen GGUF")
    p.add_argument("--ask", action="append", default=[])
    p.add_argument(
        "--verify-question",
        action="append",
        default=[],
        help="check a material goal with up to eight live bench trials",
    )
    p.add_argument("--web", action="store_true")
    p.add_argument("--timing", action="store_true", help="opt into confirmation timing for --pipe")
    p.add_argument("--retain", action="store_true", help="opt into longer history for --pipe")
    p.add_argument("--practice", type=int, help="0 to 128 additional learning steps for --pipe")
    p.add_argument(
        "--interval", type=int, help="maximum 1 to 60 received seconds between commits for --pipe"
    )
    landing = p.add_mutually_exclusive_group()
    landing.add_argument(
        "--home", action="store_true", help="open the integrated learning page at startup"
    )
    landing.add_argument("--listen", action="store_true", help="open private sensor reception")
    landing.add_argument(
        "--example", action="store_true", help="open the separate public wearable example"
    )
    p.add_argument("--open", action="store_true", help="start the local web lab and open the browser")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if not 0 <= args.port <= 65535:
        p.error("port out of range")
    if args.cycles is not None and not 1 <= args.cycles <= 128:
        p.error("cycles must be between 1 and 128")
    if args.learn is not None and not 1 <= args.learn <= 128:
        p.error("learn must be between 1 and 128")
    streaming = args.listen or args.example or args.pipe is not None
    if args.pipe:
        if args.example or args.home or args.ask or args.verify_question:
            p.error("use --pipe alone, optionally with the sensor page")
        if args.practice is not None and not 0 <= args.practice <= 128:
            p.error("--practice must be between 0 and 128")
        if args.interval is not None and not 1 <= args.interval <= 60:
            p.error("--interval must be between 1 and 60")
        if args.pipe == "edge" and args.interval not in (None, 12):
            p.error("TFCDE001 batches require --interval 12")
    elif args.timing or args.retain or args.practice is not None or args.interval is not None:
        p.error("sensor options require --pipe")
    if (args.home or args.listen or args.example) and not (args.web or args.open):
        p.error("choose a start page with --web or --open")
    if args.example and args.store:
        p.error("the demonstration keeps its own separate journal")
    if args.forage is not None and not 1 <= args.forage <= 4096:
        p.error("forage steps must be between 1 and 4096")
    if args.workshop is not None and not 1 <= args.workshop <= 4096:
        p.error("workshop decisions must be between 1 and 4096")
    if args.diary is not None and not 1 <= args.diary <= 256:
        p.error("diary steps must be between 1 and 256")
    root = args.store or (
        default_store().with_name("example" if args.example else "inertial")
        if streaming
        else default_store()
    )
    if not root.exists():
        root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        initialize(root)
    with journal(root) as owner:
        lab = Lab(owner, args.seed, args.model)
        lab.example = args.example
        if args.pipe:
            from .monitor import start as start_pipe

            return start_pipe(
                lab,
                args.pipe,
                args.practice or 0,
                args.interval or 12,
                timing=args.timing,
                retain=args.retain,
                web=args.web,
                browser=args.open,
                port=args.port,
            )
        if args.learn:
            for _ in range(args.learn):
                outcome = lab.apply(dict(action="home", op="step", sha256=owner.current.digest))
                print(json.dumps(outcome, ensure_ascii=False), flush=True)
                if outcome["event"]["stop"]:
                    break
        elif args.rehearse:
            room, sentence = args.rehearse
            try:
                inquiry = lab.apply(
                    dict(
                        action="recall",
                        op="find",
                        room=room,
                        text=sentence,
                        avoid=None,
                        sha256=owner.current.digest,
                    )
                )
                print(
                    json.dumps({k: v for k, v in inquiry.items() if k != "token"}, ensure_ascii=False),
                    flush=True,
                )
                if "token" in inquiry:
                    performed = lab.apply(
                        dict(
                            action="recall",
                            op="accept",
                            token=inquiry["token"],
                            sha256=owner.current.digest,
                        )
                    )
                    print(json.dumps(performed, ensure_ascii=False), flush=True)
            except ValueError as e:
                p.error(str(e))
        elif args.diary:
            for _ in range(args.diary):
                if lab.mind.diary and (lab.mind.diary.pending or lab.mind.diary.cursor.finished):
                    break
                record = lab.apply(dict(action="diary", op="study", sha256=owner.current.digest))
                item = record["entry"] if record["new_question"] else None
                row = dict(
                    kind="diary",
                    elapsed=record["elapsed"],
                    lessons=record["lessons"],
                    entry=item["tick"] if item else None,
                    response=item["response"] if item else None,
                    sha256=record["sha256"],
                    physical_authority=False,
                )
                print(json.dumps(row, ensure_ascii=False), flush=True)
        elif args.workshop:
            for _ in range(args.workshop):
                event, oriented = workshop_step(lab)
                book = active_workshop(lab)
                row = dict(
                    kind="workshop",
                    event=event.kind if event else "learning",
                    oriented=oriented,
                    turn=book.turns,
                    completed=book.total,
                    text=describe_work(event, book) if event else "還在觀測移動方式。",
                    sha256=owner.current.digest,
                    physical_authority=False,
                )
                print(json.dumps(row, ensure_ascii=False), flush=True)
        elif args.forage:
            for _ in range(args.forage):
                record = lab.apply(dict(action="habitat", op="advance", sha256=owner.current.digest))
                print(json.dumps(record, ensure_ascii=False), flush=True)
        elif args.cycles:
            for _ in range(args.cycles):
                print(json.dumps(lab.cycle(), ensure_ascii=False), flush=True)
        elif (
            not args.verify_question
            and not args.home
            and not streaming
            and not (
                args.ask
                and all(
                    q.strip().startswith(
                        ("日誌", "感知", "順序", "研習", "句意", "回想", "主動感知", "自主")
                    )
                    for q in args.ask
                )
            )
        ):
            if args.world != "track" and not lab.mind.lexicon.words():
                lab.train("track")
            lab.train(args.world)
        for q in args.ask:
            print(json.dumps(lab.reply(q), ensure_ascii=False))
        for q in args.verify_question:
            answer = lab.apply(dict(action="workshop", op="ask", q=q))
            if not answer["can_verify"]:
                p.error("finish the current workshop order and ask about learned materials")
            confirmed = lab.apply(dict(action="workshop", op="verify", q=q, sha256=owner.current.digest))
            print(json.dumps(confirmed["answer"], ensure_ascii=False), flush=True)
        if args.web or args.open:
            with server(lab, args.port) as app:
                print(
                    "TFCD " + launch_address(app.server_port, args.home, streaming),
                    flush=True,
                )
                if args.open:
                    Thread(
                        target=show_local, args=(app.server_port, args.home, streaming), daemon=True
                    ).start()
                with contextlib.suppress(KeyboardInterrupt):
                    app.serve_forever(poll_interval=0.5)
        elif (
            not args.ask
            and not args.learn
            and not args.cycles
            and not args.forage
            and not args.workshop
            and not args.diary
            and not args.rehearse
            and not args.verify_question
        ):
            print(f"{NAMES[lab.active]} · 輸入「目標 3 2」、「如果 右 上」、「為什麼」或 quit")
            for line in sys.stdin:
                if line.strip() in ("離開", "quit"):
                    break
                if line.strip():
                    print(lab.reply(line)["text"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
