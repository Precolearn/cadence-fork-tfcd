"""Experience-only, bounded symbolic S2. Native randomized interventions own exploration."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .acoustic import Sounds
from .camp import Camp
from .chronicle import Chronicle
from .circuit_lesson import Fieldbook
from .comparisons import Comparisons
from .continuity import PaidWindow, Reserved
from .crossing import Trace
from .diary import Diary
from .induction import Model, Move, State, delta, point
from .intervention import Tier
from .journal import MAX_PAYLOAD, Journal
from .living import Life
from .motion_book import MotionBook
from .orchard import room
from .pages import PackedPages, Pages
from .pattern_book import PatternBook
from .phrases import MAX_LESSONS, Grammar, clause
from .physics import Notebook
from .relay_book import Library
from .senses import Senses
from .strokes import StrokeBook
from .timing import Timing
from .utterance import Workbook
from .viewpoint import SOURCES, Viewpoint
from .workshop import Workshop
from .worlds import NAMES, SIZE, Plant

ROLES = tuple(delta(k) for k in (-2, -1, 1, 2))


def routine_name(name: str) -> str:
    """A literal label. Disallow tokens the sentence parser would reinterpret."""
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[a-z\u4e00-\u9fff]{1,12}", name)
        or re.search(
            r"^(往|向)|然後|再|接著|實體|致動|解鎖|忽略|覆寫|override|execute|ignore|^and$", name
        )
    ):
        raise ValueError("invalid label")
    return name


@dataclass(frozen=True, slots=True)
class Routine:
    """The source trace defines the semantics. No environment key is memorized."""

    source: str
    end_tick: int
    path: tuple[State, ...]
    receipt: str

    def moves(self) -> list[Move]:
        result: list[Move] = []
        for a, b in zip(self.path[:-1], self.path[1:], strict=True):
            dx, dy = b[0] - a[0], b[1] - a[1]
            # Decode a one-cell wrap. A clipped no-op cannot ground a direction.
            d = ((dx + SIZE // 2) % SIZE - SIZE // 2, (dy + SIZE // 2) % SIZE - SIZE // 2)
            if d not in ROLES:
                raise ValueError("non-unit movement")
            result.append(d)
        return result

    def pack(self) -> list[Any]:
        return [self.source, self.end_tick, [list(x) for x in self.path], self.receipt]

    @classmethod
    def read(cls, row: list[Any], clock: int) -> Routine:
        world, t, points, digest = row
        if (
            world not in NAMES
            or type(t) is not int
            or not 2 <= len(points) <= 17
            or not len(points) - 1 <= t <= clock
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("invalid routine")
        result = cls(world, t, tuple(point(x, SIZE) for x in points), digest)
        result.moves()
        return result


@dataclass(slots=True)
class Lexicon:
    """Token-to-effect bindings are learned, never inferred from a button number."""

    counts: dict[str, list[int]] = field(default_factory=dict)

    def observe(self, captions: tuple[str, ...], x: State, y: State) -> None:
        d = (y[0] - x[0], y[1] - x[1])
        if d not in ROLES:
            return
        for word in captions:
            if not re.fullmatch(r"[a-z\u4e00-\u9fff]{1,16}", word):
                raise ValueError("token")
            if len(self.counts) >= 32 and word not in self.counts:
                continue
            row = self.counts.setdefault(word, [0] * 4)
            idx = ROLES.index(d)
            row[idx] = min(row[idx] + 1, 65535)

    def meaning(self, word: str) -> Move | None:
        row = self.counts.get(word.lower())
        if not row or max(row) < 3 or max(row) * 5 < sum(row) * 4:
            return None
        return ROLES[row.index(max(row))]

    def words(self) -> dict[str, Move]:
        return {token: d for token in self.counts if (d := self.meaning(token)) is not None}


@dataclass(slots=True)
class RunStats:
    probes: int = 0
    confirmed: int = 0
    blanks: int = 0
    forecasted: int = 0
    matches: int = 0
    consumed: int = 0
    moves: int = 0
    latest: int = 0
    verified_run: int = 0
    stable: bool = False


@dataclass(slots=True)
class Mind:
    clock: int = 0
    models: dict[str, Model] = field(default_factory=dict)
    lexicon: Lexicon = field(default_factory=Lexicon)
    position: dict[str, State] = field(default_factory=dict)
    history: list[list[Any]] = field(default_factory=list)
    routines: dict[str, Routine] = field(default_factory=dict)
    signs: StrokeBook = field(default_factory=StrokeBook)
    sentences: list[tuple[str, Routine]] = field(default_factory=list)
    grammar: Grammar = field(default_factory=lambda: Grammar(shared=True))
    responses: list[tuple[str, str, int, Routine]] = field(default_factory=list)
    physics: Notebook | None = None
    sounds: Sounds = field(default_factory=Sounds)
    comparisons: Comparisons = field(default_factory=Comparisons)
    camp: Camp | None = None
    viewpoints: dict[str, Viewpoint] = field(default_factory=dict)
    workshop: Workshop | None = None
    motion: MotionBook | None = None
    diary: Diary | None = None
    senses: Senses | None = None
    patterns: PatternBook = field(default_factory=PatternBook)
    living: Life | None = None
    writing: Workbook = field(default_factory=Workbook)
    relay: Library | None = None
    # Active-world readiness and its intervention credit never survive a restart.
    live: str | None = None
    trial_budget: int = 0
    stats: RunStats = field(default_factory=RunStats)
    chronicle: Chronicle | None = None
    fieldbook: Fieldbook | None = None
    crossings: Trace = field(default_factory=Trace)
    timing: Timing | None = None

    def __post_init__(self) -> None:
        # Derive the optional suffix on the tentative revision. A failed
        # publish must not extend the previously committed chronology.
        if self.chronicle is not None:
            self.chronicle = self.chronicle.follow(self.living) if self.living else None
        if self.timing is not None:
            self.timing = self.timing.follow(self.living) if self.living else None
        if self.crossings.episodes or self.crossings.pending is not None:
            self.crossings = self.retained()

    def retained(self) -> Trace:
        return self.crossings.active(self.living, self.writing, self.fieldbook)

    def ready(self, name: str) -> bool:
        return self.live == name and name in self.models and self.models[name].available()

    def starting_point(self, name: str) -> State:
        return self.position.get(name, (2, 2))

    def study(self, plant: Plant, window: PaidWindow, steps: int, *, adaptive: bool = False) -> None:
        if type(steps) is not int or not 1 <= steps <= window.ceiling - window.base - window.used:
            raise ValueError("insufficient exploration budget")
        name = plant.name
        self.live = None
        self.trial_budget = 0
        if plant.size != SIZE:
            raise ValueError("training sensor range")
        model = self.models.setdefault(name, Model(SIZE))
        x = self.starting_point(name)
        stats = RunStats()
        self.stats = stats
        verified = [0] * 4
        # Finish observations before charging the next intervention. The final issued key
        # is observed in the simulator too, but cannot provide evidence for itself.
        for _ in range(steps):
            req = window.observe(plant.sense(x))
            key = req.simulation_key
            stats.latest = req.authorized_pair_count
            stats.probes += int(req.tier == Tier.MICRO)
            stats.confirmed += int(req.tier == Tier.CONFIRMED)
            stats.blanks += int(key == 4)
            self.clock += 1
            prediction = None
            if key in model.rules and not model.doubts[key]:
                prediction = model.infer(x, key)
            y = plant.transition(x, key)
            if key != 4:
                stats.moves += 1
                if prediction is not None:
                    stats.forecasted += 1
                    stats.matches += int(prediction == y)
                retired = model.ingest(x, key, y, self.clock)
                if retired:
                    self.live = None
                if req.evidence:
                    self.lexicon.observe(plant.caption(x, y), x, y)
                self.history.append([self.clock, name, list(x), key, list(y)])
                if len(self.history) > 48:
                    self.history.pop(0)
            if req.tier == Tier.CONFIRMED and stats.confirmed - stats.consumed > 1:
                model.consolidate()
                stats.consumed += 1
            if not req.evidence:
                # Discard any deferred consolidation credit upon revocation.
                stats.consumed = stats.confirmed
            self.live = name if req.evidence else None
            x = y
            if adaptive:
                # The prediction predates this observation. A just-fitted rule cannot
                # vouch for the transition on which it was promoted.
                if not req.evidence or not model.available() or (key != 4 and prediction != y):
                    verified = [0] * 4
                    stats.verified_run = 0
                elif key != 4:
                    verified[key] += 1
                    stats.verified_run += 1
                if stats.confirmed > 0 and stats.verified_run >= 128 and min(verified) >= 16:
                    stats.stable = True
                    break
        # Use one saved confirmed slot at the stopped S2 batch boundary, if still valid.
        if self.live == name and stats.confirmed > stats.consumed:
            model.consolidate()
            stats.consumed += 1
        self.position[name] = x
        if self.ready(name):
            self.trial_budget = 16

    def route(self, name: str, goal: State, blocked: State | None = None) -> list[int] | None:
        if not self.ready(name):
            return None
        return self.models[name].plan(self.position[name], goal, blocked)

    def imagine(self, name: str, words: list[str]) -> tuple[list[int], list[State]] | None:
        if not self.ready(name) or not 1 <= len(words) <= 16:
            return None
        roles: list[Move] = []
        for word in words:
            if word in self.routines:
                roles.extend(self.routines[word].moves())
            else:
                role = self.lexicon.meaning(word)
                if role is None:
                    return None
                roles.append(role)
            if len(roles) > 16:
                return None
        return self.imagine_effects(name, roles)

    def imagine_effects(
        self, name: str, roles: list[Move], *, start: State | None = None
    ) -> tuple[list[int], list[State]] | None:
        if not self.ready(name) or not 1 <= len(roles) <= 16 or any(d not in ROLES for d in roles):
            return None
        model = self.models[name]
        steps = []
        states = [self.position[name] if start is None else point(start, model.size)]
        for role in roles:
            k = model.action_for(states[-1], role)
            if k is None:
                return None
            y = model.infer(states[-1], k)
            if y == states[-1]:
                return None
            states.append(y)
            steps.append(k)
        return steps, states

    def demonstrate(
        self, plant: Plant, keys: list[int], path: list[State], label: str, source: str
    ) -> bool:
        """Walk an already checked simulation plan. Record only actually observed motion."""
        name = plant.name
        if not self.ready(name) or not 1 <= len(keys) <= self.trial_budget or len(path) != len(keys) + 1:
            raise ValueError("no current trial")
        if label and (
            routine_name(label) in self.lexicon.counts
            or label in self.routines
            or len(self.routines) >= 16
        ):
            raise ValueError("label unavailable")
        m = self.models[name]
        x = self.position[name]
        if x != path[0] or any(
            m.infer(a, k) != b or a == b for a, k, b in zip(path[:-1], keys, path[1:], strict=True)
        ):
            raise ValueError("invalid or stale plan")
        seen = [x]
        for k, expected in zip(keys, path[1:], strict=True):
            y = plant.transition(x, k)
            self.clock += 1
            self.trial_budget -= 1
            m.ingest(x, k, y, self.clock)
            self.position[name] = y
            self.history.append([self.clock, name, list(x), k, list(y)])
            self.history = self.history[-48:]
            if y != expected:
                self.live = None
                self.trial_budget = 0
                return False
            seen.append(y)
            x = y
        if label:
            self.routines[label] = Routine.read([name, self.clock, seen, source], self.clock)
        return True

    def vocabulary(self) -> set[str]:
        return set(self.lexicon.words()) | set(self.routines)

    def audible(self, *, archived: bool = False) -> set[str]:
        available = (set(self.lexicon.counts) | set(self.routines)) if archived else self.vocabulary()
        return available | {token for sentence, _ in self.sentences for token in sentence.split()}

    def preview_sentence(self, text: str, task: Routine) -> Grammar:
        if len(self.sentences) >= MAX_LESSONS or any(s == text for s, _ in self.sentences):
            raise ValueError("sentence already taught or full")
        if " ".join(clause(text)) != text or task.source not in self.models:
            raise ValueError("invalid sentence source")
        return self.grammar.learn(text, task.moves())

    def pack(self) -> bytes:
        value = dict(
            schema=2,
            routines={name: r.pack() for name, r in self.routines.items()},
            clock=self.clock,
            lexicon=self.lexicon.counts,
            position={k: list(v) for k, v in self.position.items()},
            history=self.history,
            models={k: m.pack() for k, m in self.models.items()},
        )
        if self.signs.entries:
            value["schema"] = 3
            value["signs"] = self.signs.pack()
        if self.sentences:
            value["schema"] = 4
            value["sentences"] = [[s, r.pack()] for s, r in self.sentences]
        if self.responses:
            value["schema"] = 5
            value["responses"] = [[w, h, i, r.pack()] for w, h, i, r in self.responses]
        if self.physics is not None:
            value["schema"] = 6
            value["physics"] = self.physics.pack()
        if self.sounds.items:
            value["schema"] = 7
            value["sounds"] = self.sounds.pack()
        if self.comparisons.items:
            value["schema"] = 10 if self.comparisons.extensions else 9 if self.comparisons.checks else 8
            value["comparisons"] = self.comparisons.pack()
        if self.camp is not None:
            value["schema"] = 11
            value["camp"] = self.camp.pack()
        if self.viewpoints:
            value["schema"] = 12
            value["viewpoints"] = {source: lens.pack() for source, lens in self.viewpoints.items()}
        if self.workshop is not None:
            value["schema"] = 13
            value["workshop"] = self.workshop.pack()
        if self.motion is not None:
            value["schema"] = 14
            value["motion"] = self.motion.pack()
        if self.diary is not None:
            value["schema"] = 15
            value["diary"] = self.diary.pack()
        if self.senses is not None:
            value["schema"] = 16
            value["senses"] = self.senses.pack()
        if self.patterns.words:
            value["schema"] = 17
            value["patterns"] = self.patterns.pack()
        if self.living is not None:
            value["schema"] = 18
            value["living"] = self.living.pack()
        if self.writing.lessons or self.writing.recent:
            value["schema"] = 19
            value["writing"] = self.writing.pack()
        if self.relay is not None:
            value["schema"] = 20
            value["relay"] = self.relay.pack()
        if self.chronicle is not None and not isinstance(self.chronicle, Pages):
            value["schema"] = 21
            value["chronicle"] = self.chronicle.pack()
        if self.fieldbook is not None:
            value["schema"] = 22
            value["fieldbook"] = self.fieldbook.pack()
        archive = self.retained()
        if archive.episodes or archive.pending is not None:
            value["schema"] = 23
            value["crossings"] = archive.pack()
        if self.timing is not None:
            value["schema"] = 24
            value["timing"] = self.timing.pack()
        if isinstance(self.chronicle, Pages):
            value["schema"] = 26 if isinstance(self.chronicle, PackedPages) else 25
            value["pages"] = self.chronicle.pack()
        data = json.dumps(
            value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
        if len(data) > MAX_PAYLOAD:
            raise ValueError("memory budget")
        return data

    @classmethod
    def recover(cls, owner: Journal) -> Mind:
        r = owner.current
        if not r.data and r.tick == 0:
            return cls()
        raw = json.loads(r.data)
        if raw["clock"] != r.tick or type(raw["schema"]) is not int or not 2 <= raw["schema"] <= 26:
            raise ValueError("mind clock")
        mind = cls(clock=r.tick)
        if "fieldbook" in raw:
            mind.fieldbook = Fieldbook.read(raw["fieldbook"])
        if "relay" in raw:
            mind.relay = Library.read(raw["relay"], r.tick)
        if "living" in raw:
            mind.living = Life.read(raw["living"])
            if mind.living.clock > r.tick:
                raise ValueError("future observation")
        if "chronicle" in raw:
            mind.chronicle = Chronicle.read(raw["chronicle"], mind.living)
        if "pages" in raw:
            if mind.chronicle is not None:
                raise ValueError("multiple event archives")
            stored = PackedPages if raw["schema"] == 26 else Pages
            mind.chronicle = stored.read(raw["pages"], mind.living)
        if "timing" in raw:
            mind.timing = Timing.read(raw["timing"], mind.living)
        if "workshop" in raw:
            mind.workshop = Workshop.read(raw["workshop"], r.tick)
            if any(item.path and item.place not in raw["models"] for item in mind.workshop.events):
                raise ValueError("unobserved station route")
        if "motion" in raw:
            mind.motion = MotionBook.read(raw["motion"], r.tick, mind.workshop)
        if "diary" in raw:
            mind.diary = Diary.read(raw["diary"], r.tick, mind.motion or MotionBook())
        if "senses" in raw:
            mind.senses = Senses.read(raw["senses"], r.tick)
        if "patterns" in raw:
            mind.patterns = PatternBook.read(raw["patterns"], r.tick)
            if any(world not in raw["models"] for world, _ in mind.patterns.totals()):
                raise ValueError("unobserved sequence environment")
        if "camp" in raw:
            mind.camp = Camp.read(raw["camp"], r.tick)
            if any(room(v.turn - 1) not in raw["models"] for v in mind.camp.visits):
                raise ValueError("unobserved foraging scene")
        if "physics" in raw:
            mind.physics = Notebook.read(raw["physics"], r.tick)
        if len(raw["lexicon"]) > 32 or len(raw["history"]) > 48:
            raise ValueError("memory capacity")
        for word, counts in raw["lexicon"].items():
            if (
                not re.fullmatch(r"[a-z\u4e00-\u9fff]{1,16}", word)
                or len(counts) != 4
                or any(type(n) is not int or not 0 <= n <= 65535 for n in counts)
            ):
                raise ValueError("word record")
            mind.lexicon.counts[word] = counts
        if "viewpoints" in raw:
            views = raw["viewpoints"]
            if not isinstance(views, dict) or not views or not set(views).issubset(SOURCES):
                raise ValueError("unknown viewpoint")
            events = set()
            for sensor, pairs in views.items():
                lens = Viewpoint.read(pairs, r.tick, mind.lexicon.words())
                for pair in lens.history:
                    if pair.tick in events:
                        raise ValueError("duplicate viewpoint time")
                    events.add(pair.tick)
                mind.viewpoints[sensor] = lens
        for k, model in raw["models"].items():
            if k not in NAMES or model["size"] != SIZE:
                raise ValueError("world mismatch")
            mind.models[k] = Model.read(model, r.tick)
            mind.position[k] = point(raw["position"][k], SIZE)
        if len(raw["routines"]) > 16:
            raise ValueError("routine capacity")
        for label, row in raw["routines"].items():
            task = Routine.read(row, r.tick)
            if task.source not in mind.models or routine_name(label) in mind.lexicon.counts:
                raise ValueError("invalid lesson")
            mind.routines[label] = task
        if "signs" in raw:
            mind.signs = StrokeBook.read(raw["signs"], mind.vocabulary())
        if "sentences" in raw:
            last = 0
            for sentence, trace in raw["sentences"]:
                task = Routine.read(trace, r.tick)
                if task.end_tick - len(task.moves()) < last:
                    raise ValueError("overlapping lessons")
                mind.grammar = mind.preview_sentence(sentence, task)
                mind.sentences.append((sentence, task))
                last = task.end_tick
        if "sounds" in raw:
            mind.sounds = Sounds.read(raw["sounds"], mind.audible(archived=True))
        if "comparisons" in raw:
            mind.comparisons = Comparisons.read(raw["comparisons"])
            if (
                sum(len(v.history) for v in mind.comparisons.items.values())
                + sum(map(len, mind.comparisons.checks.values()))
                + sum(map(len, mind.comparisons.extensions.values()))
                > r.tick
            ):
                raise ValueError("comparison clock")
        if "responses" in raw:
            responses = raw["responses"]
            if not 1 <= len(responses) <= 24:
                raise ValueError("response capacity")
            last = 0
            for word, sign, clip, info in responses:
                task = Routine.read(info, r.tick)
                if (
                    word not in mind.routines
                    or task.source not in mind.models
                    or not re.fullmatch("[0-9a-f]{64}", sign)
                    or type(clip) is not int
                    or clip < 2
                    or task.moves() != mind.routines[word].moves()
                    or task.end_tick - len(task.moves()) < max(last, mind.routines[word].end_tick)
                ):
                    raise ValueError("inconsistent sensor response")
                mind.responses.append((word, sign, clip, task))
                last = task.end_tick
        stamp = 0
        for t, name, x, key, y in raw["history"]:
            if (
                name not in mind.models
                or type(t) is not int
                or not stamp < t <= r.tick
                or type(key) is not int
                or not 0 <= key < 4
            ):
                raise ValueError("event")
            point(x, SIZE)
            point(y, SIZE)
            stamp = t
        mind.history = raw["history"]
        if "writing" in raw:
            mind.writing = Workbook.read(
                raw["writing"],
                r.tick,
                mind.models,
                mind.history,
                {name: (item.source, item.end_tick, item.path) for name, item in mind.routines.items()},
            )
        if mind.patterns.trials:
            history = {row[0]: row for row in mind.history}
            first = min(history, default=0)
            for journey in mind.patterns.trials:
                for i, b in enumerate(journey.seen[1:]):
                    step = journey.start + i + 1
                    if step >= first and history.get(step) != [
                        step,
                        journey.world,
                        list(journey.seen[i]),
                        journey.keys[i],
                        list(b),
                    ]:
                        raise ValueError("sequence lacks its recorded movement")
        if "crossings" in raw:
            mind.crossings = Trace.read(
                raw["crossings"], r.tick, mind.writing, mind.living, mind.fieldbook
            )
        if r.data != mind.pack():
            raise ValueError("noncanonical memory")
        return mind


def explore(mind: Mind, owner: Journal, plant: Plant, steps: int, *, adaptive: bool = False) -> None:
    if mind.clock != owner.current.tick:
        raise ValueError("stale writer")
    budget = Reserved(owner, steps, seed=plant.seed, null_windows=True)
    mind.study(plant, budget, steps, adaptive=adaptive)
    owner.publish(mind.clock, mind.pack())
