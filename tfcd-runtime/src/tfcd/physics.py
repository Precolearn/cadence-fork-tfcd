"""Durable experimental notebooks for the two simulated domains. Reload only observations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .measurement import Sample, lesson, probe, vocabulary
from .probes import CHALLENGE, CHECK, MENU, NOISE, PASSIVE, STEPS, TITLES, Meaning, Prediction, Reading
from .rig import WORDS, Pair

TESTS = ("same", "changed", "late")
MAX_TRIALS = 12


def _words(text: object) -> tuple[str, ...]:
    if not isinstance(text, str) or len(text) > 24:
        raise ValueError("select two different words")
    names = tuple("".join(text.split()))
    if len(names) != 2 or len(set(names)) != 2 or any(word not in WORDS for word in names):
        raise ValueError("unknown or repeated modifier")
    return names


def _gloss(word: str, item: Meaning | None) -> dict[str, Any]:
    if not item:
        return dict(word=word, axis=None, text=f"還不能確定「{word}」改變什麼。")
    a, b = TITLES[item.axis]
    amount = item.amount
    value = (
        f"{amount.mid:+.0f} 步" if item.axis == "lag" else f"原來的 {amount.lo:.3f} 至 {amount.hi:.3f} 倍"
    )
    effect = f"增加 {amount.mid:.0f} 步" if item.axis == "lag" else f"變成{value}"
    return dict(
        word=word,
        axis=item.axis,
        from_name=a,
        to_name=b,
        value=value,
        text=f"「{word}」使滑車的{a}{effect}。若類比成立，在電路上對應{b}。",
    )


def _receipt(names: tuple[str, ...], prediction: Prediction) -> str:
    record = ["".join(names), prediction.central, [[b.lo, b.hi] for b in prediction.bounds]]
    return hashlib.sha256(json.dumps(record, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Attempt:
    names: tuple[str, ...]
    setting: str
    observations: tuple[float, ...]

    def pack(self) -> list[Any]:
        return ["".join(self.names), self.setting, list(self.observations)]

    @classmethod
    def read(cls, raw: object) -> Attempt:
        if (
            not isinstance(raw, list)
            or len(raw) != 3
            or raw[1] not in TESTS
            or not isinstance(raw[2], list)
            or any(type(v) is not float for v in raw[2])
        ):
            raise ValueError("invalid recorded test")
        answer = Reading(CHALLENGE, tuple(raw[2]))
        return cls(_words(raw[0]), raw[1], answer.x)


@dataclass(frozen=True, slots=True)
class Notebook:
    seed: int
    samples: tuple[Sample, ...]
    trials: tuple[Attempt, ...] = ()

    def __post_init__(self) -> None:
        if (
            type(self.seed) is not int
            or not 0 <= self.seed < 2**32
            or len(self.samples) not in (1, 6)
            or len(self.trials) > MAX_TRIALS
            or (len(self.samples) == 1 and self.trials)
            or (len(self.samples) > 1 and any(v.selected is None for v in self.samples))
        ):
            raise ValueError("invalid notebook")

    @property
    def stage(self) -> int:
        return 3 if len(self.samples) > 1 else 2 if self.samples[0].extra else 1

    @property
    def steps(self) -> int:
        return STEPS * (sum(1 + int(v.extra is not None) for v in self.samples) + len(self.trials))

    def pack(self) -> dict[str, Any]:
        return dict(
            seed=self.seed,
            samples=[s.save() for s in self.samples],
            trials=[s.pack() for s in self.trials],
        )

    @classmethod
    def read(cls, raw: object, clock: int) -> Notebook:
        if (
            not isinstance(raw, dict)
            or set(raw) != {"seed", "samples", "trials"}
            or not isinstance(raw["samples"], list)
            or not isinstance(raw["trials"], list)
        ):
            raise ValueError("notebook structure")
        state = cls(
            raw["seed"],
            tuple(Sample.read(x) for x in raw["samples"]),
            tuple(Attempt.read(x) for x in raw["trials"]),
        )
        if state.steps > clock:
            raise ValueError("future observations")
        if state.trials:
            book = vocabulary(state.samples)
            if any(book.predict(attempt.names) is None for attempt in state.trials):
                raise ValueError("trial lacks a prior prediction")
        return state

    def explain(self, q: str) -> str:
        if self.stage != 3:
            return "還沒學完四個滑車詞。請打開「物理實驗」先做觀察和校準。"
        word = "".join(q[2:].strip().rstrip("？?").split())
        book = vocabulary(self.samples)
        if word in WORDS:
            return str(_gloss(word, book.meaning(word))["text"])
        if word == "上次" and self.trials:
            trial = self.trials[-1]
            review = self.report(trial)
            when = review["first_dispute"]
            message = (
                f"第 {when} 步超出預測範圍，我撤回了這次推測。" if when else "40 步都落在預測範圍內。"
            )
            return f"上次測了「{''.join(trial.names)}」。{message}"
        if len(word) == 2 and word[0] != word[1] and all(v in WORDS for v in word):
            predicted = book.predict(tuple(word))
            if predicted:
                band = predicted.bounds[-1]
                return f"假設接線相容，「{word}」第 40 步量到的電壓預計在 {band.lo - NOISE:.4f} 到 {band.hi + NOISE:.4f} V。這是含感測誤差的模擬預報。"
        return "請輸入「物理」加一個詞、兩個不同的詞，或「物理 上次」。詞有岫、汐、霖、鈴。"

    def prediction(self, names: tuple[str, ...]) -> Prediction:
        if self.stage != 3:
            raise ValueError("need both apparatuses")
        predicted = vocabulary(self.samples).predict(names)
        if not predicted:
            raise ValueError("unresolved analogy")
        return predicted

    def report(self, attempt: Attempt) -> dict[str, Any]:
        data = self.preview("".join(attempt.names))
        predicted = self.prediction(attempt.names)
        observation = attempt.observations
        data.update(
            setting=attempt.setting,
            observed=observation,
            early=predicted.first_dispute(observation[: CHECK + 1]),
            first_dispute=predicted.first_dispute(observation),
            rmse=(
                sum(
                    (a - b) ** 2
                    for a, b in zip(predicted.central[CHECK + 1 :], observation[CHECK + 1 :], strict=True)
                )
                / (STEPS - CHECK)
            )
            ** 0.5,
        )
        return data

    def preview(self, text: object) -> dict[str, Any]:
        names = _words(text)
        predicted = self.prediction(names)
        return dict(
            words="".join(names),
            ticket=_receipt(names, predicted),
            central=predicted.central,
            lower=[x.lo - NOISE for x in predicted.bounds],
            upper=[x.hi + NOISE for x in predicted.bounds],
            plan=CHALLENGE.drive,
            reference=CHALLENGE.known,
        )

    def details(self) -> dict[str, Any]:
        sample = self.samples[0]
        fit = sample.solve()
        result: dict[str, Any] = dict(
            stage=self.stage,
            delays=fit.delays,
            rates=[[a.lo, a.hi] for a in fit.rates],
            measured=sample.first.x,
            drive=sample.first.pattern.drive,
            calibrated=sample.extra.x if sample.extra else None,
            control=sample.extra.pattern.drive if sample.extra else None,
            reference=sample.extra.pattern.known if sample.extra else None,
            choice=sample.extra.pattern.name if sample.extra else None,
            options=len(MENU),
            parameters=fit.estimate.pack() if fit.estimate else None,
            recent=len(self.trials),
            steps=self.steps,
        )
        if self.stage == 3:
            book = vocabulary(self.samples)
            result.update(
                words=[_gloss(w, book.meaning(w)) for w in WORDS],
                circuit=book.new_device.estimate.pack() if book.new_device.estimate else None,
                last=self.report(self.trials[-1]) if self.trials else None,
            )
        return result

    def test(self, text: object, ticket: str, setting: str) -> Notebook:
        names = _words(text)
        before = self.prediction(names)
        if setting not in TESTS or ticket != _receipt(names, before):
            raise ValueError("missing forecast or unsupported test")
        device = Pair(self.seed).target(names, setting == "changed")
        record = device.observe(
            CHALLENGE,
            self.seed,
            100 + WORDS.index(names[0]) * 4 + WORDS.index(names[1]),
            disturb_after=CHECK if setting == "late" else None,
        )
        entry = Attempt(names, setting, record.x)
        return Notebook(self.seed, self.samples, (*self.trials[-(MAX_TRIALS - 1) :], entry))


def next_lesson(saved: Notebook | None, seed: int) -> tuple[Notebook, int]:
    pair = Pair(seed)
    if saved is None:
        return Notebook(seed, (Sample(pair.cart.observe(PASSIVE, seed, 0)),)), STEPS
    if saved.seed != seed:
        raise ValueError("different original device")
    if saved.stage == 1:
        measured = probe(pair.cart, seed, 0, "active", saved.samples[0].first)
        if measured.extra is None:
            raise ValueError("no usable design")
        return Notebook(seed, (measured,)), STEPS
    if saved.stage == 2:
        records = lesson(pair, "active", saved.samples[0])
        return Notebook(seed, records), 10 * STEPS
    raise ValueError("lessons already complete")
