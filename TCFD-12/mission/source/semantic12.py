"""Native six-way operator recognition on single Traditional Chinese clauses.

The caller owns clause/operand boundaries. No entities, quantities or operands
are predicted. Each row is an isolated supervised example. The character
vocabulary is built without labels, solely from the teaching corpus.
"""

import copy
import time
import unicodedata
from collections import Counter
from functools import lru_cache

import numpy as np

from cadence import Brain

OPS = ("ADD", "SUB", "MUL", "DIV", "MIN", "MAX")

# Balanced single-stage examples, grouped by lesson label in OPS order.
# A square stands for a value supplied elsewhere. No example is searched at runtime.
_EXAMPLES = (
    (
        "□和□相加",
        "把□加上□",
        "□再加□",
        "□加□是多少",
        "□與□的和",
        "原有□又得到□",
        "□再多□",
        "合併□和□",
        "將□與□加總",
        "再加入□",
        "增加□",
        "多了□",
        "再加進□",
        "合計□及□",
        "兩數□與□求和",
        "接著補上□",
        "再添□",
        "累加□",
        "把□算進去",
        "□加上去",
        "把□跟□合在一起",
        "□與□總共多少",
        "□和□一共有多少",
        "□ + □",
    ),
    (
        "□減去□",
        "從□扣除□",
        "□扣掉□",
        "□減□是多少",
        "□與□的差",
        "原有□用掉□",
        "□少了□",
        "從□拿走□",
        "把□減掉□",
        "再扣□",
        "減少□",
        "損失□",
        "再減去□",
        "扣下□",
        "兩數□與□相減",
        "接著取走□",
        "再扣掉□",
        "刪去□",
        "把□去掉",
        "還要減□",
        "從□中移除□",
        "□用去□還剩多少",
        "原本□花掉□還有多少",
        "□ - □",
    ),
    (
        "□和□相乘",
        "把□乘上□",
        "□乘以□",
        "□乘□是多少",
        "□與□的積",
        "有□組每組□",
        "□的□倍",
        "將□放大□倍",
        "□份各有□",
        "再乘□",
        "乘上□",
        "擴大□倍",
        "再乘以□",
        "每份□有□份",
        "兩數□與□求積",
        "接著乘□",
        "再放大□倍",
        "乘法因數為□",
        "把結果變成□倍",
        "□倍的量",
        "將□和□做乘法",
        "□個每個□共多少",
        "□ × □",
        "□ * □",
    ),
    (
        "□除以□",
        "把□除以□",
        "□平分成□份",
        "□除□是多少",
        "□與□的商",
        "有□均分給□人",
        "□分成相等的□份",
        "將□平均分為□份",
        "□由□人平分",
        "再除□",
        "除以□",
        "均攤給□人",
        "再除以□",
        "平分成□份",
        "兩數□與□求商",
        "接著除以□",
        "平均分給□人",
        "分給□人各得多少",
        "把結果等分為□份",
        "□人均分",
        "將□按□等分",
        "□分作□份每份多少",
        "□ ÷ □",
        "□ / □",
    ),
    (
        "□和□取較小值",
        "把□與□比較取低",
        "□和□選小的",
        "□或□哪個小",
        "□與□的最小值",
        "在□和□中挑小的",
        "□和□較低者",
        "選□與□中的較小者",
        "□與□取小",
        "再與□取較小",
        "取較小的□",
        "以□為上限",
        "最多只能是□",
        "不得超過□",
        "兩數□與□擇小",
        "接著跟□選比較低的",
        "挑較少的數與□相比",
        "封頂□",
        "把結果限制在□以下",
        "上限設為□",
        "□與□的最低數",
        "在□跟□中選少的",
        "和□相比保留較低值",
        "最高不超出□",
    ),
    (
        "□和□取較大值",
        "把□與□比較取高",
        "□和□選大的",
        "□或□哪個大",
        "□與□的最大值",
        "在□和□中挑大的",
        "□和□較高者",
        "選□與□中的較大者",
        "□與□取大",
        "再與□取較大",
        "取較大的□",
        "以□為下限",
        "最少也要有□",
        "不得低於□",
        "兩數□與□擇大",
        "接著跟□選比較高的",
        "挑較多的數與□相比",
        "保底□",
        "把結果提高到□以上",
        "下限設為□",
        "□與□的最高數",
        "在□跟□中選多的",
        "和□相比保留較高值",
        "最低不得少於□",
    ),
)


def _ngrams(text: str) -> set[str]:
    """Unicode unigrams and adjacent pairs. Never join across operands."""
    if type(text) is not str or len(text) > 1024:
        raise ValueError("expected one short clause")
    grams: set[str] = set()
    last = ""
    for char in unicodedata.normalize("NFKC", text).casefold():
        if char != "□" and unicodedata.category(char)[0] in "LPS":
            grams.add(char)
            if last:
                grams.add(last + char)
            last = char
        else:
            last = ""
    return grams


_TRAIN = tuple((s, i) for i, group in enumerate(_EXAMPLES) for s in group)
_COUNTS = Counter(g for s, _ in _TRAIN for g in _ngrams(s))
_VOCAB = {
    g: i for i, g in enumerate(sorted(g for g, n in _COUNTS.items() if n >= 2 or len(g) == 1))
}


def _encode(text: str) -> np.ndarray:
    row = np.zeros(len(_VOCAB))
    for gram in _ngrams(text):
        if gram in _VOCAB:
            row[_VOCAB[gram]] = 1
    return row


@lru_cache(maxsize=4)
def _trained(seed: int, mode: str) -> tuple[Brain, int, float]:
    started = time.perf_counter()
    brain = Brain.compose(inputs=len(_VOCAB), actions=len(OPS), modules=(24,), seed=seed)
    labels = np.array([i for _, i in _TRAIN])
    if mode == "shuffled":
        labels = np.random.default_rng([seed, 12]).permutation(labels)
    x = np.stack([_encode(text) for text, _ in _TRAIN])
    lessons = 0 if mode == "untrained" else 64
    for _ in range(lessons):
        brain.lesson(x, labels)
    return brain, lessons, time.perf_counter() - started


def _read(brain: Brain, text: str) -> tuple[str, float]:
    x = _encode(text)
    if not x.any():
        return "", 0.0
    phase = brain.imagine([x[None]])[0]
    if not np.all(phase.qualified):
        return "", 0.0
    out = phase.state.activation[0, brain.motor_index]
    best = int(np.argmax(out))
    return OPS[best], float(out[best] - np.partition(out, -2)[-2])


class Semantic:
    """Read the selected motor and its raw gap to the runner-up, not a probability."""

    training_size = len(_TRAIN)

    def __init__(self, seed: int = 21) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("invalid seed")
        self.seed = seed
        trained, self.lessons, self.train_seconds = _trained(seed, "trained")
        self.brain = copy.deepcopy(trained)

    def raw(self, text: str) -> tuple[str, float]:
        return _read(self.brain, text)

    def choose(self, text: str) -> str:
        return self.raw(text)[0]

    def predict_shuffled(self, text: str) -> str:
        return _read(_trained(self.seed, "shuffled")[0], text)[0]

    def predict_untrained(self, text: str) -> str:
        return _read(_trained(self.seed, "untrained")[0], text)[0]
