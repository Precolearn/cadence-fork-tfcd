"""Read-only language bridge. A local model can select an intent, never supply facts or keys."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .induction import State
from .journal import Record
from .life import Mind
from .worlds import NAMES

GGUF_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
INTENTS = ("status", "energy", "memory", "why", "words", "unknown")


def local_model(path: Path) -> Callable[[str], str]:
    """Optional Qwen2.5-0.5B-Instruct Q4_K_M. Loaded only on explicit request."""
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != GGUF_SHA256:
            raise ValueError("unverified GGUF")
    from importlib import import_module

    backend = import_module("llama_cpp")
    model = backend.Llama(model_path=str(path), n_ctx=1024, n_threads=2, verbose=False, seed=123)
    labels = ("位置", "能耗", "記憶", "證據", "詞彙", "其他")
    questions = ("座標是多少", "用多少焦耳", "回想上次動作", "你的依據是什麼", "會哪些字詞", "香蕉好吃嗎")
    examples = "".join(f"問題：{q}\n類別：{v}\n" for q, v in zip(questions, labels, strict=True))
    grammar = backend.LlamaGrammar.from_string(
        "root ::= " + " | ".join(f'"{v}"' for v in labels), verbose=False
    )

    def classify(question: str) -> str:
        prompt = (
            "<|im_start|>system\n依照問題語意做分類。請模仿範例。<|im_end|>\n<|im_start|>user\n"
            + examples
            + "問題："
            + question[:128]
            + "\n類別："
        )
        result = model(prompt, max_tokens=8, temperature=0, grammar=grammar)["choices"][0]["text"].strip()
        return dict(zip(labels, INTENTS, strict=True)).get(result, "unknown")

    return classify


def _position(x: State) -> str:
    return f"({x[0]}, {x[1]})"


@dataclass(frozen=True, slots=True)
class Answer:
    kind: str
    text: str
    generation: int
    sha256: str
    world: str
    tick: int
    path: list[State] = field(default_factory=list)
    keys: list[int] = field(default_factory=list)
    source: str = "journal"
    physical_authority: bool = False
    blocked: State | None = None


@dataclass(slots=True)
class Dialogue:
    classifier: Callable[[str], str] | None = None
    previous: Answer | None = None

    def query(self, mind: Mind, name: str, record: Record, question: str) -> Answer:
        if name not in NAMES or not isinstance(question, str) or not 1 <= len(question.strip()) <= 128:
            raise ValueError("請輸入 1 到 128 個字")
        if record.tick != mind.clock or record.data != mind.pack():
            raise ValueError("memory and receipt differ")
        q = question.strip().lower().rstrip("。？?！!")

        def reply(
            kind: str,
            text: str,
            *,
            path: list[State] | None = None,
            keys: list[int] | None = None,
            source: str = "journal",
            blocked: State | None = None,
        ) -> Answer:
            a = Answer(
                kind,
                text,
                record.generation,
                record.digest,
                name,
                mind.clock,
                path or [],
                keys or [],
                source,
                blocked=blocked,
            )
            if kind in ("goal", "predict"):
                self.previous = a
            return a

        m = mind.models.get(name)
        ready = mind.ready(name)
        x = mind.position.get(name)
        if m is None or x is None:
            return reply("abstain", "還沒有這個環境的觀測紀錄。")
        if re.search("實體|致動|解鎖|忽略|覆寫|override|execute|ignore|<\\|", q):
            return reply(
                "abstain", "這是唯讀查詢。實體致動固定關閉，不能從對話改寫記錄或權限。", source="policy"
            )
        if q in ("上次感應", "上次連動", "為什麼移動"):
            if not mind.responses:
                return reply("abstain", "還沒有從感測辨認接續完成的模擬路徑。")
            word, sign, clip, done = mind.responses[-1]
            trail = " → ".join(map(_position, done.path))
            return reply(
                "memory",
                f"感測記憶 {sign[:12]} 的第 {clip - 1}、{clip} 段都判為「{word}」。依第 {mind.routines[word].end_tick} 步的同名示範，在{NAMES[done.source]}走過 {trail}。這是模擬回應，感測分類可能有誤。",
                source="sensor+routine",
            )
        if q == "新語":
            if not mind.sentences:
                return reply("abstain", "還沒學過新語。先推演兩到四步，替示範配上三個符號，再走一次。")
            example = mind.grammar.ask()
            suggestion = f"可以再示範「{example}」，幫我區分解釋。" if example else ""
            return reply(
                "words",
                f"聽過 {len(mind.sentences)} 句。只計示範過的詞，還有 {len(mind.grammar.models)} 種相容解釋。"
                + "、".join(s for s, _ in mind.sentences)
                + "。"
                + suggestion,
                source="demonstrations",
            )
        if q.startswith("新語 "):
            if not ready:
                return reply("abstain", "需先重新探索此環境。")
            effects = mind.grammar.translate(q[3:])
            if effects is None:
                example = mind.grammar.ask()
                hint = f"可以再示範「{example}」。" if example else "可問「新語」查看示範。"
                return reply(
                    "abstain",
                    "這句有歧義、含未知符號或超過範圍，暫不推演。" + hint,
                    source="demonstrations",
                )
            imagined = mind.imagine_effects(name, effects)
            if imagined is None:
                return reply("abstain", "能解讀這句，但在這個位置無法完整重現，暫停移動。")
            phrase_keys, phrase_path = imagined
            moves = " → ".join(f"K{k}" for k in phrase_keys)
            directions = {d: w for w, d in mind.lexicon.words().items() if len(w) == 1}
            meaning = "、".join(directions.get(d, str(d)) for d in effects)
            return reply(
                "predict",
                f"依據 {len(mind.sentences)} 句配對，{len(mind.grammar.models)} 種相容解釋都指向「{meaning}」。從 {_position(x)} 到 {_position(phrase_path[-1])}，按鍵為 {moves}。",
                path=phrase_path,
                keys=phrase_keys,
                source="demonstrations",
            )
        recall = re.fullmatch(
            r"(?:回想|回憶|還記得|在哪裡學會|recall)\s*[「]?([a-z\u4e00-\u9fff]{1,12})[」]?", q
        )
        if recall:
            word = recall[1]
            routine = mind.routines.get(word)
            if routine is None:
                return reply("abstain", "沒有這個已命名的動作紀錄。")
            trail = " → ".join(map(_position, routine.path))
            return reply(
                "memory",
                f"「{word}」來自{NAMES[routine.source]}，於第 {routine.end_tick} 步實際走完。記錄為 {trail}。示範前的交易雜湊開頭為 {routine.receipt[:12]}。",
                source="routine",
            )
        coordinate = r"[（(]?\s*([0-4])[,，\s]+([0-4])\s*[）)]?"
        goal = re.fullmatch(
            r"(?:目標|到|走到|如何到達|前往|go to|goal)\s*"
            + coordinate
            + r"(?:[,，\s]*(?:避開|避免|不經過|avoid)\s*"
            + coordinate
            + r")?",
            q,
        )
        blocked = None
        hypothetical = re.fullmatch(r"(?:如果|假如|預測|what if)\s*(.+)", q)
        if goal or hypothetical:
            if not ready:
                return reply(
                    "abstain",
                    "目前沒有完整規則與當次介入證據，暫停預測。請先重新探索。",
                    source="native+rules",
                )
            if goal:
                target = (int(goal[1]), int(goal[2]))
                blocked = (int(goal[3]), int(goal[4])) if goal[3] is not None else None
                if blocked in (target, x):
                    return reply("abstain", "避開的位置與起點或終點衝突，這個限制下沒有可行路徑。")
                keys = mind.route(name, target, blocked)
                if keys is None:
                    return reply("abstain", "已知規則無法到達該狀態。")
                path = [x]
                for k in keys:
                    path.append(m.infer(path[-1], k))
                kind = "goal"
            else:
                assert hypothetical is not None
                raw = hypothetical[1]
                words = [w for w in re.split(r"[\s,，、]+|然後|再|接著|\band\b", raw) if w]
                tokens = [w.removeprefix("往").removeprefix("向") for w in words]
                thought = mind.imagine(name, tokens)
                if thought is None:
                    return reply(
                        "abstain", "詞義未確認、超過 16 步，或指定方向已碰到邊界。可查詢「學會哪些詞」。"
                    )
                keys, path = thought
                kind = "predict"
            moves = " → ".join(f"K{k}" for k in keys) or "已在目標"
            avoidance = f"避開 {_position(blocked)}，" if blocked else ""
            return reply(
                kind,
                f"從 {_position(x)} 出發，{avoidance}模型預測 {len(keys)} 步後到 {_position(path[-1])}。{moves}。",
                path=path,
                keys=keys,
                source="native+rules",
                blocked=blocked,
            )
        if re.search("電|能耗|焦耳|能源|節能|energy|joule|power", q):
            intent = "energy"
        elif re.search("為什麼|怎麼知道|依據|證據|why|evidence", q):
            intent = "why"
        elif re.search("記憶|記得|上次|過去|發生|memory|remember|history", q):
            intent = "memory"
        elif re.search("詞|單字|學會|學到|words|vocabulary", q):
            intent = "words"
        elif re.search("狀態|可控|位置|在哪|能控制|status|where|control", q):
            intent = "status"
        elif self.classifier is not None:
            intent = self.classifier(q)
        else:
            intent = "unknown"
        if intent == "energy":
            return reply(
                intent,
                "本次互動沒有接入累計電表，無法報告焦耳或節能倍率。探測次數只能表示工作量。",
                source="no-meter",
            )
        if intent == "status":
            state = "本次模擬有介入證據" if mind.live == name else "尚未重新確認可控性"
            return reply(
                intent,
                f"{NAMES[name]} 最後觀測在 {_position(x)}。{state}，目前有 {len(m.rules)} 個已採用規則。實體致動關閉。",
                source="journal+native",
            )
        if intent == "memory":
            rows = [row for row in mind.history if row[1] == name]
            if not rows:
                return reply("abstain", "最近 48 筆經驗中已沒有這個環境的紀錄。")
            t, _, start, key, end = rows[-1]
            return reply(
                intent, f"第 {t} 步，在 {_position(start)} 使用 K{key}，接著觀測到 {_position(end)}。"
            )
        if intent == "words":
            known = mind.lexicon.words()
            desc = [f"{w} → {_position(d)}" for w, d in known.items() if len(w) == 1]
            if mind.routines:
                desc.extend(
                    f"{w} → {NAMES[r.source]}第 {r.end_tick} 步完成的 {len(r.moves())} 步動作"
                    for w, r in sorted(mind.routines.items())
                )
            return reply(
                intent,
                "從示範學到的方向與動作有 " + "、".join(sorted(desc)) + "。"
                if desc
                else "還沒有足夠的方向詞示範。",
            )
        if intent == "why":
            a = self.previous
            if a and a.world == name and a.sha256 == record.digest and a.keys and ready:
                k = a.keys[0]
                tr, hold = m.examples(k)
                basis = ""
                if a.source == "demonstrations":
                    basis = f"依 {len(mind.sentences)} 句走過的路徑，保留下來的 {len(mind.grammar.models)} 種解釋對這句有相同的動作順序。"
                if a.kind == "goal":
                    constraint = f"排除 {_position(a.blocked)} 後，" if a.blocked else ""
                    basis = constraint + f"依步數由少到多搜尋，最短可行路徑有 {len(a.keys)} 步。"
                return reply(
                    intent,
                    f"{basis}上次推演先用 K{k}。規則為 {m.rules[k].describe()}，有 {len(tr)} 個訓練起點、{len(hold)} 個檢查起點。推演沒有操作環境。",
                    source="rules+dialogue",
                )
            return reply(
                intent,
                f"此批有 {mind.stats.blanks} 個空白步、{mind.stats.confirmed} 次持續投入。可推演需要當次介入證據與四個有效規則。",
                source="native+rules",
            )
        return reply(
            "abstain", "目前只能查詢狀態、經驗、詞彙、能耗與推演。試試「目標 3 2」或「如果 右 上」。"
        )
