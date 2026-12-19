"""From a checkout, run with PYTHONPATH=src:. python /path/to/probe_semantic12.py.

For repeated calls, construct Semantic(seed) once. Before timing any controls,
call predict_untrained and predict_shuffled on a placeholder, since they are
lazy. The first shuffled evaluation includes all 64 supervised lessons.
"""

import hashlib
import json
import time
from pathlib import Path

from benchmarks.tcfd import semantic12 as sem

# Independent synthetic check written after freezing the curriculum and model.
# Same six known labels, unseen phrasing. No tuning or deployment decisions.
PROBES = (
    ("把□同□相加吧", "□再增加□", "再把□加進來", "現在繼續累加□", "合起來算□和□的總和", "又多出□"),
    ("請自□扣掉□", "將□減去□吧", "從□中取走□", "再用掉□", "接下來支出□", "還要扣除□"),
    ("□要乘上□", "再變成原來的□倍", "接著乘以□", "求出□和□的乘積", "□份各□是多少", "□組每組有□"),
    (
        "請將□除以□",
        "接下來均分成□等份",
        "再平均攤給□人",
        "□由□個人分享",
        "讓□個人均分它",
        "請用□和□求商",
    ),
    (
        "保留□和□中較小的",
        "在□及□之間挑較低值",
        "接下來限高為□",
        "最多取到□",
        "再和□比取最小值",
        "要和□擇小",
    ),
    (
        "保留□和□中較大的",
        "在□及□之間挑較高值",
        "接下來限低為□",
        "至少要有□",
        "再和□比取最大值",
        "要和□擇大",
    ),
)
UNKNOWN = ["", "□□", "123.45", "□霧霾□", "□亮晶晶□", "▨▨"]
PARTIAL = ["請把□塗成藍色", "□和□好看嗎", "請將□送給□", "把□寫在紙上"]


def evaluate(fn, rows):
    start = time.perf_counter()
    replies = [fn(text) for text, _ in rows]
    duration = time.perf_counter() - start
    return {
        "correct": sum(answer == gold for answer, (_, gold) in zip(replies, rows, strict=True)),
        "total": len(rows),
        "warm_seconds": duration,
        "replies": replies,
    }


def main():
    probes = [(q, label) for label, group in zip(sem.OPS, PROBES, strict=True) for q in group]
    taught = [(q, sem.OPS[i]) for q, i in sem._TRAIN]
    assert not set(q for q, _ in probes).intersection(q for q, _ in taught)
    model = sem.Semantic()
    start = time.perf_counter()
    model.predict_untrained("□")
    untrained = time.perf_counter() - start
    start = time.perf_counter()
    model.predict_shuffled("□")
    shuffled = time.perf_counter() - start
    rows = {
        "teaching": taught,
        "unseen_paraphrase": probes,
        "no_active_ngrams": [(q, "") for q in UNKNOWN],
        "out_of_scope_partial_overlap": [(q, "") for q in PARTIAL],
    }
    methods = {
        "native": model.choose,
        "untrained": model.predict_untrained,
        "shuffled": model.predict_shuffled,
    }
    scores = {
        section: {label: evaluate(fn, data) for label, fn in methods.items()}
        for section, data in rows.items()
    }
    output = {
        "source_sha256": hashlib.sha256(Path(sem.__file__).read_bytes()).hexdigest(),
        "setup": {
            "seed": model.seed,
            "lessons": model.lessons,
            "updates": {
                kind: sem._trained(model.seed, kind)[0].learner.updates
                for kind in ("trained", "untrained", "shuffled")
            },
            "size": model.training_size,
            "inputs": len(sem._VOCAB),
            "actions": sem.OPS,
            "modules": [24],
        },
        "control": (
            "Same training rows, same seed. Shuffled row labels preserve counts. "
            "Untrained has no lessons."
        ),
        "warmup": (
            "Construct Semantic(21) once, then call predict_untrained('□') and "
            "predict_shuffled('□') before timing controls. These calls perform lazy "
            "setup and do not add examples."
        ),
        "first_setup_seconds": {
            "native": model.train_seconds,
            "untrained": untrained,
            "shuffled": shuffled,
        },
        "limits": (
            "Private motor margin is not a probability. No active input returns the "
            "empty string, partial overlap can still produce unsupported actions. "
            "Synthetic probes are separate from any external benchmark."
        ),
        "examples": rows,
        "scores": scores,
        "native_paraphrase_margin": [model.raw(q)[1] for q, _ in probes],
    }
    Path(__file__).with_name("semantic-proof.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    )
    print(output["first_setup_seconds"])
    for task, result in scores.items():
        print(
            task,
            {k: (v["correct"], v["total"], round(v["warm_seconds"], 4)) for k, v in result.items()},
        )


if __name__ == "__main__":
    main()
