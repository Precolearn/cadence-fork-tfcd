"""Reproduce the held-person vocabulary transfer study. See research/GROUNDING_PROTOCOL.md."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tfcd.artifacts import digest
from tfcd.grounding import LIMIT, NAMES, SENSORS, Grounded, Reference, Witness, describe, teach, transfer
from tfcd.trace import ensure

LABELS = (
    "坐著",
    "站立",
    "仰躺",
    "右側躺",
    "上樓梯",
    "下樓梯",
    "電梯中站定",
    "電梯中走動",
    "停車場步行",
    "平面跑步機步行",
    "上坡跑步機步行",
    "跑步機跑步",
    "踏步機",
    "橢圓機",
    "臥式健身車",
    "直立健身車",
    "划船機",
    "跳躍",
    "打籃球",
)
SHA = "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e"


def load(path):
    if digest(path) != SHA:
        raise ValueError("source digest")
    descriptions = np.empty((8, NAMES, 60, 3, 80))
    excerpts = np.empty((NAMES, 3, 125, 3))
    cols = [0, 1, 2, 9, 10, 11, 27, 28, 29]
    with ZipFile(path) as z:
        files = [f for f in z.infolist() if not f.is_dir()]
        ensure(
            len(files) == 8 * NAMES * 60 and len({f.filename for f in files}) == len(files),
            "invalid corpus",
        )
        for i in range(8):
            for j in range(NAMES):
                for t in range(60):
                    p = f"data/a{j + 1:02d}/p{i + 1}/s{t + 1:02d}.txt"
                    ensure(z.getinfo(p).file_size < 100000, "bad clip length")
                    x = np.loadtxt(io.BytesIO(z.read(p)), delimiter=",", usecols=cols)
                    ensure(x.shape == (125, 9), "missing sample")
                    channels = x.reshape(125, 3, 3).transpose(1, 0, 2)
                    if i == 6 and t == 0:
                        excerpts[j] = channels
                    descriptions[i, j, t] = np.stack([describe(a) for a in channels])
            print(f"loaded person {i + 1}", flush=True)
    return descriptions, excerpts


def split(x, start, end, seed):
    rows = x[start:end].reshape(-1, 3, 80)
    index = np.random.default_rng(seed).permutation(len(rows))
    ids = np.repeat(np.arange(start + 1, end + 1), NAMES * 60)
    names = np.tile(np.repeat(LABELS, 60), end - start)
    return rows[index], names[index].tolist(), ids[index]


def scores(logits, y, who):
    ranked = np.argsort(-logits, axis=1, kind="stable")
    i = np.arange(len(y))
    gaps = logits[i, ranked[:, 0]] - logits[i, ranked[:, 1]]
    accepted = gaps >= LIMIT
    hits = ranked[:, 0] == y
    cm = np.zeros((NAMES, NAMES), int)
    np.add.at(cm, (y, ranked[:, 0]), 1)
    return dict(
        correct=int(hits.sum()),
        n=len(y),
        top3=int(np.any(ranked[:, :3] == y[:, None], axis=1).sum()),
        gap=LIMIT,
        answered=int(accepted.sum()),
        accepted_correct=int(hits[accepted].sum()),
        by_person={str(j): int(hits[who == j].sum()) for j in sorted(set(who.tolist()))},
        confusion=cm.tolist(),
    )


def run(path, root):
    x, clips = load(path)
    a, words, _ = split(x, 0, 3, 310)
    paired, held_labels, _ = split(x, 3, 6, 311)
    test, truth, who = split(x, 6, 8, 312)
    names, teacher = teach(a[:, 0], words)
    channels = {"torso": teacher}
    for i, key in enumerate(SENSORS):
        if i:
            channels[key] = transfer(teacher, paired[:, 0], paired[:, i])
    memory = Grounded(names, channels)
    # Serialize and decode before scoring. Neither ground truth nor controls choose an arm.
    raw = memory.pack()
    reader = Grounded.restore(raw)
    root.mkdir(parents=True, exist_ok=False)
    with (root / "words.bin").open("xb") as f:
        f.write(raw)
    ids = np.array([names.index(n) for n in truth])
    labels = np.array([names.index(n) for n in held_labels])
    paired_goals = np.eye(NAMES)[labels]
    order = np.random.default_rng(313).permutation(len(paired))
    report = {}
    for i, key in enumerate(SENSORS):
        source = paired[:, 0]
        target = paired[:, i]
        check = test[:, i]
        pred = reader.readers[key].scores(check)
        ensure(np.array_equal(pred, memory.readers[key].scores(check)), "lossy reader")
        item = {"learned": scores(pred, ids, who)}
        if i:
            item["direct"] = scores(teacher.scores(check), ids, who)
            mixed = transfer(teacher, source[order], target)
            item["shuffled"] = scores(mixed.scores(check), ids, who)
            basic = transfer(teacher, source, target, landmarks=False)
            item["without_anchors"] = scores(basic.scores(check), ids, who)
            supervised = Witness(Reference.capture(target))
            supervised.observe(target, paired_goals)
            item["target_labels"] = scores(supervised.consolidate().scores(check), ids, who)
        report[key] = item
    # The separate demo set is fixed in the published protocol. Quantize after scoring.
    q = np.rint(clips * 128)
    ensure(np.all(abs(q) < 32768), "clip range")
    snippets = bytes(names.index(n) for n in LABELS) + q.astype("<i2").tobytes()
    with (root / "clips.bin").open("xb") as f:
        f.write(snippets)
    rows = []
    for j, n in enumerate(LABELS):
        predictions = [reader.name(key, q[j, k] / 128) for k, key in enumerate(SENSORS)]
        rows.append(
            dict(
                reference=n,
                first=[p["first"] for p in predictions],
                words=[p["word"] for p in predictions],
            )
        )
    return dict(
        schema="tfcd.grounding.v1",
        protocol="research/GROUNDING_PROTOCOL.md",
        doi="10.24432/C5C59F",
        source_sha256=digest(path),
        weights_sha256=hashlib.sha256(raw).hexdigest(),
        clips_sha256=hashlib.sha256(snippets).hexdigest(),
        memory_bytes=len(raw),
        demo_bytes=len(snippets),
        vocabulary=names,
        demonstrations=len(words),
        unlabeled_pairs=len(paired),
        test_examples=len(ids),
        people=[[1, 2, 3], [4, 5, 6], [7, 8]],
        frequency_only=int((ids == 0).sum()),
        results=report,
        demo=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = run(a.archive, a.output)
    with (a.output / "grounding.json").open("x") as f:
        json.dump(result, f, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    print({k: {arm: v["correct"] for arm, v in row.items()} for k, row in result["results"].items()})
    print(result["weights_sha256"], result["clips_sha256"])
