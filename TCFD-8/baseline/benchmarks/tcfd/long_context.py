"""Synthetic document stress test with bounded readers and an optional native adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

SIZES = (400_000, 800_000, 1_600_000, 4_000_000)
TOKENS_PER_DOC = 8
MAX_HOPS = 3


class NativeAdapter(Protocol):
    """One full-context request per size. No search, truncation or reference answers."""

    name: str
    max_context_tokens: int
    max_new_tokens: int

    def count_tokens(self, corpus: Path, questions: str) -> int:
        """Count the exact native request, including all wrappers and questions."""
        ...

    def predict(self, corpus: Path, questions: str) -> dict[str, dict]:
        """Return {key: {"answer": str, "evidence": [document_id, ...]}}."""
        ...


def _peak_bytes():
    """Process high-water mark including imports and previous runs."""
    if sys.platform not in ("linux", "darwin"):
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1024 if sys.platform == "linux" else 1
    )


def _doc(i, key, rev, kind, payload):
    return f"DOC D{i:08d} KEY {key} REV {rev:03d} {kind} {payload}\n".encode("ascii")


def _write(path, n, seed):
    """Plant independently specified answers, including a high revision before a stale one."""
    rng = random.Random(f"{seed}/{n}")
    ids = rng.sample(range(1 << 48), 21)
    k = [f"K{i:012x}" for i in ids[:11]]
    v = [f"V{i:012x}" for i in ids[11:]]
    planted = {
        2: (k[0], 1, "VALUE", v[0]),
        n // 2: (k[1], 1, "VALUE", v[1]),
        n - 2: (k[2], 1, "VALUE", v[2]),
        n // 4: (k[3], 2, "VALUE", v[3]),
        2 * n // 3: (k[3], 13, "VALUE", v[4]),
        n - 5: (k[3], 7, "VALUE", v[5]),
        n // 3: (k[4], 9, "VALUE", v[6]),
        n - 7: (k[4], 27, "VALUE", v[7]),
        n - 11: (k[5], 1, "LINKS", k[6]),
        n // 7: (k[6], 1, "VALUE", v[8]),
        n // 6: (k[7], 1, "LINKS", k[8]),
        n // 2 - 8: (k[8], 1, "LINKS", k[9]),
        n - 13: (k[9], 1, "VALUE", v[9]),
    }
    references = {}

    def expect(name, key, answer, *ids):
        references[key] = dict(
            task=name,
            answer=answer,
            evidence=[f"D{i:08d}" for i in ids],
            documents=[_doc(i, *planted[i]).decode().strip() for i in ids],
        )

    expect("early", k[0], v[0], 2)
    expect("middle", k[1], v[1], n // 2)
    expect("late", k[2], v[2], n - 2)
    expect("stale_tail", k[3], v[4], 2 * n // 3)
    expect("newer_tail", k[4], v[7], n - 7)
    expect("two_hop", k[5], v[8], n - 11, n // 7)
    expect("three_hop", k[7], v[9], n // 6, n // 2 - 8, n - 13)
    expect("absent", k[10], "MISSING")
    keys = list(references)
    rng.shuffle(keys)
    questions = (
        "Look up each exact KEY. Use its greatest numeric REV, irrespective of order. "
        "Follow LINKS until VALUE. Return JSON mapping each key to "
        '{"answer": "value or MISSING", "evidence": ["document IDs in traversal order"]}. '
        "For a missing key return MISSING with an empty evidence list. Keys: " + json.dumps(keys)
    )
    digest = hashlib.sha256()
    tokens = 0
    reserved = set(k)
    with path.open("xb") as out:
        for i in range(1, n + 1):
            if i in planted:
                line = _doc(i, *planted[i])
            else:
                # Many exact-prefix distractors, including near matches to the missing key.
                prefix = rng.choice(k)[:7]
                key = prefix + f"{rng.getrandbits(24):06x}"
                while key in reserved:
                    key = prefix + f"{rng.getrandbits(24):06x}"
                line = _doc(i, key, rng.randrange(1, 100), "VALUE", f"V{rng.getrandbits(48):012x}")
            out.write(line)
            digest.update(line)
            tokens += len(line.split())
    if tokens != n * TOKENS_PER_DOC:
        raise ValueError("unexpected corpus token count")
    return {key: references[key] for key in keys}, questions, digest.hexdigest()


def _read(path, keys, n, limit):
    """One bounded scan per link depth. Keep only the highest revision per frontier key."""
    first = max(0, n - limit)
    width = path.stat().st_size // n
    frontier = {key: key for key in keys}
    results = {key: dict(answer="MISSING", evidence=[]) for key in keys}
    scans = peak = 0
    with path.open("rb") as f:
        for _ in range(MAX_HOPS):
            if not frontier:
                break
            wanted = {key.encode() for key in frontier.values()}
            best = {}
            scans += 1
            f.seek(first * width)
            for line in f:
                _, doc, _, key, _, rev, kind, value = line.split()
                if key in wanted and (key not in best or int(rev) > best[key][0]):
                    best[key] = (int(rev), doc, kind, value)
            peak = max(peak, len(best))
            following = {}
            for start, key in frontier.items():
                match = best.get(key.encode())
                if match is None:
                    continue
                _, doc, kind, value = match
                results[start]["evidence"].append(doc.decode())
                if kind == b"VALUE":
                    results[start]["answer"] = value.decode()
                else:
                    following[start] = value.decode()
            frontier = following
    return results, dict(
        scans=scans,
        visible_tokens=(n - first) * TOKENS_PER_DOC,
        scanned_tokens=scans * (n - first) * TOKENS_PER_DOC,
        peak_candidates=peak,
        candidate_payload_bytes=peak * width,
    )


def score(references, predictions):
    """Missing predictions fail, including a missing prediction for the absent key."""
    answers = supported = 0
    by_task = {}
    for key, ref in references.items():
        response = predictions.get(key, {})
        if not isinstance(response, dict):
            response = {}
        correct = response.get("answer") == ref["answer"]
        exact = correct and response.get("evidence") == ref["evidence"]
        answers += correct
        supported += exact
        by_task[ref["task"]] = dict(correct=correct, supported=exact, response=response)
    return dict(total=len(references), correct=answers, supported=supported, tasks=by_task)


def _native(adapter, path, questions, refs):
    start = time.perf_counter()
    count = adapter.count_tokens(path, questions)
    cap, reserve = adapter.max_context_tokens, adapter.max_new_tokens
    if any(type(x) is not int or x <= 0 for x in (count, cap, reserve)):
        raise ValueError("native token counts and limits must be positive integers")
    report = dict(
        name=adapter.name, input_tokens=count, max_context_tokens=cap, max_new_tokens=reserve
    )
    if count + reserve > cap:
        report.update(status="refused", reason="context limit")
    else:
        result = adapter.predict(path, questions)
        report.update(status="scored", **score(refs, result))
    return dict(**report, seconds=time.perf_counter() - start, process_peak_bytes=_peak_bytes())


def _run(root, tokens, seed, window, adapter):
    n = tokens // TOKENS_PER_DOC
    path = root / f"{tokens}.txt"
    start = time.perf_counter()
    refs, questions, digest = _write(path, n, seed)
    row = dict(
        tokens=tokens,
        tokenizer="ASCII whitespace split, corpus only",
        documents=n,
        corpus_bytes=path.stat().st_size,
        sha256=digest,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seed=seed,
        probes=refs,
        questions=questions,
        generation_s=time.perf_counter() - start,
        python=platform.python_version(),
        platform=platform.system(),
    )
    with (root / f"{tokens}.questions.txt").open("x", encoding="ascii") as file:
        file.write(questions)
    for name, limit in (("window", window // TOKENS_PER_DOC), ("retrieval", n)):
        start = time.perf_counter()
        result, work = _read(path, list(refs), n, limit)
        row[name] = dict(
            **score(refs, result),
            **work,
            seconds=time.perf_counter() - start,
            process_peak_bytes=_peak_bytes(),
        )
    if adapter is not None:
        row["native"] = _native(adapter, path, questions, refs)
    return row


def run(sizes=SIZES, *, seed=41, window=4096, adapter: NativeAdapter | None = None, export=None):
    """Return JSON-ready rows. Optionally write exact inputs into a new export directory."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(window) is not int or window < TOKENS_PER_DOC or window % TOKENS_PER_DOC:
        raise ValueError("window must be a positive multiple of eight tokens")
    sizes = tuple(sizes)
    if (
        not sizes
        or len(set(sizes)) != len(sizes)
        or any(
            type(n) is not int or not 2048 <= n < 800_000_000 or n % TOKENS_PER_DOC for n in sizes
        )
    ):
        raise ValueError("use distinct multiples of eight tokens in [2048, 800000000)")
    rows = []
    if export is not None:
        root = Path(export)
        root.mkdir(parents=True, exist_ok=False)
    for size in sizes:
        if export is None:
            with TemporaryDirectory() as directory:
                rows.append(_run(Path(directory), size, seed, window, adapter))
        else:
            rows.append(_run(root, size, seed, window, adapter))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--window", type=int, default=4096)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    rows = run(seed=args.seed, window=args.window, export=args.export)
    if args.out:
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(rows, file, indent=2, allow_nan=False)
            file.write("\n")
    else:
        print(json.dumps(rows, indent=2, allow_nan=False))
