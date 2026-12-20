"""Build full raw prompts of exact o200k_base length and score external document readers."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.tcfd import long_context as reader


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tail(path, documents, width, length, encode):
    """Count only complete trailing rows within a corpus-only token allowance."""
    with path.open("rb") as f:
        f.seek(max(0, documents - length) * width)
        lines = f.readlines()
    total = included = 0
    for line in reversed(lines):
        tokens = len(encode(line.decode("ascii")))
        if total + tokens > length:
            break
        total += tokens
        included += 1
    if not included:
        raise ValueError("no full document visible")
    return included, total


def build(root, size, encode, seed=41, budget=4096):
    """Padding precedes the first row. No truncation or partial final document."""
    path = root / f"{size}.docs"
    request = root / f"{size}.prompt.txt"
    if size < 20_000 or budget <= 0:
        raise ValueError("expected a long request and positive tail budget")
    # Generate a surplus of prefix distractors, then thin only those distractors.
    # This preserves every planted revision and every link, including stale rows.
    with TemporaryDirectory() as tmp:
        draft = Path(tmp) / "draft.txt"
        refs, questions, _ = reader._write(draft, size // 24, seed)
        lines = draft.read_text("ascii").splitlines(keepends=True)
    protected = set(refs) | {doc.split()[3] for ref in refs.values() for doc in ref["documents"]}
    extras = [i for i, s in enumerate(lines) if s.split()[3] not in protected]
    random.Random(seed).shuffle(extras)
    count = len(encode("".join(lines) + questions))
    for i in extras:
        if count < size:
            break
        count -= len(encode(lines[i]))
        lines[i] = ""
    corpus = "".join(lines)
    suffix = corpus + questions
    n = corpus.count("\n")
    with path.open("xb") as stream:
        stream.write(corpus.encode("ascii"))
    digest = _digest(path)
    pad = " x" * (size - count - 1) + "\n"
    prompt = pad + suffix
    if len(encode(prompt)) != size or len(encode(pad)) > size * 0.01:
        raise ValueError("tokenizer mismatch or excessive padding")
    with request.open("xb") as stream:
        stream.write(prompt.encode("ascii"))
    width = path.stat().st_size // n
    limit, visible = _tail(path, n, width, budget, encode)
    suffix_text = corpus[-width * limit :]
    if len(encode(suffix_text)) != visible:
        raise ValueError("tail token count disagrees")
    body_tokens = len(encode(corpus))
    row = dict(
        request_tokens=size,
        seed=seed,
        documents=n,
        pad_tokens=len(encode(pad)),
        corpus_tokens=body_tokens,
        question_tokens=len(encode(questions)),
        sha256=_digest(request),
        corpus_sha256=digest,
        probes=refs,
        native_model=None,
        tail_budget=budget,
    )
    for name, cap, tokens in (("window", limit, visible), ("retrieval", n, body_tokens)):
        results, work = reader._read(path, list(refs), n, cap)
        row[name] = dict(
            **reader.score(refs, results),
            documents=cap,
            visible_tokens=tokens,
            scanned_tokens=work["scans"] * tokens,
            passes=work["scans"],
            peak_candidates=work["peak_candidates"],
        )
    return row


def run(root, seed=41):
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")
    root.mkdir(parents=True, exist_ok=False)
    report = dict(
        tokenizer=encoding.name,
        version=tiktoken.__version__,
        programs={p.name: _digest(p) for p in (Path(__file__), Path(reader.__file__))},
        rows=[build(root, size, encoding.encode_ordinary, seed) for size in reader.SIZES],
    )
    with (root / "tokens.json").open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    for result in run(args.out, args.seed)["rows"]:
        print(
            result["request_tokens"],
            result["window"]["supported"],
            result["retrieval"]["supported"],
        )
