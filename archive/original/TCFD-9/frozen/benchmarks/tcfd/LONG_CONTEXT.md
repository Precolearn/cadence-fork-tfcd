# TCFD · Document retrieval at four corpus lengths

This [runtime](https://github.com/muellerberndt/cadence/issues/98) infrastructure
test asks how much evidence a reader can recover when the entire corpus is stored
outside the reader. Both controls are deterministic parsers. Neither exercises
Cadence settlement, learned memory relevance, language generation or Transformer
attention. The [paired learning experiment](DUEL.md) tests the online agents
separately. No native model was run in the measurements below.

## Reproduce or export

From the repository root, run with Python 3.11 or later. The reader has no package,
model or network dependency.

```sh
python benchmarks/tcfd/long_context.py --out contexts.json --export data/tcfd-inputs
python -m pytest -q tests/test_tcfd_long_context.py
```

Use new paths. Omitting `--export` keeps one temporary corpus at a time. Omitting
`--out` prints the JSON array. Each `N.txt` is the exact corpus and the corresponding
`N.questions.txt` is the request suffix. Keep the result JSON away from the reader.
It contains the keys, answers, ordered evidence IDs and source rows, as well as the
corpus and script SHA-256 digests, seed, timings, platform and per-probe decisions.

## What counts as a token

Split each ASCII document on whitespace using `bytes.split()`. A document is one
60-byte line with eight symbols. For example,

```text
DOC D00000002 KEY K123456789abc REV 001 VALUE V123456789abc
```

Corpus length excludes the instructions, questions and responses. A model tokenizer
can split each symbol into several tokens. The seed defaults to 41. Each length
uses a separate deterministic stream seeded by the seed and document count.

Each request contains eight shuffled keys. Three refer to rows near the start,
middle and end. Two have conflicting revisions, including a stale entry near the
end. Two require following a chain of two or three documents in traversal order.
One has no match. Filler keys share six hexadecimal prefix digits with the planted
keys, including the absent key. Exact key equality and the greatest numeric revision
decide each lookup. `LINKS` points to another key and `VALUE` ends the chain.

The answer score requires the exact value or an explicit `MISSING`. The supported
score additionally requires the exact ordered document IDs, or an empty list for
the absent key. An omitted answer fails even for the absent key. The generators
place the references independently of the lookup code.

## Controls and results

The window parser can seek only within the last 4,096 symbols. The retrieval parser
can reread the complete external file. Both scan once per required link depth, at
most three times. Each keeps the best candidate for each outstanding key and
stores the partial paths. Their shared rule and queries isolate visibility. A test
giving the window the entire file checks that their predictions coincide.

One Linux run on Python 3.12.14 with seed 41 gave the following readings.

| Corpus symbols | Documents | Tail supported | Full scan supported | Symbols scanned by retrieval | Generation (s) | Retrieval (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400,000 | 50,000 | 3/8 | 8/8 | 1,200,000 | 0.104 | 0.039 |
| 800,000 | 100,000 | 3/8 | 8/8 | 2,400,000 | 0.214 | 0.075 |
| 1,600,000 | 200,000 | 3/8 | 8/8 | 4,800,000 | 0.413 | 0.157 |
| 4,000,000 | 500,000 | 3/8 | 8/8 | 12,000,000 | 1.043 | 0.462 |

The tail recovered the late key, the newer revision at the end and the absent
key. It accepted one stale revision and lost both chains. It scanned 8,192 symbols
in two passes per corpus. The external reader retained at most seven candidate
documents, equivalent to 420 source bytes. This excludes Python objects, partial
answers, I/O buffers and the 3–30 MB file. The largest process peak RSS in this
run was 12,713,984 bytes. This high-water mark includes imports, generation and
prior runs in the process. Unsupported platforms report null.

Wall time includes reading, parsing and scoring after corpus generation. Files
can be warm in the filesystem cache. Eight constructed probes at each length are
a functional check. They cannot establish long-context model capacity, general
reasoning, energy savings or performance on natural documents.

## Native model adapter

Implement `NativeAdapter` from [long_context.py](long_context.py) for a trusted
local model. Pass the instance as `run(adapter=model)`. Each size is one fresh
request. The reader receives a path to the complete corpus and the question text.
Only the runner has the answer key.

1. Supply `name` with model and tokenizer revision, `max_context_tokens` and a
   positive output budget `max_new_tokens`.
2. In `count_tokens(corpus, questions)` tokenize the actual complete request,
   including any system prompt, separators, chat template and special tokens.
   Disable truncation. The runner refuses before prediction if this count plus
   the output budget exceeds the declared ceiling. Refused requests are unscored.
3. In `predict(corpus, questions)` submit the same prompt with that output budget.
   Return a dictionary keyed by the requested key, each item containing `answer`
   and `evidence`. Use the model's response alone, without search, chunking,
   retries with shorter context, cross-request state or hidden answer hints.

The adapter owns tokenizer accuracy, inference and response parsing. Validate the
backend's actual token usage separately. The harness cannot detect an engine
silently dropping input. Report the measured native request counts alongside the
symbol lengths. The native timer includes counting and prediction.

## Exact raw input lengths with a model tokenizer

The separate [token calibration script](token_context.py) uses the optional
`tiktoken==0.12.0` and its `o200k_base` vocabulary. First use requires access
to that vocabulary or a populated tiktoken cache.

```sh
python -m pip install tiktoken==0.12.0
python -m benchmarks.tcfd.token_context --out calibrated
```

Each `N.prompt.txt` is one raw UTF-8 request. Preserve every byte, including
leading spaces and the first line. The request includes instructions and questions
and excludes any provider chat wrapper, extra system message and generated answer.
No model was queried. Reserve room for the response separately. Changing either
the tokenizer or the prompt template calls for recounting the whole input.

Calibration starts with a surplus of fixed-width records. It removes random
distractors while protecting all revisions and chain links, then adds a short
padding line before the documents. The script re-encodes the whole file and
rejects a mismatched length or padding over one percent. The tail reader takes
the largest set of complete trailing documents that fit 4,096 corpus tokens.
Both readers receive the same queries separately. The full scan charge counts
document tokens once per pass. The system under test is the retrieval tool.
The separate `tokens.json` includes source and prompt digests, decisions and keys.
Keep it away from the candidate.

| o200k_base input | Padding | Documents in tokens | Questions | Records | Tail supported | Scan supported |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 400,000 | 23 | 399,835 | 142 | 14,698 | 3/8 | 8/8 |
| 800,000 | 24 | 799,838 | 138 | 29,734 | 3/8 | 8/8 |
| 1,600,000 | 14 | 1,599,840 | 146 | 58,716 | 3/8 | 8/8 |
| 4,000,000 | 23 | 3,999,829 | 148 | 147,977 | 3/8 | 8/8 |

The recorded run used a local copy of the vocabulary reconstructed from
`js-tiktoken@1.0.21` and checked against tiktoken's published SHA-256 digest
`446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d`.
Both libraries independently counted the four full prompts. Only the unwrapped
inputs are supplied in the separate prompt archive.
