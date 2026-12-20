# Repeated reversals against an online language model

This [TCFD](README.md) experiment tests a limited question. How much behavior does
a proposed saving preserve after the same learner has changed its policy three times?
It extends the one-life and runtime component study without changing Cadence defaults.

## Reproduce the comparison

Install the checkout with its development extras for CPU PyTorch. From the checkout run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/tcfd/duel.py --out duel_receipt.json
python -m pytest -q tests/test_tcfd*.py
```

The standard panel measures six strategies on seeds 6 through 11, separate from
the original development panel. For a quick pair use `--arms raw lm --seeds 6`.
Each strategy gets a discarded warmup life on seed 9001. The runner alternates
which schedule comes first, rotates strategy order by seed and reverses the order
for the spaced schedule. It runs serially. A new output path preserves older runs.

## Same stream, different learning rules

Each life has 19 episodes with 96 scored decisions each. The [original protocol](README.md#life-and-credit-assignment)
runs unchanged for 11 episodes. Four episodes with the first contextual rule
return, then four more with the reversed rule. The three switches start at episodes
8, 12 and 16. Neither agent receives the rule or episode number. The spaced condition
substitutes one old direct cue for each 16th contextual trial, yielding 96 revisits
within the same 1,824 choices. Later trials have fewer frames in this condition.
All agents receive their own realized payoffs once, including the first, neutral cue
action in each context episode. The final end proposal is discarded.

- **raw** uses the MVP's compact, reward-driven brain with direct one-hot inputs.
  Repeated conflicts and private simulations may add history and four-slot recall.
  **raw_history** can add just the immediately preceding event.
- **prune** and **reuse** use raw's growth rule. At a reset boundary with at most
  10% errors including revisits, rank each history, recall and next-event neuron's
  outgoing connections to the association region by absolute effective weight.
  If any selected weight is nonzero, silence and freeze the weakest half per neuron.
  These are one-way projections. No coupled pair is cut. Prune discards their
  efficacies. Reuse keeps them in an external reserve and restores them after
  a cycle with at least 25% errors. The reserve never participates in a decision.
  Its array bytes, disabled edges and actually nonzero weights are recorded separately.
  The dense graph retains its full dimensions and using a plasticity mask can add work.
- **mature** uses raw's growth rule and [Cadence maturity](../../docs/reward.md#maturity-opt-in).
  Accumulated plasticity reduces later actor steps. Scale 0.3 approximates the use
  observed after 11 episodes on pilot seed 0. The founder scale of 10 had almost
  no effect on this short task. This is an experimental setting.
- **lm** is a 2,184-parameter, randomly initialized causal decoder. It reads the last
  four observation tokens and uses learned positions, one pre-norm block of width 16,
  two masked attention heads, a 24-wide GELU feed-forward layer and tied output
  embeddings. A triangular mask makes the PyTorch self-attention block causal.
  It greedily chooses between two action tokens out of eight logits. No words or
  pretrained data enter the task. A signed outcome and the executed binary choice
  uniquely identify the paid action. The model recomputes the exact pending context
  and takes one full-vocabulary cross-entropy step on that token with AdamW
  (learning rate 0.005, betas 0.5 and 0.999, weight decay 0.01). Neutral cues teach
  no label. Intervening frames cannot enter the earlier choice's loss. Five rate
  and momentum combinations were explored on separate short synthetic streams
  with model seeds 2397, 4274 and 1734.

The agents thus have the same available evidence, but the decoder exploits known
binary reward semantics to derive a target while Cadence uses scalar reward and
explores when aroused. Parameter counts use each implementation's conventions.
The raw learner has 416 graph edges initially and 704 after full growth. Its
`parameters()` includes more than graph edges and excludes parked weights.
Neither compute, storage, optimizer state nor search budgets are equated. This
experiment cannot rank general language ability or isolate attention alone.

## Score and accounting

At each boundary, test each old cue from an empty context without feedback or
an intervening update. A seed passes if at episodes 3, 7, 11, 15 and 19 both old
answers are correct and the main task scores at least 80% each time. The main
score excludes revisits. Report all-choice accuracy separately. Retention depends
on whether the learner initially acquired each cue. Probes count just two distinct
questions. The same conditions and seeds should be compared pairwise.

The receipt contains per-episode action strings, revisits, probes, work, wall and
process CPU seconds, and optional package joules. Training time includes proposal,
feedback, updates, growth, masks, reserve work, episode reset and instrumentation.
Construction, warmup, generation, old-skill probes, final analysis and file I/O
for the receipt are excluded. The internal growth operation can itself perform I/O.
Cadence counts sampled feedback updates and graph sweeps. The LM counts optimizer
steps plus tokens in serving, forward recomputation and backpropagation. An update
or sweep is not comparable across methods. A refusal aborts the experiment.

For physical energy measurement run the following on an isolated Linux host with
readable, advancing package counters in `/sys/class/powercap` and episodes short
enough to exclude a complete wrap.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/tcfd/duel.py --require-energy --out energy_receipt.json
```

The strict option requires a successful preflight and every interval. Otherwise an
unavailable, stalled, changed or visibly wrapped counter yields a missing value.
Only sum complete lives. Divide their package joules by 1,824 for joules per scored
choice. These readings include other package activity and exclude non-package
loads. Do not infer joules from CPU time, clock speed or trainable weight counts.

## Restore a life

Run from the checkout with a fresh destination and a trusted checkpoint. The caller
records the actual stream seed, schedule and number of completed episodes.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from benchmarks.tcfd import resume

agent = resume.duel.Participant("reuse", 6)
batches = resume.duel.stream(6, False)
for _ in range(7):
    agent.cycle(next(batches)[1])
with TemporaryDirectory() as directory:
    path = resume.save(agent, Path(directory) / "episode7", seed=6, revisit=False, completed=7)
    twin, meta = resume.load(path)
    restored = twin.cycle(next(resume.remaining(meta))[1])
    assert restored["actions"] == agent.cycle(next(batches)[1])["actions"]
```

The same interface accepts `"lm"` and saves its optimizer. Save only after a whole
episode. A receipt binds each model file to its metadata. Only load trusted files.
