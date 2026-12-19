# TCFD · When should a continuing brain grow memory?

TCFD is the experiment name. This is a component study for the
[one life](https://github.com/muellerberndt/cadence/issues/391) and
[runtime](https://github.com/muellerberndt/cadence/issues/98) tracks. Can a brain use
feedback to decide when a bigger temporal circuit is worth its cost? A single stream,
six visible symbols and two motor choices let us test that question without a corpus,
a pretrained model or a new library default.

See the [paired experiment](DUEL.md) for three rule changes, pruning, reuse,
old-skill retention, energy measurement and a tiny Transformer control.

See the [agent component study](AGENT.md) for conditional review, goal drift,
long-context retrieval, claim support and tool-based planning.

The [selective correction study](SELECTIVE.md) measures recovery, retention of acquired
skills, package joules per success and goal drift after two reversals.

The [guarded correction study](GUARDED.md) adds capability checks, automatic rollback
and streak monitoring. It separates a failed seed retest from the four-arm comparison.

The [continuous-context study](ADAPTIVE.md) tests the sampled action and its
continuation, adapts the repair threshold and measures goal retention with and
without an external reminder or the policy's persistent goal slot.

The [delayed retention study](CONSOLIDATED.md) retests each accepted repair,
slows selected updates and counts reminders requested by the agent itself.

See the [end-to-end design](ARCHITECTURE07.md) for the bounded Chinese chat and
local tool demo, the optional offline language interface and open design gaps.

The [TCFD 08 hybrid study](AGENT08.md) combines a local Qwen3 model, bounded tool
planning and frozen native control, with a paired three-way dialogue panel.

The [TCFD 09 tool study](AGENT09.md) adds verified retrieval, private text files,
opt-in GitHub search and reusable procedures. It compares four application variants
and repeats transfer tasks from both an empty and a previously used workspace.

The [TCFD 10 skill study](AGENT10.md) tests whether a verified sequence of tool
actions can transfer across price contexts while reducing calls to a language
model. It measures retention separately and exercises conflicting evidence,
recovery and expiration.

The [TCFD 11 composition study](AGENT11.md) uses six systems and two transfer
controls to test new skill combinations. It includes a Chinese chat demo, local
multi-tool reports, a binary native reuse decision and a sparse reread policy.

The [TCFD 12 operator study](AGENT12.md) compares native action selection with a
tool-using language model, a fixed router, the prior agent and a text-only model.
A separate [chess experiment](CHESS12.md) learns a position score from self-play.

The [automatic chess arena](ARENA12.md) includes a read-only viewer, opt-in xAI play
and an independent [postgame review](JUDGE12.md).

The [TCFD 13 chess study](STRATEGY13.md) adds selective four-ply search, loss
memory and guarded updates. A four-game series tests changes against the frozen
player with [paired mistake replay and energy accounting](COMPARE13.md).

The [TCFD 14 depth study](STRATEGY14.md) pairs 160 blind endgames with a
20-game colour-swapped tournament. See the [results and controls](RESULTS14.md)
for the difference between forced-line search and learned behaviour.

## Run from the checkout

Use the [development environment](../../CONTRIBUTING.md#set-up) or install the checkout
with NumPy alone. The first compiled run can take longer. From the repository root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/tcfd/life.py
python -m pytest -q tests/test_tcfd.py tests/test_tcfd_energy.py
```

For a paired screen on the same cues, run

```sh
arms="tcfd compact history full awake founder frozen elman random raw raw_compact raw_history raw_full"
python benchmarks/tcfd/life.py --arms $arms --seeds 0 1 2 --out blocked_receipt.json
python benchmarks/tcfd/life.py --arms $arms --seeds 0 1 2 --revisit --out revisit_receipt.json
python benchmarks/tcfd/life.py --arms raw raw_compact raw_history raw_full --seeds 3 4 5 --out confirm_receipt.json
```

Every run writes a [Cadence receipt](../../docs/evaluate.md#receipts) with actions,
per-cycle counts, private decisions, source hashes and execution details. Verification
checks canonical bytes, digest and source identity. The experiment is synthetic.
Seeds 0–2 are development examples. Seeds 3–5 give a separate check of the raw-input
arms after selecting that comparison. Do not pool those two panels for selection.

## What is borrowed from Transformers?

[Hugging Face Llama](https://github.com/huggingface/transformers/blob/71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405/src/transformers/models/llama/modeling_llama.py#L180-L217)
computes an attention-weighted sum of values. The
[causal window](https://github.com/huggingface/transformers/blob/71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405/src/transformers/masking_utils.py#L75-L98)
limits visible positions. Here we test the corresponding functions using Cadence's
existing settlement and [recall](../../docs/memory.md#the-recall-memory-in-full).

| Transformer function | Operation in this experiment |
| --- | --- |
| Embedding | A four-unit code learned locally from six inputs, or the visible one-hot event in the raw control |
| Causal attention and cache | Read up to four slots from earlier frames. The held query depends on the current code and previous cortex. A slot gets weight proportional to exp(query · key / temperature − recency × age + position terms). Address learning uses reward eligibility. |
| Residual processing | A reciprocal association region settles with its working trace and the read held fixed. A confirmed choice needs a qualified settle. |
| Output logits | The motor population issues the choice. No external decoder or teacher supplies a solution. |

The memory is updated after the accepted moment. Recall selection stays fixed during
each solve. The experiment does not train a Transformer or compare its efficiency
against an LLM. No Hugging Face runtime or downloaded weights are needed.

## Life and credit assignment

Each founder lives 11 episodes of 96 scored decisions each. Within each episode the
body draws independent bits with a generator separate from policy sampling.

| Episodes | What the agent sees | Environment payoff |
| --- | --- | --- |
| 1–3 | A0 or A1 | +1 for choosing 0 or 1 respectively, −1 otherwise |
| 4–7 | B0 or B1, then the identical query Q | +1 for the corresponding choice at Q, −1 otherwise |
| 8–11 | The same observations | The paid choices at Q reverse without warning |

In the spaced schedule (`--revisit`), every 16th trial after episode 3 presents the old
direct task instead. This trades 48 new trials for 48 old ones. Revisit hits are separate
from context and reversal scores. The policy receives no rule, target, phase or success
threshold. At the start of a context episode the cue gets one unscored action paid zero.
Later cues are sensed with `wait` while the previous outcome is in flight. The next
`live` call takes that outcome once, by decision ID, and answers Q. A final end frame
delivers the last reward with `done=True`. Its unused motor proposal is counted, then
discarded by reset. Reset clears temporary context and keeps arousal, parameters and
durable stores. A refused solve aborts the run. There is no fallback answer.

**Drive and judgment.** The small recipe uses the first 30 moments for exploration.
Thereafter [arousal](../../docs/life.md#routine-and-repair-live) depends on surprise
and unmet reward needs. Aroused choices sample, keep eligibility and learn from actual
outcomes. Calm choices still pay for settling. The actor discounts future rewards at
zero here because each measured payoff belongs to a single choice.

**Private check and topology.** The controller keeps at most one episode of actual
cue, prompt, action and reward tuples. At an error rate of at least 25%, it looks for
opposite payoffs for the same choice and prompt following two distinct cues. It privately
settles those two witnessed sequences from the cleared boundary. If the motor winners
agree, or either activation gap is below 0.1 (the policy temperature), it requests
one [growth](../../docs/grow.md) operation. This is a hand-set heuristic. Private
responses can trigger growth but cannot change a score, overwrite a real choice or
create a training label. The branch simulates the brain's response to supplied frames.
It establishes neither a learned transition model nor subjective consciousness.

Growth adds initially silent projections from one history block and the bounded
recall and successor ports. Later local updates can make them active. Parameter,
optimizer and arousal state carry over. A grown brain cannot grow again in this
experiment. The receipt separates available edges from nonzero read weights. Even
nonzero weights alone cannot attribute a correct answer to a particular connection.

## Screen against simpler explanations

| Arm | Difference |
| --- | --- |
| `tcfd`, `raw` | Conditional growth with a learned code or raw events respectively |
| `compact`, `raw_compact` | Same starting brain, no growth |
| `history`, `raw_history` | Same decision rule, add only the preceding event |
| `full`, `raw_full` | Grow the same initially silent parts before the first trial |
| `awake` | As full, with threshold zero to keep learning and sampling |
| `founder` | Standard System 1 with arousal, including its default memories and width |
| `frozen` | Compact brain after episode 3. Follow each later stream through private greedy simulation, with no feedback or writes. |
| `elman`, `random` | Online recurrent actor-critic from the shared competitors module, or uniform random actions |

For each seed require at least 80% correct on the final episode of **each** phase and
both old cues correct on separate feedback-free probes after acquisition and after
reversal. The probes start from a clean boundary without changing the live brain.
The random arm has no old-skill probe. This tiny screen tests retention of two cues,
with no unseen vocabulary or long-term generalization claim. Compare costs only beside
behavior and exposure. Favor a simpler passing control unless a larger circuit earns
its cost on fresh streams.

**Work and energy.** For each cycle, multiply graph sweeps (forecast, answer,
eligibility, feedback, waits and growth probes) by the number of synapses before growth.
This is a structural work proxy. Code sweeps are separate. Private branches restore
code counters. Neither count includes all residual checks, address computation, memory
traffic, growth or optimizer work. Elman reports its own analytic MAC ledger.
Cycle elapsed time and optional Linux powercap package joules include growth, resets
and bookkeeping. Initial construction, reporting and separate old-skill probes are
outside that interval. Probe sweeps are recorded separately for Cadence. Package
readings include other CPU users. Use an isolated machine and cycles shorter than
one counter wrap. Missing, incomplete or visibly wrapped readings produce null.
Do not convert sweeps, time or residuals to joules.

## Continue the same brain

At a completed cycle the body has no pending feedback. This example saves that
boundary, reloads the acquired brain and runs the next cycle.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from cadence import Brain
from benchmarks.tcfd.life import Life, world

stream = world(0, 96)
agent = Life("raw", 0)
for _ in range(4):
    agent.cycle(next(stream)[1])
with TemporaryDirectory() as directory:
    path = agent.brain.save(Path(directory) / "brain.npz")
    agent.brain = Brain.load(path, backend="cpu")
print(agent.cycle(next(stream)[1])["work"])
```

On a new process recreate the same stream and advance it by the completed cycle
count. For a mid-episode save retain the body's cursor, evidence so far and pending
reward with its decision ID as well as the brain. The tests exercise pending feedback
across a save with an intervening cue.
