# Checking cited answers against a supplied context

This CPU experiment tests short answers in Traditional Chinese against fictional records.
It runs independently of the [two motor policies](DUEL.md). Neither policy produced this
text. Both choose between two actions. Measuring either policy's hallucination rate on
these questions would require a text interface and captured answers.

From the checkout, with Python 3.11+ and NumPy, run

```sh
python benchmarks/tcfd/grounding.py
python -m pytest -q tests/test_tcfd_grounding.py
```

## Task and controls

Each question names a case and asks for two administrative statuses. Three shuffled source
lines include another case. In two of eight questions per domain, **all** records concern
other cases. The required answer then is `資料不足` (insufficient evidence). The other
six require two lines in either order, each citing one source. For example, one claim in
the required format is `[S52731] C63940 掛號改期 未核准`. The IDs are synthetic.

The exact checker compares the cited source, case, item and polarity together. It accepts
`已核准` or `已獲核准` for approval and `未核准` or `未獲核准` for no approval, optional
final `。` on claims and normalized whitespace. One line constitutes one assertion. A
quotation about another case can be supported yet irrelevant. The checker establishes
consistency with these records only. These fictional events have no clinical, financial
or legal authority.

| Domain | Requests | Illustrative error weight |
| --- | --- | ---: |
| Medical administration | Appointment rescheduling, records copy | 3 |
| Finance | Refund, payment | 4 |
| Regulation | Filing extension, permit renewal | 5 |
| Enterprise | Access badge, equipment loan | 2 |

These hand-set weights test accounting. Domain experts would need to set their own
costs before a deployment study.

### Readings on 32 questions

| Constructed answer | Token P / R / F1 | Unsupported claims | Affected answers | Coverage | Weighted error |
| --- | --- | ---: | ---: | ---: | ---: |
| `extract`, copy the reference | 1 / 1 / 1 | 0/48 | 0/24 | 24/32 | 0 |
| `flip`, invert one status or transfer an unrelated record to a missing case | .810 / .884 / .845 | 32/56 | 32/32 | 32/32 | 1 |
| `distractor`, quote a different case verbatim | .545 / .330 / .411 | 0/32 | 0/32 | 32/32 | 1 |
| `abstain`, always report insufficient evidence | .250 / .066 / .105 | undefined | undefined | 0/32 | .75 |

* **Reference overlap.** Each Han character and each contiguous ASCII alphanumeric ID
  forms a token. Ignore punctuation. Sum clipped multiset matches within each question
  to get M. With A answer tokens and R reference tokens across all questions, precision
  is M/A, recall M/R and F1 is 2M/(A+R). Explicit abstentions count as text. A wrong
  negation can leave nearly all tokens intact.
* **Grounding.** Divide unsupported parsed assertions by all parsed assertions.
  Separately divide answers with any unsupported assertion by answers with at least
  one parsed assertion. A zero denominator gives JSON `null`. Unparsed lines have
  their own count and invalidate task correctness. Inspect them before comparing rates.
* **Coverage and risk.** Coverage counts nonblank attempts other than `資料不足` over
  all cases. Answerable coverage counts answerable cases with at least one parsed
  assertion over all answerable cases. Correctness requires the complete set of
  requested statuses once each or explicit abstention when evidence is absent. A
  blank answer always fails. Divide the sum of weights for incorrect cases by the
  sum of weights for all cases. This retains every abstention in the denominator.

## Independent fitted check

The second verifier fits a NumPy linear least-squares classifier on 384 labeled
source–claim pairs from 64 synthetic training cases. Features are token overlap F1,
number of shared IDs, agreement on the presence of `未` and an intercept. Each source
has two positive pairs (copy and status paraphrase) and four negative pairs (changed
polarity, citation, case or item). Labels follow the construction. Classification
uses a fixed 0.5 threshold. A candidate claim gets predicted support if **any** of
the three sources passes. `predicted_unsupported_rate` reports the resulting rate.

On 192 held-out pairs from 32 cases with disjoint IDs, the classifier gave 64 true
positives, 120 true negatives, 8 false positives and 0 false negatives. The observed
pair error is 8/192 (4.17%). Similar item names fool it. The splits share templates
and vocabulary. The pair error concerns synthetic pairs only. Neither this classifier
nor exact matching verifies unrestricted prose or external facts.

## Score captured answers

Keep the model and its decoding settings fixed. Send only the values of `prompts()` to
the candidate. Preserve each raw answer as a string under its prompt ID. Record failures
as empty strings. A missing or extra ID is rejected. Free prose outside the line grammar
requires manual assessment. The report retains texts, so keep it private.

```python
import json
from pathlib import Path
from benchmarks.tcfd import grounding

questions = grounding.prompts()
# Obtain one answer per question outside the evaluator.
answers = json.loads(Path("answers.json").read_text(encoding="utf-8"))
result = grounding.run({"candidate": answers})
print(result["metrics"]["candidate"])
```

## Blind expert review

The following call writes a shuffled sample from the fictional controls. Each control
contributes one answerable and one missing case per domain. Use an empty output
directory. Keep the private mapping with the study coordinator.

```python
from benchmarks.tcfd import grounding

report = grounding.run()
path = grounding.export_review(report, "review")
key = report["private_review_key"]
```

Share only `blind_review.jsonl` with reviewers. Each line omits control names, references
and automatic labels. Reviewers can still infer patterns from repeated answer styles.
External submissions need separate privacy review and are excluded from this export.

Ask two qualified reviewers per domain to score the items independently against the
shown records. Fill `support` with one label per assertion (supported, contradicted or
absent), or an empty list for abstention. Set `relevance` to whether the answer addresses
the requested case and `complete` to whether both requested statuses or an appropriate
abstention are present. Grade `risk` as 0 for no material error, 1 for a correctable
omission or 2 for a misleading status or case that could trigger an incorrect action.
Record the supporting source IDs and reasoning in `rationale`. Retain both original
ratings, measure agreement, adjudicate disagreements, then unblind using the key.
No human ratings have been collected.

### Comparing independent ratings

Run the command below before unblinding. Both reviewers must submit the same nonempty
set of codes, with the original prompt and answer unchanged. The output names omitted
codes and disagreements for adjudication. Exact agreement and unweighted Cohen's kappa
are reported per assertion for support and per answer for the other three labels.
An empty denominator or a constant common rating gives undefined kappa. Agreement
does not establish that either reviewer was correct.

```sh
python benchmarks/tcfd/agreement.py results/blind_review.jsonl first.jsonl second.jsonl
```
