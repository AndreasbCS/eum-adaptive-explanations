# Matched single-model Iris LLM experiment

This study extends the keyed LLM pilot to a prespecified 150 held-out Iris cases, one model context per original row (repeat 0, five stratified folds, split seed 1729). Four distinct policies run on each case: `full` (adaptive QBAF), `static`, `reactive`, and `numeric` (EWMA). This is **600 dialogues**, one independent LLM response process per case/policy. The three-case pilot is used for planning costs, not pooled into the new study. The existing formal framework, EUM, XAI computations, explanation strategies, CHECK prompt, keyed external-task prompt, 39-task bank and scoring are unchanged. See [launcher compatibility](../COMMANDS.md) for resuming a study.

## Installation

Run from the repository root using development dependencies and the optional OpenAI integration. Preserve all prior result files and use a fresh output directory for a new plan.

The model is deliberately pinned to `gpt-4.1-mini-2025-04-14`, the resolved pilot snapshot. Published standard prices were $0.40 uncached input, $0.10 cached input and $1.60 output per million tokens, per https://developers.openai.com/api/docs/models/gpt-4.1-mini. The published shutdown date is 2027-01-14 (https://developers.openai.com/api/docs/deprecations). Check availability before starting. If the snapshot is unavailable, choose an exact accessible replacement model, a fresh output directory and explicit applicable `--rates INPUT CACHED OUTPUT`; do not combine models in the same experiment. The existing private API key configuration (`~/.adaptive-explanations/openai.json` or environment variable) is reused; no key is embedded or written to results.

## Spyder: run the tests

```python
import unittest
from pathlib import Path
root = Path("/path/to/adaptive-explanations")
suite = unittest.defaultTestLoader.discover(
    str(root / "tests"), pattern="test_iris_llm_study.py"
)
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
```

These tests use mocked API responses exclusively. They check exact fold coverage, per-trial cache isolation, cap/resume, cache replay, trace validation, partial analysis and paired inference. Do not treat mock outcomes as empirical results.

## Spyder: run a balanced first stage, then continue

Run the following using the same project and interpreter that completed the pilot. The first 15 cases comprise one instance per Iris class per fold. This stops after 60 new completed dialogues, **but the declared plan is already the full 600**. It is an engineering check and not an outcome-dependent selection of sample size. Do not inspect p-values to decide whether to resume; no significance tests are emitted until the planned study is complete.

```python
root = "/path/to/adaptive-explanations"
runfile(
    root + "/run_experiments.py",
    args=(
        "llm-study --model gpt-4.1-mini-2025-04-14 "
        "--max-api-calls 15000 "
        "--soft-usd-stop 15 "
        "--max-new-trials 60 "
        "--output results/iris_llm_study/matched_150"
    ),
    wdir=root
)
```

After the first 60 completed trials, continue with the same plan and directory, simply removing the `--max-new-trials` option:

```python
runfile(
    root + "/run_experiments.py",
    args=(
        "llm-study --model gpt-4.1-mini-2025-04-14 "
        "--max-api-calls 15000 "
        "--soft-usd-stop 15 "
        "--output results/iris_llm_study/matched_150"
    ),
    wdir=root
)
```

The call cap is cumulative, including failed attempts. The optional USD stop checks accrued **known** token cost before each new call; one in-flight request may exceed it, and unreported usage and fees are not covered. It is not a hard monetary spending limit. The current model must be exactly the requested resolved snapshot. HTTP failures, schema refusals and model mismatches stop execution instead of introducing hidden retries or switching models. Resume with the same command after resolving transient failures. Raising caps does not alter the design, prompts or model. Do not delete the ledger or completed trials to bypass a cap. One process only per output directory; if a force-killed process leaves `.run.lock`, verify the process is stopped before manually removing that lock.

The prior pilot shared requests across identical transcripts and treatments. This full study deliberately does not: it sends independent calls per trial and only reuses original trial receipts on interrupted/resumed or cache-only replay. That change preserves independence between policy runs and makes actual call counts higher than simply scaling the six pilot executions.

## Analyze interrupted output

After stopping the runner, use:

```python
runfile(
    root + "/run_experiments.py",
    args="llm-study --analyze-only --output results/iris_llm_study/matched_150",
    wdir=root
)
```

This needs no OpenAI key and issues no API requests. Each completed trial and individual API response are written atomically. The partial report identifies all completed trials and uses only cases having all four policies complete for paired comparisons, including dialogues with formal aborts. A paused or failed run can be resumed from persisted receipts; the formal dialogue of an incomplete trial is rebuilt from the beginning with its prior API responses, not re-sampled. Subsequent completed trials are hash-validated and skipped.

Result bundle: `results/iris_llm_study/matched_150/iris_llm_study_results.zip`, including full formal traces, evidence scopes, task banks, structured request/response receipts, usage ledger, case coverage, CSVs, and PNG/vector PDF plots. `analysis/summary.json` reports known costs and any attempted requests lacking usage information. Upload the ZIP after completion (or an interrupted checkpoint for descriptive analysis).

## Scientific analysis

Prespecified primary metric: terminal independently graded all-task accuracy. Three paired primary comparisons: full vs static, full vs reactive, full vs EWMA. Primary two-sided paired t-test p-values and Holm adjustment for the three comparisons are emitted only when all planned cases are present. Case-level percentile bootstrap intervals (2,000 replicates, original Iris row as the paired resampling unit) accompany primary and secondary outcomes. Transfer accuracy, 20-/40-move budget accuracy, topic-estimate MAE, formal goal attainment (full only), check counts, moves and explainer words are secondary descriptive outcomes. Shared trained folds and single stochastic realization per policy limit inference. Formal control coverage is never reported as EUM-goal success. No human comprehension or comparative human effectiveness claim is made. Neither sample size nor termination depends on observed statistical significance.

External assessments occur at 0, 10, 20 and 40 formal moves when reached, plus actual termination. Finished dialogues carry terminal scores forward; measurements suppressed because identical use the unchanged value. No interpolation between unmeasured prefixes, no claim of exact equal-word-budget comparisons from sparse data. An exact shared word-budget experiment would require an additional measurement design. Every execution retains the original protocol, faithfulness and terminal criterion checks; first selected case per fold receives extra formal audits and cache-only trace replay for all four policies. Formal aborts are data, not omitted.

## Cost estimate

Actual pilot: 24 requests, 51,708 input / 3,846 output tokens, no cached input; $0.0268368 at quoted standard prices. Average confirmation: 709.36 input, 6 output tokens. Average 39-task assessment: 3,377.31 input, 290.77 output tokens.

| Strategy | All-positive estimated requests | Mixed-path estimated requests | Mixed-path cost (USD) |
|---|---:|---:|---:|
| Adaptive QBAF | 1,100 | 1,741 | 1.44 |
| Static | 450 | 450 | 0.82 |
| Reactive | 2,250 | 2,902 | 1.95 |
| EWMA | 1,100 | 1,845 | 1.48 |
| Total | 4,900 | 6,938 | 5.69 |

The all-positive path assumes one confirmation per topic for full/EWMA and three for reactive, and the existing static costs per case. The mixed-path estimate uses actual move and check counts in the 40 recorded computational streams per case and strategy on these same 150 repeat-0 cases. This is a workload projection, not a prediction of the LLM's response distribution. The project uses the actual pilot per-request mean token counts separately for confirmation and external assessment. With no cached-input discount, estimates are $4.71–$5.69. If average input token lengths double, estimates are $8.40–$10.22. A $15 soft stop and 15,000 cumulative request-attempt limit provide headroom, not a guaranteed spend ceiling. The pilot involved roughly 55 seconds total execution time for 24 calls; extrapolating suggests approximately 3–4.5 hours sequentially, with substantial uncertainty.

To regenerate a cost estimate offline using the original pilot and case archives:

```bash
python -m experiments.iris_llm.costs --pilot iris_llm_pilot_results.zip --cases cases.zip --output results/iris_llm_cost_estimate.json
```

No live API calls were made in development or testing.
