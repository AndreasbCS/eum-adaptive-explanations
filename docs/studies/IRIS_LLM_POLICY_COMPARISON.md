# Matched EUM-based and LLM explanation-policy comparison

This additive experiment reuses the `full` treatment of the existing matched Iris LLM-recipient study. No existing source, engine, configuration, cached response, or reference result is modified. With the standard plan it adds 150 independent LLM-policy dialogues and compares them with the 150 existing EUM-based dialogues (the other 450 control dialogues are not repeated). Run after stopping or completing the earlier experiment.

## Design

For each of 150 Iris observations, the original study fixes one stratified out-of-fold classifier and XAI context (five folds, seed 1729). The same case, feature attributions, counterfactual, reference value, natural-language presentation and assessment bank, formal move horizon, max two attempts per assessment, recipient prompt and model snapshot, and hidden external evaluation tasks are used in both treatments. The new policy receives public dialogue history, candidate bank moves and remaining formal moves, not the EUM, private rubric, evaluation queries, gold answers, or external grades. Both treatments execute the same required initial topic requests and grounded responses; thereafter the LLM selects among eligible grounded presentations (including remedies), checks, clarification and closes. It cannot generate new claims or illegal moves. All calls are separate and stateless; the same pinned LLM is used in separate recipient, policy and assessment roles. Cache is isolated by treatment and case. A coverage-only goal replaces the EUM goal gate for the comparator; the engine's EUM is maintained only as an unaided shadow for the pre-existing transition and audit machinery. Comparator EUM strengths, calibration and EUM goal success are not defined.

This comparison isolates **grounded policy selection**, not unrestricted LLM dialogue generation. The original fixed user scheduler opens all topics and answers checks; a clarification request once all topics are opened ends the dialogue without a further answer. This is disclosed in the selector prompt. Front-loaded evidence and the finite bank may reduce differences between policies. The EUM reference was run earlier, so API execution order is not randomized across arms; the pinned snapshot does not eliminate service-level effects or stochastic response variability. One run per case/arm is not sufficient to estimate within-case LLM variability. Iris rows, classifier folds and tasks share dependencies; intervals and paired t tests are conditional descriptive/sampling summaries for these fixed contexts, not independent human participants or a generalization to arbitrary datasets. No real human comprehension is measured. Any claimed superiority must follow the actual outcomes.

Primary endpoint: terminal accuracy across all independently scored held-out tasks (one accuracy per original case, equal case weights). Secondary: compositional task accuracy, checkpoints at 0/10/20/40 formal moves, dialogue verbosity, moves, checks, coverage and API usage. Terminal values are carried forward beyond termination; the checkpoints are observed, not interpolated. No EUM-only outcome is counted as a failure for the LLM policy. Case-level paired bootstrap (2,000 replicates) and differences in percentage points; secondary comparisons are exploratory. Only after all planned pairs complete is the single primary paired t test reported; if combined with the earlier study's primary contrasts, correct the combined family for multiplicity. This is an additional comparison designed after the earlier pilot, not preregistered before that pilot. Cases without both complete records excluded from paired estimates, never imputed; unfinished, aborted and completed are distinguished (engine-aborted dialogues with terminal grades are included). 

## Run in Spyder

Run from the repository root using the existing matched-study components. Do not overwrite previous study files. Use the same interpreter/packages and source version as the existing study. No separate subscription or additional API key is needed. The launcher loads the API key/model using the existing project setup and uses the model frozen in the earlier study plan.

```python
import unittest
from pathlib import Path
root = Path("/path/to/adaptive-explanations")
suite = unittest.defaultTestLoader.discover(
    str(root / "tests"), pattern="test_iris_llm_policy_comparison.py"
)
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
```

Pilot on the first 15 balanced, planned cases (five folds × three classes):
```python
runfile(
    str(root / "run_experiments.py"),
    args="llm-policy --max-api-calls 15000 --soft-usd-stop 15 --max-new-trials 15",
    wdir=str(root)
)
```

Resume to the full 150 using the same output directory, removing the new-trial cap:
```python
runfile(
    str(root / "run_experiments.py"),
    args="llm-policy --max-api-calls 15000 --soft-usd-stop 15",
    wdir=str(root)
)
```

Both caps apply to the cumulative *new study*, not the previous study. The USD stop uses the recorded rates from the previous study and known tokens only; it is not a guaranteed billing limit (the final request may overshoot, and failed/unknown-token calls may cost money). Completed results and cached responses survive interruptions. A call interrupted before recording a receipt may be repeated on resume and counts against the request cap. API errors stop without silently switching the model or retrying. No reference calls are issued by this launcher. If needed, explicit paths are `--reference results/iris_llm_study/matched_150 --output results/iris_llm_policy_comparison/matched_150`. Both studies must be stopped before analyzing. A stale lock after a killed process should only be removed after confirming the corresponding process is no longer running.

```python
runfile(
    str(root / "run_experiments.py"),
    args="llm-policy --analyze-only",
    wdir=str(root)
)
```

The analysis directory contains paired metrics, per-case differences, task-family contrasts, checkpoints, coverage, individual task marks, and PDF/PNG figures. Upload only `results/iris_llm_policy_comparison/matched_150/iris_llm_policy_comparison_results.zip` for combined analysis. This archive includes the reference full-arm receipts and new-arm results, not API credentials. API usage is stratified by selector vs other requests. The values in `progress.json` report known cumulative new-study token costs. All previous controls remain in the previous results directory.

## Implementation

- `policy.py`: strict structured option-ID schema, public transcript, eligible candidate generation and deterministic immediate-response path.
- `runner.py`: frozen plan identity, same original sources/interpreter, case equivalence checks, isolated ledger, receipt validation, sampled no-API replay in all five folds, resume.
- `analysis.py`: matched-only summaries, task-family and prefix plots, audit-linked archive.
- `test_iris_llm_policy_comparison.py`: offline mock checks for strict IDs, no shadow-EUM dependence, interruption/resume, reference immutability, analysis and corrupted receipt rejection.

The reference source hashes do not include these additional files, so the existing study may continue using its exact original implementation. The experiment itself requires live API calls; offline tests are validation of software, not performance evidence.
