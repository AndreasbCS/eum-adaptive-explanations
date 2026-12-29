# Unified dialogue ablation figures

## Run

Run from the repository root after producing a dialogue-ablation result directory. This comparison consumes previously generated data and preserves the earlier experiment source and configuration.

In Spyder:

```python
root = "/path/to/adaptive-explanations"
runfile(root + "/run_experiments.py", args="ablation-comparison", wdir=root)
```

The runner finds the newest source experiment in `results/dialogue_ablations/`.
It verifies the source plan and history/probability/scale table hashes before
reconstructing matched seed classifications. Specify a source explicitly with
`args="ablation-comparison --source results/dialogue_ablations/<timestamp>"` if needed. If no source
experiment exists, run `python run_experiments.py ablation` first. If you have the separate archive of reference results, the tables in
`source_reference/<source timestamp>/` can also be used as input.
The new analysis is written under `results/dialogue_ablation_comparisons/`.
To redraw an existing comparison result, use
`args="ablation-comparison --plot-existing results/dialogue_ablation_comparisons/<timestamp>"`.
No server or API key is needed. The default resolution of the new parameter grids
is 1/200; use `--grid-denominator 100` for a quicker sweep (a multiple of 20,
between 20 and 400). The probability grid and topic-count sweep reuse the
source plan exactly. The runtime curve reuses the measured source repetitions;
if no timing data exist the runtime figure is omitted.

## Scientific setup

Seven distinct configurations share the same generated fixture, priors,
response-history generator, evidence, operation, assessment allowance and goal:
full, without PEN, without NEP, without both, without corrective presentation,
fixed order with threshold stopping, and fixed two-pass order without stopping.
The last two are nested strategy controls, not single removals from the full
policy. The fixed threshold strategy is a capacity-oriented diagnostic, not a
recommendation to repeat already-positive assessments in human dialogues.

The source default uses 10,000 matched synthetic seeds per cell, five topics,
three assessments per topic (at most two uses per item), p = 0.90 for scaling,
weights PU = NU = 0.60, and thresholds 0.80 and 0.90. The full factorial figure
shows all 4 x 4 profiles and policies at each source threshold. The new sweeps
add:
- Threshold: all 0.005-spaced points strictly above the initial U = 0.52 through 1.
- Positive observation base strength: 0 to 1 in steps of 0.005; negative
  strength stays 0.60 and threshold defaults to the lower source threshold.
- Temporal response reversals: initial response fair, then conditional switch
  probability q in [0,1] with 0.005 spacing. This preserves the marginal
  probability of positive evidence at 0.5 while varying serial dependence.
  At q=0 a topic's responses are constant; q=1 they alternate. History
  probabilities are computed exactly as 0.5 * q^switches * (1-q)^stays.
- Finite dialogue budgets: every integer from 1 to the source fixture's
  generous horizon (116 moves for five topics and a three-item bank).

Every synthetic seed has the same topic-local indexed response histories for
all treatments; all probability grids and parameter axes reuse those seeds.
Unchanged cells match the old counts and exact rates.

## Composition and validation

The composition restriction is the one documented in DIALOGUE_ABLATIONS.md:
independent topic EUM components, shared consistent COMPUTE, front-loaded
OPEN/PRESENT, binary exogenous responses. Success is the conjunction of local
success; for completed trajectories the move count equals
1 + sum(local successful moves - 1). Do not use this count on aborted runs.
At a finite budget B, success holds iff the same untruncated trajectory succeeds
and its full completion length is <= B, because the budget does not affect the
strategy's next-move choice before exhaustion.

For new threshold/positive-weight combinations, local dialogue results may be
reused exactly when the predicate U(prefix) >= theta has identical truth values
for every binary prefix of the local response bank. In a one-topic binary
fixture, the policy uses only these threshold predicates, item-use counters and
response signs to decide its moves; changed magnitudes do not affect that local
sequence. Otherwise every one of the 64 histories is executed and audited.
The runner also samples fresh full multi-topic trajectories across each new
sweep, tests finite budgets against actual truncated dialogues and samples
uncached local re-executions. This is a validated fixture-specific composition,
not a blanket theorem about arbitrary dialogue strategies. See the counts in
comparison_summary.json and the test log.

## Figure index and interpretation

1. Unified overview, six panels (goal attainment and successful cost across
   response probability and threshold; topic attainment and measured runtime).
2. Seven configurations across positive-response probability at both thresholds.
3. Seven configurations across topic count, success and conditional successful cost.
4. Paired relative success-rate differences (percentage points), full = 0.
5. Paired relative dialogue costs among jointly successful seeds, including a zoom
   excluding the fixed two-pass schedule.
6–7. Full factorial of 16 configurations at the two source thresholds.
8. Threshold and positive-base-strength sensitivity.
9. Temporally dependent feedback (response-reversal probability).
10. Finite-budget effectiveness and restricted completion-effort trade-off.
11. Actual measured quotient runtime of seven configurations and their timed
    trajectory move counts, including failed trajectories.
12. Independent forced-history strength-revision diagnostic from the source run.

Success bands: pointwise 95% Wilson intervals for the finite Monte Carlo seed
sample. Paired effect bands: conservative pointwise intervals from discordant
seed counts. Successful moves: median and IQR, hidden where fewer than 30
successes (or 30 joint successes for paired differences) are observed. Budget
trade-off: if T is the successful completion length and infinity otherwise,
the horizontal coordinate is E[min(T,B)], assigning non-completion the full
budget rather than pretending that early failure is efficient. It is not the
actual mean number of moves executed before abort. Vertical bands are Wilson
intervals; horizontal uncertainty is not displayed.

Runtime: prior actual warm randomized-block repetitions, median and IQR,
alternating response script and threshold 0.80, log time axis. Distinct outcomes
and move counts can affect runtime. No noise, data jitter or smoothing is
introduced. Curves may legitimately coincide, and intervals can be narrow.
All intervals are pointwise, not simultaneous. The data are synthetic; the
exogenous grade model cannot establish causal effects of remedial text on people.
Model attainment is not externally verified comprehension.

## Output files

unified_summary.csv contains absolute rates, exact expected success probability,
success counts, intervals and conditional cost; relative_summary.csv contains
paired contrasts against the full framework; budget_summary.csv contains the
budget curves; factorial_probability.csv is the verified earlier factorial data;
unified_runtime_ms.csv summarizes actual source timings. comparison_summary.json
contains provenance and verification, and comparison_manifest.json hashes the
output and analysis code. Individual figures are PDF and PNG; combined PDF is
also provided. Source runtime/strength data are copied when available.

## Tests

```python
import unittest
suite = unittest.defaultTestLoader.discover(
    root + "/tests", pattern="test_dialogue_ablation_comparison.py"
)
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
```
