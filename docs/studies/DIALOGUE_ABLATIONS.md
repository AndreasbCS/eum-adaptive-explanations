# Dense dialogue mechanism ablations

## Run

Use the repository's development environment (see the README). This controlled study evaluates opt-in EUM dependency profiles and strategy controls, without modifying the interactive application.

In Spyder:

```python
root = "/path/to/adaptive-explanations"
runfile(root + "/run_experiments.py", args="ablation", wdir=root)
```

The plan is `configs/experiments/dialogue_ablations.json`. Results are saved in a timestamped directory under `results/dialogue_ablations`. The default run includes full reference validation, probability and topic-count sweeps, a repeated real-trajectory timing experiment and all figures. The empirical curves are not smoothed, resampled, or jittered. Intervals are explained below. Exact expected probabilities are also supplied, avoiding reliance on Monte Carlo noise for mathematical claims.

Options:

* `--replicates 20000` doubles the synthetic seeds per cell, within the memory guard; reduce `scale_max_topics` in a copied plan if increasing seeds would exceed the guard for a larger assessment bank.
* `--skip-runtime` skips the separate (relatively slow) real timing benchmark. Its runtime figure will correctly be omitted.
* `--plan path/to/custom.json` uses a different explicit plan within the declared limits.
* `--plot-existing results/dialogue_ablations/<timestamp>` regenerates plots, computing only the deterministic complementary strength diagnostic if missing. It does not rerun the timing benchmark.

Automated tests:

```python
from pathlib import Path
import unittest
root = Path("/path/to/adaptive-explanations")
suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_dialogue_ablations.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
```

## Factors

All conditions share the same protocol, vocabulary, exact DF-QUAD, priors, frozen evidence, assessment responses, goal and two-use-per-item allowance. The generated fixture has one consistent shared operation, independent topics with distinct singleton claims, front-loaded OPEN/PRESENT, and positive/negative assessments. Topic bank order is predeclared. Corrective PRESENT is a strategy choice, not a new observation type. The original framework's normative EUM has all eight dependencies; the partial profiles below are experimental ablations, not alternate definitions of EUM.

### Temporal dependencies: 2 × 2 factorial

| Profile | PEN | NEP |
|---|---:|---:|
| minimal | off | off |
| pen | on | off |
| nep | off | on |
| pen_nep | on | on |

The four paired conditional contrasts add PEN with NEP held off or on and add NEP with PEN held off or on. This distinguishes their simple effects; do not identify their joint effect with either individual relation. The complete profile is normative.

### Strategy controls

| Policy | Per-topic threshold stopping | Assessment allocation | Corrective PRESENT |
|---|---|---|---|
| fixed_twice | No | Predeclared two passes | No |
| fixed_threshold | Yes | Same predeclared two passes, halted at threshold | No |
| adaptive_no_remedy | Yes | Original negative-targeted retry (direct retry) | No |
| adaptive | Yes | Original negative-targeted retry | Yes |

Three nested matched contrasts:

1. **Early stopping:** fixed_threshold minus fixed_twice. The assessment order and cap are identical; only earlier closure changes.
2. **Targeted allocation:** adaptive_no_remedy minus fixed_threshold. Both stop at threshold and omit corrective PRESENT. The fixed schedule can repeat a previously positive item; the adaptive schedule retries a genuinely negative item once, and otherwise uses previously unasked items. This identifies the effect of this allocation choice, not simply positive/negative input. The allowance of two uses/item is identical, the actually used count can differ.
3. **Remedial presentation:** adaptive minus adaptive_no_remedy. Same targeted allocation, except the corrective presentation is actually emitted before the retry. Under the deliberately exogenous response-indexed grade generator, it cannot change the user responses; equality of success rates is the expected negative control, not a verdict that real explanations are ineffective. The contrast measures formal cost of the presentation, not causal learning.

The fixed-threshold control is a diagnostic capacity-witnessing baseline on this fixture, not recommended as a human dialogue policy: repeating previously positive checks can inflate modeled understanding. The original adaptive strategy has not been silently refined.

## Scale and computation

Default conditions: 5 topics, 3 questions/topic, threshold .80 or .90, priors K=.40 U=.20 N=.50, request=.80, positive/negative observation strengths=.60; all four dependency profiles × four policies = 32 threshold/profile/policy combinations. Stochastic probability points are 0, .005, …, 1, each 10,000 matched seeds (64,320,000 classified dialogue configurations, 6,432 cells). Nested topic counts 1,…,100 at p=.90 add 32,000,000 classifications (3,200 cells). These are **composed outcome evaluations**, not 96.32 million separately executed full dialogues or independent participants.

This computation is possible because each topic contributes a separate EUM component with no cross-topic edges. In the complete generated fixture, the shared operation occurs once; every topic is opened and presented before assessment, and an answer depends only on the topic-local response index and seed. All responses are binary, no reopening or unseen operation is allowed. At fixed policy the assessment selection/closure of a topic is determined by its local state (other topics affect scheduling, not its relative local order). A final global successful completion requires each topic's local success; local failure may lead to one global clarification/abort instead of separate failed terminal states. The budget is the generous horizon from Config, not an arbitrary smaller truncation. Conditional capacity is an analogous conjunction of topic-local prefix-crossing bounds.

We explicitly enumerate every one of the 64 binary histories of length 6 for each of the 32 combinations (2,048 actual one-topic dialogues, all protocol/faithfulness checked). Let H_i be an indexed response history per topic. Success for a seed is the conjunction of the lookup outcome for its H_i. For **successful** dialogues only, count moves as 1 + sum(local moves - 1) because each local success includes the shared COMPUTE. We never infer abort length by this formula. We check the success, conditional capacity and, on success, exact measures of cost against 2,048 fully executed multi-topic quotient trajectories; 48 small cases additionally match the original exhaustive engine at every move, argument, strength, observation and status. These finite checks support the restricted factorization, not a universal proof for other strategies or richer dialogue semantics.

For each probability p, the exact local expectation is the sum over successful bit histories h of p^(#P(h)) (1-p)^(6-#P(h)). Raise to the number of independent topics for exact goal-attainment probability. All exact rates appear in data tables; confidence bands on empirical curves quantify finite-seed Monte Carlo uncertainty, not uncertainty of the exact probability under the assumed response generator. Same counter-keyed pseudo-random seed/topic/response index is used for all cells; p cutoffs use integer comparisons. Seeds are reused across treatments, probabilities, thresholds and topic counts; comparisons are paired, not independent samples between grid points.

## Figures and bands

1. **Runtime scaling:** seven warm randomized-block repetitions at every integer topic count (seven unique policy/profile cells per count; full adaptive with PEN+NEP shared between panels); 4,900 actual timed quotient executions. Alternating N/P script, 3-item bank, θ=.80, measured median and IQR on linear x/log y axes. Different strategies may have different trajectory lengths. Technical repetitions measure timing variability, not a sampling distribution over users. Do not compare with unmeasured generic-engine runtime.
2. **Dependency success:** four profiles under full adaptive policy across 201 p values, two thresholds; Wilson pointwise 95% bands.
3. **Dependency topic scale:** 1…100 topics under fixed p=.90, nested prefixes; pointwise Wilson bands.
4. **Individual dependency effects:** paired differences for four simple effects, holding the other dependency fixed. Intervals subtract the 97.5% Wilson limits of each of the two discordant proportions (approximate conservative pointwise 95% interval). Not simultaneous coverage across the grid.
5. **Threshold crossing directional diagnostic:** evaluate a forced complete history independently of dialogue stopping, count occurrence of recovery crossing after a negative/positive or loss crossing after a positive/negative. A zero event rate means no crossing at that particular threshold, not no effect on strength.
6. **Strength response magnitude:** for each forced complete local history, measure largest increase in U following a positive that follows earlier negative evidence, or largest decrease in U following a negative that follows earlier positive evidence. Set zero for no qualifying change. Empirical mean and normal-approximation pointwise 95% Monte Carlo mean intervals; exact mean in CSV. This does not conflate graded responsiveness with threshold crossing.
7. **Strategy success:** four policies at full dependencies. Overlapping curves are not separated artific­ially. Direct-retry and remedial retry have identical success in this exogenous feedback fixture.
8–9. **Strategy paired effects:** success-rate differences and successful paired move differences separately for θ=.80 and .90. Cost panel median/IQR over seed pairs in which both succeed; omit cells with fewer than 30 such pairs. No efficiency claim from earlier failure.

## Files and reproducibility

* `plan.json`, `summary.json`, `manifest.json`: resolved study configuration, validation counts, source hashes and data hashes.
* `local_histories.csv`: all generated one-topic trajectories' metrics, history, exact strength and sequence digest.
* `probability_summary.csv`, `topic_scale_summary.csv`: sample denominator, success rate, intervals, exact probabilities; conditional capacity classification and successful cost statistics in the probability table.
* `paired_contrasts.csv`: signed discordance counts, conservative intervals and conditional cost statistics for all profiles and policies.
* `recency_diagnostics.csv`, `strength_reversal_magnitude.csv`: forced history diagnostic rates/magnitudes and exact expectations.
* `exhaustive_reference.json`, `composition_validation.json`: original-engine and complete special-case composition validations.
* `runtime_repetitions.csv`, `runtime_summary_ms.csv`, `runtime_manifest.json`: real timed trajectories, replay hashes and IQR.
* `dialogue_ablation_figures.pdf`, individual PDF and PNG plots.

The exact history table plus deterministic counter hash and plan reconstruct every paired classified row without including a 96-million-row CSV. No claims are based on treating these repeated conditions as independent participants. All intervals are pointwise; do not interpret a band as simultaneous coverage. Under the current model no effect of remediation on human comprehension can be identified. Additional response-dependent models or independent human outcomes are required.

To repeat only the technical timing benchmark and regenerate figures from an existing result directory in Spyder:

```python
runfile(
    root + "/run_experiments.py",
    args="ablation-runtime results/dialogue_ablations/<timestamp>",
    wdir=root
)
```

This replaces the timing measurements in that experiment directory. Preserve the original directory before rerunning if the original machine-specific measurements matter.
