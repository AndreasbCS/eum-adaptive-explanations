# Factorial ablation of EUM dependencies and PRESENT preferences

## Scope and dependencies

Run in the repository checkout with `requirements-dev.txt`. The factorial study operates on configured experiment plans and verified raw archives; it does not change the formal EUM, strategy, protocol, goals or replay formats. No running server or API key is required.

## Design

The four binary factors are encoded by the existing two categorical settings:

| PEN | NEP | observation_model |
| --- | --- | --- |
| 0 | 0 | minimal |
| 1 | 0 | pen |
| 0 | 1 | nep |
| 1 | 1 | pen_nep |

| Need in PRESENT preference | Quality in PRESENT preference | condition |
| --- | --- | --- |
| 0 | 0 | fixed |
| 1 | 0 | eum |
| 0 | 1 | quality |
| 1 | 1 | full |

These are ablations of particular implementation components, NOT ablations
of the entire EUM, dialogue strategy, or Co-12 taxonomy. The need component
uses the EUM estimated need strength in PRESENT comparison. The quality
component uses the existing coverage/compactness proxies in PRESENT comparison.
Compute preference, corrective presentation policy, scheduling, legal moves,
faithfulness, completion criterion, user response rubric, budget and all other
settings are held fixed within each block. Setting either preference to zero
does not remove the EUM-based completion threshold or corrective policy.
Only the pen_nep setting satisfies the declared normative eight-dependency
EUM; the other profiles are deliberately non-normative counterfactuals.

Each block has all 16 binary combinations, with identical resolved values for
all other trial fields. Scenario and script are blocking variables, not
independent participant samples. One deterministic run per cell suffices
for these exact comparisons. The two plans are distinct blocks, not one
causal comparison of thresholds or scripts.

| Plan | Threshold | Script profiles | Scenarios | Cells |
| --- | --- | --- | --- | ---: |
| factorial_ablation.json | 4/5 | positive, negative_then_positive | synthetic_machine@1, iris_classification@2 | 64 |
| temporal_stress_ablation.json | 19/20 | positive_then_negative, alternating | same | 64 |

In both, the move budget is 24, maximum attempts per check is 2,
and the existing exact XAI and reference DF-QuAD backends are used.
All remaining parameters retain the normal defaults. The default first
positive measurement yields understanding 101/125 = 0.808, enough to reach
the normal threshold. The stress threshold of 0.95 intentionally leaves
room for a subsequent negative observation. The alternating script can
expose both relations simultaneously. This is a mechanism stress test,
not a representative human response or a suggested deployment threshold.

## Run in Spyder

Run the main plan and its analysis:

```python
root = "/path/to/adaptive-explanations"

runfile(
    root + "/run_experiments.py",
    args="--plan configs/experiments/factorial_ablation.json",
    wdir=root
)
runfile(root + "/run_experiments.py", args="analyze-ablations")
```

Then run the separate stress plan and analysis:

```python
runfile(
    root + "/run_experiments.py",
    args="--plan configs/experiments/temporal_stress_ablation.json",
    wdir=root
)
runfile(root + "/run_experiments.py", args="analyze-ablations")
```

Both launchers create fresh timestamped directories. The analyzer selects the
latest complete raw archive by default; it rejects archives without complete
16-cell blocks (including the earlier sensitivity or pilot experiments).
For a specific recorded archive use the actual path printed by the runner,
e.g. `args="analyze-ablations --experiment results/experiments/<timestamp>"` in the analysis
runfile call, with `wdir=root`. Use `--output PATH` optionally to select a
new output directory outside the underlying raw archive.

The previous `python run_experiments.py analyze` remains available for vector figures,
strength trajectories and general pairwise tables. It can use either of
these raw archives as input with exactly the same CLI. The new factorial
analysis specifically decomposes the four binary components without changing
the general analyzer.

## Analysis definitions and output

The analysis performs the existing whole-directory replay verification before
accepting data, collapses technical reruns only if canonical results agree,
and rejects missing or duplicate factorial cells. It does not change the
raw result archives. Output is written to
`results/ablation_analysis/<experiment-directory>/<UTC timestamp>/`.

For a subset S of k components and fixed background z for all other components,
the exact conditional contrast is:

    Delta_S(z) = sum_{x in {0,1}^S} (-1)^(k - sum(x)) * Y(x,z)

The reported factorial effect is the equally weighted mean of these
conditional contrasts over all 2^(4-k) backgrounds. For a single component
this is mean(on - off); for two it is the mean difference of differences,
not the half-scaled factorial coefficient. All 15 nonempty subsets are
reported separately within each complete block (65 conditional contrasts per
outcome). No significance test, standard error or human-effect inference is
computed from this deterministic design. Missing endpoints propagate through
a conditional contrast. The block mean is undefined if any of its backgrounds
is missing; the number of defined backgrounds remains visible. In particular,
success-conditioned effort is only comparable when every participating cell
succeeds; all-outcome effort is always retained and cannot be interpreted as
successful-dialogue efficiency.

- `ablation_cells.csv`: treatment bits, full context, terminal outcomes,
  effort and observed temporal opportunities. Opportunities count ordered
  pairs of opposite observations in the same topic, even if the corresponding
  relation is disabled. Active attack counts must agree with the opportunity
  counts and the enabled/disabled treatment.
- `conditional_contrasts.csv`: exact values, participating cell IDs, signs,
  background settings, and signed contrasts for each main effect/interaction.
- `factorial_effects.csv`: complete-block mean contrast by metric, order,
  effect, topic and context; exact rational strings and floating representations.
- `component_pairs.csv`: each of the 32 one-bit toggles in a block.
  Records the common prefix of formal moves AND observations, first divergence
  or start of a missing suffix, eventual outcome and effort differences,
  and count of shared moves with different maximal-set cardinality.
  Equal cardinality does not prove equal sets or an inactive preference.
- `temporal_events.csv`: later opposite-type observations on an identical
  formal-history prefix of a PEN or NEP one-bit pair. Records before/after
  understanding under both profiles, after-value contrast and change contrast.
  No events after prefix divergence are attributed to a shared intervention.
  The equal-pre-event-understanding flag is a strength comparison, not a
  claim of identical EUM graphs. Repeated events can include accumulated
  effects from earlier enabled relations; they are not independent samples.
- `summary.json` and `ablation_manifest.json`: design counts, outcome and
  mechanism diagnostics, exact verified source digest/report and hashes of
  derived files and analysis source.

## Tests

Run `python -m unittest tests.research.test_ablation_analysis -v` from the repository root.
This suite covers exact main effects and interactions, incomplete blocks, missing endpoints,
enabled and disabled opportunities, PEN/NEP signed responses on matching prefixes,
divergence censoring, plan structure, verified exports and tamper rejection.

## Interpretation

The main plan is the end-to-end computational comparison at the normal
settings. The stress plan exposes revision and interaction mechanisms, not
a demonstration that the system should maximize success under continual
negative or alternating evidence. A shortened unsuccessful dialogue is not
evidence of improved efficiency. No difference in success in the tested
conditions does not establish that a component is irrelevant in general.
Coverage/compactness are implementation proxies, not validated complete
explanation quality. External outcome measurements, real users and independent
evaluation of natural-language extraction are still required.

## Local reference outcomes

Both complete 64-cell plans passed the formal audit and deterministic replay
for all 128 configurations. The main plan had 48 formal successes and 16
script aborts. All positive-script cells succeeded. All 16
negative-then-positive cells with PEN enabled succeeded; the 16 matched cells
without PEN aborted. NEP had no activation opportunity in the main plan.

The stress plan had 40 script aborts and 24 budget-exhausted dialogues,
with no formal successes. It was designed to exercise revisions under
difficult observations: all eight alternating-script cells with both relations
enabled contained both PEN and NEP attacks. The analysis identified 36 shared-
prefix PEN events and 64 shared-prefix NEP events in the stress plan.
At the first matched PEN event in the main negative-then-positive script,
estimated understanding changed from 4/25 to 41/125 (PEN off) versus 77/125
(PEN on). At the first matched NEP event in the positive-then-negative stress
script it changed from 101/125 to 41/125 (NEP off) versus 118/625 (NEP on).
These are formal internal state differences, not improvements or declines
in measured human understanding. The combined effect is not assumed monotonic
for mixed histories.

The main plan found no change in success from either individual PRESENT
preference factor; they did change some formal move histories. Therefore
report selection and effort differences, rather than inventing a success
advantage. The quality proxies do not constitute a validated Co-12 measurement.
