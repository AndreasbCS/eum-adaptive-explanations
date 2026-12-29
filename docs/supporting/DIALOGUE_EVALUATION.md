# Generated dialogue evaluation: matched strategies and goal attainability

## Research questions

This experiment evaluates the **actual explanation dialogue system** rather than
only QBAF or EUM operations. It runs the existing finite dialogue protocol,
engine, completeness goal and faithful-presentation criterion with exact DF-QuAD.
It asks:

1. How many formal moves are needed to attain a multi-topic explanation goal at
   different assessment capacities and budgets?
2. How do the PEN/NEP dependencies influence recovery from negative evidence,
   holding the scenario, response script and explanation strategy fixed?
3. How do adaptive stopping and corrective checking compare with predeclared
   fixed assessment schedules, both in attainment and dialogue effort?
4. When failure occurs, does a relaxed response-capacity bound exclude success,
   or is the goal compatible with the bound but not witnessed by this strategy?
5. How does the actual dialogue behave when a threshold is increased, or when
   the user responses are non-monotone, uncertain or heterogeneous across topics?

The file set is additive. It does not change the paper, production engine,
existing scenarios, prior experiment plans, or historical replay fingerprints.
Requires the earlier EUM structural study module (the independent exact oracle
and generic helpers). The scalability study is not required for execution.

## Run (Spyder)

```python
root = "/path/to/adaptive-explanations"
runfile(root + "/run_experiments.py", args="dialogue-evaluation", wdir=root)
```

A timestamped run folder is printed under `results/dialogue_evaluation/`.
Matplotlib is used for figures. No server, API key, sklearn/SHAP computation,
external QBAF-Py extension, or model training is required for these fixtures.
`--plan configs/experiments/dialogue_evaluation.json` is the default.
Copy the plan to make changes; `--no-plots` writes the numeric output only.
This engine enumerates candidate moves including all nonempty subsets of obtained
evidence; it is deliberately not benchmarked with dozens of distinct evidence
literals. A guard limits to four topics/literals and four assessment items per
topic, budget <= 64 and 200 distinct trials. No automatic truncation of invalid
plans. Four-topic cases may take substantially longer than smaller cases.

To reexecute and compare every record from the declared plan, check the source
fingerprints and verify the artifact checksums:

```python
runfile(root + "/run_experiments.py",
        args='dialogue-evaluation --verify "results/dialogue_evaluation/<timestamp>"', wdir=root)
```

Execution exceptions are not converted into unsuccessful dialogues. An incomplete
run without manifest is not a verified result set. Timing values are retained but
not compared in deterministic replay.

## Controlled design

Generated finite fixtures: each topic refers to a distinct atomic synthetic
proposition (recorded signal i is high), with one shared frozen operation returning
all the topic facts. Only faithful explanations of obtainable evidence are admitted.
For each topic there are 1–3 distinct confirmation utterances in the default study
(related paraphrases of the same proposition, **not independent human items**).
Each has a unique remedial presentation. The user's script is indexed by the
number of previous CHECK/ANSWER pairs on that topic, independent of presentation
content or the selected question. Every new topic is introduced following the
preceding required presentation, so several topics can be open at once, with
immediate request responsiveness preserved. Forced checks receive the declared
responses; after all topics have been introduced, a forced clarification ends the
script if no further introduction is available. The engine is not forced to report
successful termination, and the user script never supplies DK observations.

Defaults: base K=.4, U=.2, N=.5, observation weights request=.8, all others=.6,
threshold=.8, horizon=move budget=48. Every study cell is a deterministic,
fully resolved scenario and strategy configuration; no sampling of human users.

| Cohort | Design | Unique trials |
|---|---|---:|
| Core | 1,2,3 topics × 1,2,3 assessment items × positive/recovery script × six/eight dependencies × three strategies | 108 |
| Stress | 3 topics, 2 items, full dependencies; persistent negative, alternating, uncertain-then-positive, mixed by topic; three strategies | 12 |
| Threshold | 2 topics, 2 items, full dependencies, recovery; thresholds .6,.7,.8,.9,.95 × three strategies | 15 (3 overlap core; 12 additional) |

132 distinct configurations. Each cell has one observed trajectory. Counts and
proportions summarize the enumerated design; no p-values, confidence intervals,
independence of topics within dialogues or claims of population generalization.

### Strategy treatment definitions

All treatments use **the identical vocabulary, evidence, observation extraction,
EUM profile within a matched pair, formal protocol, goal and faithfulness**. All
retain the base `full` PRESENT preference (need and explicit quality proxies)
plus the original COMPUTE preference. They are alternative concrete strategy
instantiations of the existing framework, not three different formal systems.

- **Adaptive:** the existing `configure_chat` policy: stop checking understood
  topics, prefer question-specific remediation on negative evidence, prioritize
  the failed-item retry where available, then unused assessment items. The two-use
  limit is a retry preference, not an absolute protocol restriction.
- **Fixed one pass:** remove targeted repair priority, schedule every distinct
  assessment once in declared order irrespective of interim U. It still uses the
  shared EUM and threshold for topic closure, the common goal and faithfulness.
- **Fixed two passes:** same comparator but two complete passes through the bank
  regardless of response grade or interim threshold. This matches the nominal
  maximum two uses per item of the adaptive strategy's retry preference, although
  the adaptive policy does not repeat already-positive items to inflate U.

The fixed schedules are intentionally transparent computational baselines, not
recommended tutoring practices and not wholly non-adaptive agents. Their extra
repeated positive checks can increase internal strengths without any independently
validated increase in actual understanding. The contrast is a bundle (fixed
allocation/stopping plus no targeted remediation), not an isolated causal test of
one specific strategy component. The six-versus-eight dependency contrast is
separately matched within every strategy and core script. The former is a declared
ablation, not the amended paper's normative EUM.

## Bounds and interpretation of failure

For each topic, evaluate every prefix of the declared per-topic response script
up to the nominal cap (bank size for fixed-once, twice bank size otherwise) using
the independent exact topic-level DF-QuAD formula. The extracted request does not
change U, and there is no demonstration in this particular script. The maximum
of these scores bounds U *conditional on the assessment cap and script*. A cap
violation is not silently equated with impossibility; the observed per-item check
counts are explicitly checked. Every final success is checked against the bound.
If the relaxed score cannot reach theta for some topic, success is excluded in
that relaxation. If every topic can reach theta separately, scheduling, budget,
faithfulness and strategy may still prevent a successful dialogue.

For feasible topic prefixes, let r_i be the minimum number of assessment responses
needed for topic i to reach theta. Every successful dialogue under this fixture
and script must present and open/close every goal topic, obtain nonempty evidence
via the shared compute, and make both a check and an answer per assessment. Hence

    minimum moves >= 1 + 3*c + 2*sum_i(r_i)

This is a **necessary lower bound**, not an attained optimum. Some tasks incur
remediation or clarification overhead. If the check-use bound is violated, the
computed bound is not used to exclude success. Counts of observations and moves
include actual formal protocol actions; aborted trajectories are not counted as
cheap successes.

The success-by-budget curves show the fraction of these matched deterministic
traces with a witnessed successful completion by each integer budget 0–48. They
are not claims of all possible dialogues or every possible explainer strategy.
Because changing the horizon preserves the induced strengths in these minimal
models and the declared selector doesn't use the horizon for ranking, the natural
prefix boundary interpretation can be tested. The study actually reexecutes two
successful one-topic recovery cells (adaptive and fixed-two-pass) at the terminal
move count and one move below it, checks the entire common move/strength prefix,
and verifies the corresponding success / budget-exhausted statuses (four checks).
This finite check is not a general proof for arbitrary criteria, schedulers or EUMs.

## Figures

1. **Success-by-budget frontier:** empirical goal attainment over all integer move
   budgets, matched by response script, relation profile, topic and bank size.
2. **Phase diagram:** attainment across topic/assessment capacities after negative
   evidence; successful move count versus conditional capacity/budget exclusion.
3. **Observed vs attainable upper envelope:** compare success witness to the
   necessary-check/move bound; distinguish numerical-capacity issues from
   policy/budget non-witnessed feasibility.
4. **Matched strategy outcomes:** paired successes/failures and move counts among
   pairs that both succeed (with denominators exposed). No selection of successes
   without the corresponding outcome comparison.
5. **Move decomposition:** actual computational, opening/closing, presentation,
   clarification, check and answer actions for matched representative tasks.
6. **Recovery trajectory:** topic-wise U over actual formal dialogue moves;
   individual lines end at the last state, not artificially extrapolated.
7. **Threshold sensitivity:** final weakest-topic U and move count with success
   and unsuccessful marker types. Compare the strategy-specific policy gap.
8. **Response robustness:** stress scripts, worst-topic strength, recovery among
   topics with observed negatives (denominator visible; N/A if absent).
9. **Dialogue execution cost:** descriptive wall time and time per formal move.
   These are single runs of distinct treatment configurations, not technical
   replicate timings; engine-loop only, excluding setup, audit, export and plot.
   No LLM, XAI, memory or independent performance claims.

## Files and verification

- `records.jsonl`: resolved scenario inputs and exact deterministic move sequence,
  observations, active arguments, strengths and evidence for every state; terminal
  metrics and status. Reconstruct the global EUM from trial parameters and source.
- `trials.csv`: configurations, attained status, counts, conditional bounds,
  per-item cap integrity, timing and success-excess moves.
- `topics.csv`, `strengths.csv`, `moves.csv`, `move_timings.csv`: topic-level and
  move-level data joined via `trial_id`. Rational columns are exact strings;
  plotting uses decimal values only for display. Timing rows include any final
  script abort or undefined-strategy decision at the last move index, which is not
  counted as an additional formal move.
- `budget_validation.json`: matched boundary reexecutions.
- `summary.json`, `manifest.json`: counts, normalized plan, source and artifact hashes.
- `dialogue_evaluation_figures.pdf` and `figures/*.png`: nine figures (vector PDF,
  220 dpi raster copies, optional figures omitted for subset plans).

Every trajectory calls `audit_trace`: legal prefixes, induced model state sequence,
extraction, evidence accumulation, maximal strategy moves (including exhaustive
candidate check), faithfulness, and terminal goal/properties. The independent
capacity-bound calculation and exact replay are complementary, not replacements.

## Scientific limits

The results are a computational evaluation of controlled explanation dialogues.
A user confirming an explanation is not proof of actual understanding; no
inference on the efficacy of explanations or educational benefit follows from
these scripted user models. All claims in the task are frozen fixtures rather
than XAI output. The engine's combinatorial move space and exact arithmetic limit
this particular experiment's size. Stronger external validity needs independent
user-response models or a carefully designed human study. Realistic domain/XAI
scenarios and natural-language replay already available in the project remain
separate evidence, rather than being conflated with these synthetic sweeps.
