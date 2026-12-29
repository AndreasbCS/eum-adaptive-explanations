# Dense, controlled generated-dialogue evaluation

## Scope and dependencies

The generated-dialogue study runs with the development dependencies and uses exact rational reference/quotient computation. It does not require OpenAI, SHAP or QBAF-Py, or change the interactive application's policy.

In Spyder:

```python
root = "/path/to/adaptive-explanations"
runfile(root + "/run_experiments.py", args="scaled-dialogues", wdir=root)
```

All default trials are produced from the committed plan. Use `args="scaled-dialogues --replicates 10000"` for a much finer Monte Carlo estimate (1,230,000 stochastic dialogues on the 41-level grid; roughly ±0.98 percentage points at 50%, pointwise). Results are in a timestamped directory under `results/scaled_dialogues`. Do not pool independent study runs or count exact reruns as new samples. For plot regeneration use `args="scaled-dialogues --plot-existing results/scaled_dialogues/<timestamp>"`. The latter reads the CSV; compare its SHA-256 with the manifest before using it. To compare the original pilot records, supply `--reference-pilot <path-to-records.jsonl>`; the fresh exhaustive checks run automatically.

## Experimental design

| Family | Varied parameters | Fixed parameters | Number |
|---|---|---|---:|
| Topic scale | Every integer c = 1,…,100; positive-only vs negative-then-positive; minimal vs PEN+NEP; three strategies | 2 assessments per topic, θ=.80, positive and negative weights .60 | 1,200 |
| Parameter grid | θ=.50,…,.95 by .01; positive observation weight .20,…,1.00 by .02; three strategies | 3 topics, 2 assessments, negative then positive, negative weight .60, PEN+NEP | 5,658 |
| Stochastic | p=0,…,1 by .025; 2,000 seeded response processes per p; three matched strategies | 5 topics, 3 assessments, θ=.80, positive/negative weights .60, PEN+NEP | 246,000 |
| Total | | | 252,858 |

All three strategies share the same protocol, vocabulary, exact gradual semantics, criterion goal and faithfulness. The direct comparators are fixed one-pass and fixed two-pass assessment allocation. They are **not** competitors that lack an EUM and are not claims about other published approaches. Adaptive can retry an item after a negative with a relevant remedial presentation and can stop checking when the threshold is reached; fixed performs the predeclared number of checks and has no priority for targeted correction. The two-pass schedule shares the adaptive per-item cap of two; the one-pass schedule uses each item once. The user opens all topics one at a time after the preceding required PRESENT; no topic is silently opened or closed. The scripted user answers CHECK and aborts at an unresolved CLARIFY after all topics have been introduced. All conditions use one shared operation returning c distinct consistent positive literals, one target per topic. No assertion-based evidence and no context-level change of priors or weights is used. Priors K=.40, U=.20, N=.50; request weight=.80; demonstrate weight=.60 (inactive). Generous horizon H=1+c(5+6b) (b is bank size). Success-by-budget plots count the earliest successful termination of the generous-horizon trajectory; this is not existential reachability.

## Why a restricted quotient is necessary

The ordinary engine's exhaustive eligible moves contain a PRESENT candidate for each topic, utterance and nonempty subset of obtained evidence; after acquisition of c evidence atoms there are 2^c−1 subsets. Its straightforward maximality filter compares eligible candidates, with an at-most-quadratic number of comparisons in that candidate set, not a proven tight runtime bound. Independently, a materialized minimal EUM with c topics and H potential observation times contains c(3+4H) arguments and, for the normative PEN/NEP profile, c[2+4H+H(H−1)] mandatory edges. The large study would otherwise be dominated by constructing unused candidate moves and unactivated observation arguments.

The implementation therefore uses a *restricted, explicit quotient* of the **generated** task family, never a heuristic beam or candidate cutoff in the ordinary engine. It remains a dialogue-level computation: each actual formal Move is produced with its topic, utterance, evidence set or compute operation. No coarse aggregate substitutes for CHECK/ANSWER/OPEN/PRESENT/CLOSE. It checks every generated trajectory using the actual unchanged protocol and verifies its evidence support, result/goal consistency, assessment cap and conditional bound. The original complete exhaustive audit is run on small reference cases, not on all large-scale trials. Do not equate these two validation levels.

### Reduction argument and invariants

1. **Induced EUM.** Mandatory edges for this construction are confined to the same topic. No cross-topic dependencies or demonstrations are present. Only activated request and assessment observations enter the induced QBAF. In a component, PEN/NEP depend on relative time order, not elapsed time. The exact sequence of positive/negative observations and fixed base strengths suffices for exact independent DF-QuAD evaluation; unclassified answers introduce no observation. Absolute timestamps are restored for small reference state comparisons. An unopened topic has the unchanged initial component. Closed topics retain their strengths. No extra argument or relation is introduced.
2. **Evidence representatives.** All acquired literals are consistent and independent positive atoms. Faithfulness of a ground singleton claim p requires p∈S. Preference and the tie-break's quality functions for a fixed topic and utterance are independent of which consistent faithful superset S is chosen (apart from the final move key). Among all S containing p, the lexicographically least sorted sequence includes exactly every obtained literal ordered ≤p. It is the representative used by the quotient; thus the trace preserves the original selected evidence, not merely an equivalent claim.
3. **Pending request.** Before first acquisition, COMPUTE is maximal and preferred by the configured ranking of available helpful actions. After acquisition, the required pending-topic complete ordinary PRESENT is selected. Any other topic's PRESENT violates request responsiveness; incomplete claims cannot outrank the complete claim. Once all requests are serviced, every introduced topic is covered. No new operations become relevant.
4. **Assessment/control ranks.** In covered states, adaptive priority is targeted remedial PRESENT immediately after a negative, a maximal complete ordinary PRESENT after an unclassified answer (it is maximal only when its topic's need is maximal among open topics), targeted retry, eligible understood CLOSE, unused assessment of an unfinished topic, then the designated CLARIFY. The base tie-break orders first unused assessment following an ordinary presentation before other eligible choices when appropriate; the residual order is the original move key. Cached counts and last-move indices suffice for this fixture. Fixed scheduling uses predeclared one/two passes, then understood eligible CLOSE, then designated CLARIFY. The last CLOSE must satisfy the collective goal in the pre-move EUM; closing an earlier understood topic does not change it. All complete ordinary/remedial PRESENTs contain the correct claim/evidence. These ranks reduce the original configured preferences on the visited state class, not arbitrary future extensions of these criteria.
5. **Scope guard.** Topic indices 1–200, assessment bank 1–4, three declared strategies, two declared profiles, specified response scripts, one shared consistent operation, unique singleton target claims, front-loaded OPEN schedule and fixed vocabulary. No claim is made that the reduction handles arbitrary observations, richer claims, alternate user policies, arbitrary preference relations, cyclic QBAFs, tool errors, or real language dialogue.

At fixed bank size the number of moves is O(c) under these restricted scripts (one shared COMPUTE, c open/present/close, at most 2b checks and answers per topic plus at most one remedy per negative, and a final clarification). The implemented scheduling scans up to c topics per XA choice; explicit evidence representatives may hold O(c²) literals cumulatively. Thus a conservative quadratic bound in c for the dominant scheduling and evidence handling applies at fixed b, treating bounded-size exact fractions as constant cost. This is not a complexity result for arbitrary dialogue or QBAF semantics. The global EUM counts above are structural, not a measured runtime baseline. Runtime measurements include full protocol pass and bound calculation, excluding data export and reference audits; machine-specific, no speedup claim against an unmeasured baseline. The initial trial table includes one timing per trajectory; the separate warm, repeated benchmark below is used for the release's runtime plot.

### Empirical equivalence

Compare 132 prior exhaustive pilot traces (every move, evidence, observation, every active argument and exact strength, outcome). Also instantiate and fully audit 21 fresh reference configurations varying strategies, profiles, thresholds, weights, response seeds and budget cutoffs; the automated tests additionally compare extreme weights and threshold. These finite checks support the restricted derivation, not universal formal equivalence. All large trials must pass the quotient's checks or the run fails; no invalid trial is discarded.

## Estimands and uncertainty

The stochastic condition defines a response sequence independently of the explainer. A SHA-256 counter-keyed pseudo-random draw for each (seed, topic, response index) is compared with p. Every strategy sees the same sequence conditional on its number of responses per topic; probability levels also use common random numbers. Each distinct seed is a synthetic process replicate, **not** a participant. The design isolates the assessment allocation policy under identical exogenous feedback: it cannot establish that remediation actually improves comprehension, nor that p represents a calibrated population.

For each probability × strategy, report n and observed success proportion, pointwise 95% Wilson intervals. With 2,000 seeds, the maximum marginal half-width is approximately 2.19 percentage points. For adaptive versus fixed, estimate the paired difference by (adaptive-only successes − fixed-only successes)/n, with conservative pointwise intervals obtained by subtracting Bonferroni-adjusted Wilson intervals for the two discordant proportions. These are approximate intervals using the pseudo-random simulation model; not simultaneous envelopes over probabilities, nor inferential evidence about people. The move-cost contrast is the median and interquartile range over both-success pairs only; report that denominator. Early aborts are not interpreted as efficient success.

A conditional capacity bound examines every response-prefix length within the assigned per-item cap. If any topic never reaches threshold, the script cannot attain the collective goal under that cap. If each can cross individually, the sum of the earliest response counts gives a necessary lower bound of 1+3c+2Σ first-crossing-index on successful formal moves. It ignores order, scheduling, closure and need-based choices. A feasible bound with failed strategy is **not** evidence of global attainability; it identifies a candidate policy/capacity distinction for investigation.

## Outputs and reproducibility

* `trials.csv`: one record per resolved configuration/seed/strategy, exact rational min U and relaxed ceiling, full ordered move-token SHA-256, runtime and separate failure class. A MOVE hash identifies the entire actual move sequence via fixture and config, not an LLM transcript.
* `stochastic_summary.csv`: proportions, denominators, Wilson intervals and costs.
* `paired_summary.csv`: discordant and concordant counts, paired differences and intervals, conditional paired move-cost summaries.
* `reference_equivalence.json`: fresh original-engine audits and prior pilot comparison count when supplied.
* `plan.json`, `summary.json`, `manifest.json`: resolved plan, checks and counts, environment, source hashes and deterministic record hash (excludes wall time), raw CSV digest.
* `figures/`: eight individual vector PDFs and PNGs plus combined PDF.

A full replay of any configuration uses `simulate(Config(...))`; compare its `trace_sha256` with that row. For small traces, `simulate(config, capture=True)` also emits each exact EUM state and original Move payload. Do not materialize full snapshots for every large dialogue; use the per-trial configuration and digest instead.

Automated tests:

```python
import unittest
from pathlib import Path
root = Path("/path/to/adaptive-explanations")
suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_scaled_dialogue.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
```

The existing unrestricted engine and its tests are unchanged; run the entire suite before using any experimental release.

## Paper-level limitations and next validation

This is the appropriate scale for a controlled computational sensitivity/ablation study on the instantiated formal mechanism. Large N and dense grids do not alleviate model or external validity limitations. Real explanation feedback is endogenous, repeated confirmation items are not independent human evidence, the synthetic task has distinct literals and a single operation, and no LLM/API or actual model-XAI latency is measured. A general scalability investigation must separately improve the actual general move generator with a formally justified reduction for arbitrary evidence/criteria, then benchmark equivalent trajectories on diverse tasks. A human evaluation needs an independently defined comprehension outcome, pre-specified comparisons, and appropriate sample-size reasoning.

### Repeated runtime benchmark

The release additionally contains 2,100 runtime measurements: every integer c=1,…,100 × three strategies × seven warm technical repetitions, positive-only responses, normative dependency profile, two items/topic. Warmup checks the deterministic trace digest; the order of cells is randomized within each block. This measures only the restricted implementation. Figure 2 reports median and IQR on log-log axes rather than using individual trial timings. Timing runs are separate from synthetic user replicates; no inferential runtime confidence interval is claimed. To reproduce using your own results directory:

```python
runfile(
    root + "/run_experiments.py",
    args="scalability results/scaled_dialogues/<timestamp> --repetitions 7",
    wdir=root
)
```

This saves `runtime_repetitions.csv`, `runtime_summary.csv` and `runtime_manifest.json` before regenerating all plots. In the paired cost panel, display only cells with at least 30 both-success pairs; all denominators and summaries remain available in the CSV.

The release also contains 36 additional stratified pseudo-random fresh reference configurations (exact original-engine audit and full trace equivalence) in `additional_reference_checks.json`. These plus the 21 standard reference checks make 57 fresh checks, in addition to the prior 132 pilot traces. The separate extreme-weight tests also run the original engine.
