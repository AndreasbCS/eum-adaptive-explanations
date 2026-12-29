# Cross-validated Iris dialogue benchmark

## Scope and design

This experiment complements the generated-EUM/dialogue studies. It uses actual
held-out tabular inputs, predictions and XAI results from the Iris dataset,
but **not human participants**. It is not a test of predictive superiority,
causal explanations, or the validity of the EUM as a cognitive model.

No files belonging to the existing application, formal protocol, EUM,
strategies, replay, or interface are replaced. This isolated experiment
imports those components. The same seven treatments are imported from
`dialogue_ablation_comparison.TREATMENTS`.

| Preset | Folds | Cases per fold | Streams per case | Treatments | Actual dialogue runs |
|---|---:|---:|---:|---:|---:|
| smoke | 1 | 3 | 4 | 7 | 84 |
| pilot | 5 | 6 | 8 | 7 | 1,680 |
| full | 50 | 30 | 100 | 7 | 1,050,000 |

Full mode fits the project's existing decision-tree configuration in 10
repeated stratified five-fold CV partitions (50 fitted classifiers).
Each of the 150 original Iris rows is held out once per repetition; 1,500
case/model pairs are therefore **not** 1,500 independent data points.
Every case is explained for the model's predicted class, including
misclassifications. Training-only backgrounds contain the first ten rows
per class in sorted training-index order. No held-out labels enter topic
construction, attribution, or counterfactual search.

For a fitted classifier and held-out row, use the existing operation
registry to compute the four exact finite-background interventional Shapley
values of the predicted-class probability. The four signed contributions
plus the baseline must reconstruct the model output. Optionally select
`--xai-backend shap` to use the project's verified Tree SHAP adapter.
Both use the same declared background. The counterfactual is the first
prediction-changing input under an exhaustive finite search ordered by:
(1) number of changed features, (2) L1 distance normalized by training
feature ranges, (3) training exemplar index, (4) feature subset. Values
for a changed subset are taken from one training exemplar. This is not
a global-optimality, biological feasibility or causal guarantee.
Each result is checked against the actual classifier.

Define the topics for a case as reference/reconstruction, one separate
topic for every feature whose absolute attribution is at least 0.001 in
probability (0.1 percentage points), and a model-input counterfactual.
All four attributions are disclosed in the reference topic regardless of
the cutoff. Each topic has three distinct confirmation assessments with
two attempts each. All topics are required in the original multi-topic
goal, with understanding threshold 4/5. The global EUM uses the project's
existing bases/observation weights and treatment-specific dependency
profile. The neutral move horizon is 3 + 21 times the number of topics.
Actual formal COMPUTE moves acquire precomputed scoped results; fitting,
counterfactual search and attribution times are measured separately.

### Matched synthetic feedback

Each case/model pair receives the same 100 independent keyed random streams
in all seven treatments, 25 for each setting. A stream is keyed by the
experiment seed, repeat, fold, original row and stream index; no treatment
name or EUM strength is involved in random draws.

- **Exogenous**: positive responses with probability 0.8 or 0.9 per topic
  assessment occurrence; no latent knowledge variable.
- **Evidence-conditioned**: each of the three assessment items per topic has
  an independent latent binary mastery state, initially positive with
  probability 0.25. On each complete actual PRESENT for that topic, each
  unmastered item independently becomes mastered with probability 0.35 or
  0.65. Both ordinary and remedial presentations use exactly the same rule.
  The response is positive iff the assessed item is mastered. The
  simulator has no access to EUM strengths. No forgetting, cross-topic
  transfer, check-induced learning or response noise is modeled.

These are deliberately controlled, specified response processes, not
estimated human learning parameters. Any learning effect or estimation
error is conditional on this simulator.

### Execution and audit

Every run takes actual original Engine transitions; no local-outcome
composition is used. Experiment-only adapters cache exact induced
submodels and identical exact DF-QUAD evaluations; they reduce the PRESENT
candidate search to the lexicographically minimal eligible evidence
superset for each utterance. This is exact in this finite scenario because
all scoped evidence is consistent and positive, and the existing
preference criteria and tie ranks do not distinguish these supersets before
the final lexicographic move key. For fallback-rank moves the original
exhaustive selection is used. The pinned preference relations are
maximized separately within COMPUTE and PRESENT; the remaining kinds are
incomparable. Regression tests compare the optimized and stock engine.
Each execution validates the original protocol prefix, claim faithfulness,
terminal goal and properties, extracted observation and assessment cap.
For the first selected case per fold, one stream per treatment (selected
before execution) also compares every induced EUM to the original induced
model, compares an explainer selection to the entire eligible move universe,
and reexecutes deterministically from a cleared selection cache.
The full study has 350 such sampled audit/replay trials, not 1,050,000
independent exhaustive audits. Raw trial rows include formal trace hashes;
sampled formal moves and final strengths are retained in the audit files.

## Run

Run from the repository root. The existing dependencies numpy,
scikit-learn, pandas, matplotlib are required. No API key, server,
OpenAI calls or external QBAF package are needed. The default backends are
the project's exact reference DF-QUAD and exact finite-background Shapley.

In Spyder:

```python
root = "/path/to/adaptive-explanations"

runfile(root + "/run_experiments.py",
        args="iris --mode smoke --output results/iris_cv_benchmark/smoke",
        wdir=root)

runfile(root + "/run_experiments.py",
        args="iris --mode pilot --output results/iris_cv_benchmark/pilot",
        wdir=root)
```

For full mode, starting a separate Python process is recommended with
Windows multiprocessing, which avoids Spyder's interactive spawn behavior:

```python
import subprocess
import sys
subprocess.run(
    [sys.executable, root + "/run_experiments.py", "iris",
     "--mode", "full", "--workers", "4",
     "--output", "results/iris_cv_benchmark/full"],
    cwd=root, check=True
)
```

Use a worker count suitable for available CPU and memory. Full mode is
intentionally computationally expensive; measure your pilot first and allow
hours depending on hardware. Completed case shards are checkpointed and
SHA-256 validated. If interrupted, rerun with the same plan, environment,
code and output directory; validated completed cases are skipped. Never
run two benchmark processes against the same output directory at once.
A different seed, XAI backend or code/environment requires a fresh output
directory. To regenerate analysis only:

```python
runfile(root + "/run_experiments.py",
        args="iris --analyze-only results/iris_cv_benchmark/full",
        wdir=root)
```

Tests:

```python
import unittest
suite = unittest.defaultTestLoader.discover(
    root + "/tests", pattern="test_iris_benchmark.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
```

## Outputs

Each output directory contains the design, source/dependency provenance,
fold provenance (training/test/background IDs, fitted tree hash,
predictions, model parameters), case/model evidence, compressed per-run
metrics and sampled formal traces, plus source hash manifests.

`analysis/` contains terminal metrics, assessment-budget curves, paired
contrasts (including discordant success counts), per-original-row cluster
metrics, all case/model metadata, and the following PDF/PNG figures:

- **iris_budget**: compact one-column, two-panel figure. (a) Fraction of all
  trials reaching a successful terminal dialogue with at most k completed
  checks; (b) mean absolute EUM-versus-latent-mastery error after the kth
  answer. Seven matched treatments, evidence-conditioned regime.
- **iris_budget_exogenous**: equivalent attainment curve under exogenous
  feedback. No latent-error calculation is meaningful in this regime.
- **iris_paired_ablation**: terminal success differences vs full, in
  percentage points, with paired case-cluster intervals, by feedback regime.
- **iris_topic_counts**: distribution of required topics over actual held-out
  case/model pairs, not over duplicated response streams.

The success curves are cumulative terminal attainment by observed number of
assessments, not experiments imposing a different move budget at each x
value. The error curve includes the initial EUM at k=0, subsequent snapshots
just after each answer and carries the last assessment snapshot forward
after termination. Error is averaged over all required topics, including
unvisited topics. Terminal MAE is separately recorded.

All intervals are pointwise 2.5/97.5 quantiles from resampling original Iris
row IDs (2,000 replicates in full mode), keeping all repetitions, matched
streams and treatments together. Equal original-row weighting. Repeated
fitted models share training examples, so these are conditional
descriptive uncertainty bands, not independent samples of people,
population-level confidence guarantees, or inferential tests. Terminal
contrasts use the same bootstrap draws for both treatments. Tables
include raw pooled counts as well as row-weighted estimates.

**Send only `iris_paper_results.zip` from the completed full output directory**
for paper drafting. It contains compact result tables, plots, cluster-level
data, design and integrity manifests. Retain the full raw files locally.
