# Independent Iris task-based evaluation

## Purpose

This is an extension of the earlier cross-validated Iris benchmark, answering
different questions. The earlier benchmark measures formal goal attainment
and estimates under two specified response processes. This benchmark measures
whether the explanation **recipient can solve independent, objectively scored
tasks**, how much dialogue that requires, and how the EUM's topic understanding
scores track the external outcome. Neither is evidence about human cognition
or comparative human effectiveness.

All experiments use the project's actual finite model, protocol, evidence
registry, scope, explanation utterances and Engine transitions. No production
file, EUM definition, protocol, chat UI, or existing explanation strategy has
been modified. The study reuses the cross-validated Iris benchmark components.

## Experimental design

Full: the existing Iris dataset, 150 original rows, 10 repeated stratified
five-fold CV splits, 50 fitted classifiers, 1,500 held-out case/model pairs.
Existing decision-tree configuration, training-only background of 30
stratified training rows, exact finite-background interventional Shapley
(default) or verified Tree SHAP, independently checked prediction-changing
counterfactual obtained from the declared finite training-substitution
search. The true label of the test row is not used in the explanation. The
model's predicted class is explained, even if the classifier is wrong.

| Mode | Case/model pairs | Streams per pair | Treatments | Dialogue executions |
|---|---:|---:|---:|---:|
| smoke | 3 | 4 | 11 | 132 |
| pilot | 30 | 8 | 11 | 2,640 |
| full | 1,500 | 40 | 11 | 660,000 |

Use `--streams 100` with full mode if desired (1,650,000 executions).
A multiple of four is required to maintain balance. Forty streams per
case gives ten per setting in the default full design. The 1,500 pairs
and their streams are **not independent human observations**.

### Independent external tasks

Each case gets a private bank of numerical, categorical and compositional
reasoning tasks. The evaluator's private answer objects are computed by
direct classifier evaluations (including the modified input), the registered
exact or verified attribution result and explicitly defined interpretation
rules. Only a public question, type and required arguments are given to the
deterministic solver; the optional LLM gets only question text, IDs and
answer format, not solver operations or reference answers.

Tasks include predicted class and probability, reference probability,
reconstruction, signed or absolute attribution, relative ordering, pairwise
sums, largest absolute effect, changed counterfactual features and feature
count, original-class probability after modification, probability changes,
and noncausal interpretation. Compositional/transfer tasks are combinations
of disclosed facts (including across topics); they are **not** predictions
for arbitrary unseen inputs or proof of transfer of a general mental model.
There is no arbitrary external task on an undisclosed counterfactual.

The existing utterance generator renders probabilities and contributions
to 0.1 percentage points. Numerical grading uses a fixed tolerance of
0.05 pp per contributing rounded term, plus a small machine-precision
margin. Discrete comparisons whose ordering could be obscured by display
rounding are excluded by a declared, result-independent rule. Exact ties
are permitted. All tasks must be answerable by a lossless reader of the
ordinary, actually displayed explanation bank. This is checked separately
for every case before any treatments run; a failure stops that case, rather
than silently dropping questions. Abstention and wrong answers both
receive zero. Evaluation does not inject answers into the dialogue.

All tasks have equal weight for primary accuracy. A designated transfer
subset is separately scored. Topic-level scores use the tasks assigned to
each required topic (feature-attribution tasks for features without a
separate topic belong to the reference topic; transfer tasks are evaluated
separately). The topic-task score is an operational external criterion,
not an assertion that it measures a person's true understanding.

For topic c at prefix t, q_t(c) is the proportion of correct external
tasks assigned to c. The estimation discrepancy is the mean over required
topics of |estimated_U_t(c) - q_t(c)|. For the QBAF treatments the estimate
is the original gradual strength of und(c); for numeric and reactive
controls it is the corresponding simple score. Non-estimating controls
have missing (not zero) MAE. Task accuracy is not the formal goal.

### Independent knowledge-based recipient

The recipient is initialized without any case-specific facts. It receives
only the natural-language PRESENT utterance, not the ScenarioSpec,
private test bank, XAI result objects, ground truth, hidden model, QBAF
strengths, or an evidence superset. A strict decoder of the pinned
utterance templates extracts explicitly displayed rounded factual values
and interpretation facts. If one fact is expressed in more than one topic,
the same retained fact is reused across topics.

Each occurrence of a stated fact gives one opportunity to acquire an
unretained fact, with probability 0.35 or 0.65. Previously acquired facts
remain retained. Both ordinary and corrective presentations are governed
by the same acquisition process. A confirmation is positive iff the public
requirements of the particular confirmation prompt are retained, with a
symmetric response flip probability of 0 or 0.10. The four settings are
the Cartesian product. This is a declared mechanistic model, not a model
fitted to or validated against people. It assumes no forgetting, no
inference of facts not communicated, no learning from CHECK prompts, and
deterministic arithmetic/reasoning on retained facts. False confidence
and false negatives can occur. The task evaluation never mutates the
recipient, is not observed by the explainer, and is not part of the strategy.

Draws for acquisition are keyed by (experiment seed, repeat, fold,
original row, stream, fact, exposure index); confirmation noise by the same
base key, topic, prompt and occurrence index. Thus every treatment uses
the same random stream for the same opportunity. Shared public information
and equal opportunities are not artificially differentiated by policy name.

### Treatments

The seven original benchmark treatments are imported unmodified:

- full, without PEN, without NEP, without both, without corrective
  presentations, fixed with EUM-based stopping, fixed two passes.

Four additional comparator strategies receive the same offered topic order,
same scoped evidence, confirmation bank and two-use-per-item cap:

- static: one ordinary presentation per topic, no checks or repairs;
- fixed_no_eum: one confirmation pass through each topic, no repair;
- reactive: one pass with a corrective presentation and retry immediately
  after a negative when an attempt remains;
- numeric: simple exponentially weighted moving average (EWMA) of topic
  confirmations, s_0 = 0.52 (same initial U as the default EUM),
  s_new = 0.6*y + 0.4*s_old, y = 0 or 1. Chooses the lowest-score
  available topic, stops checking at 0.8 or when the bank is exhausted,
  and uses a corrective presentation after negative feedback.

Reactive comparator's estimation score is the last confirmation (0/1),
or 0.52 before any confirmation. EWMA is a prespecified simple comparator,
not an optimized estimator. These non-EUM control decisions never inspect
QBAF strengths, the hidden recipient or evaluator. They use the unchanged
Engine as a shadow transition/audit mechanism; the formal closure
criterion for these controls is coverage, not an EUM-dependent gate.
Coverage success is therefore not compared to EUM-goal success. Static
content is noninteractive, with the same formal OPEN/COMPUTE/PRESENT/CLOSE
bookkeeping for matched cost accounting; it is not forced to ask questions.
Numeric is a matched alternative scheduling/estimation policy, not a
one-line exact replacement of DF-QUAD.

All outcomes are reported, including aborted runs. This permits finding
that a simpler baseline is better. No strategy has been tuned to the
task results. The actual engine's protocol and faithfulness are checked
on all executions. The first case of each fold has one preselected stream
per treatment independently compared to original graph restrictions and
deterministically replayed with an empty selection cache; for the original
treatments an exhaustive candidate comparison is also performed at a
sampled prefix. This is sampled audit (550 in full mode), not exhaustive
verification of every dialogue.

## Run locally

Run from the repository root. Dependencies: numpy, pandas, matplotlib,
scikit-learn, and the original project. No external API or separate QBAF
package is needed for the offline run. If resuming an incomplete *older*
Iris benchmark, its strict all-package source hash will change upon
adding files: finish in the old copy before installing or choose a fresh
output directory. Existing completed benchmark results remain intact.

In Spyder:

```python
root = "/path/to/adaptive-explanations"

runfile(root + "/run_experiments.py",
        args="iris-tasks --mode smoke --output results/iris_task_evaluation/smoke",
        wdir=root)

runfile(root + "/run_experiments.py",
        args="iris-tasks --mode pilot --output results/iris_task_evaluation/pilot",
        wdir=root)
```

Full, with Windows-safe parallel worker launch:

```python
import subprocess
import sys
subprocess.run(
    [sys.executable, root + "/run_experiments.py", "iris-tasks",
     "--mode", "full", "--workers", "4",
     "--output", "results/iris_task_evaluation/full"],
    cwd=root, check=True
)
```

Full mode may take hours; use pilot throughput to estimate hardware-specific
runtime. Reduce worker count when memory is limited. Rerunning the exact
same plan/code/runtime/output resumes integrity-checked per-case shards.
Do not start concurrent processes on the same output folder. Different
plans or versions require a fresh directory. Analyze a completed run with
`--analyze-only results/iris_task_evaluation/full`. Optional
`--xai-backend shap` uses installed verified Tree SHAP support.

Tests:

```python
import unittest
suite = unittest.defaultTestLoader.discover(
    root + "/tests", pattern="test_iris_task_evaluation.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
```

## Analysis

Cost curves are equal-weight original-row averages (thus preserving repeated
fold/stream/treatment matching), including all executions. At a fixed cost
prefix take the last observed state within the allowance; after termination,
carry its score forward. The costs are formal moves (0–80), explainer
utterance words (0–1,200 in steps of 20), and complete presentations (0–24).
These are prefix allowances on a common generous execution horizon, not
separate globally optimized finite-budget strategies. Zero-word bookkeeping
moves are included at the relevant word budget. Terminal metrics are separate.
The normalized AUC uses the declared fixed grid. Contrasts at 20 moves and
400 words are declared in advance. Raw per-task marks, using the order in the
case's private task bank, are stored as a bit string; task_accuracy.csv
contains descriptive pooled per-task totals, with denominators.

Bands are pointwise 2.5/97.5 quantiles of a 2,000-replicate case-cluster
bootstrap in full mode. The unit resampled is an original Iris row, not
a case-model pair or simulated dialogue; all repeated fold results, streams
and paired treatments remain together. Overlapping training sets induce
dependence across rows; these are conditional descriptive uncertainty
bands, not proof of population-level confidence or human effects.

Outputs in analysis/:

- iris_task_performance.pdf: accuracy and estimation discrepancy vs
  explainer word allowance (main paper column; full and four non-EUM controls).
- iris_task_ablation.pdf: external accuracy & compositional performance for
  full and the six existing ablation configurations.
- iris_task_budget_controls.pdf: alternative formal-move and presentation budgets.
- iris_task_paired.pdf: paired accuracy differences vs full at 400 words.
- iris_task_efficiency.pdf: terminal mean external accuracy vs word cost.
- terminal_summary.csv, prefix_curves.csv, paired_contrasts.csv,
  task_accuracy.csv, case_cluster_metrics.csv.gz, cases.csv and manifests.

The generated `iris_task_paper_results.zip` is the compact upload package.
Keep the raw case shards, prediction/evidence metadata, task banks and sampled
formal traces locally. Send that ZIP for paper writing.

## Optional LLM recipient / LLM selection pilot

The large-scale experiment above is entirely offline. A separate opt-in
pilot uses an OpenAI LLM as transcript-grounded recipient. It sees only
public dialogue acts, utterances and topic labels, and must confirm whether
it understands the latest prompt. The external tasks are sent in a
separate stateless request with no gold responses, EUM, evidence literals,
or private classifier access; the task responses are never appended to
the dialogue. The prompt requires abstention if a task is not supported
by the public transcript. It may still use prior model knowledge or
hallucinate; the measured initial accuracy, task grading and scope make
this explicit. This is a transcript-based task solver and not a validated
simulation of human memory.

Compare full, static, fixed, reactive, EWMA, and an LLM explainer **action
selector** that does not read EUM strengths. The latter chooses from the
same publicly stated, formally eligible presentation/check/close bank
(responses constrained by protocol, evidence, attempt cap, and cost);
it is not an unrestricted free-text explainer. Allowing unrestricted
generation would require independent claim extraction and a faithfulness
audit that are outside this controlled comparison. The API pilot does
not benchmark arbitrary free-form user grounding/extraction.

The pilot evaluates fixed move checkpoints 0, 10, 20, 40 and terminal;
no cross-prefix feedback from evaluation. It uses up to 3 held-out cases
per class from the first split, defaults to 1, and is reported separately
from the offline study. It is not a large-sample human comparison.
No live provider call was required for the local offline verification.

The optional dependency `openai` and pydantic are required. It reuses
OPENAI_API_KEY and OPENAI_MODEL or the existing private
~/.adaptive-explanations/openai.json; it never prints or exports credentials.
Use an explicit model identifier (prefer a pinned snapshot) and explicit
request-attempt cap. It stores public inputs and structured responses
with response IDs and usage; repeated exact requests replay cached responses.
Failed requests count toward the cap; no automatic retry. An interrupted
pilot can resume in the same folder (raise the total request cap explicitly
if needed). This is an upper bound on attempted requests, not a monetary
cost estimate; the user authorizes the API expense by running the command.

Example narrowly scoped pilot (6 actual dialogues; two treatments):

```python
runfile(
    root + "/run_experiments.py",
    args="legacy-llm --model gpt-4.1-mini --max-api-calls 100 --treatments full static "
         "--output results/iris_task_llm/pilot",
    wdir=root
)
```

For all six LLM-recipient treatments omit --treatments and select a suitable
request cap. It saves results, checkpoint scores and replayable structured
requests to `iris_llm_pilot_results.zip`. The output contains only public
Iris transcripts/queries and responses, not API keys. Do not mix these
data with the deterministic knowledge-recipient confidence bands.
