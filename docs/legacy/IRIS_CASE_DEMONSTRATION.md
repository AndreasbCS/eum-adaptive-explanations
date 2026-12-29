# Iris case demonstration

The original `iris_classification@1` experiment is retained for reproducing the real-data case demonstration with its declared prediction and XAI operations. The later Iris confirmation and granular applications are available separately in the workspace. Run in Spyder without starting a server:

```python
runfile("/path/to/adaptive-explanations/run_experiments.py", args="legacy-iris")
```

This uses exact attribution and the reference DF-QuAD implementation. To test
the locally installed external dependencies on the same task:

```python
runfile(
    "/path/to/adaptive-explanations/run_experiments.py",
    args="legacy-iris --xai-backend shap --qbaf-backend qbaf-py"
)
```

The optional backends fail closed if unavailable or inconsistent. Each run writes
four complete replayable web-format traces, four verification reports and
summary.json into results/iris_step2c (relative to the project location).
Running with the same output path overwrites that experiment's previous outputs;
use --output to retain distinct backend runs. No listening socket, API key,
network access or human participant is needed. The run exercises the actual
session/turn/trace code through an in-process HTTP client. The current web interface also supports selecting the registered Iris variants.

## Registered application

ID/version: iris_classification@1. Uses all four measured numeric features of
scikit-learn's bundled Iris dataset, and the three declared species classes.
The 150 rows are partitioned by a reproducible 80/20 stratified split
(random_state=17), before training. A bounded decision tree
(max_depth=3, min_samples_leaf=4, random_state=17) is fitted to the 120 training
rows only. No hyperparameter search, data transformations or test-selection
optimization is used. Thirty test rows are reserved for reporting classifier
performance. The reference distribution consists of the first ten training
indices in each class in sorted dataset order (30 rows in total), not a random
sample or the test data. The explanation case is the middle index of the sorted
held-out indices, not selected by prediction confidence or explanation values.
The target class is explicitly versicolor.

The provenance records the canonical data/label digest, feature/class order,
split indices, model parameters, fitted tree arrays digest, background indices,
case selection, scikit-learn version, and input encoding. Model performance
metrics and predicted probabilities are recorded separately. A fresh model is
fitted for each reconstruction; no pickle or executable user-provided model
artifact is loaded. A change to data, fitted model, reference, or version
may cause replay to reject a trace as intended.

## Model and XAI results in the local reference run

scikit-learn 1.8.0, exact finite-background interventional Shapley and
reference DF-QuAD. On the fixed 30 held-out rows: 29 correct predictions, accuracy and balanced
accuracy 0.9666667, macro-F1 0.9665831. Class-order confusion matrix
(setosa, versicolor, virginica): [[10,0,0],[0,9,1],[0,0,10]].
This is one small held-out split, not a population performance or calibration
claim and not evidence of explanation quality.

Case index 65 (zero-based): sepal length 6.7 cm, sepal width 3.1 cm,
petal length 4.4 cm, petal width 1.4 cm. Prediction for versicolor about
97.4%; reference baseline about 35.7%. Attribution contributions in percentage
points: sepal length +0.0, sepal width +0.0, petal length +42.1, petal width +19.6.
The fixed input substitution (petal length 4.4 to 2.0 cm, others held fixed)
changes the versicolor model probability to 0%. This is not a causal or
biologically feasible intervention claim. Display values are rounded; exact
rational representations of the model's finite-precision probabilities are
stored and audited. Independent permutation enumeration over all 4! permutations
is used in the test to check the coalition-based attribution calculation.
The optional SHAP computation is subject to the same exact-reference
verification as the registered operation-evidence implementation. No scalable high-dimensional attribution algorithm is
added; four dimensions were chosen deliberately to make the exact audit feasible.

## Formal instantiation

The existing dependency profiles, formal protocol, EUM implementation, engine,
semantics, explanation quality proxies, strategy, and criteria are untouched.
The same generic scenario builder sees the new registered scenario specification:

- Two topics (attribution and counterfactual) each have an explicit operation,
  target claim set, finite claim-annotated presentations, a demonstration,
  two question/answer checks and question-specific remedies.
- The four individual attribution facts and one counterfactual-evaluation fact
  are stored using the generic scoped JSON literal codec. The result function
  is derived entirely from the registry.
- Presentations describe all target facts in plain language. The primary
  attribution check asks for the largest positive contribution; the secondary
  asks for its magnitude. The counterfactual checks ask for the direction of
  change and which feature changes. Reference keys are derived from computed
  values, with explicit version-specific preconditions if the check premise is
  invalid. Remedies restate all topic targets. The user-model score refers to
  the rubric observation, not verified human understanding.
- The engine acquires evidence only through legal COMPUTE moves. PRESENT moves
  are audited for faithfulness and maximality under the existing strategy.
  There is no new inference logic or unverified LLM numerical claim.

The default website still exposes synthetic_machine@1, so previously saved
sessions, layout, controls, menu, graphs and launcher are unaffected. The
framework can instantiate iris_classification@1 programmatically with:

```python
from adaptive_explanations.scenario import make_scenario
from adaptive_explanations.scenario_registry import available_scenarios
print([(r.id, r.version) for r in available_scenarios()])
engine, spec, oracle = make_scenario(scenario_id="iris_classification",
                                     scenario_version=1, backend="exact")
print(spec.metadata)
print(spec.evidence_registry.manifest())
```

For the full conversational policy (including retry/remedy), call configure_chat
before the first move or use the supplied experiment driver. Legacy controlled
CLI replay still pertains to the synthetic case; the real-data experiment
exports current web-format replay manifests instead.

## Controlled dialogue comparison (actual local run)

The default EUM and the original six-dependency minimal ablation use the same
case, result function, strategy, threshold 0.8, and canonical answer policy.
Four scripted runs were made, no human participants or live language model.
The negative-then-positive profile issues a negative first check answer and
positive answers thereafter, conditional on the actual question asked. This
is a matched response policy, not an identical sequence of moves coerced into
two different strategies. The scripted controller opens unused topics at a
follow-up and aborts when no further unused topic or check is offered.

| Profile | EUM profile | Moves | Final U attribution | Outcome | Replay |
|---|---|---:|---:|---|---|
| Positive | pen_nep | 13 | 0.808 | success | verified |
| Negative then positive | pen_nep | 18 | 0.8464 | success | verified |
| Persistent negative | pen_nep | 19 | 0.08512 | aborted | verified |
| Negative then positive | minimal | 14 | 0.4432 | aborted | verified |

The negative outcomes are explicit aborts, not formal successes or proven
inability under arbitrary future users/strategies. The minimal profile cannot
match the same recovery in this trajectory; the previous negative observation
remains unchallenged. In both negative runs, the strategy stays focused on the
unresolved attribution topic and the new counterfactual topic is computed but
not presented before the scripted abort. No strategy change is made to conceal
this limitation. The test verifies PEN targets the actual earlier error,
checks faithful evidence acquisition at each step, and verifies all four replay
records. It also checks a mocked LLM grounding/observation call against the new
rubric, not actual language understanding performance.

## Replay compatibility and tests

The original Iris demonstration explicitly identifies `iris_classification@1`.
Historical records require the source compatibility checks described in
[Replay verification](../developer/REPLAY_VERIFICATION.md). Older records cannot establish
provenance for evidence fields they did not store.

Run `python -m unittest tests.integration.test_iris_scenario -v` to check
train/test/reference separation, independently recomputed metrics and attribution,
model fingerprints, counterfactual substitution, grounded rubrics, recovery,
optional external backends and replay integrity. The demonstration uses scripted
responses and mocked language-model calls. Human comprehension requires separate evaluation.
