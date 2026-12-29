# Application and scenario specification

The scenario abstraction separates a finite application-specific instantiation of the formal explanation framework from the prediction model and dialogue machinery. It includes a synthetic machine-inspection scenario and versioned Iris scenarios. The scenario and operation registries are explicit trusted registrations. See the [architecture overview](ARCHITECTURE.md) for natural-conversation and web integration.

## Code structure

| Module | Responsibility |
|---|---|
| `xai/prediction.py` | Wrap a fitted single-output probability classifier with explicit numeric feature ordering, target class, case, and reference background. An optional row encoder supports explicit model-specific input representations. |
| `scenarios/specification.py` | Immutable `ScenarioSpec`, `TopicSpec`, `Assessment` declarations and fail-closed validation of inputs to the existing finite policies. |
| `scenarios/synthetic_machine.py` | The existing machine-inspection model training, attribution/counterfactual computation, provenance, utterances, topic/assessment bank, remediation and threshold, isolated from policy code. |
| `scenarios/registry.py` | Trusted, explicit scenario IDs, versions and factories. No user-controlled imports. |
| `scenarios/factory.py` | Generic formal engine construction (`build_scenario`), stable registered entry point (`make_scenario`), rubric, criterion and scheduling/tie-break policies. `scripted` remains the controlled legacy experiment driver. |
| `xai/shapley.py` | Existing exact finite-background Shapley computation; the legacy direct `synthetic_machine(backend)` API and `Computation` record are retained. The domain implementation is delegated to the registered module. |
| `replay/verification.py`, `replay/replay_compat.py` | Strict offline replay and explicit source-compatibility transition from the previous release. |
| `web/api.py` | Existing session behavior; obtain the understanding threshold from the scenario and include the actual scenario ID/version in new replay manifests. |

The scenario builder reads topic names, operation associations, assessments and thresholds from the supplied specification. The dialogue engine enforces the protocol independently of the scenario.

## Prediction adapter

The adapter receives a fitted model supporting `classes_` and `predict_proba`; it checks class uniqueness, selected class, feature count and model-declared feature order when available, numerical dimensions/finiteness, and returned probability distributions. It does not fit, load, serialize, or preprocess a model. The adapter output is a floating probability for the declared class, not a log-odds or other unannounced score. An explicit encoder may be provided for e.g. a fitted model expecting named columns. The model must stay unchanged during the task; arbitrary code in a model or encoder is not sandboxed. The adapter does not provide a general assurance of model correctness, calibration, or feature feasibility.

```python
from adaptive_explanations.xai.prediction import TabularPredictionTask

# model is an already fitted local, trusted probability classifier.
# feature_names, case and reference_rows must be declared in model-input order.
task = TabularPredictionTask(model, tuple(feature_names), target_class,
                             tuple(case), tuple(tuple(row) for row in reference_rows))
p = task.predict(task.instance)
```

The synthetic scenario continues to use the exact finite-background Shapley computation and its original optional TreeExplainer integration check. The adapter is also exercised with a tiny logistic regression classifier in a test. Registered Iris applications use a decision tree. High-dimensional exhaustive Shapley and automated counterfactual search are not introduced here.

## Scenario contract and formal correspondence

| Specification | Framework |
|---|---|
| Ordered, distinct `TopicSpec.id` values | $\mathcal C$ and its topic-indexed EUM mappings. Order belongs to the interactive menu/control policy, not QBAF semantics. |
| Finite `ScenarioSpec.results` | Operations and the fixed result function `res`. Each result is a set of signed logical literals. |
| Base `texts` | Canonical utterances in the finite vocabulary. Additional explicitly declared chat assessments/remedies enter the chat vocabulary through the existing `configure_chat` policy. |
| `claims` and `TopicSpec.target_claims` | The finite claim map and coverage target of the current demonstration strategy. |
| Topic assessment bank, demonstration and canonical answers | Configured observation extraction/rubric; the original observation types and dependency definitions are unchanged. |
| Explicit `threshold` and `max_attempts` | Understanding threshold for the selected completeness criterion and bounded experimental retry policy. Defaults retain the demonstrator's values, not universal empirically calibrated parameters. |
| `build_scenario(..., weights=..., observation_model=...)` | Existing EUM construction and experimental dependency-profile configuration. |

A topic may refer to several registered operation IDs. The target claim set must be nonempty, jointly satisfiable, obtainable from those result sets, and represented by a complete base presentation, because that is an assumption of the current experimental strategy. Additional question-specific remediation can be omitted; if supplied, it is explicitly mapped to the same topic target claims. Base questions, distinct positive/negative answers, and demonstration utterances must be declared in the base vocabulary; the uncertainty answer is not treated as either positive or negative. No global consistency constraint is added to the result universe or acquired evidence set; the original formal faithfulness predicate governs eligible presentation evidence. The scenario validator checks structural provenance, not whether an annotation correctly captures the semantic content or whether a rubric is empirically valid. The fixture tests use explicitly declared symbolic claims, not inferred user understanding.

The immutable spec snapshots result/claim sets and utterances, derives compatibility views (`topic_claims`, `topic_labels`, `check_questions`, `positive_answers`, `negative_answers`) from the topic declarations, and exposes a separate JSON copy of model metadata. The spec metadata uses JSON-normalized arrays. The direct legacy `xai.synthetic_machine()` computation retains its previous metadata API. This refactor preserves the serialized synthetic trace exactly in the same model environment, including its legacy atom namespace and metadata.

## Build and inspect the registered scenario

In Spyder:

```python
from adaptive_explanations.scenarios.registry import available_scenarios, load_scenario
from adaptive_explanations.scenarios.factory import build_scenario

print([(s.id, s.version) for s in available_scenarios()])
spec = load_scenario("synthetic_machine", version=1, backend="shap")
engine, data, oracle = build_scenario(spec, qbaf_backend="qbaf-py")
print(spec.topic_ids)
print(list(spec.results))
print(engine.semantics(engine.state.M.q))
```

`make_scenario(backend="shap", qbaf_backend="qbaf-py")` remains supported and pins the default scenario to version 1. `build_scenario` also works with a validated in-memory spec containing other topic and operation IDs, without registering that test fixture in the web application. Registration of a new reproducible application requires a trusted factory, explicit version, domain-specific provenance, evidence and rubric, and corresponding tests. Arbitrary custom specifications are not automatically promoted to replayable registered scenarios. Extending the XAI operation/claim construction pipeline and the scenario selection interface is intentionally deferred; the current web setup still represents machine inspection.

## Replay and tests

The registered scenario ID/version and evidence manifest are used to reconstruct formal evidence at replay. See [the replay guide](REPLAY_VERIFICATION.md) for current and historical traces.

    python run_tests.py --suite integration
    python run_tests.py --suite conversation

The conformance tests include historical trajectory fixtures and validate model scope, result mappings, operational evidence, eligibility and replay. Optional backends are tested when installed.
