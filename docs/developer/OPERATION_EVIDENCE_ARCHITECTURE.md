# Registered XAI operations and formal evidence

The operation and evidence registries provide versioned, scoped results for application specifications. They isolate XAI computation from the formal dialogue engine. Run the examples from the repository root with the demo dependencies; SHAP is optional.

## Architecture and formal correspondence

| Layer | Responsibility |
|---|---|
| `xai/prediction.py` | Explicit fitted probability model, feature order, target class, case, background and optional input encoder. |
| `xai/operations.py` | Trusted versioned method registry, immutable operation requests, task scope, execution and evidence binding. |
| `xai/methods.py` | Individual computational methods, isolated from dialogue, language model, QBAF and UI logic. |
| `xai/evidence.py` | Structured outputs, immutable provenance records, literal codec and fixed result function. |
| `scenarios/specification.py` | Explicit topics, proposition-to-utterance claim annotations and check rubrics; validates equality of registry-derived and declared result functions. |
| Existing formal engine | Unchanged: legal compute moves acquire the result literals; presentation faithfulness, extraction, EUM updates and strategy all use the existing predicates. |

In particular, each operation request names a formal operation and versioned computational method with explicit parameters. The method computes a structured record and a finite set of named facts. The codec maps each fact to exactly one positive propositional literal. Different facts cannot silently share a literal. The registry snapshots the finite function res(op) = set of the operation's literals. The original controlled scenarios compute results at construction. Sessions with lazy operations materialise results on demand. In both paths the explainer acquires formal evidence through the COMPUTE move. Other moves do not acquire these facts automatically.

A negative numerical contribution is an affirmative proposition asserting a negative number, not logical negation. There is no new numeric entailment relation, probabilistic logic, or change to the original faithfulness condition. Existing symbolic test fixtures may still supply a handcrafted res without a registry.

The normal codec binds each literal to a SHA-256 task scope, operation identity, version, parameters, fact key and canonical JSON fact. The task scope hashes declared model identity/provenance, class order, selected class, feature order, case, reference background and output space. This is **declared** provenance: it is not a cryptographic measurement of fitted model weights or the encoder's executable behavior. Trusted application factories must keep those fixed and declare versioned provenance. Result snapshots and request parameters are immutable; the fitted estimator itself is not frozen. The old synthetic scenario uses an explicit legacy codec solely to preserve its previous literal identities and traces. New applications should use the default scoped codec.

## Registered methods

| ID/version | Output | Validity limitations |
|---|---|---|
| `exact_interventional_shapley@1` | Per-feature signed attribution, baseline and prediction, in the chosen class's probability space. Finite explicit background, local additivity verified in exact rational representation of model probability outputs. | Exponential coalition enumeration, bounded to 100,000 model row evaluations; no causal claim or conditional/observational SHAP interpretation. |
| `verified_tree_shap@1` | Same facts; uses probability-output interventional TreeExplainer and requires agreement with the exact reference to absolute tolerance 1e-8. Retains exact reference values. | Optional SHAP; modern single-output classifier's class-indexed SHAP array layout, feature-preserving numerical encoding, at most 100 explicit background rows, same exact budget. Other model families and output layouts fail closed. Not suitable as a scalable general SHAP backend. |
| `counterfactual_evaluation@1` | Original and modified feature values, original and modified target probabilities, and probability difference. | Explicit nonempty replacements by feature name, all other inputs fixed; each replacement changes its feature. No search, minimality, feasibility, recourse or causal claim. A zero probability difference is valid. |

Unknown method versions, duplicate requests, invalid output mappings and invalid operation parameters raise errors. There is no heuristic fallback. Custom method addition requires a trusted code registration and tests; no trace or language-model response can import or execute arbitrary operation code.

## Inspect the existing scenario

```python
from adaptive_explanations.xai.operations import available_operations
from adaptive_explanations.scenarios.registry import load_scenario

print([(r.id, r.version) for r in available_operations()])
spec = load_scenario("synthetic_machine", version=1, backend="exact")
reg = spec.evidence_registry

for execution in reg.executions:
    print(execution.request.id, execution.output.result_data)

for literal in reg.result_function["local_attribution"]:
    print(literal, reg.resolve(literal).fact)

print(reg.manifest())
```

For the synthetic example, the result is baseline 1/4, two contributions of 3/8, predicted class probability 1, and revised probability 0 under the declared substitution. A task may independently request the exact backend instead.

## Reuse the computation layer for a new scenario

```python
from adaptive_explanations.xai.prediction import TabularPredictionTask
from adaptive_explanations.xai.operations import (
    OperationContext, OperationRequest, compute_operations,
)

# Supply a trusted fitted model and declared numeric application data:
task = TabularPredictionTask(model, tuple(feature_names), target_class,
                             tuple(case), tuple(tuple(r) for r in reference_rows))
context = OperationContext(task, "my_model@1", {
    "training_data_id": "declared_training_snapshot",
    "model_parameters": declared_parameters,
    "input_encoding_version": "identity@1",
})
registry = compute_operations(context, (
    OperationRequest("local_attribution", "exact_interventional_shapley"),
    OperationRequest("counterfactual", "counterfactual_evaluation",
                     parameters={"replace": {feature_names[0]: new_value}}),
))
res = registry.result_function
```

To instantiate a full application, explicitly declare a valid ScenarioSpec with results=res and evidence_registry=registry plus topic targets, presentations/claim annotations, checks, rubric and threshold. The existing generic builder validates and constructs the dialogue engine. For reproducible web applications, add a trusted scenario factory and registry entry with its own tests. The factual output codec does not automatically generate valid utterances, topic targets, user-model observations or human comprehension rubrics. Those require a separate application specification and validation. Large tabular tasks need an appropriately registered, independently validated scalable attribution method.

## Replay and tests

The registered scenario ID/version and evidence manifest are used to reconstruct formal evidence at replay. See [the replay guide](REPLAY_VERIFICATION.md) for current and historical traces.

    python run_tests.py --suite integration
    python run_tests.py --suite conversation

The conformance tests include historical trajectory fixtures and validate model scope, result mappings, operational evidence, eligibility and replay. Optional backends are tested when installed.
