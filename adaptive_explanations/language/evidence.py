"""Lazy, session-scoped XAI evidence for the optional natural dialogue mode.

A result reference names one fact of a *fixed* operation on a fixed prediction
task, not an already acquired value. The reference's interpretation is bound
exactly once by the trusted operation; only successful COMPUTE moves add
references to K. The existing numerical-literal codec is unchanged elsewhere.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from types import MappingProxyType

from adaptive_explanations.xai.evidence import OperationRequest, digest
from adaptive_explanations.core.logic import Literal
from adaptive_explanations.xai.operations import OperationContext, compute_operations, available_operations
from adaptive_explanations.xai.prediction import TabularPredictionTask


CODEC = "lazy_scoped_reference_v1"


@dataclass(frozen=True)
class DeclaredOperation:
    request: OperationRequest
    keys: tuple[str, ...]


class LazyEvidence:
    def __init__(self, context, declarations):
        self.context = context
        self.declarations = tuple(declarations)
        registered = {(m.id, m.version) for m in available_operations()}
        if (not self.declarations or len({d.request.id for d in self.declarations}) != len(self.declarations)
                or any(not d.keys or len(set(d.keys)) != len(d.keys)
                       or (d.request.method, d.request.version) not in registered for d in self.declarations)):
            raise ValueError("Invalid lazy operation declarations")
        self._by_op = {d.request.id: d for d in self.declarations}
        self._slots = {
            (d.request.id, key): Literal("result:" + context.scope + ":" +
                                        digest(d.request.as_dict()) + ":" + key)
            for d in self.declarations for key in d.keys
        }
        self.results = MappingProxyType({
            d.request.id: frozenset(self._slots[d.request.id, k] for k in d.keys)
            for d in self.declarations
        })
        self._cache = {}
        self.events = []

    def materialize(self, op):
        if op not in self._by_op:
            raise ValueError("Undeclared operation")
        if op in self._cache:
            self.events.append({"operation": op, "cache_hit": True})
            return self._cache[op]
        d = self._by_op[op]

        def encode(scope, request, key, fact):
            if scope != self.context.scope or request != d.request or key not in d.keys:
                raise ValueError("Unexpected fact for lazy operation")
            return self._slots[op, key]

        registry = compute_operations(self.context, (d.request,), codec=CODEC, encode_fact=encode)
        result = registry.execution(op)
        if set(result.literals) != set(d.keys) or result.evidence != self.results[op]:
            raise ValueError("Operation output differs from declared result references")
        self._cache[op] = result
        self.events.append({"operation": op, "cache_hit": False})
        return result

    def facts(self, obtained):
        """Return materialized facts in the actual K (never uncomputed slots)."""
        obtained = frozenset(obtained)
        result = {}
        for op, execution in self._cache.items():
            for key, literal in execution.literals.items():
                if literal in obtained:
                    result[str(literal)] = {"operation": op, "key": key,
                                            "fact": execution.output.fact_data[key]}
        return dict(sorted(result.items()))

    def manifest(self):
        return {
            "codec": CODEC, "scope": self.context.scope,
            "context": self.context.descriptor,
            "declarations": [
                {**d.request.as_dict(), "keys": list(d.keys),
                 "references": {k: str(self._slots[d.request.id, k]) for k in d.keys}}
                for d in self.declarations
            ],
            "executions": [self._cache[op].manifest() for op in sorted(self._cache)],
            "events": list(self.events),
        }


@dataclass(frozen=True)
class NaturalTopic:
    id: str
    label: str
    operations: tuple[str, ...]
    target_claims: frozenset
    description: str
    # Compatibility with the read-only chat UI; no assessment or utterance bank.
    demonstrate: str = ""
    assessments: tuple = ()


@dataclass
class NaturalScenario:
    scenario_id: str
    version: int
    topics: tuple[NaturalTopic, ...]
    evidence: LazyEvidence
    metadata: dict
    threshold: Fraction = Fraction(".8")
    max_attempts: int = 3

    @property
    def results(self):
        return self.evidence.results

    @property
    def topic_ids(self):
        return tuple(t.id for t in self.topics)

    @property
    def topic_labels(self):
        return {t.id: t.label for t in self.topics}

    def topic(self, key):
        return next(t for t in self.topics if t.id == key)

    def topic_catalog(self):
        return [{"id": t.id, "label": t.label, "scope": t.description,
                 "operations": list(t.operations)} for t in self.topics]


def make_lazy_scenario(scenario_id, version, backend="exact"):
    """Build the same fixed prediction tasks, without calling any XAI method."""
    if backend not in ("exact", "shap"):
        raise ValueError("Unknown XAI backend")
    method = "exact_interventional_shapley" if backend == "exact" else "verified_tree_shap"
    if (scenario_id, version) == ("synthetic_machine", 1):
        import sklearn
        from sklearn.tree import DecisionTreeClassifier
        rows = tuple(product((0, 1), repeat=2))
        labels = [int(a and b) for a, b in rows]
        model = DecisionTreeClassifier(max_depth=2, random_state=17).fit(rows, labels)
        task = TabularPredictionTask(model, ("temperature_high", "vibration_high"), 1, (1, 1), rows)
        provenance = {"training": rows, "labels": labels, "sklearn_version": sklearn.__version__,
                      "model_parameters": model.get_params(),
                      "fitted_tree": {k: getattr(model.tree_, k).tolist()
                                      for k in ("children_left", "children_right", "feature", "threshold", "value")}}
        target = "inspection flag"
        replace = {"temperature_high": 0}
        extra = {}
    elif (scenario_id, version) in {
        ("iris_classification", 1), ("iris_classification", 2),
        ("iris_granular", 1), ("iris_granular_enriched", 1)
    }:
        from adaptive_explanations.scenarios.iris_classification import fit_task, SUBSTITUTION_FEATURE, SUBSTITUTION_VALUE
        task, extra = fit_task()
        provenance = extra["provenance"]
        target = extra["target_class_name"]
        replace = {SUBSTITUTION_FEATURE: SUBSTITUTION_VALUE}
    else:
        raise ValueError("This scenario is not registered for natural conversational mode")
    context = OperationContext(task, scenario_id + "@natural_v1", provenance)
    evidence = LazyEvidence(context, (
        DeclaredOperation(OperationRequest("local_attribution", method), task.feature_names),
        DeclaredOperation(OperationRequest("counterfactual", "counterfactual_evaluation",
                                           parameters={"replace": replace}), ("evaluation",)),
    ))
    attr, cf = evidence.results["local_attribution"], evidence.results["counterfactual"]
    if scenario_id.startswith("iris_granular"):
        # Retain the registered topic granularity. One attribution execution
        # serves both topics; the reference fact includes baseline/prediction.
        ref = frozenset({evidence._slots["local_attribution", task.feature_names[0]]})
        topics = (
            NaturalTopic("attribution_reference", "Attribution: reference probability",
                         ("local_attribution",), ref,
                         "Meaning of the reference probability and its relation to the case probability."),
            NaturalTopic("attribution_contributions", "Attribution: contribution interpretation",
                         ("local_attribution",), attr,
                         "Feature contribution signs, magnitudes, comparisons and non-causal interpretation."),
        )
    else:
        topics = (NaturalTopic("attribution", "Feature attribution", ("local_attribution",), attr,
                               "Which input features contribute to the target probability relative to the reference, "
                               "including signs, magnitudes, comparisons and interpretation."),)
    topics += (NaturalTopic("counterfactual", "Model counterfactual", ("counterfactual",), cf,
                            "Model probability for the registered hypothetical substitution only: "
                            + str(replace) + ". Not a causal intervention or counterfactual search."),)
    md = {**extra, "scope": context.scope, "xai_backend": backend, "feature_names": list(task.feature_names),
          "instance": list(task.instance), "target_class_name": target, "prediction": str(Fraction(str(task.predict(task.instance)))),
          "target_class": int(task.target_class), "output_space": "probability",
          "declared_substitution": replace, "operation_codec": CODEC}
    return NaturalScenario(scenario_id, version, topics, evidence, md,
                           max_attempts=4 if scenario_id == "iris_granular_enriched" else 3)
