"""Trusted metadata catalogue, formal operation, and interactive scenario profile.

Only registered scenario data and fitted-model descriptors are used. Background
rendering does not execute an operation or change the formal evidence state.
Natural sessions resolve typed evidence on demand; controlled sessions retain
their ordinary precomputed evidence registry and formal acquisition semantics.
"""
from dataclasses import replace
from fractions import Fraction
from types import MappingProxyType
from pathlib import Path
from hashlib import sha256
import json

from adaptive_explanations.xai.evidence import (OperationRequest, OperationOutput, OperationExecution,
                       EvidenceRegistry, digest, object_snapshot)
from adaptive_explanations.core.logic import Literal
from adaptive_explanations.language.evidence import (NaturalTopic, make_lazy_scenario, CODEC)
from adaptive_explanations.scenarios.specification import ScenarioSpec, TopicSpec, Assessment

PROFILE = "model_metadata_v1"
OP = "model_metadata"
TOPIC = "model_overview"
REQUEST = OperationRequest(OP, "model_metadata_retrieval", 1)
SCOPE_DESCRIPTION = (
    "Recorded model purpose, model type and parameters, input features and output "
    "classes, dataset and training split, reference background, current case "
    "prediction and recorded evaluation results. No unrecorded training rationale, "
    "causal mechanism, decision rules or data correlations."
)


def source_sha256():
    return sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest()


def metadata_facts(scenario_id, metadata, descriptor):
    """Build a bounded catalogue of typed facts and exact renderings."""
    provenance = descriptor["model_provenance"]
    features = list(descriptor["feature_names"])
    iris = scenario_id.startswith("iris_")
    if iris:
        purpose = "The model predicts the species of an Iris flower from its measured characteristics."
        classes = list(metadata["held_out_metrics"]["class_order"])
        dataset = "Iris"
        training = len(provenance["split"]["train_indices"])
        test = len(provenance["split"]["test_indices"])
        dataset_text = (f"The dataset is Iris, with {training + test} examples. "
                        f"The model was trained on {training} examples; {test} were held out for evaluation.")
    elif scenario_id == "synthetic_machine":
        purpose = "The model predicts whether a machine should receive an inspection flag from temperature and vibration indicators."
        classes = ["no inspection flag", "inspection flag"]
        dataset = "synthetic machine-inspection examples"
        training = len(provenance["training"])
        test = None
        dataset_text = f"The model was trained on {training} synthetic combinations of the two binary inputs."
    else:
        raise ValueError("No trusted metadata adapter for this scenario")
    # These registered demos all instantiate sklearn decision trees. Iris records
    # the explicit type; the synthetic task's construction also fixes that type.
    model_type = provenance.get("model_type", provenance.get("model", "DecisionTreeClassifier"))
    if model_type != "DecisionTreeClassifier":
        raise ValueError("Unexpected registered model type")
    parameters = provenance.get("model_parameters", provenance)
    # Only declared, stable, useful hyperparameters; do not dump model internals.
    selected_parameters = {k: parameters[k] for k in ("max_depth", "min_samples_leaf", "random_state") if k in parameters}
    param_text = ", ".join(f"{k}={v}" for k,v in selected_parameters.items())
    target = metadata.get("target_class_name", "inspection flag")
    prob = str(Fraction(str(metadata["prediction"])))
    pretty_features = [name.replace("_", " ") for name in features]
    facts = {}
    def add(key, text, **values):
        facts[key] = {"kind": "model_metadata", "text": text, **values}
    add("purpose", purpose, task="classification", dataset=dataset)
    add("model", f"The model is a decision tree classifier ({param_text}).",
        model_type=model_type, parameters=selected_parameters)
    add("features", "The model uses these input features: " + ", ".join(pretty_features) + ".",
        feature_names=features)
    add("classes", "The possible output classes are " + ", ".join(classes) + ".",
        class_names=classes, class_labels=descriptor["classes"])
    add("training", dataset_text, dataset=dataset, training_count=training, held_out_count=test)
    count = len(descriptor["background"])
    add("reference", f"The reference background used for attribution contains {count} input examples.",
        reference_count=count)
    add("case", f"For the displayed case, the model's probability of {target} is approximately {float(Fraction(prob)*100):.1f}%.",
        target=target, target_probability=prob, output_space=descriptor["output_space"])
    if iris:
        metrics = metadata["held_out_metrics"]
        accuracy = float(metrics["accuracy"])
        add("evaluation", f"On the recorded held-out split of {metrics['sample_count']} Iris examples, "
            f"the classifier's accuracy was {accuracy*100:.1f}%. This is not a guarantee of accuracy on new data.",
            sample_count=metrics["sample_count"], accuracy=accuracy,
            correct_predictions=metrics["correct_predictions"],
            balanced_accuracy=metrics["balanced_accuracy"], macro_f1=metrics["macro_f1"])
    return facts


def background_catalog(facts):
    """Return deterministic text cards; no new model calculations or claims."""
    overview = " ".join(facts[k]["text"] for k in ("purpose","model","features","classes"))
    return {"overview": overview, **{k: f["text"] for k, f in facts.items()}}


def result_slots(scope, facts):
    return {key: Literal("result:" + scope + ":" + digest(REQUEST.as_dict()) + ":" + key)
            for key in facts}


def retrieve_metadata(scope, facts):
    """Trusted, read-only operation using the same typed operation/evidence API."""
    return OperationExecution(REQUEST, OperationOutput({"source": PROFILE, "facts": facts}, facts),
                              scope, result_slots(scope, facts))


class MetadataEvidence:
    """Compose the historical lazy XAI provider with one registered metadata operation."""
    def __init__(self, base, facts):
        self.base = base
        self.context = base.context
        self._facts_json = object_snapshot(facts)
        self._slots = result_slots(self.context.scope, facts)
        self.results = MappingProxyType({**base.results, OP: frozenset(self._slots.values())})
        self._execution = None
        self.events = []

    @property
    def metadata_facts(self):
        return json.loads(self._facts_json)

    def materialize(self, op):
        if op != OP:
            result = self.base.materialize(op)
            self.events.append(dict(self.base.events[-1]))
            return result
        hit = self._execution is not None
        if not hit:
            execution = retrieve_metadata(self.context.scope, self.metadata_facts)
            if execution.evidence != self.results[OP]:
                raise ValueError("Metadata result differs from declared slots")
            self._execution = execution
        self.events.append({"operation": OP, "cache_hit": hit})
        return self._execution

    def facts(self, obtained):
        result = self.base.facts(obtained)
        if self._execution is not None:
            acquired = set(obtained)
            for key, literal in self._execution.literals.items():
                if literal in acquired:
                    result[str(literal)] = {"operation": OP, "key": key,
                                             "fact": self._execution.output.fact_data[key]}
        return dict(sorted(result.items()))

    def manifest(self):
        out = self.base.manifest()
        out["declarations"].append({**REQUEST.as_dict(), "keys": list(self._slots),
                                     "references": {k:str(v) for k,v in self._slots.items()}})
        if self._execution is not None:
            out["executions"].append(self._execution.manifest())
        out["executions"].sort(key=lambda e:e["id"])
        out["events"] = list(self.events)
        return out


def _extended_metadata(original, facts):
    return {**original, "interaction_profile": PROFILE,
            "background_metadata": background_catalog(facts)}


def make_metadata_scenario(scenario_id, version, backend="exact"):
    data = make_lazy_scenario(scenario_id, version, backend)
    facts = metadata_facts(scenario_id, data.metadata, data.evidence.context.descriptor)
    evidence = MetadataEvidence(data.evidence, facts)
    topics = tuple(replace(t, operations=(*t.operations, OP),
                           description=t.description + " Relevant recorded model metadata may support the explanation.")
                   for t in data.topics)
    topics += (NaturalTopic(TOPIC, "Model overview", (OP,), evidence.results[OP], SCOPE_DESCRIPTION),)
    return replace(data, topics=topics, evidence=evidence,
                   metadata=_extended_metadata(data.metadata, facts))


def extend_controlled_spec(base):
    """An explicitly selected interactive profile; original scenario stays intact."""
    registry = base.evidence_registry
    if registry is None:
        raise ValueError("Metadata profile requires a registered evidence source")
    descriptor = registry.manifest()["context"]
    facts = metadata_facts(base.scenario_id, base.metadata, descriptor)
    # The controlled bank has a single fixed overview presentation. Encode its
    # full, structured content as one atomic result, rather than introducing
    # eight independent slots into the exhaustive controlled move generator.
    presentation = " ".join(f["text"] for f in facts.values())
    overview_fact = {"kind": "model_metadata", "text": presentation, "records": facts}
    execution = retrieve_metadata(registry.scope, {"overview": overview_fact})
    expanded = EvidenceRegistry(descriptor, registry.codec + "+" + PROFILE,
                                (*registry.executions, execution))
    topics = tuple(replace(t, operations=(*t.operations, OP)) for t in base.topics)
    demonstration = facts["purpose"]["text"]
    check = Assessment("Does the model overview make sense to you?", "Yes", "No",
                       "Let's revisit the model overview. " + presentation)
    overview = TopicSpec(TOPIC, "Model overview", (OP,), execution.evidence, demonstration, (check,))
    texts = {**base.texts, "model_overview_presentation": presentation,
             "model_overview_demonstrate": demonstration, "model_overview_check": check.question,
             "model_overview_positive": check.positive, "model_overview_negative": check.negative}
    claims = {**base.claims, presentation:execution.evidence}
    return ScenarioSpec(base.scenario_id, base.version, (*topics, overview),
                        expanded.result_function, texts, claims,
                        _extended_metadata(base.metadata, facts),
                        threshold=base.threshold, max_attempts=base.max_attempts,
                        evidence_registry=expanded, unique_demonstrations=base.unique_demonstrations)


def make_interactive_scenario(condition="full", budget=24, backend="exact",
                              qbaf_backend="reference", extract_override=None,
                              weights=None, observation_model="pen_nep", *,
                              scenario_id="synthetic_machine", scenario_version=None):
    from adaptive_explanations.scenarios.registry import load_scenario
    from adaptive_explanations.scenarios.factory import build_scenario
    base = load_scenario(scenario_id, version=scenario_version, backend=backend)
    return build_scenario(extend_controlled_spec(base), condition, budget, qbaf_backend,
                          extract_override, weights, observation_model)
