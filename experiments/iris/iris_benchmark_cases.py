"""Held-out Iris scenarios for the dialogue benchmark (no changes to registered demos)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from time import perf_counter

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier
import sklearn

from adaptive_explanations.xai.evidence import digest, OperationRequest
from adaptive_explanations.xai.operations import OperationContext, compute_operations
from adaptive_explanations.xai.prediction import TabularPredictionTask
from adaptive_explanations.scenarios.specification import Assessment, ScenarioSpec, TopicSpec
from adaptive_explanations.scenarios.iris_classification import MODEL_PARAMS, _percent

# All four contributions are reported. Only features at or above this absolute
# effect get their own additional required topic (fixed before observing results).
MIN_ABS_CONTRIBUTION = Fraction(1, 1000)  # 0.1 percentage points


@dataclass(frozen=True)
class Fold:
    repeat: int
    fold: int
    train: tuple[int, ...]
    test: tuple[int, ...]


def folds(repeats=10, n_splits=5, seed=1729):
    ds = load_iris()
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=repeats, random_state=seed)
    out = []
    for idx, (train, test) in enumerate(splitter.split(ds.data, ds.target)):
        train, test = tuple(sorted(map(int, train))), tuple(sorted(map(int, test)))
        if set(train) & set(test) or set(train) | set(test) != set(range(len(ds.target))):
            raise ValueError("Invalid train/test partition")
        out.append(Fold(idx // n_splits, idx % n_splits, train, test))
    for repeat in range(repeats):
        ids = [row for f in out if f.repeat == repeat for row in f.test]
        if sorted(ids) != list(range(len(ds.target))):
            raise ValueError("Repeat is not a complete out-of-fold partition")
    return tuple(out)


def fit_fold(fold):
    ds = load_iris()
    train, test = list(fold.train), list(fold.test)
    if set(train) & set(test):
        raise ValueError("Training/test leakage")
    names = tuple(ds.feature_names)
    classes = tuple(map(str, ds.target_names))
    start = perf_counter()
    model = DecisionTreeClassifier(**MODEL_PARAMS).fit(ds.data[train], ds.target[train])
    fit_seconds = perf_counter() - start
    background_ids = tuple(i for c in range(len(classes)) for i in
                           [j for j in train if ds.target[j] == c][:10])
    if len(background_ids) != 30 or not set(background_ids) <= set(train):
        raise ValueError("Invalid background")
    tree = {k: getattr(model.tree_, k).tolist() for k in
            ("children_left", "children_right", "feature", "threshold", "value")}
    provenance = {
        "dataset_id": "sklearn.datasets.load_iris",
        "dataset_sha256": digest({"features": list(names), "class_names": list(classes),
                                  "data": ds.data.tolist(), "labels": ds.target.tolist()}),
        "sklearn_version": sklearn.__version__, "repeat": fold.repeat, "fold": fold.fold,
        "train_indices": train, "test_indices": test,
        "background_indices": list(background_ids),
        "background_rule": "first_10_sorted_training_indices_per_class",
        "model_type": "DecisionTreeClassifier", "model_parameters": model.get_params(),
        "fitted_tree_sha256": digest(tree),
    }
    return ds, model, background_ids, provenance, fit_seconds


@dataclass(frozen=True)
class Candidate:
    replacements: dict[str, float]
    modified: tuple[float, ...]
    foil_index: int
    modified_class: int
    changed: int
    distance: float
    candidate_count: int


def find_counterfactual(model, ds, train_ids, row):
    """Finite search over subsets of substitutions from one training exemplar.

    Rank by (number changed, training-range-normalized L1, exemplar index,
    feature subset). Require a different argmax prediction. Not a causal or
    biologically feasible intervention; no global minimality claim.
    """
    ids = tuple(sorted(map(int, train_ids)))
    X = np.asarray(ds.data[list(ids)], dtype=float)
    row = np.asarray(row, dtype=float)
    span = np.ptp(X, axis=0)
    if np.any(span <= 0):
        raise ValueError("Constant training feature in CF distance")
    before = int(model.predict(row.reshape(1, -1))[0])
    count = 0
    for size in range(1, len(row)+1):
        candidates = []
        keys = []
        for subset in combinations(range(len(row)), size):
            changed = np.all(X[:, subset] != row[list(subset)], axis=1)
            for pos in np.flatnonzero(changed):
                edited = row.copy()
                edited[list(subset)] = X[pos, list(subset)]
                dist = float(np.sum(np.abs(edited-row)/span))
                candidates.append(edited)
                keys.append((dist, ids[pos], subset))
        count += len(candidates)
        if not candidates:
            continue
        labels = model.predict(np.asarray(candidates))
        eligible = np.flatnonzero(labels != before)
        if len(eligible):
            i = min(map(int, eligible), key=lambda j: keys[j])
            dist, exemplar, subset = keys[i]
            edited = candidates[i]
            return Candidate({ds.feature_names[j]: float(edited[j]) for j in subset},
                             tuple(map(float, edited)), exemplar, int(labels[i]),
                             size, dist, count)
    raise ValueError("No class-changing candidate in declared training-substitution search")


def build_case(fitted, case_index, *, backend="exact", threshold="4/5"):
    """Build a finite, independently grounded ScenarioSpec for one held-out case.

    Target: model's predicted class, including errors. No held-out labels enter
    either SHAP reference, CF selection, or dialogue topic construction.
    """
    ds, model, bg_ids, provenance, _ = fitted
    if case_index not in provenance["test_indices"] or case_index in provenance["train_indices"]:
        raise ValueError("Case must be held out")
    if set(bg_ids) & set(provenance["test_indices"]):
        raise ValueError("Held-out row in reference background")
    row = tuple(map(float, ds.data[case_index]))
    names = tuple(ds.feature_names)
    target_idx = int(model.predict([row])[0])
    target = str(ds.target_names[target_idx])
    task = TabularPredictionTask(model, names, target_idx, row,
                                 tuple(tuple(map(float, ds.data[i])) for i in bg_ids))
    start = perf_counter()
    candidate = find_counterfactual(model, ds, provenance["train_indices"], row)
    cf_search_s = perf_counter()-start
    context = OperationContext(task, "iris_cv_benchmark@1", {**provenance, "case_index": case_index})
    method = {"exact": "exact_interventional_shapley", "shap": "verified_tree_shap"}[backend]
    start = perf_counter()
    registry = compute_operations(context, (
        OperationRequest("local_attribution", method),
        OperationRequest("counterfactual", "counterfactual_evaluation",
                         parameters={"replace": candidate.replacements}),
    ))
    xai_s = perf_counter()-start
    attr_op, cf_op = registry.execution("local_attribution"), registry.execution("counterfactual")
    attr, cf = attr_op.output.result_data, cf_op.output.result_data
    base, pred = Fraction(attr["baseline"]), Fraction(attr["prediction"])
    phis = {r["feature"]: Fraction(r["contribution"]) for r in attr["contributions"]}
    after = Fraction(cf["modified_probability"])
    if tuple(phis) != names or base+sum(phis.values()) != pred or pred != Fraction(cf["original_probability"]):
        raise ValueError("Attribution/counterfactual inconsistency")
    if abs(float(pred)-task.predict(row)) > 1e-10 or abs(float(after)-task.predict(candidate.modified)) > 1e-10:
        raise ValueError("Explanation evidence contradicts direct model evaluation")
    if cf["changed_features"] != [n for n in names if n in candidate.replacements]:
        raise ValueError("Substitution record mismatch")
    if int(model.predict([candidate.modified])[0]) == target_idx or candidate.foil_index not in provenance["train_indices"]:
        raise ValueError("Invalid class-changing foil")

    topics, texts, claims = [], {"request": "Please explain this topic.",
                                 "uncertain": "I am not sure."}, {}

    def add_topic(key, label, operation, facts, ordinary, checks):
        # Every check has a distinct, same-topic remedial presentation. Each
        # presentation contains the full factual content it claims to convey.
        assert len(checks) == 3
        assert facts
        assessment = tuple(Assessment(q, "Yes", "No", f"{cue} {ordinary}")
                           for q, cue in checks)
        demonstration = f"I understand the model explanation concerning {label}."
        texts.update({key+"_present": ordinary, key+"_demonstrate": demonstration,
                      key+"_check": assessment[0].question, key+"_yes": "Yes", key+"_no": "No"})
        claims[ordinary] = facts
        topics.append(TopicSpec(key, label, (operation,), facts, demonstration, assessment))

    human = {n: n.removesuffix(" (cm)") for n in names}
    values = "; ".join(f"{human[n]}: {_percent(v, signed=True)} pp" for n,v in phis.items())
    ordinary = (f"For this flower, the model probability of {target} is approximately {_percent(pred)}%. "
                f"The selected training-reference probability is {_percent(base)}%. "
                f"Signed contributions, in percentage points, are {values}. "
                "Before rounding, adding the four contributions to the reference reconstructs the case probability. "
                "They are model attributions, not causal effects.")
    add_topic("reference", "Prediction and reference reconstruction", "local_attribution",
              attr_op.evidence, ordinary, (
                  (f"Is the model probability for {target} clear?", "Distinguish this case prediction from the reference."),
                  ("Is the meaning of the training-reference probability clear?", "The reference averages predictions over the selected training inputs."),
                  ("Is the additive reconstruction of the case probability clear?", "Add the signed contributions to the reference, before rounding."),
              ))
    for idx, n in enumerate(names):
        phi = phis[n]
        if abs(phi) < MIN_ABS_CONTRIBUTION:
            continue
        name = human[n]
        sign = "raises" if phi > 0 else "lowers"
        ordinary = (f"For {name}, the contribution to the model probability of {target} "
                    f"is about {_percent(phi, signed=True)} percentage points. "
                    f"Its sign {sign} the prediction relative to the reference decomposition; "
                    "this is not a causal effect of changing the measurement.")
        add_topic(f"feature_{idx}", f"Attribution: {name}", "local_attribution",
                  frozenset({attr_op.literals[n]}), ordinary, (
                      (f"Is the direction (sign) of the {name} contribution clear?", f"Read the signed {name} contribution."),
                      (f"Is the magnitude of the {name} contribution clear?", f"Read the {name} value in percentage points, not percent change."),
                      (f"Is the noncausal interpretation of the {name} attribution clear?", f"The {name} attribution concerns this model's prediction, not a causal intervention."),
                  ))
    changes = "; ".join(f"{human[n]} {row[i]:g} to {candidate.modified[i]:g} cm"
                        for i,n in enumerate(names) if n in candidate.replacements)
    direction = "decreases" if after < pred else "increases" if after > pred else "does not change"
    ordinary = (f"For the hypothetical model input, change {changes}; keep other measurements fixed. "
                f"The model probability of {target} {direction}, from about {_percent(pred)}% "
                f"to {_percent(after)}%. This evaluates a hypothetical input, not a biological or causal intervention.")
    add_topic("counterfactual", "Model counterfactual", "counterfactual", cf_op.evidence, ordinary, (
        ("Is it clear which measurements are changed and which remain fixed?", "Only the listed model inputs are changed."),
        (f"Is the change in the model probability of {target} clear?", "Compare the original and modified target probabilities."),
        ("Is the distinction between a model-input counterfactual and a causal intervention clear?", "The counterfactual is a prediction on a hypothetical input."),
    ))
    if len(set(t.target_claims for t in topics)) != len(topics):
        raise ValueError("Topic target claims must be distinct for the existing strategy")
    info = {
        "provenance": {**provenance, "case_index": case_index},
        "case_index": case_index, "repeat": provenance["repeat"], "fold": provenance["fold"],
        "case_actual_class": str(ds.target_names[int(ds.target[case_index])]),
        "case_predicted_class": target, "prediction_correct": int(model.predict([row])[0]) == int(ds.target[case_index]),
        "target_class_name": target, "target_class": target_idx, "prediction": str(pred),
        "baseline": str(base), "contributions": {n: str(v) for n,v in phis.items()},
        "feature_topic_rule_min_abs_probability": str(MIN_ABS_CONTRIBUTION),
        "counterfactual": {"modified_input": list(candidate.modified), "foil_train_index": candidate.foil_index,
                           "modified_predicted_class": str(ds.target_names[candidate.modified_class]),
                           "changed_count": candidate.changed, "normalized_l1": candidate.distance,
                           "candidates_evaluated": candidate.candidate_count, "modified_probability": str(after),
                           "search": "min_changed_then_range_l1_then_train_id_then_subset"},
        "xai_backend": backend, "scope": registry.scope, "instance": list(row),
        "output_space": "probability",
    }
    spec = ScenarioSpec("iris_cv_benchmark", 1, tuple(topics), registry.result_function, texts,
                        claims, info, threshold=Fraction(threshold), max_attempts=2,
                        evidence_registry=registry, unique_demonstrations=True)
    return spec, {"cf_search_seconds": cf_search_s, "xai_seconds": xai_s}
