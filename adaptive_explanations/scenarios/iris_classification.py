"""Version 1: a measured three-class Iris task with a held-out case.

The experiment is fixed before explanation: all four input dimensions, one
stratified train/test split, one bounded decision tree and a balanced training
reference. Utterances and assessment keys are derived from computed facts.
"""
from fractions import Fraction

from adaptive_explanations.xai.evidence import digest, OperationRequest
from adaptive_explanations.xai.operations import OperationContext, compute_operations
from adaptive_explanations.xai.prediction import TabularPredictionTask
from adaptive_explanations.scenarios.specification import Assessment, ScenarioSpec, TopicSpec

SCENARIO_ID = "iris_classification"
VERSION = 1
SPLIT_SEED = 17
MODEL_PARAMS = {"max_depth": 3, "min_samples_leaf": 4, "random_state": 17}
TARGET = 1  # versicolor, as declared by the bundled dataset
SUBSTITUTION_FEATURE = "petal length (cm)"
SUBSTITUTION_VALUE = 2.0


def fit_task():
    """Return a fresh task and JSON provenance; test data never enter fitting/background."""
    import sklearn
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

    ds = load_iris()
    X, y = ds.data, ds.target
    names, classes = tuple(ds.feature_names), tuple(map(str, ds.target_names))
    if len(names) != 4 or classes[TARGET] != "versicolor" or len(y) != 150:
        raise ValueError("Unexpected bundled Iris data schema.")
    train, test = train_test_split(
        list(range(len(y))), test_size=0.2, random_state=SPLIT_SEED, stratify=y
    )
    train, test = sorted(map(int, train)), sorted(map(int, test))
    # Deterministic positional rule, independent of any prediction or explanation.
    case_id = test[len(test) // 2]
    # Ten training examples per class, in dataset order; no test rows.
    background_ids = [
        i for c in range(len(classes)) for i in [j for j in train if y[j] == c][:10]
    ]
    if len(background_ids) != 30 or not set(background_ids) <= set(train) or case_id in train:
        raise ValueError("Invalid training/reference/evaluation partition.")
    model = DecisionTreeClassifier(**MODEL_PARAMS).fit(X[train], y[train])
    case = tuple(map(float, X[case_id]))
    background = tuple(tuple(map(float, X[i])) for i in background_ids)
    task = TabularPredictionTask(model, names, TARGET, case, background)
    fitted_tree = {
        name: getattr(model.tree_, name).tolist()
        for name in ("children_left", "children_right", "feature", "threshold", "value")
    }
    provenance = {
        "dataset_id": "sklearn.datasets.load_iris",
        "dataset_sha256": digest({
            "features": list(names), "class_names": list(classes),
            "data": X.tolist(), "labels": y.tolist()
        }),
        "sklearn_version": sklearn.__version__,
        "split": {"strategy": "stratified_80_20", "random_state": SPLIT_SEED,
                  "train_indices": train, "test_indices": test},
        "background_rule": "first_10_sorted_training_indices_per_class",
        "background_indices": background_ids,
        "case_rule": "middle_sorted_held_out_index",
        "case_index": case_id,
        "model_type": "DecisionTreeClassifier",
        "model_parameters": model.get_params(),
        "fitted_tree_sha256": digest(fitted_tree),
        "input_encoding": "identity_numeric_features_v1",
    }
    labels = model.predict(X[test])
    metrics = {
        "sample_count": len(test),
        "accuracy": float(accuracy_score(y[test], labels)),
        "balanced_accuracy": float(balanced_accuracy_score(y[test], labels)),
        "macro_f1": float(f1_score(y[test], labels, average="macro")),
        "confusion_matrix": confusion_matrix(y[test], labels, labels=list(range(len(classes)))).tolist(),
        "class_order": list(classes),
        "correct_predictions": int(sum(labels == y[test])),
    }
    info = {
        "provenance": provenance,
        "held_out_metrics": metrics,
        "case_actual_class": classes[int(y[case_id])],
        "case_predicted_class": classes[int(model.predict([case])[0])],
        "case_class_probabilities": {
            name: float(p) for name, p in zip(classes, model.predict_proba([case])[0])
        },
        "target_class_name": classes[TARGET],
    }
    return task, info


def _percent(value, signed=False):
    """Human-readable, approximate percentages; exact values remain in facts."""
    value = Fraction(value) * 100
    return format(float(value), "+.1f" if signed else ".1f")


def make_spec(backend="exact"):
    if backend not in ("exact", "shap"):
        raise ValueError("Unknown XAI backend.")
    task, info = fit_task()
    context = OperationContext(task, "iris_classification@1:decision_tree", info["provenance"])
    method = "exact_interventional_shapley" if backend == "exact" else "verified_tree_shap"
    registry = compute_operations(context, (
        OperationRequest("local_attribution", method),
        OperationRequest("counterfactual", "counterfactual_evaluation",
                         parameters={"replace": {SUBSTITUTION_FEATURE: SUBSTITUTION_VALUE}}),
    ))
    attr = registry.execution("local_attribution").output.result_data
    cf = registry.execution("counterfactual").output.result_data
    baseline, prediction = Fraction(attr["baseline"]), Fraction(attr["prediction"])
    before, after = Fraction(cf["original_probability"]), Fraction(cf["modified_probability"])
    if prediction != before:
        raise ValueError("Explanation operations disagree about the original prediction.")
    phis = {r["feature"]: Fraction(r["contribution"]) for r in attr["contributions"]}
    if list(phis) != list(task.feature_names) or baseline + sum(phis.values()) != prediction:
        raise ValueError("Incomplete or non-additive attribution.")
    names = {name: name.removesuffix(" (cm)") for name in task.feature_names}
    # The versioned assessment asks about the largest positive attribution.
    # Fail closed if a different installed dataset/model invalidates its premise.
    largest = max(phis, key=phis.get)
    if phis[largest] <= 0 or list(phis.values()).count(phis[largest]) != 1:
        raise ValueError("Assessment requires a unique largest positive contribution.")
    alternative = next(name for name in task.feature_names if name != largest)
    if after == before or _percent(before) == _percent(after):
        raise ValueError("Version-1 counterfactual assessment needs a visible change.")
    direction = "decreases" if after < before else "increases"
    opposite = "increases" if direction == "decreases" else "decreases"

    target = info["target_class_name"]
    scores = "; ".join(f"{names[n]}: {_percent(v, signed=True)}" for n, v in phis.items())
    attr_short = (
        f"For {target}, the model probability is about {_percent(prediction)}%. "
        f"Relative to the reference baseline of about {_percent(baseline)}%, the "
        f"attributions in percentage points are approximately {scores}."
    )
    attr_long = (
        f"{attr_short} These are interventional Shapley contributions to the fixed "
        "model prediction relative to the selected training reference, not causal effects."
    )
    change = next(r for r in cf["features"] if r["feature"] == SUBSTITUTION_FEATURE)
    unchanged = ", ".join(f"{names[r['feature']]} {float(Fraction(r['before'])):g} cm"
                          for r in cf["features"] if r["feature"] != SUBSTITUTION_FEATURE)
    cf_short = (
        f"If the model input for petal length changes from {float(Fraction(change['before'])):g} "
        f"to {float(Fraction(change['after'])):g} cm, with {unchanged} held fixed, the "
        f"model probability of {target} {direction} from about {_percent(before)}% "
        f"to {_percent(after)}%."
    )
    cf_long = f"{cf_short} This is an evaluation of a hypothetical input, not a causal or biological claim."

    a1 = Assessment(
        f"Which measurement has the largest positive attribution to the model probability of {target}?",
        f"{names[largest].capitalize()}.", f"{names[alternative].capitalize()}.",
        f"The largest positive contribution is from {names[largest]}. {attr_short}",
    )
    a2 = Assessment(
        f"What is the contribution of {names[largest]} in percentage points (to one decimal place)?",
        f"{_percent(phis[largest], signed=True)} percentage points.",
        f"{_percent(-phis[largest], signed=True)} percentage points.",
        f"The contribution is positive, not negative. {attr_short}",
    )
    c1 = Assessment(
        f"What happens to the model probability of {target} when petal length is set to {SUBSTITUTION_VALUE:g} cm and the other inputs remain fixed?",
        f"It {direction} to {_percent(after)}%.", f"It {opposite}.",
        f"The direction is that the probability {direction}. {cf_short}",
    )
    c2 = Assessment(
        "Which measurement is changed in this model counterfactual?",
        "Petal length only.", "Sepal length only.",
        f"Only the petal length is changed. {cf_short}",
    )
    demonstration_a = "Feature attributions describe model contributions relative to a reference, not causal effects."
    demonstration_c = "A model counterfactual evaluates a modified input, not a guaranteed real-world outcome."
    texts = {
        "attr_short": attr_short, "attr_long": attr_long,
        "cf_short": cf_short, "cf_long": cf_long,
        "attr_check": a1.question, "attr_positive": a1.positive, "attr_negative": a1.negative,
        "cf_check": c1.question, "cf_positive": c1.positive, "cf_negative": c1.negative,
        "attr_demonstrate": demonstration_a, "cf_demonstrate": demonstration_c,
        "request": "Please explain this topic.", "clarify": "What part of this topic would you like explained?",
        "uncertain": "I am not sure.",
    }
    res = registry.result_function
    claims = {attr_short: res["local_attribution"], attr_long: res["local_attribution"],
              cf_short: res["counterfactual"], cf_long: res["counterfactual"]}
    topics = (
        TopicSpec("attribution", "Feature attribution", ("local_attribution",),
                  res["local_attribution"], demonstration_a, (a1, a2)),
        TopicSpec("counterfactual", "Model counterfactual", ("counterfactual",),
                  res["counterfactual"], demonstration_c, (c1, c2)),
    )
    metadata = {
        **info, "scope": registry.scope, "xai_backend": backend,
        "dataset": "Iris", "instance": list(task.instance), "feature_names": list(task.feature_names),
        "target_class": TARGET, "output_space": "probability",
        "sklearn_version": info["provenance"]["sklearn_version"],
        "baseline": str(baseline), "prediction": str(prediction),
        "contributions": [str(phis[name]) for name in task.feature_names],
        "counterfactual_probability": str(after),
        "counterfactual": [float(Fraction(r["after"])) for r in cf["features"]],
    }
    return ScenarioSpec(SCENARIO_ID, VERSION, topics, res, texts, claims, metadata,
                        threshold=Fraction(".8"), max_attempts=2, evidence_registry=registry)
