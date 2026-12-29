"""Nonformal scenario selection and presentation for the web interface.

The application registry remains the authority for scenario identities. The
catalog does not instantiate a model. Case descriptions are built from the
chosen validated specification, never from a browser-supplied label or score.
"""
from fractions import Fraction
from functools import partial

from adaptive_explanations.scenarios.factory import make_scenario
from adaptive_explanations.scenarios.registry import available_scenarios, DEFAULT_SCENARIO, DEFAULT_VERSION

_PREVIEWS = {
    ("synthetic_machine", 1): "The model flags a case with high temperature and high vibration. Ask why, or explore how an input change affects the prediction.",
    ("iris_granular_enriched", 1): "The granular Iris task with additional targeted assessments and distinct knowledge evidence.",
    ("iris_granular", 1): "The same Iris prediction, with separate reference-probability and contribution-interpretation topics.",
    ("iris_classification", 2): "An Iris species classifier trained on measured flowers. Explore its prediction and confirm whether each explanation makes sense.",
    ("iris_classification", 1): "An Iris species classifier trained on measured flowers. Explore which measurements contribute to the versicolor prediction or how a changed input affects it.",
}


def catalog_for(factory, *, include_historical=False):
    """Advertise only registered identities the configured factory admits.

    Existing custom factories retain their old no-selection contract. The
    application's standard make_scenario function and functools.partial of it
    support explicit selection; a partial that pins an identity remains pinned.
    This handles the existing integrated launcher without editing it.
    """
    kwargs = {}
    if isinstance(factory, partial):
        kwargs = factory.keywords or {}
        factory = factory.func
    if factory is not make_scenario:
        return [], None

    entries = []
    for r in available_scenarios():
        if "scenario_id" in kwargs and r.id != kwargs["scenario_id"]:
            continue
        if kwargs.get("scenario_version") is not None and r.version != kwargs["scenario_version"]:
            continue
        entries.append({
            "id": r.id, "version": r.version, "label": r.label,
            "preview": _PREVIEWS.get((r.id, r.version), "Explore the model prediction and explanation topics."),
        })

    # Normal setup shows only the latest version per application. Historical
    # versions are retained for explicitly versioned requests and offline replay.
    if not include_historical and kwargs.get("scenario_version") is None:
        latest = {e["id"]: max(x["version"] for x in entries if x["id"]==e["id"]) for e in entries}
        entries = [e for e in entries if e["version"]==latest[e["id"]]]
    identity = kwargs.get("scenario_id", DEFAULT_SCENARIO)
    chosen_version = kwargs.get("scenario_version")
    if chosen_version is None:
        chosen_version = max((e["version"] for e in entries if e["id"]==identity), default=DEFAULT_VERSION)
    key = (identity, chosen_version)
    entries.sort(key=lambda e: ((e["id"], e["version"]) != key, e["id"], e["version"]))
    default = {"id": entries[0]["id"], "version": entries[0]["version"]} if entries else None
    return entries, default


def describe_scenario(spec):
    """A detached JSON view of the actual case and topic labels for one session."""
    key = (spec.scenario_id, spec.version)
    registration = next((r for r in available_scenarios() if (r.id, r.version) == key), None)
    label = registration.label if registration else f"{spec.scenario_id} (version {spec.version})"
    md = spec.metadata
    if key[0] in ("iris_classification", "iris_granular", "iris_granular_enriched") and key[1] in (1,2):
        inputs = ", ".join(f"{name.removesuffix(' (cm)')}: {value:g} cm"
                           for name, value in zip(md["feature_names"], md["instance"]))
        probability = float(Fraction(md["prediction"])) * 100
        description = (f"Case: {inputs}. "
                       f"Model probability of {md['target_class_name']}: {probability:.1f}%.")
    elif key == ("synthetic_machine", 1):
        temperature, vibration = ("high" if v else "low" for v in md["instance"])
        probability = float(Fraction(md["prediction"])) * 100
        description = (f"Case: {temperature} temperature and {vibration} vibration. "
                       f"Model inspection-flag probability: {probability:g}%.")
    else:
        description = "Configured prediction case. Choose an explanation topic."
    return {
        "id": spec.scenario_id, "version": spec.version, "label": label,
        "description": description, "topic_labels": dict(spec.topic_labels),
    }
