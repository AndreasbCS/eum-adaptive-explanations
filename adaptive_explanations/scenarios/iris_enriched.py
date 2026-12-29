"""Granular Iris variant with one additional distinct assessment per split topic."""
from dataclasses import replace
from .iris_granular import make_spec as make_granular
from .iris_classification import _percent
from adaptive_explanations.scenarios.specification import Assessment, ScenarioSpec

SCENARIO_ID = "iris_granular_enriched"
VERSION = 1


def make_spec(backend="exact"):
    original = make_granular(backend)
    md = original.metadata
    texts = dict(original.texts)
    # Both confirmations concern a different implication of the SAME narrow
    # topic, not a new unrelated aspect or repeated wording of the original.
    reference = Assessment(
        "Is it clear why the reference probability and the prediction for this individual flower are different quantities?",
        "Yes", "No",
        f"The reference averages the model predictions over the background inputs (about "
        f"{_percent(md['baseline'])}%), whereas this particular flower has a predicted probability of "
        f"about {_percent(md['prediction'])}%. The first is a reference value, the second is a case prediction.",
    )
    contributions = Assessment(
        "Is it clear how adding all four signed contributions to the reference probability reconstructs the prediction for this flower?",
        "Yes", "No",
        "The signed contributions form an additive decomposition in probability space. "
        + texts["attr_present"],
    )
    # A knowledge demonstration is a declarative, domain-specific claim, not
    # a yes/no answer. It is not credit for parroting a second time.
    ref_demo = original.topic("attribution_reference").demonstrate
    attr_demo = (
        "Adding all signed feature contributions to the reference probability reconstructs "
        "the model probability for the explained flower."
    )
    texts["attr_demonstrate"] = attr_demo
    topics = (
        replace(original.topic("attribution_reference"), demonstrate=ref_demo,
                assessments=original.topic("attribution_reference").assessments+(reference,)),
        replace(original.topic("attribution_contributions"), demonstrate=attr_demo,
                assessments=original.topic("attribution_contributions").assessments+(contributions,)),
        original.topic("counterfactual"),
    )
    return ScenarioSpec(SCENARIO_ID, VERSION, topics, original.results, texts,
                        original.claims, md, threshold=original.threshold,
                        max_attempts=original.max_attempts,
                        evidence_registry=original.evidence_registry,
                        unique_demonstrations=True)
