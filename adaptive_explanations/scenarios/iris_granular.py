"""Granular Iris attribution: controlled split of one broad topic.

Reuse the exact Iris@2 prediction, XAI results and counterfactual assessments.
Split the two attribution assessment opportunities into two topic-specific
checks. No new operation, observation, EUM relation or dialogue policy.
"""
from .iris_confirmation import make_spec as make_coarse
from .iris_classification import _percent
from adaptive_explanations.scenarios.specification import Assessment, ScenarioSpec, TopicSpec

SCENARIO_ID = "iris_granular"
VERSION = 1


def make_spec(backend="exact"):
    original = make_coarse(backend)
    md = original.metadata
    execution = original.evidence_registry.execution("local_attribution")
    result = execution.output.result_data
    target = md["target_class_name"]
    baseline = _percent(result["baseline"])
    prediction = _percent(result["prediction"])
    # Every attribution atom explicitly includes the baseline and prediction.
    # Choose a deterministic witness; retain the complete atom set for the
    # explanation of the individual contributions. Claim sets must be distinct
    # so the existing complete-presentation selector can identify each topic.
    first_feature = result["contributions"][0]["feature"]
    ref_claims = frozenset({execution.literals[first_feature]})
    attr_claims = execution.evidence
    if not ref_claims < attr_claims:
        raise ValueError("Granular reference and contribution topics require distinct claim sets.")
    example = result["contributions"][0]
    name = first_feature.removesuffix(" (cm)")
    reference = (
        f"For {target}, the reference probability is about {baseline}%. "
        "It is the model's average probability on the selected training reference, "
        "not the probability for this particular flower. "
        f"The case probability is about {prediction}%; for example, {name} has a "
        f"contribution of about {_percent(example['contribution'], signed=True)} percentage points."
    )
    contributions = (
        f"{original.texts['attr_short']} "
        "A positive contribution adds to the reference probability; a negative one "
        "subtracts from it. These values are in percentage points, not causal effects."
    )
    ref_check = Assessment(
        "Is it clear what the reference probability represents?",
        "Yes", "No",
        f"Think of the reference probability as the starting value in the attribution decomposition. {reference}",
    )
    attr_check = Assessment(
        "Is it clear how the sign and size of each contribution affect the predicted probability relative to the reference?",
        "Yes", "No",
        f"The contributions add to the reference, so together they account for the difference "
        f"between about {baseline}% and {prediction}%. {contributions}",
    )
    ref_demo = "The reference probability averages the model predictions over the selected reference inputs."
    attr_demo = original.topic("attribution").demonstrate
    cf = original.topic("counterfactual")
    texts = {
        key: original.texts[key] for key in
        ("cf_short", "cf_long", "cf_check", "cf_positive", "cf_negative",
         "cf_demonstrate", "request", "clarify", "uncertain")
    }
    texts.update({
        "reference_present": reference, "reference_check": ref_check.question,
        "reference_positive": ref_check.positive, "reference_negative": ref_check.negative,
        "reference_demonstrate": ref_demo,
        "attr_present": contributions, "attr_check": attr_check.question,
        "attr_positive": attr_check.positive, "attr_negative": attr_check.negative,
        "attr_demonstrate": attr_demo,
    })
    claims = {
        reference: ref_claims, contributions: attr_claims,
        original.texts["cf_short"]: cf.target_claims,
        original.texts["cf_long"]: cf.target_claims,
    }
    topics = (
        TopicSpec("attribution_reference", "Attribution: reference probability",
                  ("local_attribution",), ref_claims, ref_demo, (ref_check,)),
        TopicSpec("attribution_contributions", "Attribution: contribution interpretation",
                  ("local_attribution",), attr_claims, attr_demo, (attr_check,)),
        cf,
    )
    return ScenarioSpec(SCENARIO_ID, VERSION, topics, original.results,
                        texts, claims, md, threshold=original.threshold,
                        max_attempts=original.max_attempts,
                        evidence_registry=original.evidence_registry)
