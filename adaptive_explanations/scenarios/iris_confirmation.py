"""Iris v2: the same computed task with self-reported understanding checks.

This is a separate application version, not a new check move or observation
type. V1 stays intact for exact replay of factual-answer experiments.
"""
from dataclasses import replace
from .iris_classification import make_spec as make_v1
from adaptive_explanations.scenarios.specification import Assessment, ScenarioSpec

VERSION = 2


def make_spec(backend="exact"):
    original = make_v1(backend)
    texts = dict(original.texts)
    target = original.metadata['target_class_name']
    attr = texts['attr_short']
    cf = texts['cf_short']
    a1 = Assessment(
        f"Does it make sense how the different measurements contribute to the model's {target} prediction?",
        "Yes", "No",
        f"Think of the reference probability as the starting point. In this attribution decomposition, positive values add to the reference probability and negative values subtract from it. {attr}",
    )
    a2 = Assessment(
        "Is it clear how to read the size of the feature contributions in percentage points relative to the reference probability?",
        "Yes", "No",
        f"The sign shows the direction of the contribution and the number shows its size in percentage points. These are contributions to this model's prediction, not causal effects. {attr}",
    )
    c1 = Assessment(
        f"Is it clear how changing the petal length, while keeping the other measurements fixed, affects the model's {target} probability?",
        "Yes", "No",
        f"We evaluate the same classifier again, replacing just the petal-length measurement. The other measurements remain the same. {cf}",
    )
    c2 = Assessment(
        "Is it clear that only petal length is changed and the other model inputs remain fixed?",
        "Yes", "No",
        f"The counterfactual tells us what the classifier predicts for a hypothetical input. It does not tell us what would necessarily happen to a real flower. {cf}",
    )
    for prefix, assessment in (('attr', a1), ('cf', c1)):
        texts.update({f'{prefix}_check': assessment.question,
                      f'{prefix}_positive': assessment.positive,
                      f'{prefix}_negative': assessment.negative})
    topics = (replace(original.topic('attribution'), assessments=(a1,a2)),
              replace(original.topic('counterfactual'), assessments=(c1,c2)))
    return ScenarioSpec(original.scenario_id, VERSION, topics, original.results,
                        texts, original.claims, original.metadata,
                        threshold=original.threshold, max_attempts=original.max_attempts,
                        evidence_registry=original.evidence_registry)
