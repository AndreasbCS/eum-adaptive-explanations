"""Finite, evidence-scoped assessment opportunities for interactive dialogue.

Prompts ask for confirmation or a substantive demonstration; they assert no
model results and do not supply user answers. Facets are derived from typed
facts already presented on the topic, not from arbitrary new utterance text.
"""
from dataclasses import dataclass
from collections import Counter
from adaptive_explanations.core.dialogue import Kind, Agent
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.strategies.topic_strategy import Plan


@dataclass(frozen=True)
class Focus:
    key: str
    question: str
    demonstration: str


def facets(topic, cards):
    """Stable semantic keys; a new wording cannot make an old facet novel."""
    items = {}
    def add(key, aspect, demonstration):
        items.setdefault(key, Focus(key, f"Is it clear {aspect}?", demonstration))
    for card in sorted(cards, key=lambda x: (x["operation"], x["key"])):
        fact = card["fact"]
        kind = fact.get("kind")
        if kind == "interventional_shapley":
            if topic == "attribution_reference":
                add("reference_meaning", "what the reference probability represents",
                    "Could you describe in your own words what the reference probability represents?")
                add("reference_difference", "how the reference probability differs from the probability for this case",
                    "Could you describe the difference between the reference and case probabilities?")
            elif topic in {"attribution", "attribution_contributions"}:
                name = str(fact["feature"]).replace("_", " ")
                add("contribution:"+fact["feature"],
                    f"how the sign and size of the {name} contribution relate to this prediction",
                    f"Could you explain in your own words what the {name} contribution tells you about this prediction?")
        elif kind == "model_counterfactual_evaluation" and topic == "counterfactual":
            add("counterfactual_probability", "how to interpret the change between the original and modified-input probabilities",
                "Could you describe what happens to the model's predicted probability for the modified input?")
            add("counterfactual_inputs", "which inputs are modified and which are held fixed",
                "Could you describe which inputs change in this hypothetical example?")
        elif kind == "model_metadata" and topic == "model_overview":
            # The controlled overview packages several records in one literal.
            keys = fact["records"].keys() if "records" in fact else (card["key"],)
            descriptions = {
                "purpose": ("what the model is intended to predict", "Could you describe in your own words what the model predicts?"),
                "features": ("which measurements or indicators the model uses as inputs", "Could you describe the model's input features?"),
                "classes": ("which output classes the model can predict", "Could you describe the possible predictions?"),
                "model": ("what type of model is being used", "Could you describe the type of model used here?"),
                "training": ("what data the model was trained on", "Could you describe the training data?"),
                "reference": ("what reference background is used for attribution", "Could you describe the attribution reference background?"),
                "case": ("which model prediction is being explained for the displayed case", "Could you describe the prediction for this case?"),
                "evaluation": ("what the recorded evaluation measures", "Could you describe what the recorded evaluation tells us?"),
            }
            for k in keys:
                if k in descriptions:
                    add("metadata:"+k, *descriptions[k])
    # Purpose before other overview facets; otherwise stable lexical order.
    return tuple(sorted(items.values(), key=lambda f: (f.key != "metadata:purpose", f.key)))


def presented_evidence(s, topic):
    return frozenset().union(*(m.evidence for m in s.D if m.kind == Kind.PRESENT and m.topic == topic))


def answered_checks(s, topic):
    observed = {(o.time, o.topic): o.kind for o in s.M.obs
                if o.kind in {ObservationType.POSITIVE, ObservationType.NEGATIVE}}
    return [(q, observed.get((i+2, topic))) for i, (q, a) in enumerate(zip(s.D, s.D[1:]))
            if q.kind == Kind.CHECK and q.topic == topic and a.kind == Kind.ANSWER and a.topic == topic]


def answer_counts(s, topic):
    return Counter(q.utterance for q, _ in answered_checks(s, topic))


def demonstration_due(s, topic, prompt):
    """At most one solicitation plus one resumption after an interruption.

    An ASSERT (whether verified or not) is a response to the solicitation.
    Existing DK evidence also makes another automatic solicitation unnecessary.
    """
    if any(o.topic == topic and o.kind == ObservationType.DEMONSTRATE for o in s.M.obs):
        return False
    times = [i for i, m in enumerate(s.D) if m.kind == Kind.CLARIFY and m.topic == topic
             and m.utterance == prompt]
    if not times:
        return True
    if len(times) >= 2:
        return False
    i = times[-1]
    return (i+1 < len(s.D) and s.D[i+1].agent == Agent.UA
            and s.D[i+1].kind in {Kind.OPEN, Kind.ASK})


def completed_topic_plan(engine, data, s, topic):
    """Proceed after a fresh explicit answer if no distinct check is available."""
    _, opened, _ = engine.protocol.inspect(s.D)
    if len(opened) > 1 or engine.criterion.goal(s):
        return Plan("close", topic)
    strengths = engine.semantics(s.M.q)
    visited = {m.topic for m in s.D if m.kind == Kind.OPEN}
    unvisited = set(data.topic_ids) - visited
    suggestion = min(unvisited, key=lambda c: (-strengths[s.M.need[c]], c)) if unvisited else None
    return Plan("suggest", topic, suggestion)


def exhausted_prompt(data, topic):
    return (f"The estimated understanding of {data.topic_labels[topic]} remains below the threshold, "
            "but I have no further distinct assessment available from the presented evidence. "
            "Which aspect would you like to revisit?")
