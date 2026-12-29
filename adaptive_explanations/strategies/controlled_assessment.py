"""Focused assessment bank for the controlled interactive strategy.

The experimental ScenarioSpec objects are never modified. The interactive copy
extends its existing assessment bank with finite confirmation prompts for
declared evidence, using the existing controlled rubric and answer options.
"""
from adaptive_explanations.compatibility.sources import source_path
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from adaptive_explanations.scenarios.specification import Assessment
from adaptive_explanations.core.dialogue import Agent, Kind, Move, Vocabulary
from adaptive_explanations.strategies.controlled_adaptive import configure_adaptive_chat
from adaptive_explanations.strategies.topic_strategy import plan, navigation, pending_check
from adaptive_explanations.strategies.assessment_focus import (facets, presented_evidence, answered_checks,
                               demonstration_due, completed_topic_plan, exhausted_prompt)

POLICY = "adaptive_controlled_v2"


def source_sha256():
    return {name: sha256(source_path(name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in ("topic_strategy.py", "controlled_adaptive.py", "conversational.py",
                         "assessment_focus.py", "controlled_assessment.py")}


def demonstration_prompt(topic):
    # Correspond to the canonical ASSERT already registered for the topic.
    return {
        "attribution": "Could you explain in your own words what feature attributions represent relative to the reference?",
        "attribution_contributions": "Could you explain in your own words how feature contributions relate to the reference probability?",
        "attribution_reference": "Could you describe in your own words what the reference probability represents?",
        "counterfactual": "Could you explain in your own words what a model counterfactual represents?",
        "model_overview": "Could you describe in your own words what the model predicts?",
    }.get(topic.id, f"Could you describe in your own words what you understand about {topic.label}?")


def interactive_assessments(data):
    """Create only an interactive bank; result function and target claims unchanged."""
    if data.evidence_registry is None:
        return data
    topics = []
    for t in data.topics:
        rows = [data.evidence_registry.resolve(l) for l in t.target_claims]
        fs = facets(t.id, ({"operation":r.operation_id, "key":r.fact_key, "fact":r.fact}
                           for r in rows))
        # Reference/counterfactual topics already include the same conceptual
        # facets in their declared banks. Do not add a semantic duplicate.
        if t.id == "attribution_reference":
            fs = tuple(f for f in fs if f.key == "reference_difference" and len(t.assessments) == 1)
        elif t.id == "counterfactual":
            fs = tuple(f for f in fs if f.key == "counterfactual_inputs" and len(t.assessments) == 1)
        known = {a.question for a in t.assessments}
        canonical = next(v for v, claims in data.claims.items() if claims == t.target_claims)
        extra = tuple(Assessment(f.question, "Yes", "No",
                                 f"To clarify {f.question.removeprefix('Is it clear ').removesuffix('?')}: {canonical}")
                      for f in fs if f.question not in known)
        topics.append(replace(t, assessments=t.assessments + extra))
    return replace(data, topics=tuple(topics), model_metadata=data.metadata)


def configure_assessment_chat(engine, data):
    configure_adaptive_chat(engine, data)
    provider = engine.strategy.provider
    prompts = {t.id: demonstration_prompt(t) for t in data.topics}
    old = engine.vocab
    engine.vocab = engine.protocol.vocab = engine.strategy.vocab = Vocabulary(
        old.topics, old.utterances | set(prompts.values()) | {exhausted_prompt(data, c) for c in data.topic_ids}, old.results, old.evidence, old.ops)

    def candidates(s):
        choice = plan(engine, data, s)
        if choice is None:
            return ()
        c = choice.topic
        # Explicit requests, corrections and interrupted checks take priority.
        # The shared policy resumes the highest-need unfinished open topic.
        batch = provider(s)
        if choice.action == "continue" and not pending_check(s, c):
            answers = answered_checks(s, c)
            if (answers and data.topic(c).target_claims <= presented_evidence(s, c)
                    and not any(m.kind in {Kind.COMPUTE, Kind.PRESENT} for m in batch)
                    and demonstration_due(s, c, prompts[c])):
                return (Move(Agent.XA, Kind.CLARIFY, c, prompts[c]),)
        if (choice.action == "assess" and batch and all(m.kind == Kind.CLARIFY for m in batch)
                and engine.semantics(s.M.q)[s.M.und[c]] >= data.threshold):
            p = completed_topic_plan(engine, data, s, c)
            if p.action == "close":
                return (Move(Agent.XA, Kind.CLOSE, c),)
            return (Move(Agent.XA, Kind.CLARIFY, c, navigation(data,p.action,c,p.suggestion)),)
        if choice.action in {"assess", "continue"} and batch and all(m.kind == Kind.CLARIFY for m in batch):
            if engine.semantics(s.M.q)[s.M.und[c]] < data.threshold:
                return (Move(Agent.XA, Kind.CLARIFY, c, exhausted_prompt(data, c)),)
        return batch

    engine.strategy.provider = candidates
    engine.chat_policy = POLICY
    return engine
