"""Descriptive metrics over actual formal trajectories, not human outcomes."""
from collections import Counter

from adaptive_explanations.core.dialogue import Agent, Kind
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.scenarios.factory import chat_remedies


def collect_metrics(engine, spec):
    D = engine.gamma.D
    strengths = [engine.semantics(s.M.q) for s in engine.gamma.states]
    remedies = chat_remedies(spec)
    counts = Counter(m.kind.value for m in D)
    grades = Counter()
    checks = Counter()
    answers = []
    for i, m in enumerate(D):
        if m.agent == Agent.XA and m.kind == Kind.CHECK:
            checks[m.topic, m.utterance] += 1
        if (m.agent == Agent.UA and m.kind == Kind.ANSWER and i
                and D[i-1].kind == Kind.CHECK and D[i-1].topic == m.topic):
            kinds = {o.kind for o in engine.gamma.observations[i] if o.topic == m.topic}
            if {ObservationType.POSITIVE, ObservationType.NEGATIVE} <= kinds:
                raise ValueError("Conflicting assessment observations.")
            grade = ("positive" if ObservationType.POSITIVE in kinds else
                     "negative" if ObservationType.NEGATIVE in kinds else "unclassified")
            grades[grade] += 1
            answers.append({"t": i+1, "topic": m.topic, "check": D[i-1].utterance,
                            "response": m.utterance, "observation": grade,
                            "estimated_understanding": str(strengths[i+1][engine.global_eum.und[m.topic]])})
    topic_rows = []
    G = engine.global_eum
    for topic in spec.topic_ids:
        values = [vs[G.und[topic]] for vs in strengths]
        responses = [a for a in answers if a["topic"] == topic]
        negative = [a for a in responses if a["observation"] == "negative"]
        neg_t = negative[0]["t"] if negative else None
        repeated_positive = (any(a["observation"] == "positive" and
                                  any(b["check"] == a["check"] and b["t"] < a["t"] for b in negative)
                                  for a in responses) if negative else None)
        first_crossing = next((i for i,v in enumerate(values) if v >= spec.threshold), None)
        # Reaching threshold after negative is an internal estimate; only count a
        # subsequent crossing from below, not a threshold already satisfied.
        recovery_crossing = (next((i for i in range(neg_t+1,len(values))
                                    if values[i-1] < spec.threshold <= values[i]), None)
                             if neg_t is not None else None)
        topic_rows.append({
            "topic": topic, "initial_understanding": str(values[0]),
            "final_understanding": str(values[-1]), "threshold": str(spec.threshold),
            "final_threshold_reached": values[-1] >= spec.threshold,
            "first_threshold_time": first_crossing,
            "negative_observed": bool(negative),
            "first_negative_time": neg_t,
            "same_check_positive_after_negative": repeated_positive,
            "first_recovery_crossing_time": recovery_crossing,
            "checks": sum(n for (c,_),n in checks.items() if c == topic),
            "positive_observations": sum(a["observation"] == "positive" for a in responses),
            "negative_observations": len(negative),
            "unclassified_answers": sum(a["observation"] == "unclassified" for a in responses),
        })
    active_attacks = engine.state.M.q.attacks
    present = [m for m in D if m.agent == Agent.XA and m.kind == Kind.PRESENT]
    metrics = {
        "status": engine.outcome.status.value,
        "success": engine.outcome.status.value == "success",
        "terminal_goal": engine.outcome.goal,  # None when no well-formed completion
        "goal_at_last_state": bool(engine.criterion.goal(engine.state)),
        "well_formed": engine.protocol.is_well_formed(D),
        "formal_faithfulness": engine.strategy.faithfulness(engine.gamma),
        "formal_audit_passed": True,  # caller must run audit_trace first
        "normative_global_eum": G.is_eum(),
        "profile_valid": G.conforms_to_profile(),
        "moves": len(D),
        "user_moves": sum(m.agent == Agent.UA for m in D),
        "explainer_moves": sum(m.agent == Agent.XA for m in D),
        "compute_moves": counts["compute"],  # acquisitions of frozen operation results
        "presentation_moves": len(present),
        "presentation_words": sum(len(m.utterance.split()) for m in present),
        "first_presentation_topic": present[0].topic if present else None,
        "check_moves": counts["check"],
        "repeat_checks": sum(max(0,n-1) for n in checks.values()),
        "remedial_presentations": sum(m.utterance in remedies.values() for m in present),
        "positive_observations": grades["positive"],
        "negative_observations": grades["negative"],
        "unclassified_answers": grades["unclassified"],
        "active_pen_attacks": len(active_attacks & G.dependency_edges["PEN"]),
        "active_nep_attacks": len(active_attacks & G.dependency_edges["NEP"]),
        "terminal_properties": dict(engine.outcome.verification),
        "topics": topic_rows,
        "assessment_history": answers,
    }
    return metrics
