"""Interactive scheduling shared by controlled and natural conversations.

This is an instantiated explainer policy, not a change to the dialogue
protocol, EUM dependencies, completeness goal or experimental policies.
Realizers supply only evidence-grounded presentations and assessments.
"""
from dataclasses import dataclass
from adaptive_explanations.core.dialogue import Agent, Kind, Move
from adaptive_explanations.core.eum import ObservationType


@dataclass(frozen=True)
class Plan:
    action: str
    topic: str
    suggestion: str | None = None


def last_noncompute(D):
    return next((m for m in reversed(D) if m.kind != Kind.COMPUTE), None)


def assessment_history(s, topic):
    """(check, observation kind or None), chronologically; no inferred feedback."""
    observed = {(o.time, o.topic): o.kind for o in s.M.obs
                if o.kind in {ObservationType.POSITIVE, ObservationType.NEGATIVE}}
    return [(m, observed.get((i + 2, topic)))
            for i, m in enumerate(s.D) if m.kind == Kind.CHECK and m.topic == topic]


def plan(engine, data, s):
    D = s.D
    _, opened, _ = engine.protocol.inspect(D)
    if not opened:
        return None
    pending = engine.protocol.pending_request(D)
    if pending is not None:
        return Plan("request", pending)
    strengths = engine.semantics(s.M.q)
    covered = {m.topic for m in D if m.kind == Kind.PRESENT}
    complete = {c for c in opened if c in covered and
                strengths[s.M.und[c]] >= data.threshold}
    unfinished = opened - complete
    rank = lambda c: (-strengths[s.M.need[c]], c)
    last = last_noncompute(D)
    # ASSERT and closing an unrelated topic are not new explanation requests.
    # Preserve the last focused topic while it remains open.
    focus = next((m.topic for m in reversed(D) if m.kind in {
        Kind.OPEN, Kind.ASK, Kind.PRESENT, Kind.CHECK, Kind.CLARIFY, Kind.ANSWER}), None)
    current = focus if focus in opened else None
    if last and last.kind == Kind.PRESENT:
        # A new explicit question may warrant a check even after an earlier
        # threshold was reached. It must not be a repeated autonomous check.
        if current in unfinished or engine.protocol.pending_request(D[:-1]) == current:
            return Plan("assess", current)
    if current in unfinished:
        return Plan("continue", current)
    if current in complete and (len(opened) > 1 or engine.criterion.goal(s)):
        return Plan("close", current)
    if unfinished:
        return Plan("continue", min(unfinished, key=rank))
    if complete and (len(opened) > 1 or engine.criterion.goal(s)):
        return Plan("close", min(complete, key=rank))
    # Suggest only a topic the user has not already opened. An explicit
    # closure is never silently undone, nor is an OPEN fabricated by XA.
    visited = {m.topic for m in D if m.kind == Kind.OPEN}
    available = {c for c in data.topic_ids if c not in visited and
                 (strengths[s.M.und[c]] < data.threshold or c not in covered)}
    anchor = current or min(opened, key=rank)
    return Plan("suggest", anchor, min(available, key=rank) if available else None)


def navigation(data, action, topic, suggestion=None):
    label = data.topic_labels[topic]
    if action == "suggest" and suggestion is not None:
        return (f"The estimated understanding of {label} has reached the threshold. "
                f"I suggest exploring {data.topic_labels[suggestion]} next. "
                "Ask about it or select that topic to continue.")
    if action == "suggest":
        return "What would you like to explore next, or would you like to finish?"
    return (f"Would you like to revisit a specific part of {label}, "
            "or describe what you understood in your own words?")


def compute_moves(data, state, topic):
    return tuple(Move(Agent.XA, Kind.COMPUTE, operation=op)
                 for op in sorted(data.topic(topic).operations)
                 if not data.results[op] <= state.K)


def pending_check(s, topic):
    """Prior CHECK interrupted by a request/other move rather than an ANSWER."""
    for i in range(len(s.D)-1, -1, -1):
        m = s.D[i]
        if m.topic != topic:
            continue
        if m.kind == Kind.CHECK:
            if i+1 < len(s.D) and not (s.D[i+1].kind == Kind.ANSWER and s.D[i+1].topic == topic):
                return m
            return None
        if m.kind == Kind.PRESENT:
            return None
    return None
