"""Finite-bank realization of the shared interactive EUM topic policy."""
from adaptive_explanations.compatibility.sources import source_path
from collections import Counter
from hashlib import sha256
from pathlib import Path
from adaptive_explanations.language.conversation import CandidateStrategy
from adaptive_explanations.core.dialogue import Agent, Kind, Move, Vocabulary
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.scenarios.factory import configure_chat, chat_checks, chat_remedies
from adaptive_explanations.strategies.topic_strategy import plan, navigation, compute_moves, assessment_history, pending_check

POLICY = "adaptive_controlled_v1"


def source_sha256():
    return {name: sha256(source_path(name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in ("topic_strategy.py", "controlled_adaptive.py", "conversational.py")}


def configure_adaptive_chat(engine, data):
    configure_chat(engine, data)
    checks, remedies = chat_checks(data), chat_remedies(data)
    # The controlled vocabulary is finite and fixed at initialization, including
    # all possible navigation utterances (so offline replay is deterministic).
    words = {navigation(data, "continue", c) for c in data.topic_ids}
    words |= {navigation(data, "suggest", c, d) for c in data.topic_ids
              for d in (*data.topic_ids, None) if c != d}
    old = engine.vocab
    engine.vocab = engine.protocol.vocab = Vocabulary(
        old.topics, old.utterances | words, old.results, old.evidence, old.ops)

    def candidates(s):
        choice = plan(engine, data, s)
        if choice is None:
            return ()
        action, c = choice.action, choice.topic
        def clarify():
            return (Move(Agent.XA, Kind.CLARIFY, c, navigation(data, action, c, choice.suggestion)),)
        def present(v):
            evidence = engine.claims(s.D + (Move(Agent.XA, Kind.PRESENT, c, v),))
            return Move(Agent.XA, Kind.PRESENT, c, v, evidence) if evidence and evidence <= s.K else None
        def standard():
            target = data.topic(c).target_claims
            return tuple(m for v, claims in data.claims.items() if claims == target
                         and (m := present(v)) is not None)
        if action == "close":
            return (Move(Agent.XA, Kind.CLOSE, c),)
        if action == "suggest":
            return clarify()
        history = assessment_history(s, c)
        # An interrupted assessment is not an attempted answer and must not
        # consume the finite retry allowance.
        count = Counter(m.utterance for m, answer in zip(s.D, s.D[1:])
                        if m.kind == Kind.CHECK and m.topic == c
                        and answer.kind == Kind.ANSWER and answer.topic == c)
        last, feedback = history[-1] if history else (None, None)
        remaining = next((q for q, _, _ in checks[c] if not count[q]), None)
        repair = remedies.get((c, last.utterance)) if last and feedback == ObservationType.NEGATIVE else None
        can_retry = repair and count[last.utterance] < data.max_attempts
        if action == "assess":
            # Retry a negative only after its dedicated remedy; otherwise
            # choose a different, unasked bank item, never a successful item.
            if can_retry and s.D[-1].utterance == repair:
                return (Move(Agent.XA, Kind.CHECK, c, last.utterance),)
            if remaining:
                return (Move(Agent.XA, Kind.CHECK, c, remaining),)
            return clarify()
        # Only compute operations needed for the canonical target claims.
        target = data.topic(c).target_claims
        ops = tuple(m for m in compute_moves(data, s, c)
                    if data.results[m.operation] & (target - s.K))
        if ops:
            return ops
        if action == "request":
            return standard() or clarify()
        waiting = pending_check(s, c)
        if waiting:
            return (waiting,)
        if can_retry:
            m = present(repair)
            if m:
                return (m,)
        if remaining:
            if not any(z.kind == Kind.PRESENT and z.topic == c for z in s.D):
                return standard() or clarify()
            # Each bank item assesses a different declared aspect of the
            # already presented target claims. No repeated PRESENT is needed.
            return (Move(Agent.XA, Kind.CHECK, c, remaining),)
        return clarify()

    engine.strategy = CandidateStrategy(engine.vocab, engine.protocol, engine.criterion,
                                        engine.claims, engine.strategy.tie_break, provider=candidates)
    engine.core_properties = tuple(
        (name, engine.strategy.faithfulness if name == "faithfulness" else prop)
        for name, prop in engine.core_properties)
    engine.chat_policy = POLICY
    return engine
