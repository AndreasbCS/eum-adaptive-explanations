"""Natural interactive topic strategy with finite, focused assessments."""
from adaptive_explanations.language.policies import factory_for
from adaptive_explanations.language.conversation import CHECK, UNKNOWN
from adaptive_explanations.strategies.natural_adaptive import TopicScheduling
from adaptive_explanations.language.intent import IntentRouting
from adaptive_explanations.language.guidance import GuidedConversation
from adaptive_explanations.core.dialogue import Agent, Kind, Move
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.strategies.topic_strategy import plan, navigation, compute_moves, pending_check
from adaptive_explanations.strategies.assessment_focus import (facets, presented_evidence, answered_checks, answer_counts,
                               demonstration_due, completed_topic_plan, exhausted_prompt)

POLICY = "natural_conversation_v14"


class NaturalConversationV14(TopicScheduling, IntentRouting, GuidedConversation):
    policy = POLICY

    def scheduled_candidates(self, s, generate):
        choice = plan(self.engine, self.data, s)
        if choice is None:
            return ()
        action, c = choice.action, choice.topic
        def emit(kind, text=None):
            if text is not None:
                self.engine.register_utterances(text)
            return (Move(Agent.XA, kind, c, text),)
        def clarify(text):
            return emit(Kind.CLARIFY, text)
        def navigate(p):
            return emit(Kind.CLOSE) if p.action == "close" else clarify(
                navigation(self.data, p.action, c, p.suggestion))
        if action in {"close", "suggest"}:
            return navigate(choice)
        counts = answer_counts(s, c)
        answers = answered_checks(s, c)
        last_check, feedback = answers[-1] if answers else (None, None)
        negative = feedback == ObservationType.NEGATIVE
        retry = negative and counts[last_check.utterance] < self.data.max_attempts
        prior_facts = presented_evidence(s, c)
        cards = self.data.evidence.facts(s.K & prior_facts)
        focused = facets(c, cards.values())
        unused = next((f for f in focused if not counts[f.question]), None)
        waiting = pending_check(s, c)
        understood = self.engine.semantics(s.M.q)[s.M.und[c]] >= self.data.threshold

        if action == "assess":
            # A different, reviewed presentation can justify reassessing a
            # failed check. The initial general check is used only once, except
            # after corrective presentation or an unanswered interruption.
            presented_now = facets(c, self.data.evidence.facts(s.K & s.D[-1].evidence).values())
            distinct_presentation = (s.D[-1].utterance not in {m.utterance for m in s.D[:-1]
                                                              if m.kind == Kind.PRESENT and m.topic == c})
            if retry and distinct_presentation and (last_check.utterance == CHECK or
                          last_check.utterance in {f.question for f in presented_now}):
                return emit(Kind.CHECK, last_check.utterance)
            if not counts[CHECK] and not any(counts.values()):
                return emit(Kind.CHECK, CHECK)
            current_unused = next((f for f in presented_now if not counts[f.question]), None)
            if current_unused or unused:
                return emit(Kind.CHECK, (current_unused or unused).question)
            if understood:
                return navigate(completed_topic_plan(self.engine, self.data, s, c))
            # Fall through to continuation, not a second generic check.
        ops = compute_moves(self.data, s, c)
        if ops:
            return ops
        if action == "request":
            return tuple(generate(s, c)) + clarify(UNKNOWN)
        if waiting:
            return (waiting,)

        # First offer genuinely different corrective PRESENT material after a
        # negative response. Do not retry if the new material was rejected.
        previous = [m for m in s.D if m.kind == Kind.PRESENT and m.topic == c]
        seen = {" ".join(m.utterance.casefold().split()) for m in previous}
        allowed = frozenset().union(*(self.data.results[op] for op in self.data.topic(c).operations))
        unpresented = (s.K & allowed) - prior_facts
        generated = None
        def fresh(allow_repair):
            nonlocal generated
            if generated is None:
                generated = tuple(generate(s, c))
            return tuple(m for m in generated
                         if " ".join(m.utterance.casefold().split()) not in seen
                         and (m.evidence - prior_facts or allow_repair))
        # Do not keep attempting to generate another remedy at every ASSERT or
        # CLARIFY; only after a negative answer or when resuming it before a new
        # presentation. This is bounded by the answered-check retry allowance.
        if retry and action != "assess":
            last_answer = next((i for i in range(len(s.D)-1, -1, -1)
                                if s.D[i].kind == Kind.ANSWER and s.D[i].topic == c), -1)
            if not any(m.topic == c and m.kind in {Kind.PRESENT, Kind.CLARIFY}
                       for m in s.D[last_answer+1:]):
                repaired = fresh(True)
                if repaired:
                    return repaired

        # A specific knowledge solicitation is a formal CLARIFY. The user
        # chooses whether to ASSERT, ASK, OPEN, or close. Only the existing
        # observation extractor can activate DK; the prompt itself never does.
        if focused and answers and demonstration_due(s, c, focused[0].demonstration):
            return clarify(focused[0].demonstration)
        if unused:
            return emit(Kind.CHECK, unused.question)
        # Reuse the already computed evidence above before expanding what has
        # been presented. When no distinct facet remains, try additional
        # relevant explanation, still subject to the existing review gate.
        if unpresented:
            expanded = fresh(False)
            if expanded:
                return expanded
        return clarify(exhausted_prompt(self.data, c))


make_natural_conversation_v14 = factory_for(14)
