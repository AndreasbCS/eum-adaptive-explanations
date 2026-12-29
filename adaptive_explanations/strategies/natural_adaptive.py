"""Current natural conversation: shared EUM-driven topic scheduling."""
from adaptive_explanations.language.policies import factory_for
from adaptive_explanations.language.conversation import CHECK, UNKNOWN
from adaptive_explanations.language.intent import IntentRouting
from adaptive_explanations.language.guidance import GuidedConversation
from adaptive_explanations.core.dialogue import Agent, Kind, Move
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.strategies.topic_strategy import plan, navigation, compute_moves, assessment_history, pending_check

POLICY = "natural_conversation_v13"


class TopicScheduling:
    """Keep scheduling and presentation accounting independent of assessment policy."""

    def request_text(self, D, topic):
        """Keep the original question; distinguish autonomous continuation."""
        text = super().request_text(D, topic)
        if self.engine.protocol.pending_request(D) == topic:
            return text
        return (text + "\n[Explainer scheduling instruction: continue addressing this topic. "
                "If the latest assessment on this topic was negative, address the difficulty with a different "
                "explanation. Otherwise explain an additional, previously unpresented relevant "
                "aspect. Do not repeat an earlier answer or ask the same assessment merely to "
                "increase the estimated understanding.]")

    def candidates(self, s):
        batch = self.scheduled_candidates(s, self.generated_presentations)
        notes = self.selection_notes.get(len(s.D))
        if notes is not None:
            notes["scheduled_presentations"] = sum(m.kind == Kind.PRESENT for m in batch)
        return batch


class NaturalConversationV13(TopicScheduling, IntentRouting, GuidedConversation):
    policy = POLICY

    def scheduled_candidates(self, s, generate):
        choice = plan(self.engine, self.data, s)
        if choice is None:
            return ()
        action, c = choice.action, choice.topic
        def clarify(text):
            self.engine.register_utterances(text)
            return (Move(Agent.XA, Kind.CLARIFY, c, text),)
        if action == "close":
            return (Move(Agent.XA, Kind.CLOSE, c),)
        if action == "suggest":
            return clarify(navigation(self.data, action, c, choice.suggestion))
        if action == "assess":
            return (Move(Agent.XA, Kind.CHECK, c, CHECK),)
        ops = compute_moves(self.data, s, c)
        if ops:
            return ops
        if action == "request":
            return tuple(generate(s, c)) + clarify(UNKNOWN)
        waiting = pending_check(s, c)
        if waiting:
            return (waiting,)
        history = assessment_history(s, c)
        last_negative = bool(history and history[-1][1] == ObservationType.NEGATIVE)
        negatives = sum(kind == ObservationType.NEGATIVE for _, kind in history)
        previous = [m for m in s.D if m.kind == Kind.PRESENT and m.topic == c]
        seen = {" ".join(m.utterance.casefold().split()) for m in previous}
        prior_facts = frozenset().union(*(m.evidence for m in previous))
        # One bounded remediation per negative assessment, or actually new
        # acquired evidence. Never create an automatic yes/no loop by repeating
        # or merely rephrasing a positively assessed presentation.
        can_repair = last_negative and negatives < self.data.max_attempts
        allowed = frozenset().union(*(self.data.results[op] for op in self.data.topic(c).operations))
        if not can_repair and not (s.K & allowed) - prior_facts:
            return clarify(navigation(self.data, "continue", c))
        approved = tuple(m for m in generate(s, c)
                         if " ".join(m.utterance.casefold().split()) not in seen
                         and (m.evidence - prior_facts or can_repair))
        return approved + clarify(navigation(self.data, "continue", c))


make_natural_conversation_v13 = factory_for(13)
