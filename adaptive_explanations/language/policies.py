"""The supported natural dialogue profiles for live sessions and offline replay.

Only names in this catalogue can be imported. A trace selects a profile by
its recorded policy ID and must also match its replay manifest version.
"""
from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Policy:
    version: int
    manifest: int
    module: str
    sources: tuple[str, ...]

    @property
    def name(self):
        return f"natural_conversation_v{self.version}"

    @property
    def conversation(self):
        suffix = "" if self.version == 1 else f"V{self.version}"
        return getattr(import_module(self.module), "NaturalConversation" + suffix)

    def create(self, scenario_id, version, grounding, *, condition="full", budget=24,
               backend="exact", qbaf_backend="reference", observation_model="pen_nep"):
        if self.version == 3:
            from adaptive_explanations.conversational_domains import make_domain_scenario as build
        elif self.version >= 7:
            from adaptive_explanations.xai.model_metadata import make_metadata_scenario as build
        else:
            from .evidence import make_lazy_scenario as build
        data = build(scenario_id, version, backend)
        return self.conversation(data, grounding, condition, budget, qbaf_backend, observation_model)


# Source names are the stable identifiers used in existing trace manifests.
# The expanded-domain format is an optional branch from the reviewed policy.
_BASE = ("conversational.py", "conversational_evidence.py", "conversational_replay.py",
         "language/policies.py")
_REVIEW = _BASE + ("conversational_evidence_review.py",)
_SCOPE = _REVIEW + ("conversational_scoped.py",)
_HISTORY = _SCOPE + ("conversational_history.py",)
_CHOICES = _HISTORY + ("conversational_route_choice.py",)
_METADATA = _CHOICES + ("model_metadata.py", "conversational_metadata.py")
_QUESTION = _METADATA + ("conversational_question.py",)
_GUIDANCE = _QUESTION + ("conversational_guidance.py",)
_FEEDBACK = _GUIDANCE + ("conversational_feedback.py",)
_INTENT = _FEEDBACK + ("conversational_intent.py",)
_ADAPTIVE = _INTENT + ("conversational_adaptive.py", "topic_strategy.py")
_FOCUSED = _ADAPTIVE + ("conversational_assessment.py", "assessment_focus.py")

_PROFILES = (
    Policy(1, 5, "adaptive_explanations.language.conversation", _BASE),
    Policy(2, 6, "adaptive_explanations.language.evidence_review", _REVIEW),
    Policy(3, 7, "adaptive_explanations.conversational_routing",
           _REVIEW + ("conversational_routing.py", "conversational_domains.py")),
    Policy(4, 8, "adaptive_explanations.language.scoped", _SCOPE),
    Policy(5, 9, "adaptive_explanations.language.history", _HISTORY),
    Policy(6, 10, "adaptive_explanations.language.route_choice", _CHOICES),
    Policy(7, 11, "adaptive_explanations.language.metadata", _METADATA),
    Policy(8, 12, "adaptive_explanations.language.question", _QUESTION),
    Policy(9, 13, "adaptive_explanations.language.guidance", _GUIDANCE),
    Policy(10, 14, "adaptive_explanations.language.guidance", _GUIDANCE),
    Policy(11, 15, "adaptive_explanations.language.feedback", _FEEDBACK),
    Policy(12, 16, "adaptive_explanations.language.intent", _INTENT),
    Policy(13, 17, "adaptive_explanations.strategies.natural_adaptive", _ADAPTIVE),
    Policy(14, 18, "adaptive_explanations.strategies.natural_assessment", _FOCUSED),
)
BY_VERSION = {profile.version: profile for profile in _PROFILES}
BY_NAME = {profile.name: profile for profile in _PROFILES}


def factory_for(version):
    """Keep the original named factory call signatures for Python callers."""
    if version == 3:
        from adaptive_explanations.conversational_routing import make_natural_conversation_v3
        return make_natural_conversation_v3
    return BY_VERSION[version].create
