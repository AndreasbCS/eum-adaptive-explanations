"""Validated finite application specification for the existing dialogue policies.

The specification is an input to, not a redefinition of, the formal framework.
It makes the domain-dependent result function, claims, questions, and topics
explicit. The current strategy uses complete topic presentations and bounded,
question-specific remediation; valid specifications support those assumptions.
"""
from dataclasses import dataclass, field, InitVar
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping
import json
from adaptive_explanations.core.logic import Literal, satisfiable
from adaptive_explanations.xai.evidence import EvidenceRegistry


def _text(value):
    return isinstance(value,str) and bool(value.strip())


def _literals(values):
    result = frozenset(values)
    if any(not isinstance(v,Literal) for v in result):
        raise ValueError('Expected a finite set of logical literals.')
    return result


def _facts(values):
    result = _literals(values)
    if not result or not satisfiable(result):
        raise ValueError('Expected nonempty, jointly satisfiable logical claims.')
    return result


@dataclass(frozen=True)
class Assessment:
    question: str
    positive: str
    negative: str
    remedy: str | None = None

    def __post_init__(self):
        if not all(_text(v) for v in (self.question,self.positive,self.negative)) or self.positive == self.negative:
            raise ValueError('Assessment requires a question and distinct positive/negative answers.')
        if self.remedy is not None and not _text(self.remedy):
            raise ValueError('A provided corrective utterance must be nonempty.')

    @property
    def triple(self):
        return (self.question,self.positive,self.negative)


@dataclass(frozen=True)
class TopicSpec:
    id: str
    label: str
    operations: tuple[str,...]
    target_claims: frozenset[Literal]
    demonstrate: str
    assessments: tuple[Assessment,...]

    def __post_init__(self):
        if not all(_text(v) for v in (self.id,self.label,self.demonstrate)):
            raise ValueError('Topic requires a nonempty ID, label and demonstration utterance.')
        # Explicit order is used by UI options and controlled user policies.
        ops = tuple(self.operations)
        if not ops or any(not _text(v) for v in ops) or len(ops) != len(set(ops)):
            raise ValueError('Declare one or more distinct operations per topic.')
        bank = tuple(self.assessments)
        if not bank or any(not isinstance(a,Assessment) for a in bank) or len({a.question for a in bank}) != len(bank):
            raise ValueError('Declare at least one uniquely keyed assessment per topic.')
        object.__setattr__(self,'operations',ops)
        object.__setattr__(self,'target_claims',_facts(self.target_claims))
        object.__setattr__(self,'assessments',bank)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    version: int
    topics: tuple[TopicSpec,...]
    results: Mapping[str,frozenset[Literal]]
    texts: Mapping[str,str]
    claims: Mapping[str,frozenset[Literal]]
    model_metadata: InitVar[Mapping]
    threshold: Fraction = Fraction('0.8')
    max_attempts: int = 2
    evidence_registry: EvidenceRegistry | None = None
    unique_demonstrations: bool = False  # optional conservative extraction policy
    _metadata_json: str = field(init=False,repr=False)
    _topic_map: Mapping = field(init=False,repr=False,compare=False)

    def __post_init__(self,model_metadata):
        if not _text(self.scenario_id) or type(self.version) is not int or self.version < 1:
            raise ValueError('Specify a scenario ID and positive version.')
        if type(self.unique_demonstrations) is not bool:
            raise ValueError("unique_demonstrations must be Boolean.")
        topics = tuple(self.topics)
        if not topics or any(not isinstance(t,TopicSpec) for t in topics) or len({t.id for t in topics}) != len(topics):
            raise ValueError('Scenario requires a finite nonempty list of distinct topics.')
        results = {op:_literals(facts) for op,facts in self.results.items()}
        if not results or any(not _text(op) for op in results):
            raise ValueError('Declare named operations and finite result sets.')
        if self.evidence_registry is not None:
            if not isinstance(self.evidence_registry,EvidenceRegistry) or results!=dict(self.evidence_registry.result_function):
                raise ValueError('Declared res must exactly match the computed operation evidence registry.')
        vocabulary = dict(self.texts)
        if any(not _text(k) or not _text(v) for k,v in vocabulary.items()) or not {'request','uncertain'} <= vocabulary.keys():
            raise ValueError('Declare canonical base utterances, including request and uncertain.')
        utterances = set(vocabulary.values())
        if vocabulary['request'] == vocabulary['uncertain']:
            raise ValueError('Request and uncertain utterances must differ.')
        E = frozenset().union(*results.values())
        # Do not impose global consistency on E or K. The existing formal
        # faithfulness predicate selects satisfiable supporting subsets.
        claims = {text:_facts(facts) for text,facts in self.claims.items()}
        if any(text not in utterances or not facts<=E for text,facts in claims.items()):
            raise ValueError('Presentation claims must map base utterances to available result literals.')
        remedies = set()
        for t in topics:
            if not set(t.operations) <= results.keys():
                raise ValueError(f'Topic {t.id} references an unknown operation.')
            reachable = frozenset().union(*(results[op] for op in t.operations))
            if not t.target_claims <= reachable or t.target_claims not in claims.values():
                raise ValueError(f'Topic {t.id} needs obtainable target claims and a complete presentation.')
            if not {t.demonstrate,*t.assessments[0].triple} <= utterances:
                raise ValueError(f'Topic {t.id} base assessment and demonstration must belong to the base vocabulary.')
            for a in t.assessments:
                if vocabulary['uncertain'] in (a.positive,a.negative):
                    raise ValueError('Uncertain must not be a positive or negative answer.')
                if a.remedy is not None:
                    if a.remedy in utterances or a.remedy in remedies:
                        raise ValueError('Corrective utterances must be distinct from base and other corrective utterances.')
                    remedies.add(a.remedy)
        theta = Fraction(str(self.threshold))
        if not 0 < theta <= 1 or type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError('Invalid understanding threshold or assessment attempt limit.')
        # Store a canonical, immutable JSON snapshot; expose a detached copy.
        if not isinstance(model_metadata,Mapping) or any(not isinstance(k,str) for k in model_metadata):
            raise ValueError('Model metadata must be a JSON-compatible object.')
        metadata = json.dumps(dict(model_metadata),ensure_ascii=False,allow_nan=False)
        object.__setattr__(self,'topics',topics)
        object.__setattr__(self,'results',MappingProxyType(results))
        object.__setattr__(self,'texts',MappingProxyType(vocabulary))
        object.__setattr__(self,'claims',MappingProxyType(claims))
        object.__setattr__(self,'threshold',theta)
        object.__setattr__(self,'_metadata_json',metadata)
        object.__setattr__(self,'_topic_map',MappingProxyType({t.id:t for t in topics}))

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    @property
    def topic_ids(self):
        return tuple(self._topic_map)

    def topic(self,key):
        return self._topic_map[key]

    # Compatibility views for the previous Computation data API. Values are
    # derived from the typed topic definitions, never kept in parallel tables.
    @property
    def topic_claims(self):
        return {t.id:t.target_claims for t in self.topics}

    @property
    def topic_labels(self):
        return {t.id:t.label for t in self.topics}

    @property
    def check_questions(self):
        return {t.id:t.assessments[0].question for t in self.topics}

    @property
    def positive_answers(self):
        return {t.id:t.assessments[0].positive for t in self.topics}

    @property
    def negative_answers(self):
        return {t.id:t.assessments[0].negative for t in self.topics}
