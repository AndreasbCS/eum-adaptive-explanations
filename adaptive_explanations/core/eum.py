"""Manuscript: def:user-model, def:explanation-user-model, def:induced-user-model,
    def:application-observation, def:induced-eum-sequence; prop:eum-*.
    Exact reference arithmetic; QBAF-Py is a separately testable backend.
"""
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from functools import cached_property
from math import prod
from types import MappingProxyType
from typing import Mapping

class ObservationType(str, Enum):
    REQUEST = "request"
    POSITIVE = "positive"
    NEGATIVE = "negative"
    DEMONSTRATE = "demonstrate"

@dataclass(frozen=True, order=True)
class Observation:
    kind: ObservationType
    topic: str
    time: int
    def __post_init__(self):
        if not isinstance(self.kind, ObservationType) or type(self.time) is not int or self.time < 0:
            raise ValueError("Invalid observation type/time")


def fraction(value):
    return value if isinstance(value, Fraction) else Fraction(str(value))

@dataclass(frozen=True)
class QBAF:
    arguments: frozenset[str]
    attacks: frozenset[tuple[str, str]]
    supports: frozenset[tuple[str, str]]
    base: Mapping[str, Fraction]

    def __post_init__(self):
        for field in ("arguments", "attacks", "supports"):
            object.__setattr__(self, field, frozenset(getattr(self, field)))
        base = {a: fraction(v) for a, v in self.base.items()}
        if set(base) != set(self.arguments) or any(not 0 <= v <= 1 for v in base.values()):
            raise ValueError("Base scores must be total on X and in [0,1]")
        if any(len(edge) != 2 or not set(edge) <= self.arguments for edge in self.attacks | self.supports):
            raise ValueError("Relation endpoints must belong to X")
        object.__setattr__(self, "base", MappingProxyType(base))

    def restrict(self, active):
        active = frozenset(active)
        if not active <= self.arguments:
            raise ValueError("Restriction must be a subset of X")
        return QBAF(active, {e for e in self.attacks if set(e) <= active},
                    {e for e in self.supports if set(e) <= active}, {a: self.base[a] for a in active})

    def topological_order(self):
        remaining = set(self.arguments)
        edges = self.attacks | self.supports
        ordered = []
        while remaining:
            roots = sorted(remaining - {y for x, y in edges if x in remaining})
            if not roots:
                raise ValueError("Cyclic graph: reference DF-QuAD requires acyclicity")
            ordered.extend(roots)
            remaining.difference_update(roots)
        return tuple(ordered)


def dfquad(q: QBAF) -> dict[str, Fraction]:
    """Exact reference evaluator of manuscript product aggregation/linear influence."""
    if q.attacks & q.supports:
        raise ValueError("Reference DF-QuAD requires disjoint relations")
    values = {}
    for a in q.topological_order():
        agg = (prod(1-values[x] for x,y in q.attacks if y == a)
               - prod(1-values[x] for x,y in q.supports if y == a))
        w = q.base[a]
        values[a] = w + (1-w)*max(0, agg) - w*max(0, -agg)
    return values


def qbaf_py_dfquad(q: QBAF) -> dict[str, float]:
    """Explicit adapter; never silently substitutes the reference backend."""
    from qbaf import QBAFramework
    q.topological_order()
    if q.attacks & q.supports:
        raise ValueError("Adapter operates on disjoint acyclic graphs")
    args = sorted(q.arguments)
    if not args:
        return {}
    model = QBAFramework(arguments=args, initial_strengths=[float(q.base[a]) for a in args],
                         attack_relations=sorted(q.attacks), support_relations=sorted(q.supports),
                         semantics="DFQuAD_model")
    return dict(model.final_strengths)

# The amended manuscript defines an EUM by ALL eight dependencies.
# Experimental profiles require subsets; they do not redefine is_eum().
NORMATIVE_PROFILE = 'pen_nep'
_BASE_DEPENDENCIES = ('KU', 'UN', 'RN', 'PU', 'NU', 'DK')
DEPENDENCY_PROFILES = MappingProxyType({
    'minimal': _BASE_DEPENDENCIES,
    'pen': _BASE_DEPENDENCIES + ('PEN',),
    'nep': _BASE_DEPENDENCIES + ('NEP',),
    NORMATIVE_PROFILE: _BASE_DEPENDENCIES + ('PEN','NEP'),
})
OBSERVATION_MODELS = tuple(DEPENDENCY_PROFILES)
ATTACK_DEPENDENCIES = frozenset({'UN','NU','PEN','NEP'})


def profile_dependencies(profile=NORMATIVE_PROFILE):
    if profile not in DEPENDENCY_PROFILES:
        raise ValueError(f'Unknown observation model: {profile}')
    return DEPENDENCY_PROFILES[profile]


@dataclass(frozen=True)
class UserModel:
    q: QBAF
    topics: frozenset[str]
    observations: frozenset[Observation]
    times: frozenset[int]
    know: Mapping[str,str]
    und: Mapping[str,str]
    need: Mapping[str,str]
    obs: Mapping[Observation,str]
    dependency_profile: str = NORMATIVE_PROFILE

    def __post_init__(self):
        profile_dependencies(self.dependency_profile)
        for name in ("topics", "observations", "times"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        if not self.times or any(type(t) is not int or t < 0 for t in self.times):
            raise ValueError("I must be a nonempty finite subset of natural numbers")
        if any(o.topic not in self.topics or o.time not in self.times for o in self.observations):
            raise ValueError("O must be a subset of T x C x I")
        images = set()
        for name in ("know", "und", "need", "obs"):
            mapping = dict(getattr(self, name))
            domain = self.observations if name == "obs" else self.topics
            image = set(mapping.values())
            if not set(mapping) <= domain or not image <= self.q.arguments:
                raise ValueError(f"Invalid domain/codomain for {name}")
            if len(image) != len(mapping) or images & image:
                raise ValueError("Mappings must be injective with pairwise disjoint images")
            images.update(image)
            object.__setattr__(self, name, MappingProxyType(mapping))

    @cached_property
    def dependency_edges(self):
        """Antecedent witnesses for all eight dependencies, with immutable sets.
        This enumerates REQUIRED edges, not arbitrary graph edges. It uses only
        the defined partial mappings, so the same logic works on induced models.
        """
        edges = {d:set() for d in profile_dependencies()}
        for c in self.topics:
            if c in self.know and c in self.und:
                edges['KU'].add((self.know[c], self.und[c]))
            if c in self.und and c in self.need:
                edges['UN'].add((self.und[c], self.need[c]))
        destinations = {
            ObservationType.REQUEST: ('RN',self.need),
            ObservationType.POSITIVE: ('PU',self.und),
            ObservationType.NEGATIVE: ('NU',self.und),
            ObservationType.DEMONSTRATE: ('DK',self.know),
        }
        groups = {}
        for o,x in self.obs.items():
            name,mapping = destinations[o.kind]
            if o.topic in mapping:
                edges[name].add((x,mapping[o.topic]))
            if o.kind in (ObservationType.POSITIVE,ObservationType.NEGATIVE):
                groups.setdefault((o.topic,o.kind),[]).append((o.time,x))
        for c in self.topics:
            positive = groups.get((c,ObservationType.POSITIVE), ())
            negative = groups.get((c,ObservationType.NEGATIVE), ())
            for pt,px in positive:
                for nt,nx in negative:
                    if pt>nt: edges['PEN'].add((px,nx))
                    elif nt>pt: edges['NEP'].add((nx,px))
        return MappingProxyType({d:frozenset(v) for d,v in edges.items()})

    def required_relations(self, profile=NORMATIVE_PROFILE):
        """By default, the amended paper's normative eight-dependency relation."""
        attacks,supports=set(),set()
        for d in profile_dependencies(profile):
            (attacks if d in ATTACK_DEPENDENCIES else supports).update(self.dependency_edges[d])
        return frozenset(attacks),frozenset(supports)

    def missing_dependencies(self, profile=NORMATIVE_PROFILE):
        """Unfulfilled required relations, grouped by the violated dependency."""
        missing={}
        for d in profile_dependencies(profile):
            present=self.q.attacks if d in ATTACK_DEPENDENCIES else self.q.supports
            absent=self.dependency_edges[d]-present
            if absent: missing[d]=absent
        return MappingProxyType(missing)

    def satisfies_dependencies(self, profile=NORMATIVE_PROFILE):
        return not self.missing_dependencies(profile)

    def is_eum(self):
        """Formal EUM predicate: always test all eight dependencies.
        An ablation may satisfy this vacuously on some induced subsets.
        """
        return self.satisfies_dependencies(NORMATIVE_PROFILE)

    def unexpected_temporal_dependencies(self):
        """For an ablation, omitted PEN/NEP edges must actually be absent.
        This is a treatment-integrity check, not an additional EUM axiom.
        """
        enabled=profile_dependencies(self.dependency_profile)
        return MappingProxyType({d:self.dependency_edges[d] & self.q.attacks
                                 for d in ('PEN','NEP') if d not in enabled
                                 and self.dependency_edges[d] & self.q.attacks})

    def conforms_to_profile(self):
        """Experimental validity, distinct from normative EUM membership."""
        return (self.satisfies_dependencies(self.dependency_profile)
                and not self.unexpected_temporal_dependencies())

    def minimal(self, profile=NORMATIVE_PROFILE):
        """Unique inclusion-minimal relation construction for the chosen profile.
        The default is the paper's eight-dependency EUM; an ablation must be named.
        Only the relations (and experimental profile annotation) change.
        """
        a,s=self.required_relations(profile)
        return UserModel(QBAF(self.q.arguments,a,s,self.q.base),self.topics,
                         self.observations,self.times,self.know,self.und,self.need,self.obs,
                         dependency_profile=profile)

    def induce(self, active):
        active=frozenset(active)
        maps=[{k:v for k,v in m.items() if v in active} for m in (self.know,self.und,self.need,self.obs)]
        return UserModel(self.q.restrict(active),self.topics,self.observations,self.times,*maps,
                         dependency_profile=self.dependency_profile)

    def apply(self, previous, observations):
        if not self.conforms_to_profile() or previous != self.induce(previous.q.arguments):
            raise ValueError("Expected an induced model of a valid declared dependency profile")
        obs=frozenset(observations)
        if not obs <= self.obs.keys():
            raise ValueError("Observation mapping undefined")
        return self.induce(previous.q.arguments | {self.obs[o] for o in obs})

    def initial(self, active, start=1):
        active=frozenset(active)
        if not self.conforms_to_profile():
            missing=", ".join(self.missing_dependencies(self.dependency_profile))
            unexpected=", ".join(self.unexpected_temporal_dependencies())
            raise ValueError(f"Global model violates {self.dependency_profile}: "
                             f"missing dependencies [{missing}]; disabled temporal edges [{unexpected}]")
        if any(x in active and o.time>=start for o,x in self.obs.items()):
            raise ValueError("Initial model must not contain future observations")
        return self.induce(active)


def full_minimal_eum(topics,times,priors=None,weights=None,observation_model=NORMATIVE_PROFILE):
    """Total-mapping minimal model; use an explicit profile for an ablation."""
    profile_dependencies(observation_model)
    topics,times=frozenset(topics),frozenset(times)
    priors=priors or {"K":"0.4","U":"0.2","N":"0.5"}
    weights=weights or {ObservationType.REQUEST:"0.8",ObservationType.POSITIVE:"0.6",
                        ObservationType.NEGATIVE:"0.6",ObservationType.DEMONSTRATE:"0.6"}
    maps=[{c:f"{kind}:{c}" for c in topics} for kind in ("K","U","N")]
    obs={Observation(k,c,t):f"obs:{k.value}:{c}:{t}" for k in ObservationType for c in topics for t in times}
    base={v:priors[k] for k,mapping in zip(("K","U","N"),maps) for v in mapping.values()}
    base.update({v:weights[o.kind] for o,v in obs.items()})
    return UserModel(QBAF(frozenset(base),frozenset(),frozenset(),base),topics,frozenset(obs),times,
                     *maps,obs,dependency_profile=observation_model).minimal(observation_model)


def temporal_observation_attacks(model, mode=NORMATIVE_PROFILE):
    enabled=profile_dependencies(mode)
    return frozenset().union(*(model.dependency_edges[d] for d in ('PEN','NEP') if d in enabled))


def with_temporal_observations(model,mode=NORMATIVE_PROFILE):
    """Compatibility helper: add required temporal edges before a dialogue.
    It cannot silently relabel a graph containing a disabled temporal dependency
    as an ablation; reconstruct with minimal(mode) to intentionally omit edges.
    """
    required=temporal_observation_attacks(model,mode)
    if not model.satisfies_dependencies('minimal'):
        raise ValueError('Expected a model satisfying the six original dependencies')
    disabled=temporal_observation_attacks(model)-required
    if disabled & model.q.attacks:
        raise ValueError('Existing graph contains a disabled temporal edge; use minimal(mode) to construct an ablation')
    q=QBAF(model.q.arguments,model.q.attacks|required,model.q.supports,model.q.base)
    if q.attacks & q.supports:
        raise ValueError('Temporal extension produces overlapping attack/support relations')
    q.topological_order()
    extended=UserModel(q,model.topics,model.observations,model.times,
                       model.know,model.und,model.need,model.obs,dependency_profile=mode)
    if not extended.conforms_to_profile():
        raise ValueError('Temporal extension failed its dependency profile')
    return extended
