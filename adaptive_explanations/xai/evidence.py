"""Immutable snapshots linking computed XAI facts to formal propositional literals.

This is a provenance layer, not a new inference logic. A negative numerical
contribution is a positive assertion about a negative number, not logical negation.
"""
from dataclasses import dataclass, field, InitVar
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping
import json
from adaptive_explanations.core.logic import Literal


def canonical_json(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def object_snapshot(value):
    if not isinstance(value,Mapping) or any(not isinstance(k,str) for k in value):
        raise ValueError('Expected a JSON-compatible object with string keys.')
    return canonical_json(dict(value))


def digest(value):
    return sha256(canonical_json(value).encode('utf-8')).hexdigest()


def nonempty_text(value):
    return isinstance(value,str) and bool(value.strip())


@dataclass(frozen=True)
class OperationRequest:
    id: str
    method: str
    version: int = 1
    parameters: InitVar[Mapping | None] = None
    _parameters_json: str = field(init=False,repr=False)

    def __post_init__(self,parameters):
        if not nonempty_text(self.id) or not nonempty_text(self.method) or type(self.version) is not int or self.version<1:
            raise ValueError('An operation requires an ID, method and positive version.')
        object.__setattr__(self,'_parameters_json',object_snapshot({} if parameters is None else parameters))

    @property
    def config(self):
        return json.loads(self._parameters_json)

    def as_dict(self):
        return {'id':self.id,'method':self.method,'version':self.version,'parameters':self.config}


@dataclass(frozen=True)
class OperationOutput:
    """Result and named facts emitted by a trusted registered method."""
    result: InitVar[Mapping]
    facts: InitVar[Mapping]
    _result_json: str = field(init=False,repr=False)
    _facts_json: str = field(init=False,repr=False)

    def __post_init__(self,result,facts):
        if not isinstance(facts,Mapping) or any(not nonempty_text(k) or not isinstance(v,Mapping) for k,v in facts.items()):
            raise ValueError('Operation facts must be named structured records.')
        object.__setattr__(self,'_result_json',object_snapshot(result))
        object.__setattr__(self,'_facts_json',object_snapshot(facts))

    @property
    def result_data(self):
        return json.loads(self._result_json)

    @property
    def fact_data(self):
        return json.loads(self._facts_json)


@dataclass(frozen=True)
class EvidenceRecord:
    literal: Literal
    operation_id: str
    fact_key: str
    scope: str
    _fact_json: str = field(repr=False)

    @property
    def fact(self):
        return json.loads(self._fact_json)


@dataclass(frozen=True)
class OperationExecution:
    request: OperationRequest
    output: OperationOutput
    scope: str
    literals: Mapping[str,Literal]

    def __post_init__(self):
        if not isinstance(self.request,OperationRequest) or not isinstance(self.output,OperationOutput):
            raise ValueError('Expected a validated request and computed output.')
        literals=dict(self.literals)
        if set(literals)!=set(self.output.fact_data) or any(not isinstance(v,Literal) or not v.positive for v in literals.values()) or len(set(literals.values()))!=len(literals):
            raise ValueError('Each computed fact must map to exactly one distinct positive literal.')
        object.__setattr__(self,'literals',MappingProxyType(literals))

    @property
    def evidence(self):
        return frozenset(self.literals.values())

    def manifest(self):
        facts=self.output.fact_data
        return {**self.request.as_dict(),'result':self.output.result_data,
                'evidence':[{'key':k,'literal':str(self.literals[k]),'fact':facts[k]} for k in sorted(facts)]}


def scoped_literal(scope,request,key,fact):
    """Canonical scoped atom; quantitative content carries no implicit inference."""
    return Literal('xai:'+scope+':'+canonical_json({'operation':request.as_dict(),'key':key,'fact':fact}))


@dataclass(frozen=True)
class EvidenceRegistry:
    """One fixed result function and complete lookup of its generated facts."""
    context: InitVar[Mapping]
    codec: str
    executions: tuple[OperationExecution,...]
    scope: str = field(init=False)
    _context_json: str = field(init=False,repr=False)
    _by_literal: Mapping = field(init=False,repr=False)
    _by_operation: Mapping = field(init=False,repr=False)

    def __post_init__(self,context):
        descriptor=object_snapshot(context);scope=digest(json.loads(descriptor))
        executions=tuple(self.executions)
        if not nonempty_text(self.codec) or not executions or any(not isinstance(e,OperationExecution) or e.scope!=scope for e in executions):
            raise ValueError('All executions must belong to this declared task scope.')
        by_op={};by_literal={}
        for execution in executions:
            op=execution.request.id
            if op in by_op:raise ValueError('Duplicate formal operation ID.')
            by_op[op]=execution
            facts=execution.output.fact_data
            for key,literal in execution.literals.items():
                if literal in by_literal:raise ValueError('Ambiguous evidence literal across operations.')
                by_literal[literal]=EvidenceRecord(literal,op,key,scope,canonical_json(facts[key]))
        object.__setattr__(self,'executions',executions)
        object.__setattr__(self,'scope',scope)
        object.__setattr__(self,'_context_json',descriptor)
        object.__setattr__(self,'_by_operation',MappingProxyType(by_op))
        object.__setattr__(self,'_by_literal',MappingProxyType(by_literal))

    @property
    def result_function(self):
        return MappingProxyType({op:execution.evidence for op,execution in self._by_operation.items()})

    @property
    def evidence(self):
        return frozenset(self._by_literal)

    def execution(self,operation_id):
        return self._by_operation[operation_id]

    def resolve(self,literal):
        return self._by_literal[literal]

    def manifest(self):
        return {'schema_version':1,'scope':self.scope,'context':json.loads(self._context_json),
                'codec':self.codec,'operations':[e.manifest() for e in self.executions]}
