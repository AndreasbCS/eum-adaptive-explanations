"""Trusted versioned XAI operation registry. No user-controlled imports or execution.

A registry invocation freezes a finite res function before dialogue construction.
The formal engine still acquires evidence only through a legal COMPUTE move.
"""
from dataclasses import dataclass, field, InitVar
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping, Callable
import json
from adaptive_explanations.xai.prediction import TabularPredictionTask
from adaptive_explanations.xai.evidence import (OperationRequest,OperationOutput,OperationExecution,EvidenceRegistry,
                       object_snapshot,digest,scoped_literal,nonempty_text)
from adaptive_explanations.xai.methods import exact_attribution,verified_tree_attribution,evaluate_counterfactual


def _class_label(value):
    # Normalize NumPy scalar labels without silently transforming arbitrary objects.
    if hasattr(value,'item') and callable(value.item):value=value.item()
    if type(value) not in (str,int,float,bool):raise ValueError('Unsupported target-class label type.')
    return value


@dataclass(frozen=True)
class OperationContext:
    task: TabularPredictionTask = field(repr=False,compare=False)
    model_id: str
    model_provenance: InitVar[Mapping]
    _descriptor_json: str = field(init=False,repr=False)

    def __post_init__(self,model_provenance):
        if not isinstance(self.task,TabularPredictionTask) or not nonempty_text(self.model_id) or not model_provenance:
            raise ValueError('Explicit prediction task, model identity and provenance are required.')
        task=self.task
        descriptor={'model_id':self.model_id,'model_provenance':json.loads(object_snapshot(model_provenance)),
                    'feature_names':list(task.feature_names),'classes':[_class_label(v) for v in task.model.classes_],
                    'target_class':_class_label(task.target_class),'output_space':task.output_space,
                    'instance':[str(Fraction(str(v))) for v in task.instance],
                    'background':[[str(Fraction(str(v))) for v in r] for r in task.background]}
        object.__setattr__(self,'_descriptor_json',object_snapshot(descriptor))

    @property
    def descriptor(self):
        return json.loads(self._descriptor_json)

    @property
    def scope(self):
        return digest(self.descriptor)


@dataclass(frozen=True)
class MethodRegistration:
    id: str
    version: int
    label: str
    execute: Callable[[TabularPredictionTask,dict],OperationOutput] = field(repr=False)


_METHODS=MappingProxyType({
    ('exact_interventional_shapley',1):MethodRegistration('exact_interventional_shapley',1,'Exact interventional Shapley',exact_attribution),
    ('verified_tree_shap',1):MethodRegistration('verified_tree_shap',1,'Probability Tree SHAP verified against exact reference',verified_tree_attribution),
    ('counterfactual_evaluation',1):MethodRegistration('counterfactual_evaluation',1,'Evaluate declared input substitutions',evaluate_counterfactual),
})


def available_operations():
    return tuple(_METHODS[key] for key in sorted(_METHODS))


def compute_operations(context,requests,*,codec='scoped_json_v1',encode_fact=None):
    """Run each trusted method once; bind output facts to immutable literals.

    Custom codecs are for explicit trusted application migrations only, not for
    language-model outputs. The original demonstration has such a legacy codec.
    A failure returns no partially constructed result function.
    """
    if not isinstance(context,OperationContext):raise TypeError('Expected OperationContext.')
    requests=tuple(requests)
    if not requests or any(not isinstance(r,OperationRequest) for r in requests) or len({r.id for r in requests})!=len(requests):
        raise ValueError('Declare one or more distinct formal operation requests.')
    if encode_fact is None:
        if codec!='scoped_json_v1':raise ValueError('Unknown evidence codec.')
        encode_fact=scoped_literal
    elif codec=='scoped_json_v1' or not nonempty_text(codec) or not callable(encode_fact):
        raise ValueError('Custom mappings require their own explicit codec ID.')
    unknown=[(r.method,r.version) for r in requests if (r.method,r.version) not in _METHODS]
    if unknown:raise ValueError(f'Unregistered operation method/version: {unknown[0]}')
    executions=[]
    for request in requests:
        output=_METHODS[(request.method,request.version)].execute(context.task,request.config)
        if not isinstance(output,OperationOutput):raise ValueError('Registered method returned an invalid result.')
        literals={key:encode_fact(context.scope,request,key,fact) for key,fact in output.fact_data.items()}
        executions.append(OperationExecution(request,output,context.scope,literals))
    return EvidenceRegistry(context.descriptor,codec,tuple(executions))
