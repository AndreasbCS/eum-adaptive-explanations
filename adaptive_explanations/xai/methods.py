"""Registered XAI computations for explicit numeric tabular probability tasks.

All results are acquired by evaluating the declared model; no LLM participates.
The counterfactual method evaluates provided substitutions, not a search or a
causal intervention. Exact Shapley is intentionally bounded to small tasks.
"""
from fractions import Fraction
from math import isfinite
from numbers import Real
from adaptive_explanations.xai.evidence import OperationOutput
from adaptive_explanations.xai.shapley import exact_interventional_shapley

# Algorithmic resource limit, not a new constraint on formal dialogue moves.
MAX_EXACT_MODEL_EVALUATIONS=100_000


def _probability(value):
    result=Fraction(str(value))
    if not 0<=result<=1:raise ValueError('Invalid target probability.')
    return result


def _attribution(task,params,verify_tree=False):
    if params:raise ValueError('This registered attribution method takes no additional parameters.')
    d=len(task.feature_names)
    # exact_interventional_shapley currently evaluates v twice per marginal
    # contribution and twice more for the empty/full coalition.
    calls=(d*(2**d)+2)*len(task.background) if d<=20 else MAX_EXACT_MODEL_EVALUATIONS+1
    if calls>MAX_EXACT_MODEL_EVALUATIONS:
        raise ValueError('Exact attribution exceeds the declared model-evaluation budget; use a different registered method.')
    base,phis,pred=exact_interventional_shapley(task.predict,task.instance,task.background)
    if base+sum(phis)!=pred or len(phis)!=d:raise ValueError('Exact attribution violates local additivity.')
    if verify_tree:
        import numpy as np
        import shap
        # Preserve feature identity. Encodings that change dimensionality or
        # numerical values are not supported by this probability-space backend.
        if len(task.background)>100:
            raise ValueError('Verified Tree SHAP requires at most 100 explicit background rows.')
        bg=np.asarray(task.background);x=np.asarray([task.instance])
        if not np.array_equal(np.asarray(task.encode_rows(task.background)),bg) or not np.array_equal(np.asarray(task.encode_rows((task.instance,))),x):
            raise ValueError('Verified Tree SHAP requires feature-preserving numerical model inputs.')
        shap_result=shap.TreeExplainer(task.model,bg,feature_perturbation='interventional',model_output='probability')(x)
        vals=np.asarray(shap_result.values);bases=np.asarray(shap_result.base_values)
        classes=tuple(task.model.classes_);idx=classes.index(task.target_class)
        if vals.shape!=(1,d,len(classes)) or bases.shape!=(1,len(classes)):
            raise ValueError(f'Unsupported SHAP output shapes {vals.shape}, {bases.shape}.')
        if not np.allclose(vals[0,:,idx],[float(v) for v in phis],atol=1e-8,rtol=0) or not np.isclose(bases[0,idx],float(base),atol=1e-8,rtol=0):
            raise ValueError('Tree SHAP does not agree with the exact finite-background coalition reference.')
    # Explicitly maintain the exact representation after the optional audit.
    rows=[{'feature':name,'contribution':str(value)} for name,value in zip(task.feature_names,phis)]
    data={'output_space':'probability','baseline':str(base),'prediction':str(pred),'contributions':rows,
          'background_size':len(task.background),'verification':'tree_shap_vs_exact' if verify_tree else 'exact_local_additivity'}
    facts={name:{'kind':'interventional_shapley','feature':name,'contribution':str(value),'baseline':str(base),'prediction':str(pred),'output_space':'probability'}
           for name,value in zip(task.feature_names,phis)}
    return OperationOutput(data,facts)


def exact_attribution(task,params):
    return _attribution(task,params)


def verified_tree_attribution(task,params):
    return _attribution(task,params,verify_tree=True)


def evaluate_counterfactual(task,params):
    if set(params)!= {'replace'} or not isinstance(params['replace'],dict) or not params['replace']:
        raise ValueError('Specify a nonempty replace mapping by feature name.')
    replacements=params['replace'];names=task.feature_names
    if not set(replacements)<=set(names):raise ValueError('Unknown replacement feature.')
    original=task.instance
    edited=tuple(replacements.get(name,value) for name,value in zip(names,original))
    task.validate_row(edited)
    if any(edited[names.index(name)]==original[names.index(name)] for name in replacements):
        raise ValueError('Every declared replacement must change its feature value.')
    before=_probability(task.predict(original));after=_probability(task.predict(edited))
    rows=[{'feature':name,'before':str(Fraction(str(a))),'after':str(Fraction(str(b)))} for name,a,b in zip(names,original,edited)]
    data={'kind':'model_counterfactual_evaluation','output_space':'probability','features':rows,
          'changed_features':[name for name in names if name in replacements],
          'original_probability':str(before),'modified_probability':str(after),'difference':str(after-before)}
    return OperationOutput(data,{'evaluation':data})
