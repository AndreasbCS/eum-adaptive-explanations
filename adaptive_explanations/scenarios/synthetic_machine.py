"""The version-1 machine-inspection scenario; all domain-specific content lives here."""
from itertools import product
from fractions import Fraction
from hashlib import sha256
import json
from adaptive_explanations.core.logic import Literal
from adaptive_explanations.xai.prediction import TabularPredictionTask
from adaptive_explanations.scenarios.specification import ScenarioSpec, TopicSpec, Assessment
from adaptive_explanations.xai.shapley import Computation
from adaptive_explanations.xai.operations import OperationContext, OperationRequest, compute_operations

def _compute_synthetic_machine(backend='exact'):
    from sklearn.tree import DecisionTreeClassifier
    import sklearn
    background=tuple(product((0,1),repeat=2)); labels=[int(a and b) for a,b in background]
    tree=DecisionTreeClassifier(max_depth=2,random_state=17).fit(background,labels)
    x=(1,1)
    task=TabularPredictionTask(tree,('temperature_high','vibration_high'),1,x,background)
    if backend not in ('exact','shap'):
        raise ValueError('Unknown XAI backend')
    cf=(0,1)
    # Preserve the exact old provenance namespace and literal encoding for this
    # versioned application. New applications use the generic scoped JSON codec.
    provenance={'training':background,'labels':labels,'instance':x,'background':background,'target_class':1,'output_space':'probability','model':'DecisionTreeClassifier','sklearn_version':sklearn.__version__,'random_state':17,'max_depth':2,'xai_backend':backend}
    scope=sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()[:16]

    def legacy_encode(_scope,request,key,fact):
        if request.id=='local_attribution':
            return Literal(f"{scope}:interventional_shapley:{key}={fact['contribution']};baseline={fact['baseline']};target=1")
        if request.id=='counterfactual' and key=='evaluation':
            return Literal(f"{scope}:model_counterfactual:replace(temperature_high,0);vibration_high=1;positive_probability={fact['modified_probability']};original={fact['original_probability']}")
        raise ValueError('Unexpected operation/fact for synthetic legacy codec.')

    context=OperationContext(task,'synthetic_machine@1:DecisionTreeClassifier',provenance)
    method='exact_interventional_shapley' if backend=='exact' else 'verified_tree_shap'
    registry=compute_operations(context,(
        OperationRequest('local_attribution',method),
        OperationRequest('counterfactual','counterfactual_evaluation',parameters={'replace':{'temperature_high':0}}),
    ),codec='synthetic_machine_v1_legacy',encode_fact=legacy_encode)
    attribution=registry.execution('local_attribution')
    counterfactual=registry.execution('counterfactual')
    values=attribution.output.result_data;cf_values=counterfactual.output.result_data
    base=Fraction(values['baseline']);phis=tuple(Fraction(v['contribution']) for v in values['contributions']);pred=Fraction(values['prediction'])
    cf_pred=Fraction(cf_values['modified_probability'])
    if pred!=Fraction(cf_values['original_probability']) or pred==cf_pred:
        raise ValueError('Inconsistent machine-inspection computation.')
    a=attribution.literals['temperature_high'];b=attribution.literals['vibration_high'];c=counterfactual.literals['evaluation']
    short=f'Temperature and vibration each contribute +{float(phis[0]):.3f} to the model’s inspection-flag probability, relative to the reference background.'
    long=f'For this case, using interventional Shapley values relative to the reference background, temperature contributes +{float(phis[0]):.3f} and vibration contributes +{float(phis[1]):.3f} to the model’s inspection-flag probability.'
    cf_short=f'With temperature set to low and vibration kept high, the model’s flag probability changes from {float(pred):g} to {float(cf_pred):g}.'
    cf_long=f'Consider this model counterfactual for the same case: with temperature set to low and vibration kept high, the model’s inspection-flag probability changes from {float(pred):g} to {float(cf_pred):g}.'
    texts={'attr_short':short,'attr_long':long,'cf_short':cf_short,'cf_long':cf_long,
           'attr_check':'Which features contribute positively relative to the reference background?',
           'cf_check':'What happens to the model’s flag probability if temperature is set to low, with vibration held high?',
           'attr_positive':'Both temperature and vibration.','attr_negative':'Neither feature.',
           'cf_positive':f'It changes to {float(cf_pred):g}.','cf_negative':f'It stays at {float(pred):g}.',
           'attr_demonstrate':'A feature attribution describes contributions relative to a reference, not a causal effect.',
           'cf_demonstrate':'A model counterfactual is a prediction for a modified input, not a guaranteed real-world outcome.',
           'request':'Please explain this topic.','clarify':'What part of this topic would you like explained?','uncertain':'I am not sure.'}
    claims={short:frozenset({a,b}),long:frozenset({a,b}),cf_short:frozenset({c}),cf_long:frozenset({c})}
    provenance.update({'scope':scope,'baseline':str(base),'contributions':[str(z) for z in phis],'prediction':str(pred),'counterfactual_probability':str(cf_pred),'counterfactual':cf})
    data=Computation(dict(registry.result_function),provenance,texts,claims,
                       {'attribution':frozenset({a,b}),'counterfactual':frozenset({c})},
                       {'attribution':texts['attr_check'],'counterfactual':texts['cf_check']},
                       {'attribution':texts['attr_positive'],'counterfactual':texts['cf_positive']},
                       {'attribution':texts['attr_negative'],'counterfactual':texts['cf_negative']},
                       {'attribution':'Feature attribution','counterfactual':'Model counterfactual'})
    return data,registry


def compute_synthetic_machine(backend='exact'):
    """Retain the public legacy Computation API."""
    data,_=_compute_synthetic_machine(backend)
    return data


def make_spec(backend='exact'):
    data,registry=_compute_synthetic_machine(backend)
    v,w=(float(Fraction(x)) for x in data.metadata['contributions'])
    before=float(Fraction(data.metadata['prediction']))
    after=float(Fraction(data.metadata['counterfactual_probability']))
    # Explicitly declared assessments: no inferred human knowledge or causal claims.
    attribution=TopicSpec('attribution',data.topic_labels['attribution'],('local_attribution',),
        data.topic_claims['attribution'],data.texts['attr_demonstrate'],(
            Assessment(data.check_questions['attribution'],data.positive_answers['attribution'],data.negative_answers['attribution'],
                f"Both features contribute positively: temperature adds +{v:.3f} and vibration adds +{w:.3f} to the model’s inspection-flag probability relative to the reference background."),
            Assessment("What is the temperature contribution to the inspection-flag probability relative to the reference background?",
                f"+{v:.3f}.",f"-{v:.3f}.",
                f"Temperature’s contribution is +{v:.3f}, not negative; vibration contributes +{w:.3f} to the model’s inspection-flag probability relative to the reference background."),
        ))
    counterfactual=TopicSpec('counterfactual',data.topic_labels['counterfactual'],('counterfactual',),
        data.topic_claims['counterfactual'],data.texts['cf_demonstrate'],(
            Assessment(data.check_questions['counterfactual'],data.positive_answers['counterfactual'],data.negative_answers['counterfactual'],
                f"The flag probability decreases from {before:g} to {after:g} in this model counterfactual, with temperature set to low and vibration held high."),
            Assessment("With temperature low and vibration high, is the model's flag probability lower or unchanged?",
                f"Lower, from {before:g} to {after:g}.","Unchanged.",
                f"It is lower, not unchanged: with low temperature and high vibration, the model’s flag probability is {after:g} rather than {before:g}."),
        ))
    return ScenarioSpec('synthetic_machine',1,(attribution,counterfactual),data.results,data.texts,data.claims,
                        data.metadata,threshold=Fraction('.8'),max_attempts=2,evidence_registry=registry)
