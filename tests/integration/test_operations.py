"""Step 2B: registered computations, evidence provenance and formal acquisition.

These are deterministic computational fixtures, not user-study observations.
"""
from copy import deepcopy
from fractions import Fraction
from importlib.util import find_spec
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from adaptive_explanations.core.dialogue import Agent,Kind,Move
from adaptive_explanations.core.engine import Status,audit_trace
from adaptive_explanations.xai.evidence import (OperationRequest,OperationOutput,OperationExecution,EvidenceRegistry,scoped_literal)
from adaptive_explanations.core.logic import Literal,entails
from adaptive_explanations.xai.operations import OperationContext,available_operations,compute_operations
from adaptive_explanations.xai.prediction import TabularPredictionTask
from adaptive_explanations.scenarios.factory import build_scenario,configure_chat,chat_user_options,advance_chat_until_user
from adaptive_explanations.scenarios.registry import load_scenario
from adaptive_explanations.scenarios.specification import ScenarioSpec,TopicSpec,Assessment
from adaptive_explanations.replay import verify_trace,formal_source_sha256
from adaptive_explanations.replay.replay_compat import STEP2A_SOURCE_SHA256,STEP2B_SOURCE_SHA256,STEP2C_SOURCE_SHA256, POS_NEG_SOURCE_SHA256, IRIS_CONFIRMATION_SOURCE_SHA256
from adaptive_explanations.replay.terminology import migrate_trace


class AffineModel:
    classes_=('other','target','third')
    n_features_in_=2
    def __init__(self):self.calls=0
    def predict_proba(self,rows):
        self.calls+=len(rows)
        return [[1-(p:=.5+.25*x-.125*y)-.125,p,.125] for x,y in rows]


def context(instance=(1,1), model_id='affine_fixture@1',background=((0,0),(0,1),(1,0),(1,1)),target='target'):
    model=AffineModel()
    task=TabularPredictionTask(model,('a','b'),target,instance,background)
    return OperationContext(task,model_id,{'version':'one','coefficients':['1/4','-1/8']})


def requests():
    return (OperationRequest('reason','exact_interventional_shapley'),
            OperationRequest('change','counterfactual_evaluation',parameters={'replace':{'a':0}}))


def registry():return compute_operations(context(),requests())


def scenario(reg,results=None):
    evidence=reg.evidence
    text='Explain the registered fixture results.'
    a=Assessment('What is the declared target result?','The computed result.','A different result.','Review the computed result.')
    words={'request':'Explain.','uncertain':'Unsure.','present':text,'demonstrate':'A prediction is not causal.',
           'question':a.question,'answer':a.positive,'wrong':a.negative}
    topic=TopicSpec('model_behaviour','Model behaviour',tuple(reg.result_function),evidence,words['demonstrate'],(a,))
    return ScenarioSpec('operation_unit_fixture',1,(topic,),reg.result_function if results is None else results,
                        words,{text:evidence},{'purpose':'unit test'},evidence_registry=reg)


class RegisteredOperationTests(unittest.TestCase):
    def test_exact_attribution_with_negative_contribution_and_multiclass_target(self):
        reg=registry();ex=reg.execution('reason');r=ex.output.result_data
        self.assertEqual(r['baseline'],'9/16');self.assertEqual(r['prediction'],'5/8')
        self.assertEqual([x['contribution'] for x in r['contributions']],['1/8','-1/16'])
        self.assertEqual(Fraction(r['baseline'])+sum(Fraction(x['contribution']) for x in r['contributions']),Fraction(r['prediction']))
        neg=ex.literals['b'];self.assertTrue(neg.positive)
        self.assertEqual(reg.resolve(neg).fact['contribution'],'-1/16')
        self.assertFalse(entails(ex.evidence,neg.negated()))
        self.assertEqual(reg.resolve(neg).operation_id,'reason')
        self.assertEqual(reg.manifest()['context']['target_class'],'target')

    def test_counterfactual_fixed_other_inputs_and_no_search(self):
        reg=registry();ex=reg.execution('change');r=ex.output.result_data
        self.assertEqual(r['original_probability'],'5/8');self.assertEqual(r['modified_probability'],'3/8')
        self.assertEqual(r['difference'],'-1/4');self.assertEqual(r['changed_features'],['a'])
        self.assertEqual(r['features'][1],{'feature':'b','before':'1','after':'1'})
        self.assertEqual(reg.resolve(ex.literals['evaluation']).fact,r)
        self.assertEqual(len(ex.evidence),1)

    def test_counterfactual_multiple_requests_and_no_prediction_change(self):
        task=TabularPredictionTask(SimpleNamespace(classes_=(0,1),predict_proba=lambda rows:[[.5,.5] for _ in rows]),('a','b'),1,(1,1),((0,0),))
        c=OperationContext(task,'constant_fixture',{'version':1})
        reqs=(OperationRequest('one','counterfactual_evaluation',parameters={'replace':{'a':0}}),
              OperationRequest('two','counterfactual_evaluation',parameters={'replace':{'a':0,'b':0}}))
        reg=compute_operations(c,reqs)
        self.assertEqual(reg.execution('one').output.result_data['difference'],'0')
        self.assertEqual(reg.execution('two').output.result_data['changed_features'],['a','b'])
        self.assertTrue(reg.result_function['one'].isdisjoint(reg.result_function['two']))

    def test_scoped_atoms_deterministic_and_case_model_background_target_specific(self):
        reg=registry();self.assertEqual(reg.manifest(),registry().manifest())
        others=[context(instance=(1,0)),context(model_id='different'),context(background=((0,0),)),context(target='other')]
        for c in others:
            r=compute_operations(c,requests());self.assertNotEqual(r.scope,reg.scope);self.assertTrue(r.evidence.isdisjoint(reg.evidence))
        same=compute_operations(context(),(OperationRequest('reason','exact_interventional_shapley'),OperationRequest('change','counterfactual_evaluation',parameters={'replace':{'b':0}})))
        self.assertEqual(same.scope,reg.scope);self.assertTrue(same.result_function['change'].isdisjoint(reg.result_function['change']))

    def test_explicit_version_and_duplicate_request_rejection_without_model_calls(self):
        self.assertEqual({(r.id,r.version) for r in available_operations()},{('exact_interventional_shapley',1),('verified_tree_shap',1),('counterfactual_evaluation',1)})
        c=context();valid=requests()[0]
        for reqs in ((valid,valid),(valid,OperationRequest('unknown','some.module')), (OperationRequest('bad','exact_interventional_shapley',2),),()):
            with self.subTest(reqs=reqs),self.assertRaises(ValueError):compute_operations(c,reqs)
        self.assertEqual(c.task.model.calls,0)

    def test_invalid_operation_parameters_fail_closed(self):
        for params in ({},{'replace':{}},{'replace':{'unknown':0}},{'replace':{'a':1}},{'replace':{'a':'0'}},{'replace':{'a':0},'other':1}):
            with self.subTest(params=params),self.assertRaises(ValueError):
                compute_operations(context(),(OperationRequest('bad','counterfactual_evaluation',parameters=params),))
        with self.assertRaises(ValueError):compute_operations(context(),(OperationRequest('bad','exact_interventional_shapley',parameters={'guess':True}),))
        with self.assertRaises(ValueError):OperationRequest('bad','exact_interventional_shapley',parameters={'nan':float('nan')})

    def test_exponential_resource_limit_before_prediction(self):
        class LargeModel:
            classes_=(0,1);calls=0
            def predict_proba(self,rows):self.calls+=1;return [[.5,.5]]
        m=LargeModel();d=20
        task=TabularPredictionTask(m,tuple(f'x{i}' for i in range(d)),1,(0,)*d,((0,)*d,))
        with self.assertRaisesRegex(ValueError,'evaluation budget'):
            compute_operations(OperationContext(task,'large',{'version':1}),(OperationRequest('expensive','exact_interventional_shapley'),))
        self.assertEqual(m.calls,0)

    def test_immutable_result_and_evidence_snapshots(self):
        params={'replace':{'a':0}};req=OperationRequest('edit','counterfactual_evaluation',parameters=params);params['replace']['a']=1
        self.assertEqual(req.config['replace']['a'],0)
        detached=req.config;detached['replace']['a']=1;self.assertEqual(req.config['replace']['a'],0)
        reg=compute_operations(context(),(req,));ex=reg.execution('edit');before=reg.manifest()
        after=reg.manifest();after['operations'][0]['evidence'][0]['fact']['difference']='100';self.assertEqual(reg.manifest(),before)
        fact=reg.resolve(ex.literals['evaluation']);copy=fact.fact;copy['difference']='100';self.assertEqual(fact.fact['difference'],'-1/4')
        with self.assertRaises(TypeError):ex.literals['new']=Literal('not computed')
        with self.assertRaises(TypeError):reg.result_function['new']=frozenset()
        with self.assertRaises(KeyError):reg.resolve(Literal('not computed'))

    def test_missing_duplicate_or_negative_literal_mapping_rejected(self):
        reg=registry();ex=reg.execution('reason');lit=next(iter(ex.evidence))
        for literals in ({},{'a':lit,'b':lit},{'a':lit.negated(),'b':Literal('other')}):
            with self.subTest(literals=literals),self.assertRaises(ValueError):OperationExecution(ex.request,ex.output,reg.scope,literals)
        with self.assertRaises(ValueError):compute_operations(context(),requests(),codec='bad',encode_fact=lambda *args:Literal('same'))
        with self.assertRaises(ValueError):compute_operations(context(),requests(),codec='scoped_json_v1',encode_fact=lambda *args:Literal('ignored'))
        with self.assertRaises(ValueError):EvidenceRegistry(context(model_id='different').descriptor,reg.codec,reg.executions)

    def test_scenario_rejects_res_mismatch(self):
        reg=registry();bad=dict(reg.result_function);bad['change']=frozenset()
        with self.assertRaisesRegex(ValueError,'res must exactly match'):scenario(reg,bad)

    def test_formal_acquisition_only_via_compute_and_faithful_present(self):
        reg=registry();spec=scenario(reg);engine,_,_=build_scenario(spec,budget=24);configure_chat(engine,spec)
        self.assertEqual(engine.vocab.evidence,reg.evidence);self.assertFalse(engine.state.K)
        engine.advance_user(Move(Agent.UA,Kind.OPEN,'model_behaviour'));self.assertFalse(engine.state.K)
        advance_chat_until_user(engine)
        self.assertEqual(engine.state.K,reg.evidence)
        answer=next(m for m in chat_user_options(engine,spec) if m.kind==Kind.ANSWER)
        engine.advance_user(answer);advance_chat_until_user(engine)
        self.assertEqual(engine.outcome.status,Status.SUCCESS);self.assertTrue(audit_trace(engine))
        for i,m in enumerate(engine.gamma.D):
            before=engine.gamma.states[i].K;after=engine.gamma.states[i+1].K
            self.assertEqual(after,before|reg.result_function[m.operation] if m.kind==Kind.COMPUTE else before)
            if m.kind==Kind.PRESENT:self.assertTrue(engine.claims(engine.gamma.states[i+1].D)<=m.evidence<=before)


@unittest.skipUnless(find_spec('sklearn'),'Demo dependencies not installed')
class IntegratedEvidenceTests(unittest.TestCase):
    def test_synthetic_legacy_codec_preserves_literal_values_and_provenance(self):
        spec=load_scenario();reg=spec.evidence_registry;self.assertEqual(dict(reg.result_function),dict(spec.results))
        scope=spec.metadata['scope'];self.assertEqual(reg.codec,'synthetic_machine_v1_legacy')
        self.assertEqual({str(a) for a in reg.result_function['local_attribution']},{f'{scope}:interventional_shapley:temperature_high=3/8;baseline=1/4;target=1',f'{scope}:interventional_shapley:vibration_high=3/8;baseline=1/4;target=1'})
        self.assertEqual(reg.execution('counterfactual').output.result_data['modified_probability'],'0')

    @unittest.skipUnless(all(find_spec(x) for x in ('fastapi','httpx','pydantic')),'Web dependencies not installed')
    def test_replay_recomputes_operation_evidence_and_detects_tampering(self):
        from adaptive_explanations.web import create_app
        from fastapi.testclient import TestClient
        with TestClient(create_app()) as client:
            s=client.post('/sessions',json={}).json();url='/sessions/'+s['session_id'];client.post(url+'/turn',json={'revision':0,'index':0});record=client.get(url+'/trace').json()
        v=verify_trace(record);self.assertTrue(v['verified'],v);self.assertEqual(v['operation_evidence'],'recomputed_and_matched')
        self.assertEqual(record['replay_manifest']['version'],4)
        for field,value in (('method','unknown'),('version',99),('parameters',{'unsupported':1}),('result',{'prediction':'999'}),('evidence',[])):
            bad=deepcopy(record);bad['replay_manifest']['operation_evidence']['operations'][0][field]=value
            v=verify_trace(bad);self.assertFalse(v['verified'],v);self.assertIn('operation_evidence',v.get('mismatch_path',''))
        bad=deepcopy(record);bad['replay_manifest']['operation_evidence']['scope']='other';self.assertFalse(verify_trace(bad)['verified'])
        legacy=migrate_trace(record,reverse=True);m=legacy['replay_manifest'];m['version']=2;del m['operation_evidence'];m['formal_source_sha256']=dict(STEP2A_SOURCE_SHA256)
        self.assertNotEqual(formal_source_sha256(),IRIS_CONFIRMATION_SOURCE_SHA256)
        v=verify_trace(legacy);self.assertFalse(v['verified'],v);self.assertEqual(v['status'],'unsupported')
        with patch('adaptive_explanations.replay.verification.formal_source_sha256',return_value={'changed':'hash'}):self.assertFalse(verify_trace(legacy)['verified'])

    @unittest.skipUnless(find_spec('shap'),'SHAP not installed')
    def test_verified_tree_registered_backend(self):
        spec=load_scenario(backend='shap');ex=spec.evidence_registry.execution('local_attribution')
        self.assertEqual(ex.request.method,'verified_tree_shap');self.assertEqual(ex.output.result_data['verification'],'tree_shap_vs_exact')
        self.assertEqual(spec.metadata['contributions'],['3/8','3/8'])


if __name__=='__main__':unittest.main()
