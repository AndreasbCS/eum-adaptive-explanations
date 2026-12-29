"""Stage 2A: validated specification, adapter and unchanged baseline behaviour.

The non-synthetic fixtures are deliberately small logical/unit-test instances;
no additional empirical model or explanation-quality claim is made here.
"""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adaptive_explanations.core.dialogue import Agent, Kind, Move
from adaptive_explanations.core.engine import Status, audit_trace
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.core.logic import Literal
from adaptive_explanations.xai.prediction import TabularPredictionTask
from adaptive_explanations.scenarios.specification import Assessment, TopicSpec, ScenarioSpec
from adaptive_explanations.scenarios.factory import (build_scenario, make_scenario, configure_chat,
    chat_needs_user, chat_user_options, advance_chat_until_user, advance_until_user, user_options, chat_checks, chat_remedies)
from adaptive_explanations.scenarios.registry import available_scenarios, load_scenario
from adaptive_explanations.replay import verify_trace, formal_source_sha256
from adaptive_explanations.replay.replay_compat import STEP1_SOURCE_SHA256, STEP2A_SOURCE_SHA256, STEP2B_SOURCE_SHA256, STEP2C_SOURCE_SHA256, POS_NEG_SOURCE_SHA256, IRIS_CONFIRMATION_SOURCE_SHA256
from adaptive_explanations.replay.terminology import migrate_trace
from adaptive_explanations.replay.trace import export


def generic_spec(ids=('alpha','beta','gamma'), threshold=Fraction('.8'),max_attempts=2, extra_operation=False):
    """Independent, tiny symbolic application; neither sensor terms nor model-specific metadata."""
    topics=[];results={};texts={'request':'Please explain.','uncertain':'Unsure.','clarify':'Which part?'};claims={}
    for i,c in enumerate(ids):
        atom=Literal('fixture:'+c);op='compute_'+c;results[op]={atom};ops=[op];facts={atom}
        if i==0 and extra_operation:
            other=Literal('fixture:extra');results['compute_extra']={other};ops.append('compute_extra');facts.add(other)
        demonstrate=f'Demonstration of {c}.';present=f'Explanation of {c}.'
        a1=Assessment(f'First question {c}?',f'Positive {c}.',f'Negative {c}.',f'Correction one {c}.')
        a2=Assessment(f'Second question {c}?',f'Second positive {c}.',f'Second negative {c}.',f'Correction two {c}.')
        texts.update({f'{c}_demonstrate':demonstrate,f'{c}_present':present,
                      f'{c}_question':a1.question,f'{c}_positive':a1.positive,f'{c}_negative':a1.negative})
        claims[present]=facts
        topics.append(TopicSpec(c,c.upper(),tuple(ops),frozenset(facts),demonstrate,(a1,a2)))
    return ScenarioSpec('unit_fixture',1,tuple(topics),results,texts,claims,{'purpose':'symbolic fixture'},threshold,max_attempts)


def choose(e,d,kind,topic,answer=0):
    options=chat_user_options(e,d)
    candidates=[m for m in options if m.kind==kind and m.topic==topic]
    if len(candidates)<=answer:raise AssertionError((e.state.D,options,kind,topic))
    e.advance_user(candidates[answer]);advance_chat_until_user(e)


class PredictionAdapterTests(unittest.TestCase):
    def test_explicit_multiclass_target_and_feature_order(self):
        captured=[]
        class Classifier:
            classes_=('third','first','second')
            n_features_in_=3
            feature_names_in_=('a','b','c')
            def predict_proba(self,rows):
                captured.append(rows)
                return [[.1,.2,.7]]
        model=Classifier()
        task=TabularPredictionTask(model,('a','b','c'),'second',(1,2,3),((0,0,0),(1,1,1)))
        self.assertEqual(task.predict((3,2,1)),.7)
        self.assertEqual(captured,[[[3,2,1]]])
        self.assertEqual(task.output_space,'probability')
        with self.assertRaises(ValueError):TabularPredictionTask(model,('b','a','c'),'second',(1,2,3),((0,0,0),))
        with self.assertRaises(ValueError):TabularPredictionTask(model,('a','b','c'),'missing',(1,2,3),((0,0,0),))
        with self.assertRaises(ValueError):TabularPredictionTask(model,('a','b','c'),'second',(1,2),((0,0,0),))
        with self.assertRaises(ValueError):TabularPredictionTask(model,('a','b','c'),'second',(1,2,3),())
        for row in ((1,2),(1,2,float('nan')),(1,2,'3')):
            with self.subTest(row=row),self.assertRaises(ValueError):task.predict(row)
        model.classes_=('first','second','third')
        with self.assertRaises(ValueError):task.predict((1,2,3))

    @unittest.skipUnless(find_spec('sklearn'),'scikit-learn not installed')
    def test_actual_logistic_regression_predictor(self):
        # Tiny computational adapter test, not a new experimental dataset.
        from sklearn.linear_model import LogisticRegression
        X=((0,0),(0,1),(1,0),(1,1),(2,1),(1,2))
        y=('low','low','mid','mid','high','high')
        model=LogisticRegression(max_iter=500,random_state=0).fit(X,y)
        task=TabularPredictionTask(model,('a','b'),'mid',(1,1),X)
        idx=list(model.classes_).index('mid')
        for row in X:
            self.assertEqual(task.predict(row),float(model.predict_proba([row])[0,idx]))

    def test_input_encoder_is_explicit(self):
        class NamedModel:
            classes_=(0,1)
            feature_names_in_=('a','b')
            def predict_proba(self,data):
                self.asserted=data
                return [[.3,.7]]
        model=NamedModel()
        encode=lambda rows:[dict(zip(('a','b'),row)) for row in rows]
        task=TabularPredictionTask(model,('a','b'),1,(1,2),((0,0),),encode_rows=encode)
        self.assertEqual(task.predict((4,5)),.7)
        self.assertEqual(model.asserted,[{'a':4,'b':5}])

    def test_invalid_probability_distributions_fail_closed(self):
        for output in ([[.3,.3]],[[1.1,-.1]],[[float('nan'),.5]],[[.3]],[],[.3,.7],[["0.3",.7]],[[.3,.7],[.3,.7]]):
            model=SimpleNamespace(classes_=(0,1),predict_proba=lambda rows,out=output:out)
            task=TabularPredictionTask(model,('a',),1,(1,),((0,),))
            with self.subTest(output=output),self.assertRaises(ValueError):task.predict((1,))


class SpecificationTests(unittest.TestCase):
    def test_specification_is_frozen_and_compatibility_views_derived(self):
        spec=generic_spec();self.assertEqual(spec.topic_ids,('alpha','beta','gamma'))
        self.assertEqual(spec.topic_labels['alpha'],'ALPHA')
        self.assertEqual(spec.check_questions['beta'],'First question beta?')
        self.assertEqual(spec.positive_answers['gamma'],'Positive gamma.')
        self.assertEqual(spec.topic_claims['alpha'],spec.topic('alpha').target_claims)
        self.assertEqual(len(chat_checks(spec)['alpha']),2)
        with self.assertRaises(TypeError):spec.results['compute_alpha']=frozenset()
        with self.assertRaises(TypeError):spec.texts['new']='new'
        d=spec.metadata;d['purpose']='changed';self.assertEqual(spec.metadata['purpose'],'symbolic fixture')
        d=spec.topic_claims;d.clear();self.assertEqual(len(spec.topic_claims),3)

    def test_invalid_specifications_rejected(self):
        spec=generic_spec(('alpha',));t=spec.topics[0]
        def make(**kwargs):
            fields=dict(scenario_id=spec.scenario_id,version=spec.version,topics=spec.topics,results=spec.results,
                        texts=spec.texts,claims=spec.claims,model_metadata=spec.metadata)
            fields.update(kwargs);return ScenarioSpec(**fields)
        with self.assertRaises(ValueError):make(topics=(t,t))
        with self.assertRaises(ValueError):make(topics=())
        with self.assertRaises(ValueError):make(results={'unrelated':t.target_claims})
        with self.assertRaises(ValueError):make(results={'compute_alpha':{Literal('other')}})
        with self.assertRaises(ValueError):make(claims={})
        with self.assertRaises(ValueError):make(claims={'not a base utterance':t.target_claims})
        with self.assertRaises(ValueError):make(texts={'request':'x','uncertain':'unknown'})
        with self.assertRaises(ValueError):make(threshold=0)
        with self.assertRaises(ValueError):make(max_attempts=0)
        with self.assertRaises(ValueError):make(model_metadata={'invalid':float('nan')})
        with self.assertRaises(ValueError):TopicSpec(t.id,t.label,t.operations,t.target_claims,t.demonstrate,(t.assessments[0],t.assessments[0]))
        with self.assertRaises(ValueError):Assessment('Question?','same','same')
        with self.assertRaises(ValueError):Assessment('Question?','positive','negative','')

    def test_does_not_add_global_consistency_constraint_to_evidence(self):
        spec=generic_spec(('alpha',));atom=next(iter(spec.topic_claims['alpha']))
        altered=dict(spec.results);altered['opposed']={atom.negated()};altered['empty']=set()
        data=ScenarioSpec('consistency_fixture',1,spec.topics,altered,spec.texts,spec.claims,{})
        e,_,_=build_scenario(data)
        self.assertTrue({atom,atom.negated()}<=e.vocab.evidence)
        self.assertEqual(e.vocab.results['empty'],frozenset())

    def test_unregistered_or_unknown_versions_rejected_without_fallback(self):
        self.assertEqual([(r.id,r.version) for r in available_scenarios()],[('iris_classification',1),('iris_classification',2),('iris_granular',1),('iris_granular_enriched',1),('synthetic_machine',1)])
        with self.assertRaises(ValueError):load_scenario('some.module.path')
        with self.assertRaises(ValueError):load_scenario('synthetic_machine',version=99)
        with self.assertRaises(ValueError):load_scenario('synthetic_machine',version=True)
        with self.assertRaises(ValueError):make_scenario(scenario_id='unknown')


class GenericBuilderTests(unittest.TestCase):
    def test_single_topic_scripted_and_conversational(self):
        data=generic_spec(('alpha',))
        plain,_,_=build_scenario(data,budget=16)
        plain.advance_user(Move(Agent.UA,Kind.OPEN,'alpha'));advance_until_user(plain)
        self.assertEqual(plain.state.D[-1].kind,Kind.CHECK)
        plain.advance_user(next(m for m in user_options(plain,data) if m.kind==Kind.ANSWER));advance_until_user(plain)
        self.assertEqual(plain.outcome.status,Status.SUCCESS);self.assertTrue(audit_trace(plain))
        e,returned,oracle=build_scenario(data,budget=16)
        self.assertIs(returned,data);self.assertEqual(e.vocab.topics,{'alpha'})
        self.assertEqual(len(e.state.M.q.arguments),3)
        configure_chat(e,data)
        self.assertEqual([m.topic for m in chat_user_options(e,data)],['alpha'])
        choose(e,data,Kind.OPEN,'alpha');choose(e,data,Kind.ANSWER,'alpha')
        self.assertEqual(e.outcome.status,Status.SUCCESS);self.assertTrue(audit_trace(e))
        self.assertEqual(e.state.K,data.results['compute_alpha'])
        self.assertEqual(e.semantics(e.state.M.q)['U:alpha'],Fraction('.808'))

    def test_three_topics_and_multi_operation_results(self):
        data=generic_spec(extra_operation=True)
        e,_,_=build_scenario(data,budget=36);configure_chat(e,data)
        self.assertEqual(len(e.state.M.q.arguments),9)
        self.assertEqual([m.topic for m in chat_user_options(e,data)],list(data.topic_ids))
        for c in data.topic_ids:
            choose(e,data,Kind.OPEN,c)
            present=[m for m in e.state.D if m.kind==Kind.PRESENT and m.topic==c]
            self.assertTrue(present,c)
            self.assertTrue(data.topic(c).target_claims<=e.state.K)
            choose(e,data,Kind.ANSWER,c)
        self.assertEqual(e.outcome.status,Status.SUCCESS)
        self.assertTrue(audit_trace(e))
        self.assertTrue(e.global_eum.is_eum())
        self.assertEqual(e.state.K,frozenset().union(*data.results.values()))
        self.assertTrue(all(c in e.state.M.und for c in data.topic_ids))

    def test_explicit_assessment_config_threshold_and_retry(self):
        data=generic_spec(('alpha',),threshold=Fraction('.9'),max_attempts=1)
        e,_,_=build_scenario(data,budget=20);configure_chat(e,data)
        choose(e,data,Kind.OPEN,'alpha');assessments=data.topic('alpha').assessments
        first=e.state.D[-1];self.assertEqual(first.utterance,assessments[0].question)
        choose(e,data,Kind.ANSWER,'alpha')
        self.assertEqual(e.state.D[-1].utterance,assessments[1].question)
        self.assertEqual(e.outcome.status,Status.RUNNING)
        choose(e,data,Kind.ANSWER,'alpha')
        self.assertEqual(e.outcome.status,Status.SUCCESS);self.assertTrue(audit_trace(e))
        e,_,_=build_scenario(data,budget=20);configure_chat(e,data)
        choose(e,data,Kind.OPEN,'alpha');choose(e,data,Kind.ANSWER,'alpha',1)
        self.assertEqual(e.state.D[-1].utterance,assessments[1].question)
        self.assertEqual(sum(m.kind==Kind.CHECK and m.utterance==first.utterance for m in e.state.D),1)
        self.assertTrue(audit_trace(e))

    def test_pen_nep_with_novel_topics_and_symbolic_remediation(self):
        data=generic_spec(('alpha',),threshold=Fraction('.99'))
        e,_,_=build_scenario(data,budget=24);configure_chat(e,data)
        choose(e,data,Kind.OPEN,'alpha');choose(e,data,Kind.ANSWER,'alpha',1)
        self.assertEqual(e.state.D[-1].utterance,data.topic('alpha').assessments[0].question)
        self.assertIn(chat_remedies(data)[('alpha',e.state.D[-1].utterance)],{m.utterance for m in e.state.D if m.kind==Kind.PRESENT})
        choose(e,data,Kind.ANSWER,'alpha');choose(e,data,Kind.ANSWER,'alpha',1)
        R=e.state.M.q.attacks
        self.assertTrue(any(a.startswith('obs:positive:alpha:') and b.startswith('obs:negative:alpha:') for a,b in R))
        self.assertTrue(any(a.startswith('obs:negative:alpha:') and b.startswith('obs:positive:alpha:') for a,b in R))
        self.assertTrue(audit_trace(e))


@unittest.skipUnless(find_spec('sklearn'),'Demo dependencies not installed')
class BaselineRegressionTests(unittest.TestCase):
    def test_36_responsive_trajectory_digests(self):
        from adaptive_explanations.scenarios.factory import scripted
        from experiments.legacy.temporal_experiment import trial
        expected=json.loads((Path(__file__).resolve().parents[1]/'fixtures'/'responsive_trace_digests.json').read_text(encoding='utf-8'))
        def normalize(record):
            raw=migrate_trace(json.loads(json.dumps(record,ensure_ascii=False)),reverse=True);md=raw['model_metadata'];scope=md['scope'];md['sklearn_version']='<sklearn-version>'
            def replace(x):
                if isinstance(x,str):return x.replace(scope,'<scope>')
                if isinstance(x,list):return [replace(v) for v in x]
                if isinstance(x,dict):return {k:replace(v) for k,v in x.items()}
                return x
            return sha256(json.dumps(replace(raw),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.assertEqual(len(expected),36)
        for key,digest in expected.items():
            kind,condition,profile=key.split(':')
            from adaptive_explanations.replay.terminology import PROFILES, SCRIPT_PROFILES
            condition=PROFILES.get(condition,condition);profile=SCRIPT_PROFILES.get(profile,profile)
            with self.subTest(trajectory=key):
                if kind=='scripted':
                    e,d=scripted(condition,profile);r=export(e,d)
                else:
                    _,r=trial(condition,profile)
                self.assertEqual(normalize(r),digest)

    @unittest.skipUnless(all(find_spec(x) for x in ('fastapi','httpx','pydantic')),'Web dependencies not installed')
    def test_versioned_pinned_replay_compatibility(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        with TestClient(create_app()) as client:
            s=client.post('/sessions',json={}).json();url='/sessions/'+s['session_id']
            client.post(url+'/turn',json={'revision':0,'index':0})
            record=client.get(url+'/trace').json()
        self.assertEqual(record['replay_manifest']['version'],4)
        self.assertEqual(record['replay_manifest']['scenario_version'],1)
        report=verify_trace(record);self.assertTrue(report['verified'],report)
        self.assertEqual(report['source_compatibility'],'exact_source_match')
        # Exercise the v1 migration path with a baseline-compatible formal trace.
        # This is not a claim that the transformed fixture was recorded previously.
        legacy=migrate_trace(record,reverse=True);m=legacy['replay_manifest'];m['version']=1;del m['scenario_version'];del m['operation_evidence'];m['formal_source_sha256']=dict(STEP1_SOURCE_SHA256)
        self.assertNotEqual(formal_source_sha256(),IRIS_CONFIRMATION_SOURCE_SHA256)
        report=verify_trace(legacy);self.assertFalse(report['verified'],report)
        self.assertEqual(report['status'],'unsupported')
        with patch('adaptive_explanations.replay.verification.formal_source_sha256',return_value={'modified':'hash'}):
            self.assertFalse(verify_trace(legacy)['verified'])
        tampered=deepcopy(legacy);tampered['replay_manifest']['formal_source_sha256']['engine.py']='modified'
        self.assertFalse(verify_trace(tampered)['verified'])
        bad=deepcopy(record);bad['replay_manifest']['scenario_version']=99
        self.assertEqual(verify_trace(bad)['status'],'unsupported')
        bad=deepcopy(legacy);bad['turns'][0]['strengths']['N:attribution']='0'
        self.assertFalse(verify_trace(bad)['verified'])


if __name__=='__main__':unittest.main()
