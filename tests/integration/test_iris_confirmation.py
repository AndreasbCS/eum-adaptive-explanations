"""Iris v2 confirmation rubric, complete trajectories, and versioned replay."""
from copy import deepcopy
from fractions import Fraction
from importlib.util import find_spec
import unittest

from adaptive_explanations.scenarios.registry import load_scenario
from adaptive_explanations.replay import verify_trace
from adaptive_explanations.replay.replay_compat import POS_NEG_SOURCE_SHA256

HAS_WEB = all(find_spec(x) for x in ('sklearn','fastapi','httpx','pydantic'))
IRIS = 'iris_classification'


@unittest.skipUnless(HAS_WEB,'Demo/web dependencies not installed')
class IrisConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.legacy.iris_experiment import run_profile
        cls.legacy=load_scenario(IRIS,version=1)
        cls.current=load_scenario(IRIS)
        cls.traces={p:run_profile(p)[0] for p in ('positive','negative_then_positive','persistent_negative')}
        cls.minimal=run_profile('negative_then_positive',observation_model='minimal')[0]

    def test_same_model_and_evidence_new_rubric(self):
        old,new=self.legacy,self.current
        self.assertEqual(new.version,2)
        self.assertEqual(old.metadata,new.metadata)
        self.assertEqual(old.evidence_registry.manifest(),new.evidence_registry.manifest())
        self.assertEqual(old.results,new.results)
        self.assertEqual(old.claims,new.claims)
        self.assertEqual(old.threshold,new.threshold)
        self.assertEqual(old.max_attempts,new.max_attempts)
        for topic in new.topics:
            for a in topic.assessments:
                self.assertEqual((a.positive,a.negative),('Yes','No'))
                self.assertTrue(a.question.startswith(('Does it make sense','Is it clear')))
                self.assertTrue(a.remedy)

    def test_positive_confirmations_both_topics(self):
        record=self.traces['positive']
        self.assertEqual(record['outcome']['status'],'success')
        self.assertEqual(record['replay_manifest']['scenario_version'],2)
        answers=[t for t in record['turns'] if t['move']['kind']=='answer']
        self.assertEqual([a['move']['utterance'] for a in answers],['Yes','Yes'])
        self.assertEqual({a['observations'][0]['topic'] for a in answers},{'attribution','counterfactual'})
        self.assertTrue(all(a['observations'][0]['kind']=='positive' for a in answers))
        self.assertTrue(verify_trace(record)['verified'])

    def test_negative_revisits_and_pen_recovery(self):
        record=self.traces['negative_then_positive']
        negative=next(t for t in record['turns'] if t['move']['utterance']=='No')
        self.assertEqual(negative['observations'][0]['kind'],'negative')
        n=negative['t']
        self.assertEqual(record['turns'][n]['move']['kind'],'present')
        self.assertEqual(record['turns'][n+1]['move'],record['turns'][n-2]['move'])
        positive=record['turns'][n+2]
        self.assertEqual(positive['move']['utterance'],'Yes')
        self.assertIn([f"obs:positive:attribution:{positive['t']}",f'obs:negative:attribution:{n}'],positive['attacks'])
        self.assertEqual(Fraction(positive['strengths'][f'obs:negative:attribution:{n}']),Fraction('.24'))
        self.assertEqual(record['outcome']['status'],'success')
        self.assertNotEqual(self.minimal['outcome']['status'],'success')
        self.assertNotEqual(self.traces['persistent_negative']['outcome']['status'],'success')

    def test_uncertainty_is_not_negative_confirmation(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        with TestClient(create_app()) as client:
            info=client.get('/config').json()
            self.assertEqual([s['version'] for s in info['scenarios'] if s['id']==IRIS],[2])
            start=client.post('/sessions',json={'scenario_id':IRIS,'scenario_version':2}).json()
            path='/sessions/'+start['session_id']
            state=client.post(path+'/turn',json={'revision':0,'index':0}).json()
            answers=[x for x in state['options'] if x['kind']=='answer']
            self.assertEqual([x['label'] for x in answers],['Yes','No','I am not sure.'])
            client.post(path+'/turn',json={'revision':state['revision'],'index':answers[-1]['index']}).raise_for_status()
            record=client.get(path+'/trace').json()
            answer=next(t for t in record['turns'] if t['move']['kind']=='answer')
            self.assertEqual(answer['observations'],[])
            self.assertTrue(verify_trace(record)['verified'])

    def test_pre_responsiveness_source_rejected(self):
        from experiments.legacy.iris_experiment import run_profile
        old,_=run_profile('positive',scenario_version=1)
        old['replay_manifest']['formal_source_sha256']=dict(POS_NEG_SOURCE_SHA256)
        report=verify_trace(old)
        self.assertFalse(report['verified'],report)
        self.assertEqual(report['status'],'unsupported')
        new=deepcopy(self.traces['positive'])
        new['replay_manifest']['formal_source_sha256']=dict(POS_NEG_SOURCE_SHA256)
        self.assertEqual(verify_trace(new)['status'],'unsupported')
