"""Offline replay conformance, tamper detection and UI API regressions."""
from copy import deepcopy
from functools import partial
from importlib.util import find_spec
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adaptive_explanations.replay import verify_trace
from adaptive_explanations.replay.trace import export


@unittest.skipUnless(all(find_spec(x) for x in ('fastapi','httpx','sklearn','pydantic')), 'Demo dependencies not installed')
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from adaptive_explanations.scenarios.factory import make_scenario, scripted
        from adaptive_explanations.web import create_app
        from fastapi.testclient import TestClient

        cls.calls = []
        cls.omit = False
        def parse(**kw):
            payload = json.loads(kw['input'][1]['content'])
            cls.calls.append(payload)
            if 'rubric_allowed_observations' in payload:
                output = {'observations': [] if cls.omit else payload['rubric_allowed_observations']}
            else:
                # Explicit test script, not a live model or semantic validity experiment.
                text = payload['user_text']
                lookups = {'Which features mattered?':('open','attribution',None),
                           'What would change the prediction?':('open','counterfactual',None),
                           'Both temperature and vibration.':('answer','attribution','Both temperature'),
                           'It changes to zero.':('answer','counterfactual','It changes to 0'),
                           'Neither.':('answer','attribution','Neither'),
                           'Negative.':('answer','attribution','-0.375'),
                           'Positive.':('answer','attribution','+0.375')}
                kind,topic,phrase = lookups.get(text,(None,None,None))
                output = {'index':next((i for i,m in enumerate(payload['options'])
                                        if m['kind']==kind and m['topic']==topic and (phrase is None or phrase in (m['utterance'] or ''))),-1),
                          'reason':'Deterministic recorded test response.'}
            return SimpleNamespace(status='completed',model='test-pinned',id=f'test-{len(cls.calls)}',
                                   output_parsed=kw['text_format'].model_validate(output))
        cls.mock = SimpleNamespace(responses=SimpleNamespace(parse=parse))
        cls.client = TestClient(create_app(model='test-pinned',client=cls.mock))
        def start(**kwargs):
            r=cls.client.post('/sessions',json=kwargs); assert r.status_code==200,r.text
            s=r.json();return '/sessions/'+s['session_id'],s
        def message(url,s,text):
            r=cls.client.post(url+'/message',json={'revision':s['revision'],'text':text}); assert r.status_code==200,r.text
            return r.json()['state']
        def choose(url,s,kind,topic=None,position=0):
            options=[m for m in s['options'] if m['kind']==kind and (topic is None or m['topic']==topic)]
            r=cls.client.post(url+'/turn',json={'revision':s['revision'],'index':options[position]['index']});assert r.status_code==200,r.text
            return r.json()
        def trace(url):return cls.client.get(url+'/trace').json()
        cls.start,cls.message,cls.choose,cls.trace = staticmethod(start),staticmethod(message),staticmethod(choose),staticmethod(trace)
        # Includes an uncommitted abstention, confirmation and direct Send.
        url,s=start(use_openai=True,llm_observations=True)
        s=message(url,s,'unknown')
        assert s['revision']==0
        p=cls.client.post(url+'/interpret',json={'revision':0,'text':'Which features mattered?'}).json()
        s=cls.client.post(url+'/turn',json={'revision':0,'index':p['index'],'confirm':True}).json()
        for raw in ('Both temperature and vibration.','What would change the prediction?','It changes to zero.'):
            s=message(url,s,raw)
        assert s['status']=='success',s
        cls.success=trace(url);cls.success_url=url
        # All eight dependencies in one trajectory: wrong -> positive -> wrong -> positive; DK as well.
        url,s=start(use_openai=True,llm_observations=True)
        for raw in ('Which features mattered?','Neither.','Both temperature and vibration.','Negative.','Positive.'):
            s=message(url,s,raw)
        if any(m['kind']=='assert' and m['topic']=='attribution' for m in s['options']):
            s=choose(url,s,'assert','attribution')
        cls.temporal=trace(url)
        # Mixed deterministic option and LLM-based interpretation, without LLM extraction.
        url,s=start(use_openai=True)
        s=message(url,s,'Which features mattered?');s=choose(url,s,'answer','attribution',1)
        s=choose(url,s,'close','attribution');assert s['status']=='goal_or_property_failure'
        cls.failed=trace(url)
        # LLM may omit rubric-warranted evidence; recorded omission must be preserved.
        cls.omit=True
        url,s=start(use_openai=True,llm_observations=True)
        s=message(url,s,'Which features mattered?');assert not trace(url)['turns'][0]['observations']
        cls.omission=trace(url);cls.omit=False
        cls.client.post(url+'/abort');cls.aborted=trace(url)
        url,s=start();cls.empty=trace(url)
        url,s=start(condition='manuscript',observation_model='minimal');s=choose(url,s,'open','attribution');cls.manuscript=trace(url)
        with TestClient(create_app(scenario_factory=partial(make_scenario,budget=2))) as tiny:
            s=tiny.post('/sessions',json={}).json();url='/sessions/'+s['session_id']
            s=tiny.post(url+'/turn',json={'index':0,'revision':0}).json();assert s['status']=='budget_exhausted'
            cls.budget=tiny.get(url+'/trace').json()
        e,d=scripted('manuscript','positive');cls.controlled=json.loads(json.dumps(export(e,d)))

    @classmethod
    def tearDownClass(cls):cls.client.close()

    def assert_verified(self, record, **kwargs):
        r=verify_trace(record,**kwargs)
        self.assertTrue(r['verified'],r)
        self.assertTrue(r['formal_audit'])
        self.assertEqual(r['api_calls_made'],0)
        self.assertEqual(r['moves_checked'],len(record['turns']))
        self.assertEqual(r['states_checked'],len(record['turns'])+1)
        self.assertEqual(r['outcome'],record['outcome'])
        return r

    def test_natural_language_success_offline(self):
        count=len(self.calls)
        with patch('adaptive_explanations.language.OpenAIGrounding.__init__',side_effect=AssertionError('Live API construction forbidden')), \
             patch('socket.create_connection',side_effect=AssertionError('Network forbidden')), \
             patch('socket.socket.connect',side_effect=AssertionError('Network forbidden')):
            r=self.assert_verified(self.success)
        self.assertEqual(len(self.calls),count)
        self.assertEqual(r['committed_proposals_checked'],4)
        self.assertEqual(r['observation_extractions_checked'],4)
        self.assertEqual(r['recorded_move_abstentions'],1)
        self.assertEqual(r['proposal_attempts_checked'],5)
        self.assertEqual(r['uncommitted_or_unused_api_records'],1)
        self.assertFalse(r['legacy_mode_inferred'])

    def test_temporal_replay(self):
        r=self.assert_verified(self.temporal)
        kinds={o['kind'] for t in self.temporal['turns'] for o in t['observations']}
        self.assertTrue({'positive','negative'}<=kinds)
        self.assertTrue(self.temporal['dependency_validation']['normative_global_eum'])
        all_attacks={tuple(edge) for t in self.temporal['turns'] for edge in t['attacks']}
        self.assertTrue(any(a.startswith('obs:positive:') and b.startswith('obs:negative:') for a,b in all_attacks))
        self.assertTrue(any(a.startswith('obs:negative:') and b.startswith('obs:positive:') for a,b in all_attacks))
        self.assertGreater(r['committed_proposals_checked'],0)

    def test_unsuccessful_running_abort_and_budget(self):
        for record in (self.failed,self.omission,self.aborted,self.empty,self.budget,self.manuscript):
            with self.subTest(outcome=record['outcome']['status'],condition=record['condition']):self.assert_verified(record)
        self.assertEqual(self.failed['outcome']['status'],'goal_or_property_failure')
        self.assertEqual(self.aborted['outcome']['status'],'aborted')
        self.assertEqual(self.budget['outcome']['status'],'budget_exhausted')
        self.assertEqual(self.empty['outcome']['status'],'running')
        self.assertEqual(self.failed['replay_manifest']['observation_extraction'],'rubric')
        self.assertEqual(self.omission['replay_manifest']['observation_extraction'],'recorded_llm')

    def test_protocol_and_operation_mapping_replay(self):
        old=deepcopy(self.success);old.pop('dialogue_protocol')
        self.assertEqual(verify_trace(old)['status'],'unsupported')
        altered=deepcopy(self.success);altered['operation_mapping']['attribution']=[]
        report=verify_trace(altered)
        self.assertFalse(report['verified'],report)
        self.assertIn('operation_mapping',report['mismatch_path'])

    def test_legacy_web_trace(self):
        record=deepcopy(self.success);del record['replay_manifest']
        for c in record['grounding_records']:
            c.pop('proposal_record',None);c.pop('observation_record',None)
        self.assertTrue(self.assert_verified(record)['legacy_mode_inferred'])

    def test_controlled_manuscript_replay(self):self.assert_verified(self.controlled)

    def test_http_verifies_and_never_mutates_live_session(self):
        before=self.client.get(self.success_url).json();old=deepcopy(self.success)
        r=self.client.post('/replay/verify',json={'trace':self.success});self.assertEqual(r.status_code,200)
        self.assertTrue(r.json()['verified'],r.json())
        self.assertEqual(before,self.client.get(self.success_url).json())
        self.assertEqual(old,self.success)
        self.assertEqual(old,self.client.get(self.success_url+'/trace').json())
        bad=deepcopy(self.success);bad['initial']['strengths']['K:attribution']='0'
        r=self.client.post('/replay/verify',json={'trace':bad});self.assertEqual(r.status_code,200);self.assertFalse(r.json()['verified'])

    def reject_mutation(self,base,mutate,path=None):
        record=deepcopy(base);mutate(record)
        r=verify_trace(record);self.assertFalse(r['verified'],r)
        if path:self.assertIn(path,r.get('mismatch_path',''),r)
        return r

    def test_tampered_initial_and_global(self):
        self.reject_mutation(self.success,lambda r:r['initial']['strengths'].__setitem__('K:attribution','0'),'initial.strengths')
        self.reject_mutation(self.success,lambda r:r['global']['attacks'].pop(),'global.attacks')
        self.reject_mutation(self.success,lambda r:r['model_metadata'].__setitem__('prediction','0'),'model_metadata.prediction')
        self.reject_mutation(self.success,lambda r:r['global']['base'].__setitem__('U:attribution','1'),'global.base')

    def test_tampered_turns_and_properties(self):
        self.reject_mutation(self.success,lambda r:r['turns'][0]['observations'].clear(),'turns[0].observations')
        self.reject_mutation(self.success,lambda r:r['turns'][0]['supports'].pop(),'turns[0].supports')
        self.reject_mutation(self.success,lambda r:r['turns'][0]['strengths'].__setitem__('N:attribution','0'),'turns[0].strengths')
        self.reject_mutation(self.success,lambda r:r['turns'][1]['move'].__setitem__('operation','counterfactual'),'turns[1].move')
        self.reject_mutation(self.success,lambda r:r['turns'][1]['strategy_decision'].__setitem__('selected_maximal',False),'strategy_decision')
        self.reject_mutation(self.success,lambda r:r['turns'][1]['evidence'].clear(),'evidence')
        self.reject_mutation(self.success,lambda r:r['outcome']['verification'].__setitem__('faithfulness',False),'outcome.verification')
        self.reject_mutation(self.success,lambda r:r['dependency_validation'].__setitem__('profile_valid',False),'dependency_validation')
        self.reject_mutation(self.aborted,lambda r:r['replay_manifest'].__setitem__('abort_requested',False),'outcome')

    def test_tampered_grounding_and_extraction(self):
        proposal=next(i for i,r in enumerate(self.success['grounding_records']) if r.get('output',{}).get('index')==0)
        obs=next(i for i,r in enumerate(self.success['grounding_records']) if 'observations' in r.get('output',{}))
        commit=next(i for i,r in enumerate(self.success['grounding_records']) if 'revision' in r)
        self.reject_mutation(self.success,lambda r:r['grounding_records'][proposal]['output'].__setitem__('index',-1),'grounding.output')
        self.reject_mutation(self.success,lambda r:r['grounding_records'][commit].__setitem__('raw','different text'),'grounding.input')
        self.reject_mutation(self.success,lambda r:r['grounding_records'][commit].__setitem__('proposal_record',0),'grounding')
        self.reject_mutation(self.success,lambda r:r['grounding_records'][obs]['output'].__setitem__('observations',[{'kind':'positive','topic':'attribution'}]),'observation_extraction.output')
        self.reject_mutation(self.success,lambda r:r['grounding_records'][obs]['output']['observations'].clear(),'turns[0].observations')
        self.reject_mutation(self.success,lambda r:r['grounding_records'][0]['input']['options'].clear(),'grounding_records[0].input.options')
        self.reject_mutation(self.success,lambda r:r['grounding_records'].pop(),'move')

    def test_fail_closed_missing_source_and_invalid_data(self):
        r=self.reject_mutation(self.success,lambda r:r['replay_manifest']['formal_source_sha256'].__setitem__('engine.py','x'),'formal_source_sha256')
        self.assertEqual(r['status'],'unsupported')
        for x in (None,[],{}, {'budget':True}):self.assertFalse(verify_trace(x)['verified'])
        if not find_spec('qbaf'):
            r=verify_trace(self.success,qbaf_backend='qbaf-py');self.assertEqual(r['status'],'unavailable')
        if not find_spec('shap'):
            r=self.reject_mutation(self.success,lambda r:r['model_metadata'].__setitem__('xai_backend','shap'))
            self.assertEqual(r['status'],'unavailable')

    @unittest.skipUnless(find_spec('qbaf'),'QBAF-Py not installed')
    def test_cross_backend(self):
        self.assert_verified(self.success,qbaf_backend='qbaf-py')
        self.assert_verified(self.temporal,qbaf_backend='qbaf-py')
        # Reverse direction: originate a native QBAF-Py web trace then compare with the exact reference.
        from adaptive_explanations.web import create_app
        from adaptive_explanations.scenarios.factory import make_scenario
        from fastapi.testclient import TestClient
        with TestClient(create_app(scenario_factory=partial(make_scenario,qbaf_backend='qbaf-py'))) as client:
            s=client.post('/sessions',json={}).json();url='/sessions/'+s['session_id']
            s=client.post(url+'/turn',json={'revision':0,'index':0}).json()
            self.assert_verified(client.get(url+'/trace').json(),qbaf_backend='reference')

    @unittest.skipUnless(find_spec('shap') and find_spec('qbaf'),'SHAP/QBAF-Py not installed')
    def test_integrated_external_backends(self):
        from adaptive_explanations.web import create_app
        from adaptive_explanations.scenarios.factory import make_scenario
        from fastapi.testclient import TestClient
        with TestClient(create_app(model='test-pinned',client=self.mock,
                scenario_factory=partial(make_scenario,backend='shap',qbaf_backend='qbaf-py'))) as client:
            s=client.post('/sessions',json={'use_openai':True,'llm_observations':True}).json();url='/sessions/'+s['session_id']
            for raw in ('Which features mattered?','Both temperature and vibration.','What would change the prediction?','It changes to zero.'):
                s=client.post(url+'/message',json={'revision':s['revision'],'text':raw}).json()['state']
            self.assertEqual(s['status'],'success')
            record=client.get(url+'/trace').json();self.assert_verified(record);self.assert_verified(record,qbaf_backend='reference')


if __name__=='__main__':unittest.main()
