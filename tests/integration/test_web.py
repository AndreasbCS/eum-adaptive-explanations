import json
import unittest
from importlib.util import find_spec
from types import SimpleNamespace


@unittest.skipUnless(all(find_spec(x) for x in ('fastapi','httpx','sklearn')), 'Web dependencies not installed')
class WebTests(unittest.TestCase):
    def app(self, mock=None):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        from adaptive_explanations.scenarios.factory import make_scenario
        self.engines = []
        def factory(condition, **kwargs):
            e,d,o = make_scenario(condition, **kwargs)
            self.engines.append(e)
            return e,d,o
        return TestClient(create_app(model='mock-pinned' if mock else None,
                                     client=mock, scenario_factory=factory))

    def begin(self, client, **params):
        r = client.post('/sessions', json={'condition':'full', **params})
        self.assertEqual(r.status_code, 200, r.text)
        state = r.json()
        return '/sessions/'+state['session_id'], state

    def choose(self, client, url, s, kind, topic=None):
        opt = next(o for o in s['options'] if o['kind']==kind and (topic is None or o['topic']==topic))
        r = client.post(url+'/turn', json={'revision':s['revision'],'index':opt['index']})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def mock_llm(self):
        # Validates real request schemas and emits deterministic responses, never a live API call.
        def parse(**kw):
            payload = json.loads(kw['input'][1]['content'])
            if 'rubric_allowed_observations' in payload:
                output = {'observations':payload['rubric_allowed_observations']}
            else:
                text=payload['user_text'].lower()
                if 'neither' in text: kind,topic,phrase='answer','attribution','Neither'
                elif '0.375' in text: kind,topic,phrase='answer','attribution','+0.375'
                elif 'both temperature' in text: kind,topic,phrase='answer','attribution','Both temperature'
                elif 'changes to zero' in text: kind,topic,phrase='answer','counterfactual','It changes to 0'
                elif 'explain again' in text: kind,topic,phrase='ask','attribution',None
                elif 'features' in text: kind,topic,phrase='open','attribution',None
                elif 'change the prediction' in text: kind,topic,phrase='open','counterfactual',None
                else: kind,topic,phrase=None,None,None
                idx=next((i for i,m in enumerate(payload['options']) if m['kind']==kind and m['topic']==topic and (phrase is None or phrase in (m['utterance'] or ''))),-1)
                output={'index':idx,'reason':'Mocked grounding, not actual API interpretation.'}
            return SimpleNamespace(status='completed',output_parsed=kw['text_format'].model_validate(output),id='mock-id',model='mock-pinned')
        return SimpleNamespace(responses=SimpleNamespace(parse=parse))

    def test_end_to_end_http(self):
        from adaptive_explanations.core.engine import audit_trace
        with self.app() as client:
            self.assertIn('Adaptive explanation dialogue',client.get('/').text)
            url,s=self.begin(client)
            self.assertEqual(client.post(url+'/turn',json={'revision':99,'index':0}).status_code,409)
            self.assertEqual(client.post(url+'/turn',json={'revision':0,'index':99}).status_code,400)
            self.assertEqual(client.post(url+'/interpret',json={'revision':0,'text':'hello'}).status_code,400)
            self.assertEqual(client.post(url+'/message',json={'revision':0,'text':'hello'}).status_code,400)
            s=self.choose(client,url,s,'open','attribution')
            # This is the regression for the user's reported silent explainer.
            self.assertTrue(any(m['agent']=='xa' and m['kind']=='present' for m in s['messages']))
            self.assertEqual(s['messages'][-1]['kind'],'check')
            s=self.choose(client,url,s,'answer','attribution')
            self.assertEqual(s['status'],'running')
            self.assertEqual(s['messages'][-1]['kind'],'clarify')
            self.assertEqual(s['messages'][-1]['agent'],'xa')
            feedback = [m for m in s['messages'] if m['agent']=='interface']
            self.assertEqual(len(feedback),1)
            self.assertTrue(feedback[0]['text'].startswith('Your response provides positive evidence'))
            self.assertIn('0.808',feedback[0]['text'])
            self.assertIn('reached',feedback[0]['text'])
            self.assertFalse(feedback[0]['formal'])
            self.assertFalse(any(o['kind']=='answer' for o in s['options']))
            s=self.choose(client,url,s,'open','counterfactual')
            self.assertEqual(s['messages'][-1]['kind'],'check')
            self.assertEqual(s['messages'][-1]['topic'],'counterfactual')
            s=self.choose(client,url,s,'answer','counterfactual')
            self.assertEqual(s['status'],'success')
            trace=client.get(url+'/trace').json()
            self.assertEqual(trace['interface_policy'],'conversational_v4')
            self.assertEqual(trace['observation_model'],'pen_nep')
            self.assertTrue(trace['outcome']['verification']['faithfulness'])
            self.assertEqual(len(trace['turns']),13)
            self.assertEqual(len(trace['interface_feedback']),2)
            self.assertTrue(all(not f['formal'] for f in trace['interface_feedback']))
            self.assertEqual(s['messages'][-1]['agent'],'xa')
            self.assertEqual(s['messages'][-1]['kind'],'close')
            self.assertTrue(audit_trace(self.engines[0]))
            self.assertEqual(client.post(url+'/turn',json={'revision':s['revision'],'index':0}).status_code,409)

    def test_direct_natural_language_and_abstention(self):
        from adaptive_explanations.core.engine import audit_trace
        with self.app(self.mock_llm()) as client:
            url,s=self.begin(client,use_openai=True,llm_observations=True)
            self.assertTrue(s['openai'])
            r=client.post(url+'/message',json={'revision':0,'text':'unrelated nonsense'})
            self.assertEqual(r.status_code,200,r.text)
            self.assertFalse(r.json()['accepted'])
            self.assertIn('No formal move was recorded',r.json()['reply'])
            self.assertEqual(r.json()['state']['revision'],0)
            self.assertFalse(self.engines[0].state.D)
            texts=['Which features mattered?','Both temperature and vibration.','What would change the prediction?','It changes to zero.']
            for i,text in enumerate(texts):
                before=s['revision']
                r=client.post(url+'/message',json={'revision':before,'text':text})
                self.assertEqual(r.status_code,200,r.text)
                self.assertTrue(r.json()['accepted']); s=r.json()['state']
                self.assertTrue(any(m['agent']=='ua' and m['text']==text for m in s['messages']))
                self.assertTrue(any(m['agent'] in {'xa','interface'} and m['t']>before for m in s['messages']))
                if i in (1,3):
                    self.assertTrue(any(m['agent']=='interface' and m['t']==before+1 and m['text'].startswith('Your response provides positive evidence') for m in s['messages']))
                if i==0:
                    self.assertTrue(any(m['agent']=='xa' and m['kind']=='present' for m in s['messages']))
                    self.assertEqual(s['messages'][-1]['kind'],'check')
            self.assertEqual(s['status'],'success')
            self.assertTrue(audit_trace(self.engines[0]))
            tr=client.get(url+'/trace').json()
            self.assertTrue(tr['outcome']['verification']['faithfulness'])
            self.assertEqual(sum(r.get('input_mode')=='natural_language_send' for r in tr['grounding_records']),4)

    def test_optional_confirmation_mode(self):
        with self.app(self.mock_llm()) as client:
            url,s=self.begin(client,use_openai=True)
            r=client.post(url+'/interpret',json={'revision':0,'text':'Which features mattered?'})
            self.assertEqual(r.status_code,200,r.text);idx=r.json()['index']
            self.assertEqual(client.get(url).json()['revision'],0)
            r=client.post(url+'/turn',json={'revision':0,'index':idx,'confirm':True})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(r.json()['messages'][0]['text'],'Which features mattered?')
            self.assertEqual(r.json()['messages'][0]['canonical'],'Open topic: Feature attribution')
            self.assertEqual(r.json()['messages'][-1]['kind'],'check')
            record=client.get(url+'/trace').json()['grounding_records'][-1]
            self.assertEqual(record['input_mode'],'confirmed_interpretation')

    def test_follow_up_after_understanding(self):
        from adaptive_explanations.core.engine import audit_trace
        with self.app(self.mock_llm()) as client:
            url,s=self.begin(client,use_openai=True)
            s=self.choose(client,url,s,'open','attribution')
            s=self.choose(client,url,s,'answer','attribution')
            r=client.post(url+'/message',json={'revision':s['revision'],'text':'Explain again please.'})
            self.assertEqual(r.status_code,200,r.text);s=r.json()['state']
            self.assertEqual(s['messages'][-1]['kind'],'clarify')
            self.assertEqual(s['messages'][-2]['kind'],'present')
            self.assertEqual(s['messages'][-2]['topic'],'attribution')
            self.assertTrue(audit_trace(self.engines[0]))

    def test_negative_answer_and_early_close(self):
        from adaptive_explanations.core.engine import audit_trace
        with self.app() as client:
            url,s=self.begin(client,observation_model="minimal")
            s=self.choose(client,url,s,'open','attribution')
            before=s['revision']
            wrong=[o for o in s['options'] if o['kind']=='answer'][1]
            r=client.post(url+'/turn',json={'revision':before,'index':wrong['index']})
            self.assertEqual(r.status_code,200,r.text);s=r.json()
            feedback=[m for m in s['messages'] if m['agent']=='interface' and m['t']==before+1]
            self.assertEqual(len(feedback),1)
            self.assertIn('negative evidence',feedback[0]['text'])
            self.assertEqual(s['messages'][-1]['kind'],'check')
            self.assertIn('0.520',feedback[0]['text'])
            before=s['revision']
            s=self.choose(client,url,s,'close','attribution')
            self.assertEqual(s['status'],'goal_or_property_failure')
            self.assertEqual(s['revision'],before+1)
            self.assertEqual(s['messages'][-1]['agent'],'interface')
            self.assertIn('not all required criteria',s['messages'][-1]['text'])
            self.assertTrue(audit_trace(self.engines[0]))

    def test_uncertain_answer_no_correctness_claim(self):
        with self.app() as client:
            url,s=self.begin(client)
            s=self.choose(client,url,s,'open','attribution')
            before=s['revision']
            unsure=[o for o in s['options'] if o['kind']=='answer'][2]
            r=client.post(url+'/turn',json={'revision':before,'index':unsure['index']})
            self.assertEqual(r.status_code,200,r.text);s=r.json()
            feedback=[m for m in s['messages'] if m['agent']=='interface' and m['t']==before+1]
            self.assertEqual(len(feedback),1)
            self.assertIn('could not establish',feedback[0]['text'])
            self.assertEqual(s['messages'][-1]['agent'],'xa')

    def test_negative_then_positive_revisit_and_recover(self):
        from fractions import Fraction
        from adaptive_explanations.core.engine import audit_trace
        with self.app() as client:
            url,s=self.begin(client)
            # Same order as the user's reported dialogue.
            s=self.choose(client,url,s,'open','counterfactual')
            s=self.choose(client,url,s,'answer','counterfactual')
            s=self.choose(client,url,s,'open','attribution')
            first=s['messages'][-1]['text']
            wrong=[o for o in s['options'] if o['kind']=='answer'][1]
            r=client.post(url+'/turn',json={'revision':s['revision'],'index':wrong['index']})
            self.assertEqual(r.status_code,200,r.text); s=r.json()
            self.assertEqual(s['messages'][-1]['text'],first)
            self.assertTrue(s['messages'][-1]['reassessment'])
            self.assertTrue(s['messages'][-2]['corrective'])
            self.assertNotEqual(s['messages'][-2]['text'],
                                next(m['text'] for m in s['messages'] if m['kind']=='present' and m['topic']=='attribution'))
            e=self.engines[0]
            self.assertEqual(e.semantics(e.state.M.q)['U:attribution'],Fraction('.16'))
            before=s['revision']
            s=self.choose(client,url,s,'answer','attribution')
            self.assertEqual(s['messages'][-1]['kind'],'check')
            self.assertNotEqual(s['messages'][-1]['text'],first)
            self.assertEqual(e.semantics(e.state.M.q)['U:attribution'],Fraction('.616'))
            f=next(m for m in s['messages'] if m['agent']=='interface' and m['t']==before+1)
            self.assertIn('0.616',f['text'])
            self.assertNotIn('cannot be reached',f['text'])
            self.assertEqual(f['temporal_effects'][0]['dependency'],'PEN')
            self.assertEqual(Fraction(f['temporal_effects'][0]['before']),Fraction('.6'))
            self.assertEqual(Fraction(f['temporal_effects'][0]['after']),Fraction('.24'))
            s=self.choose(client,url,s,'answer','attribution')
            self.assertEqual(s['status'],'success')
            self.assertEqual(e.semantics(e.state.M.q)['U:attribution'],Fraction('.8464'))
            self.assertTrue(audit_trace(e))
            self.assertEqual(len(client.get(url+'/trace').json()['turns']),18)

    def test_minimal_same_strategy_cannot_recover(self):
        from fractions import Fraction
        from adaptive_explanations.core.engine import audit_trace
        with self.app() as client:
            url,s=self.begin(client,observation_model='minimal')
            s=self.choose(client,url,s,'open','counterfactual')
            s=self.choose(client,url,s,'answer','counterfactual')
            s=self.choose(client,url,s,'open','attribution')
            first=s['messages'][-1]['text']
            wrong=[o for o in s['options'] if o['kind']=='answer'][1]
            r=client.post(url+'/turn',json={'revision':s['revision'],'index':wrong['index']})
            self.assertEqual(r.status_code,200,r.text); s=r.json()
            self.assertEqual(s['messages'][-1]['text'],first)
            self.assertTrue(s['messages'][-2]['corrective'])
            s=self.choose(client,url,s,'answer','attribution')
            self.assertNotEqual(s['messages'][-1]['text'],first)
            s=self.choose(client,url,s,'answer','attribution')
            self.assertEqual(s['messages'][-1]['kind'],'clarify')
            e=self.engines[0]
            self.assertEqual(e.semantics(e.state.M.q)['U:attribution'],Fraction('.4432'))
            s=self.choose(client,url,s,'ask','attribution')
            self.assertEqual(s['messages'][-1]['kind'],'clarify')
            self.assertEqual(len([m for m in s['messages'] if m['kind']=='check' and m['topic']=='attribution']),3)
            s=self.choose(client,url,s,'close','attribution')
            self.assertEqual(s['status'],'goal_or_property_failure')
            self.assertTrue(audit_trace(e))

    def test_nep_active_on_later_error(self):
        from fractions import Fraction
        from adaptive_explanations.core.engine import audit_trace
        with self.app() as client:
            url,s=self.begin(client)
            s=self.choose(client,url,s,'open','attribution')
            first=s['messages'][-1]['text']
            wrong=[o for o in s['options'] if o['kind']=='answer'][1]
            r=client.post(url+'/turn',json={'revision':s['revision'],'index':wrong['index']})
            self.assertEqual(r.status_code,200,r.text);s=r.json()
            s=self.choose(client,url,s,'answer','attribution')
            second=s['messages'][-1]['text']
            self.assertNotEqual(first,second)
            wrong=[o for o in s['options'] if o['kind']=='answer'][1]
            before=s['revision'];r=client.post(url+'/turn',json={'revision':before,'index':wrong['index']})
            self.assertEqual(r.status_code,200,r.text);s=r.json()
            self.assertEqual(s['messages'][-1]['text'],second)
            feedback=next(m for m in s['messages'] if m['agent']=='interface' and m['t']==before+1)
            self.assertEqual(feedback['temporal_effects'][0]['dependency'],'NEP')
            self.assertEqual(Fraction(feedback['temporal_effects'][0]['after']),Fraction('.24'))
            e=self.engines[0]
            self.assertEqual(e.semantics(e.state.M.q)['U:attribution'],Fraction('.15232'))
            s=self.choose(client,url,s,'answer','attribution')
            self.assertEqual(s['messages'][-1]['kind'],'clarify')
            self.assertEqual([m['text'] for m in s['messages'] if m['kind']=='check'],[first,first,second,second])
            self.assertTrue(audit_trace(e))

    def test_uncertain_then_positive_can_reach_threshold(self):
        from fractions import Fraction
        from adaptive_explanations.core.engine import audit_trace
        with self.app() as client:
            url,s=self.begin(client)
            s=self.choose(client,url,s,'open','attribution')
            first=s['messages'][-1]['text']
            unsure=[o for o in s['options'] if o['kind']=='answer'][2]
            r=client.post(url+'/turn',json={'revision':s['revision'],'index':unsure['index']})
            self.assertEqual(r.status_code,200,r.text); s=r.json()
            self.assertEqual(s['messages'][-1]['kind'],'check')
            self.assertNotEqual(s['messages'][-1]['text'],first)
            s=self.choose(client,url,s,'answer','attribution')
            self.assertEqual(s['messages'][-1]['kind'],'clarify')
            e=self.engines[0]
            self.assertEqual(e.semantics(e.state.M.q)['U:attribution'],Fraction('.808'))
            self.assertTrue(audit_trace(e))

    def test_alternate_check_mock_llm_rubric(self):
        from fractions import Fraction
        from adaptive_explanations.core.engine import audit_trace
        with self.app(self.mock_llm()) as client:
            url,s=self.begin(client,use_openai=True,llm_observations=True)
            for raw in ('Which features mattered?', 'neither', 'Both temperature and vibration', '+0.375'):
                r=client.post(url+'/message',json={'revision':s['revision'],'text':raw})
                self.assertEqual(r.status_code,200,r.text)
                self.assertTrue(r.json()['accepted'])
                s=r.json()['state']
            e=self.engines[0]
            self.assertEqual(e.semantics(e.state.M.q)['U:attribution'],Fraction('.8464'))
            self.assertEqual(s['messages'][-1]['kind'],'clarify')
            self.assertTrue(audit_trace(e))
