import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from fractions import Fraction as F
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.core.dialogue import Agent,Kind,Move
from adaptive_explanations.core.engine import Status,audit_trace
from adaptive_explanations.xai import exact_interventional_shapley,synthetic_machine
from adaptive_explanations.scenarios.factory import scripted,make_scenario,advance_until_user,user_options,needs_user,measured_quality
from adaptive_explanations.replay.trace import export,replay_controlled_trace
from adaptive_explanations.language import OpenAIGrounding,GroundingError

class XAITests(unittest.TestCase):
    def test_exact_shapley_independent_additivity(self):
        base,phis,pred=exact_interventional_shapley(lambda row:row[0]+2*row[1],(1,1),[(0,0),(1,1)])
        self.assertEqual((base,phis,pred),(F('1.5'),(F('.5'),F(1)),F(3)))
        self.assertEqual(base+sum(phis),pred)
    @unittest.skipUnless(find_spec('sklearn'),'scikit-learn not installed')
    def test_real_model(self):
        data=synthetic_machine()
        self.assertEqual(data.metadata['contributions'],['3/8','3/8'])
        self.assertEqual(data.metadata['baseline'],'1/4'); self.assertEqual(data.metadata['counterfactual_probability'],'0')
    @unittest.skipUnless(find_spec('shap') and find_spec('sklearn'),'SHAP not installed; external integration not verified')
    def test_shap_backend(self):
        data=synthetic_machine('shap')
        self.assertEqual(data.metadata['contributions'],['3/8','3/8'])

@unittest.skipUnless(find_spec('sklearn'),'scikit-learn not installed')
class ScenarioTests(unittest.TestCase):
    def test_controlled_end_to_end_and_trace(self):
        e,data=scripted('full')
        self.assertEqual(e.outcome.status,Status.SUCCESS); self.assertTrue(audit_trace(e))
        trace=export(e,data)
        self.assertEqual(len(trace['turns']),12)
        self.assertTrue(trace['outcome']['verification']['faithfulness'])
    def test_replay_and_tamper_detection(self):
        import json
        e,d=scripted('full'); r=json.loads(json.dumps(export(e,d)))
        self.assertTrue(replay_controlled_trace(r))
        r['turns'][0]['strengths']['U:attribution']='1'
        with self.assertRaises(ValueError): replay_controlled_trace(r)
    def test_responsiveness_across_conditions(self):
        fixed,_=scripted('fixed','counterfactual_request')
        adaptive,_=scripted('full','counterfactual_request')
        for e in (fixed,adaptive):
            for i,m in enumerate(e.state.D):
                if m.kind in {Kind.OPEN,Kind.ASK}:
                    response=next(z for z in e.state.D[i+1:] if z.kind!=Kind.COMPUTE)
                    self.assertEqual(response.topic,m.topic)
                    self.assertIn(response.kind,{Kind.PRESENT,Kind.CLARIFY})
            self.assertTrue(audit_trace(e))
        # Need preference is unchanged, but cannot override response admissibility.
        e,d,_=make_scenario('eum')
        e.advance_user(Move(Agent.UA,Kind.OPEN,'attribution'))
        e.advance_explainer(); e.advance_explainer()
        e.advance_user(Move(Agent.UA,Kind.ASK,'attribution',d.texts['request']))
        e.advance_explainer()
        e.advance_user(Move(Agent.UA,Kind.OPEN,'counterfactual'))
        e.advance_explainer()
        a,b=[next(m for m in e.vocab.moves(Agent.XA,e.state.K) if m.kind==Kind.PRESENT and m.topic==c and e.claims((m,))==d.topic(c).target_claims and m.evidence==d.topic(c).target_claims) for c in d.topic_ids]
        self.assertTrue(e.criterion.prefers(e.state,a,b))
        self.assertFalse(e.strategy.admissible(e.state.D,a))
        self.assertTrue(e.strategy.eligible(e.state,b))
        self.assertEqual(e.advance_explainer().topic,'counterfactual')
        self.assertTrue(e.strategy.admissible(e.state.D,a))
    def test_compactness_changes_presentation(self):
        fixed,_=scripted('fixed'); quality,_=scripted('quality')
        words=lambda e:sum(len(m.utterance.split()) for m in e.state.D if m.kind==Kind.PRESENT)
        self.assertEqual(words(fixed),50); self.assertEqual(words(quality),34)
        self.assertTrue(audit_trace(quality))
    def test_wrong_answer_budget(self):
        e,_=scripted('full','first_negative',budget=18,observation_model='minimal')
        self.assertEqual(e.outcome.status,Status.BUDGET_EXHAUSTED)
        self.assertTrue(audit_trace(e))
        self.assertTrue(any(o.kind==ObservationType.NEGATIVE for o in e.state.M.obs))
    def test_ui_choices_are_legal(self):
        e,d,_=make_scenario()
        self.assertEqual(len(user_options(e,d)),2)
        e.advance_user(user_options(e,d)[0]); advance_until_user(e)
        self.assertTrue(needs_user(e)); e.advance_user(Move(Agent.UA,Kind.OPEN,'counterfactual')); advance_until_user(e)
        self.assertTrue(needs_user(e)); self.assertEqual(e.state.D[-1].kind,Kind.CHECK)
        self.assertLessEqual(set(user_options(e,d)),set(e.legal_user_moves()))
    def test_quality_relation_strict(self):
        e,d=scripted('quality')
        # Full finite move space at a noninitial state; checks transitivity and irreflexivity.
        self.assertTrue(e.strategy.assert_strict_order(e.gamma.states[4]))

@unittest.skipUnless(find_spec('pydantic'),'pydantic not installed')
class LanguageTests(unittest.TestCase):
    def client(self,payload,status='completed'):
        calls=[]
        def parse(**kw):
            calls.append(kw)
            return SimpleNamespace(status=status,output_parsed=kw['text_format'].model_validate(payload) if status=='completed' else None,id='mock-id',model='mock-model')
        return SimpleNamespace(responses=SimpleNamespace(parse=parse)),calls
    def test_grounding_mock_and_abstention(self):
        move=Move(Agent.UA,Kind.OPEN,'c')
        for idx in (0,-1,20):
            api,calls=self.client({'index':idx,'reason':'test'})
            g=OpenAIGrounding('mock',api)
            if idx==20:
                with self.assertRaises(GroundingError): g.propose_move('open',(),[move])
            else: self.assertEqual(g.propose_move('open',(),[move]).move,move if idx==0 else None)
            self.assertFalse(calls[0]['store'])
    def test_observation_extraction_rubric(self):
        from adaptive_explanations.core.eum import Observation
        m=Move(Agent.UA,Kind.OPEN,'c'); expected=Observation(ObservationType.REQUEST,'c',1)
        api,calls=self.client({'observations':[{'kind':'request','topic':'c'}]})
        g=OpenAIGrounding('mock',api); extract=g.observation_extractor(lambda D:{expected})
        self.assertEqual(extract((m,)),{expected})
        self.assertEqual(extract((Move(Agent.XA,Kind.COMPUTE,operation='op'),)),set());self.assertEqual(len(calls),1)
        api,_=self.client({'observations':[{'kind':'positive','topic':'c'}]})
        with self.assertRaises(GroundingError): OpenAIGrounding('mock',api).observation_extractor(lambda D:{expected})((m,))
    def test_refusal_fails_closed(self):
        api,_=self.client({},status='incomplete'); g=OpenAIGrounding('mock',api)
        with self.assertRaises(GroundingError): g.propose_move('open',(),[Move(Agent.UA,Kind.OPEN,'c')])
