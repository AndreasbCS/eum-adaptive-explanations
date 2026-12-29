import unittest
from itertools import product
from adaptive_explanations.core.eum import *
from adaptive_explanations.core.dialogue import *
from adaptive_explanations.core.logic import *
from adaptive_explanations.core.engine import *
from adaptive_explanations.core.criteria import *


def successful_example(budget=6, phi_override=None, tie_override=None):
    # Manuscript ex:successful-explanation-dialogue, exactly six moves.
    o=Observation(ObservationType.POSITIVE,'c',5)
    G=UserModel(QBAF({'x','y'},set(),{('y','x')},{'x':0,'y':1}),{'c'},{o},set(range(1,max(budget,6)+1)),{}, {'c':'x'}, {}, {o:'y'})
    p=Literal('p'); vocab=Vocabulary({'c'},{'v','w','u'},{'op':{p}},{p},{'c':{'op'}})
    P=completeness({'c'},1,vocab.results)
    if phi_override is not None: P=Criterion('override',P.goal,P.prefers,phi_override)
    def extract(D): return {o} if len(D)==5 and D[-1]==Move(Agent.UA,Kind.ANSWER,'c','u') else set()
    def claims(D): return {p} if D and D[-1].kind==Kind.PRESENT and D[-1].utterance=='v' else set()
    def tie(s,m):
        wanted={1:Move(Agent.XA,Kind.COMPUTE,operation='op'),2:Move(Agent.XA,Kind.PRESENT,'c','v',{p}),3:Move(Agent.XA,Kind.CHECK,'c','w'),5:Move(Agent.XA,Kind.CLOSE,'c')}
        return (m!=wanted.get(len(s.D)),m.key())
    return Engine(G,{'x'},vocab,P,extract,claims,budget,tie_override or tie)

class EngineTests(unittest.TestCase):
    def drive(self,e):
        e.advance_user(Move(Agent.UA,Kind.OPEN,'c'))
        for _ in range(3): e.advance_explainer()
        e.advance_user(Move(Agent.UA,Kind.ANSWER,'c','u'))
        e.advance_explainer()
        return e
    def test_exact_manuscript_dialogue(self):
        e=self.drive(successful_example())
        self.assertEqual([m.kind for m in e.gamma.D],[Kind.OPEN,Kind.COMPUTE,Kind.PRESENT,Kind.CHECK,Kind.ANSWER,Kind.CLOSE])
        self.assertEqual(e.outcome.status,Status.SUCCESS)
        self.assertEqual(dfquad(e.state.M.q)['x'],1)
        self.assertEqual(e.state.K,{Literal('p')}); self.assertTrue(audit_trace(e))
        self.assertTrue(e.strategy.is_induced(e.gamma))
        self.assertEqual(e.state.M,e.global_eum)
        for s in e.gamma.states[:-1]:
            self.assertTrue(e.strategy.assert_strict_order(s))
    def test_failure_phi_not_move_filter(self):
        e=self.drive(successful_example(phi_override=(("never",lambda gamma:False),)))
        self.assertEqual(e.outcome.status,Status.GOAL_OR_PROPERTY_FAILURE)
        self.assertTrue(e.outcome.goal); self.assertTrue(audit_trace(e))
    def test_user_early_close(self):
        e=successful_example(); e.advance_user(Move(Agent.UA,Kind.OPEN,'c'))
        with self.assertRaises(ValueError): e.advance_user(Move(Agent.UA,Kind.CLOSE,'c'))
        e.advance_explainer(); e.advance_explainer()
        e.advance_user(Move(Agent.UA,Kind.CLOSE,'c'))
        self.assertEqual(e.outcome.status,Status.GOAL_OR_PROPERTY_FAILURE); self.assertTrue(audit_trace(e))
    def test_budget_not_success(self):
        e=successful_example(budget=2); e.advance_user(Move(Agent.UA,Kind.OPEN,'c')); e.advance_explainer()
        self.assertEqual(e.outcome.status,Status.BUDGET_EXHAUSTED); self.assertTrue(audit_trace(e))
    def test_empty_utterance_vocabulary_cannot_start_dialogue(self):
        G=full_minimal_eum({'c'},{1,2})
        V=Vocabulary({'c'},set(),{},set(),{'c':set()})
        P=Criterion('unreachable',lambda _:False,lambda *_:False)
        e=Engine(G,set(G.know.values())|set(G.und.values())|set(G.need.values()),V,P,lambda D:set(),lambda D:set(),2)
        self.assertFalse(e.legal_user_moves())
        with self.assertRaises(ValueError): e.advance_user(Move(Agent.UA,Kind.OPEN,'c'))
        self.assertEqual(e.state.D,())
    def test_pre_state_goal_and_no_close_early(self):
        e=successful_example(); e.advance_user(Move(Agent.UA,Kind.OPEN,'c'))
        close=Move(Agent.XA,Kind.CLOSE,'c')
        self.assertFalse(e.strategy.admissible(e.state.D,close))
        e.advance_explainer(); e.advance_explainer()
        self.assertTrue(e.strategy.admissible(e.state.D,close)); self.assertFalse(e.strategy.eligible(e.state,close))
    def test_faithfulness_rejects_all_three_failure_modes(self):
        e=successful_example(); p=Literal('p'); n=p.negated(); q=Literal('q')
        vocab=Vocabulary({'c'},{'valid','empty','wrong'},{'op':{p,n}},{p,n,q},{'c':{'op'}})
        graph=DialogueProtocol(vocab)
        s=Strategy(vocab,graph,e.criterion,lambda D: {'valid':{p},'empty':set(),'wrong':{q}}[D[-1].utterance])
        prefix=(Move(Agent.UA,Kind.OPEN,'c'),Move(Agent.XA,Kind.COMPUTE,operation='op'))
        for evidence,v in [({p,n},'valid'),({p},'empty'),({p},'wrong'),({q},'wrong')]:
            self.assertFalse(s.admissible(prefix,Move(Agent.XA,Kind.PRESENT,'c',v,evidence)))
        self.assertTrue(s.admissible(prefix,Move(Agent.XA,Kind.PRESENT,'c','valid',{p})))
    def test_preference_and_full_move_space(self):
        e=successful_example(); e.advance_user(Move(Agent.UA,Kind.OPEN,'c'))
        a=Move(Agent.XA,Kind.COMPUTE,operation='op'); b=Move(Agent.XA,Kind.CLARIFY,'c','w')
        p=Criterion('strict',lambda _:False,lambda _,x,y:x==a and y==b)
        s=Strategy(e.vocab,e.protocol,p,e.claims,lambda _,m: m!=b)
        self.assertNotEqual(s.select(e.state),b)
        self.assertEqual(set(s.eligible_moves(e.state)),set(s.eligible_moves(e.state,True)))
        bad=Criterion('bad',lambda _:False,lambda _,x,y:x==y)
        with self.assertRaises(ValueError): Strategy(e.vocab,e.protocol,bad,e.claims).assert_strict_order(e.state)
    def test_no_xa_between_check_and_answer(self):
        e=successful_example(); e.advance_user(Move(Agent.UA,Kind.OPEN,'c'))
        for _ in range(3): e.advance_explainer()
        with self.assertRaises(ValueError): e.advance_explainer()
        self.assertEqual(len(e.state.D),4)
    def test_actionability_criterion(self):
        e=successful_example(); p=actionability('c','d',1,{Move(Agent.XA,Kind.COMPUTE,operation='op')})
        e=self.drive(e)
        self.assertTrue(p.goal(e.state)); self.assertFalse(p.properties[0][1](e.gamma))
        self.assertTrue(Strategy(e.vocab,e.protocol,p,e.claims).assert_strict_order(e.state))
