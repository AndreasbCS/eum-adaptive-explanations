"""Experimental PEN/NEP: independent exact arithmetic, structural, and strategy checks."""
import unittest
from fractions import Fraction as F
from itertools import product
from importlib.util import find_spec

from adaptive_explanations.core.eum import (
    full_minimal_eum, with_temporal_observations, temporal_observation_attacks,
    Observation, ObservationType as T, dfquad, qbaf_py_dfquad,
)


class TemporalEUMTests(unittest.TestCase):
    def model(self, mode='pen_nep', times=range(1,7)):
        return with_temporal_observations(full_minimal_eum({'a','b'},times,observation_model='minimal'),mode)

    def initial(self,g):
        return g.initial(set(g.know.values())|set(g.und.values())|set(g.need.values()))

    def history(self, kinds, mode='pen_nep'):
        g=self.model(mode); s=self.initial(g); states=[s]
        for i,k in enumerate(kinds,1):
            s=g.apply(s,{Observation(k,'a',i)})
            states.append(s)
        return g,states

    def test_exact_schema_and_ablation(self):
        g=full_minimal_eum({'a','b'},range(1,5),observation_model='minimal')
        for mode,allowed in (
            ('minimal',set()),('pen',{(T.POSITIVE,T.NEGATIVE)}),
            ('nep',{(T.NEGATIVE,T.POSITIVE)}),
            ('pen_nep',{(T.POSITIVE,T.NEGATIVE),(T.NEGATIVE,T.POSITIVE)}),
        ):
            with self.subTest(mode=mode):
                m=with_temporal_observations(g,mode)
                expected={(x,y) for newer,x in g.obs.items() for older,y in g.obs.items()
                          if newer.topic==older.topic and newer.time>older.time
                          and (newer.kind,older.kind) in allowed}
                self.assertEqual(m.q.attacks-g.q.attacks,expected)
                self.assertEqual(m.q.supports,g.q.supports)
                self.assertEqual(m.q.base,g.q.base)
                self.assertEqual(m.q.arguments,g.q.arguments)
                self.assertEqual(m.obs,g.obs)
                self.assertEqual(m.minimal('minimal'),g)
                self.assertEqual(m.minimal(mode),m)
                self.assertTrue(m.conforms_to_profile())
                self.assertEqual(m.is_eum(),mode=='pen_nep')
                self.assertEqual(len(m.q.topological_order()),len(m.q.arguments))
                self.assertEqual(with_temporal_observations(m,mode),m)
        with self.assertRaises(ValueError): with_temporal_observations(g,'bad')

    def test_pen_exact_recovery_and_immutable_history(self):
        g,states=self.history([T.NEGATIVE,T.POSITIVE,T.POSITIVE])
        expected=['.52','.16','.616','.8464']
        err=g.obs[Observation(T.NEGATIVE,'a',1)]
        for idx,(s,score) in enumerate(zip(states,expected)):
            self.assertEqual(dfquad(s.q)['U:a'],F(score))
            self.assertEqual(dfquad(s.q)['U:b'],F('.52'))
            self.assertTrue(s.is_eum())
            if idx:
                self.assertIn(err,s.q.arguments)
                self.assertEqual(s.q.base[err],F('.6'))
                self.assertEqual(dfquad(s.q)[err],F(['.6','.24','.096'][idx-1]))
                self.assertLessEqual(states[idx-1].q.arguments,s.q.arguments)
                self.assertEqual(g.induce(s.q.arguments),s)
        self.assertEqual(len(states[1].q.attacks & temporal_observation_attacks(g)),0)
        self.assertEqual(len(states[3].q.attacks & temporal_observation_attacks(g)),2)
        _,baseline=self.history([T.NEGATIVE,T.POSITIVE,T.POSITIVE],'minimal')
        self.assertEqual(dfquad(baseline[-1].q)['U:a'],F('.4432'))

    def test_nep_and_reinstatement(self):
        g,states=self.history([T.POSITIVE,T.NEGATIVE,T.POSITIVE])
        first=g.obs[Observation(T.POSITIVE,'a',1)]
        second=g.obs[Observation(T.NEGATIVE,'a',2)]
        self.assertEqual(dfquad(states[1].q)['U:a'],F('.808'))
        self.assertEqual(dfquad(states[2].q)[first],F('.24'))
        self.assertEqual(dfquad(states[2].q)['U:a'],F('.1888'))
        # A newer positive defeats the intervening attack; earlier positive
        # evidence partially regains strength. This is DF-QuAD, not deletion.
        self.assertEqual(dfquad(states[3].q)[second],F('.24'))
        self.assertEqual(dfquad(states[3].q)[first],F('.456'))
        self.assertEqual(dfquad(states[3].q)['U:a'],F('.703552'))
        _,pen_only=self.history([T.POSITIVE,T.NEGATIVE], 'pen')
        self.assertEqual(dfquad(pen_only[-1].q)['U:a'],F('.328'))

    def test_all_binary_histories_through_six_observations(self):
        g=self.model(); initial=self.initial(g)
        for history in product((T.POSITIVE,T.NEGATIVE),repeat=6):
            s=initial
            for i,k in enumerate(history,1):
                old=s
                obs=Observation(k,'a',i)
                s=g.apply(s,{obs})
                self.assertLessEqual(old.q.arguments,s.q.arguments)
                self.assertEqual(g.apply(s,{obs}),s)
                v=dfquad(s.q)
                self.assertTrue(all(0<=x<=1 for x in v.values()))
                # Independently calculate using backwards chronological recursion.
                values=[]
                for p in range(i-1,-1,-1):
                    kind=history[p]
                    attack=F(1)
                    for q,value in values:
                        if history[q]!=kind: attack*=1-value
                    values.append((p,F('.6')*attack))
                A,S=F(1),F('.6')
                for p,value in values:
                    if history[p]==T.POSITIVE: S*=1-value
                    else: A*=1-value
                delta=A-S
                ref=F('.2')+(F('.8') if delta>=0 else F('.2'))*delta
                self.assertEqual(v['U:a'],ref)
                self.assertEqual(v['U:b'],F('.52'))

    @unittest.skipUnless(find_spec('qbaf'), 'QBAF-Py not installed; temporal adapter not verified')
    def test_temporal_qbaf_adapter(self):
        for history in product((T.POSITIVE,T.NEGATIVE),repeat=4):
            _,states=self.history(history)
            for s in states:
                actual,expected=qbaf_py_dfquad(s.q),dfquad(s.q)
                self.assertEqual(actual.keys(),expected.keys())
                for k,v in expected.items(): self.assertAlmostEqual(actual[k],float(v),places=10)




@unittest.skipUnless(find_spec('sklearn'), 'Demo dependencies unavailable')
class TemporalStrategyTests(unittest.TestCase):
    def test_corrective_pref_strict_and_selected(self):
        from adaptive_explanations.scenarios.factory import make_scenario, configure_chat, chat_user_options, advance_chat_until_user, chat_remedies
        from adaptive_explanations.core.dialogue import Kind
        from adaptive_explanations.core.engine import audit_trace
        e,d,_=make_scenario(observation_model='pen_nep')
        configure_chat(e,d)
        op=next(m for m in chat_user_options(e,d) if m.kind==Kind.OPEN and m.topic=='attribution')
        e.advance_user(op);advance_chat_until_user(e)
        q=e.state.D[-1];self.assertEqual(q.kind,Kind.CHECK)
        wrong=[m for m in chat_user_options(e,d) if m.kind==Kind.ANSWER][1]
        e.advance_user(wrong)
        before=e.state
        eligible=e.strategy.eligible_moves(before)
        self.assertTrue(e.strategy.assert_strict_order(before,eligible))
        selected=e.strategy.select(before)
        self.assertEqual(selected.kind,Kind.PRESENT)
        self.assertEqual(selected.utterance,chat_remedies(d)[q.topic,q.utterance])
        self.assertEqual(e.claims(before.D+(selected,)),d.topic_claims[q.topic])
        self.assertTrue(e.strategy.faithful_present(before.D+(selected,)))
        advance_chat_until_user(e)
        self.assertEqual(e.state.D[-1],q)
        self.assertTrue(audit_trace(e))

    def test_matched_strategy_causal_ablation(self):
        from experiments.legacy.temporal_experiment import trial
        results={}
        for mode in ('minimal','pen','nep','pen_nep'):
            row,record=trial(mode,'negative_then_positive')
            results[mode]=row
            self.assertTrue(row['trace_audit'])
            self.assertEqual(row['reassessments'],1)
            self.assertEqual(row['corrective_presentations'],1)
            self.assertEqual(record['observation_model'],mode)
            self.assertEqual(record['interface_policy'],'conversational_v4')
        self.assertEqual(results['minimal']['outcome'],'goal_or_property_failure')
        self.assertEqual(results['nep']['outcome'],'goal_or_property_failure')
        self.assertEqual(results['pen']['outcome'],'success')
        self.assertEqual(results['pen_nep']['outcome'],'success')
        self.assertAlmostEqual(results['pen_nep']['U_attribution'],.8464)
        self.assertAlmostEqual(results['minimal']['U_attribution'],.4432)

if __name__=='__main__': unittest.main()
