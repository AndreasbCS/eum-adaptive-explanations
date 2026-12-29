from fractions import Fraction
import unittest
import numpy as np
from experiments.ablation.dialogue_ablation_comparison import (
    TREATMENTS, LocalCache, local_table, markov_masks, markov_weights, budget_rows, audit_case)
from experiments.ablation.dialogue_ablation_study import uniforms, masks, compose, history
from experiments.scalability.scaled_dialogue import Config, simulate

class UnifiedAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u=uniforms(100,3,4)
        cls.tables={('4/5',d,s):local_table(2,Fraction(4,5),Fraction(3,5),d,s) for d,s in TREATMENTS.values()}
    def test_treatments_unique_and_reference(self):
        self.assertEqual(len(set(TREATMENTS.values())),7)
        self.assertEqual(TREATMENTS['full'],('pen_nep','adaptive'))
    def test_markov_endpoints_and_normalization(self):
        for q in (0,Fraction(1,5),Fraction(1,2),1):
            self.assertAlmostEqual(sum(markov_weights(4,q)),1)
        for mask in markov_masks(self.u,0).flat:
            self.assertIn(int(mask),(0,15))
        for mask in markov_masks(self.u,1).flat:
            self.assertIn(int(mask),(5,10))
        np.testing.assert_allclose(markov_weights(4,Fraction(1,2)),np.full(16,1/16))
    def test_exact_sign_cache_matches_actual_dialogues(self):
        cache=LocalCache(2,self.tables)
        for theta,wp in [(Fraction(81,100),Fraction(3,5)),(Fraction(4,5),Fraction(7,10)),(Fraction(9,10),Fraction(1))]:
            for d,s in TREATMENTS.values():
                t=cache.get(theta,wp,d,s)
                actual=local_table(2,theta,wp,d,s)
                for k in actual:np.testing.assert_array_equal(t[k],actual[k])
    def test_budget_boundary(self):
        for d,s in TREATMENTS.values():
            t=self.tables['4/5',d,s];m=masks(self.u,Fraction(9,10));v=compose(t,m)
            for i in np.flatnonzero(v[0])[:3]:
                for b in (int(v[2][i])-1,int(v[2][i]),int(v[2][i])+1):
                    cfg=Config(3,2,'stochastic',s,d,threshold='4/5',seed=int(i),budget=b)
                    self.assertEqual(audit_case(cfg,t,m[i:i+1],b),1)
    def test_budget_monotonic_and_restricted_measure(self):
        ok=np.array([True,False,True]);moves=np.array([5,2,9])
        v=(ok,ok,moves,moves,moves)
        r=budget_rows(Fraction(4,5),Fraction(9,10),{'full':v},12)
        self.assertEqual(r[3]['successes'],0);self.assertEqual(r[4]['successes'],1)
        self.assertEqual(r[8]['successes'],2)
        self.assertAlmostEqual(r[11]['mean_restricted_effort'],(5+12+9)/3)
        self.assertTrue(all(a['rate']<=b['rate'] for a,b in zip(r,r[1:])))
    def test_remedial_negative_control_at_all_masks(self):
        a=self.tables['4/5','pen_nep','adaptive'];b=self.tables['4/5','pen_nep','adaptive_no_remedy']
        np.testing.assert_array_equal(a['ok'],b['ok'])
        np.testing.assert_array_equal(a['moves']-b['moves'],a['remedies'])
