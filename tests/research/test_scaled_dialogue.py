"""Conformance of the fixture-specific quotient, not universal strategy equivalence."""
from dataclasses import replace
from fractions import Fraction
import json
import unittest
from experiments.scalability.scaled_dialogue import Config, simulate, grade, scores
from experiments.scalability.scaled_dialogue_reference import compare, cases
from experiments.scalability.scaled_dialogue_experiments import PLAN, design
from experiments.scalability.scaled_dialogue_plots import wilson

def cfg(**kw):
    return Config(**dict(dict(topics=1,bank=2,user_profile='negative_then_positive',strategy='adaptive',dependency_profile='pen_nep'),**kw))

class ScaledDialogueTests(unittest.TestCase):
    def test_exact_exhaustive_reference_cases(self):
        for case in cases():
            with self.subTest(case=case):
                self.assertTrue(compare(case)['full_audit_and_exact_equivalence'])

    def test_dense_plan_cardinality(self):
        plan=json.loads(PLAN.read_text(encoding='utf-8'))
        from collections import Counter
        self.assertEqual(Counter(f for f,c in design(plan)),{'topic_scale':1200,'parameter_grid':5658,'stochastic':246000})

    def test_matched_seed_and_monotonic_probability(self):
        a=cfg(user_profile='stochastic',probability='2/5',seed=19)
        b=replace(a,strategy='fixed_twice')
        c=replace(a,probability='3/5')
        for i in range(10):
            for j in range(6):
                self.assertEqual(grade(a,i,j),grade(b,i,j))
                if grade(a,i,j)=='positive':self.assertEqual(grade(c,i,j),'positive')
                self.assertEqual(grade(replace(a,probability=0),i,j),'negative')
                self.assertEqual(grade(replace(a,probability=1),i,j),'positive')

    def test_large_topic_count_and_move_growth(self):
        for n in (1,10,50,100):
            r=simulate(cfg(topics=n,user_profile='positive'))
            self.assertTrue(r['success']);self.assertEqual(r['moves'],1+5*n)
            self.assertEqual(r['move_lower_bound'],r['moves'])
            self.assertEqual(r['trace_sha256'],simulate(cfg(topics=n,user_profile='positive'))['trace_sha256'])

    def test_ablation_and_strategy_gap(self):
        self.assertFalse(simulate(cfg(dependency_profile='minimal'))['capacity_feasible'])
        r=simulate(cfg(threshold='9/10'))
        self.assertTrue(r['capacity_feasible']);self.assertFalse(r['success'])
        self.assertTrue(simulate(cfg(threshold='9/10',strategy='fixed_twice'))['success'])

    def test_budget_boundary(self):
        t=cfg(topics=2)
        r,tr=simulate(t,True);self.assertTrue(r['success'])
        for b in (1,2,3,r['moves']-1,r['moves']):
            s,st=simulate(replace(t,budget=b),True)
            self.assertEqual(st['moves'],tr['moves'][:b])
            self.assertEqual(st['states'],tr['states'][:b+1])
            self.assertEqual(s['success'],b==r['moves'])

    def test_extreme_weights_and_threshold(self):
        for w in (0,1):
            t=cfg(weight_positive=w,weight_negative=1,threshold=1,budget=30)
            self.assertTrue(compare(t)['full_audit_and_exact_equivalence'])

    def test_interval_values(self):
        lo,hi=wilson(1000,2000)
        self.assertAlmostEqual(lo,1-hi)
        self.assertLess(hi-.5,.022)
        self.assertAlmostEqual(wilson(0,2000)[0],0)
        self.assertAlmostEqual(wilson(2000,2000)[1],1)

    def test_runtime_replicates_and_trace_identity(self):
        import csv
        import tempfile
        from pathlib import Path
        from experiments.scalability.scaled_dialogue_runtime import benchmark
        with tempfile.TemporaryDirectory() as directory:
            benchmark(directory,repetitions=3,max_topics=2)
            with (Path(directory)/'runtime_repetitions.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),18)
            for c in ('1','2'):
                for strategy in ('adaptive','fixed_once','fixed_twice'):
                    runs=[r for r in rows if r['topics']==c and r['strategy']==strategy]
                    self.assertEqual(len(runs),3)
                    self.assertEqual(len({r['trace_sha256'] for r in runs}),1)
                    self.assertTrue(all(float(r['seconds'])>=0 for r in runs))
