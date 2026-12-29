from fractions import Fraction
from itertools import product
import json
import unittest
import numpy as np
from experiments.scalability.scaled_dialogue import (Config, simulate, scores, STRATEGIES, PROFILES, ABLATION_PROFILES, ABLATION_STRATEGIES, grade)
from experiments.ablation.dialogue_ablation_study import (PLAN, normalize, masks, uniforms, local_tables, compose, validate_composition, contrast, reversals, history, probability_weights)
from experiments.ablation.dialogue_ablation_reference import compare

class DialogueAblationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=normalize({**json.loads(PLAN.read_text()),'replicates':100,'scale_max_topics':5,'reference_samples_per_condition':3})
        cls.rows,cls.tables=local_tables(cls.plan)
        cls.u=uniforms(100,5,6)
    def test_existing_study_constants_unchanged(self):
        self.assertEqual(STRATEGIES,('adaptive','fixed_once','fixed_twice'))
        self.assertEqual(PROFILES,('minimal','pen_nep'))
    def test_four_profiles_and_two_temporal_directions(self):
        f=Fraction(3,5);np_=lambda d:scores(d,f,f,True,('negative','positive'))[1];pn=lambda d:scores(d,f,f,True,('positive','negative'))[1]
        self.assertEqual(np_('pen'),np_('pen_nep'));self.assertEqual(np_('nep'),np_('minimal'));self.assertGreater(np_('pen'),np_('minimal'))
        self.assertEqual(pn('nep'),pn('pen_nep'));self.assertEqual(pn('pen'),pn('minimal'));self.assertLess(pn('nep'),pn('minimal'))
    def test_local_table_complete(self):
        self.assertEqual(len(self.rows),2*4*4*64)
        self.assertEqual(len({(r['threshold'],r['profile'],r['strategy'],r['mask']) for r in self.rows}),len(self.rows))
    def test_threshold_control_and_negative_control(self):
        for theta,d in product(self.plan['thresholds'],ABLATION_PROFILES):
            f=self.tables[theta,d,'fixed_threshold'];a=self.tables[theta,d,'adaptive'];b=self.tables[theta,d,'adaptive_no_remedy']
            np.testing.assert_array_equal(f['ok'],f['cap'])
            np.testing.assert_array_equal(a['ok'],b['ok'])
            np.testing.assert_array_equal(a['moves']-b['moves'],a['remedies'])
            self.assertTrue(np.all(~a['ok']|f['ok']))
    def test_binary_masks_match_actual_grades(self):
        for p in (Fraction(0),Fraction(1,3),Fraction(1)):
            a=masks(self.u,p)
            for i,j in product((0,50,99),(0,2,4)):
                cfg=Config(5,3,'stochastic','adaptive','pen_nep',probability=p,seed=i)
                self.assertEqual(history(int(a[i,j]),6),tuple(grade(cfg,j,k) for k in range(6)))
    def test_composition_against_actual_multi_topic_moves(self):
        rows=validate_composition(self.plan,self.tables,self.u)
        self.assertEqual(len(rows),32*3);self.assertTrue(all(r['exact_composition_agreement'] for r in rows))
    def test_exhaustive_reference_new_control(self):
        for d,s in product(ABLATION_PROFILES,('fixed_threshold','adaptive_no_remedy')):
            self.assertTrue(compare(Config(2,2,'stochastic',s,d,seed=1337,probability='4/5',budget=40))['full_audit_and_exact_equivalence'])
    def test_paired_contrast_identities(self):
        a=np.array([True,False,True,False]);b=np.array([False,True,True,False]);v=np.array([2,4,6,8])
        r=contrast((a,a,v,v,v),(b,b,v,v,v))
        self.assertEqual((r['a_only'],r['b_only'],r['both_success'],r['neither']),(1,1,1,1))
        self.assertEqual(r['difference'],0);self.assertEqual(r['median_move_difference'],0);self.assertLessEqual(r['ci_low'],0);self.assertGreaterEqual(r['ci_high'],0)
    def test_probability_weights_normalized(self):
        for p in (0,.125,.5,.9,1):
            self.assertAlmostEqual(probability_weights(6,p).sum(),1)
    def test_invalid_plan_fails_closed(self):
        for k,v in [('replicates',0),('thresholds',['1/2']),('bank',5),('runtime_repetitions',1)]:
            p={**self.plan,k:v}
            with self.assertRaises(ValueError):normalize(p)
