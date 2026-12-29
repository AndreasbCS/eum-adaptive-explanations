import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import unittest
from experiments.diagnostics.dialogue_evaluation import (DEFAULT_PLAN, Trial, make_spec, build_trial, execute, design, derive, capacity_bound, budget_validation)


def trial(**kwargs):
    return Trial(**dict(dict(topics=1,bank=2,user_profile='negative_then_positive',strategy='adaptive',dependency_profile='pen_nep',threshold='4/5',budget=48),**kwargs))


class DialogueEvaluationTests(unittest.TestCase):
    def test_default_design_matched_and_unique(self):
        rows=design(json.loads(DEFAULT_PLAN.read_text(encoding='utf-8')))
        self.assertEqual(len(rows),132)
        self.assertEqual(len({t.id for t,fs in rows}),132)
        self.assertEqual(sum('core' in fs for _,fs in rows),108)
        self.assertEqual(sum('threshold' in fs for _,fs in rows),15)

    def test_same_vocabulary_goal_and_evidence_for_strategies(self):
        base,spec=build_trial(trial(topics=2)); other,_=build_trial(trial(topics=2,strategy='fixed_twice'))
        self.assertEqual(base.vocab,other.vocab)
        self.assertEqual(base.global_eum,other.global_eum)
        self.assertEqual(base.criterion.goal(base.state),other.criterion.goal(other.state))
        self.assertEqual(set(spec.results['read_fixture']),set(base.vocab.evidence))
        self.assertEqual(len({s.target_claims for s in spec.topics}),2)

    def test_adaptive_positive_stopping_vs_fixed_allocation(self):
        configs=[trial(user_profile='positive',strategy=s) for s in ('adaptive','fixed_once','fixed_twice')]
        rs=[execute(t)[0] for t in configs]
        self.assertTrue(all(r['metrics']['success'] for r in rs))
        self.assertEqual([r['metrics']['check_moves'] for r in rs],[1,2,4])
        self.assertEqual([r['metrics']['moves'] for r in rs],[6,8,12])

    def test_matched_temporal_ablation(self):
        a,at=execute(trial());m,mt=execute(trial(dependency_profile='minimal'))
        self.assertTrue(a['metrics']['success']);self.assertFalse(m['metrics']['success'])
        self.assertEqual(derive(trial(),('core',),a,at)[0]['move_lower_bound'],10)
        self.assertEqual(derive(trial(dependency_profile='minimal'),('core',),m,mt)[0]['outcome_class'],'capacity_bound_excluded')

    def test_high_threshold_policy_gap(self):
        t=trial(threshold='9/10');r,tm=execute(t);row=derive(t,('threshold',),r,tm)[0]
        self.assertFalse(row['success']);self.assertTrue(row['conditional_capacity_feasible']);self.assertEqual(row['outcome_class'],'feasible_not_witnessed')
        z,_=execute(replace(t,strategy='fixed_twice'));self.assertTrue(z['metrics']['success'])

    def test_bound_is_conditional_not_sufficient(self):
        t=trial(bank=1);bounds,lower=capacity_bound(t)
        self.assertIsNone(lower); self.assertEqual(Fraction(bounds['c001']['max_U']),Fraction('0.616'))
        t=trial(bank=2);bounds,lower=capacity_bound(t);self.assertEqual(lower,10);self.assertEqual(bounds['c001']['min_responses'],3)

    def test_exact_reexecution_and_budget_boundary(self):
        t=trial();a,tm=execute(t);b,_=execute(t);self.assertEqual(a,b)
        row=derive(t,('core',),a,tm)[0]; valid=budget_validation([row],{t.id:a})
        self.assertEqual([v['status'] for v in valid],['budget_exhausted','success']); self.assertTrue(all(v['prefix_match'] for v in valid))

    def test_invalid_guard(self):
        for kw in ({'topics':5},{'bank':5},{'budget':65},{'strategy':'invalid'}):
            with self.assertRaises(ValueError):trial(**kw)
