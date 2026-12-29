import itertools
import unittest
from dataclasses import replace
from fractions import Fraction as F

from experiments.attainability.attainability import (
    analyse, audit_record, assessment_bank, ceiling, favourable_weight_interval,
    minimum_positives, prefix_scores, read_records,
)
from adaptive_explanations.core.eum import QBAF, dfquad, OBSERVATION_MODELS
from experiments.common.experiment_design import Trial, TrialConfig
from experiments.common.experiment_runner import execute


class AttainabilityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = TrialConfig()

    def test_exact_favourable_ceiling(self):
        cfg = replace(self.cfg, threshold="19/20")
        self.assertEqual(ceiling(cfg,0), F("0.52"))
        self.assertEqual(ceiling(cfg,1), F("0.808"))
        self.assertEqual(ceiling(cfg,2), F("0.9232"))
        self.assertEqual(minimum_positives(cfg),3)
        self.assertLess(ceiling(cfg,2), F(cfg.threshold))
        self.assertGreaterEqual(ceiling(cfg,3), F(cfg.threshold))

    def test_threshold_equality_and_degenerate_weights(self):
        self.assertEqual(minimum_positives(replace(self.cfg,threshold="101/125")),1)
        self.assertEqual(minimum_positives(replace(self.cfg,threshold="13/25")),0)
        self.assertIsNone(minimum_positives(replace(self.cfg,threshold="1")))
        self.assertIsNone(minimum_positives(replace(self.cfg,weight_positive="0")))
        self.assertEqual(minimum_positives(replace(self.cfg,weight_positive="1",threshold="1")),1)

    def test_weight_interval(self):
        cfg = replace(self.cfg, threshold="19/20")
        lo,hi = favourable_weight_interval(cfg,2)
        self.assertLess(ceiling(replace(cfg,weight_positive=str(lo)),2),F(cfg.threshold))
        self.assertGreaterEqual(ceiling(replace(cfg,weight_positive=str(hi)),2),F(cfg.threshold))
        self.assertLessEqual(hi-lo,F(1,2**20))
        self.assertIsNone(favourable_weight_interval(cfg,0))

    def test_all_small_histories_against_direct_graph_and_upper_bound(self):
        # Independent direct graph specification, rather than calling the
        # constructor used by the diagnostic.
        for mode in OBSERVATION_MODELS:
            cfg = replace(self.cfg,observation_model=mode)
            for n in range(5):
                for grades in itertools.product(("positive","negative","unclassified"),repeat=n):
                    base = {"K":F(cfg.base_k),"U":F(cfg.base_u)}
                    supports,attacks = {("K","U")},set()
                    previous = []
                    for i,g in enumerate(grades):
                        if g == "unclassified":
                            continue
                        a = str(i)
                        base[a] = F(cfg.weight_positive if g == "positive" else cfg.weight_negative)
                        (supports if g == "positive" else attacks).add((a,"U"))
                        for b,old in previous:
                            if ((g=="positive" and old=="negative" and mode in ("pen","pen_nep")) or
                                    (g=="negative" and old=="positive" and mode in ("nep","pen_nep"))):
                                attacks.add((a,b))
                        previous.append((a,g))
                    expected = dfquad(QBAF(frozenset(base), attacks, supports, base))["U"]
                    got = prefix_scores(cfg,grades)[-1]
                    self.assertEqual(got,expected)
                    self.assertLessEqual(got,ceiling(cfg,grades.count("positive")))

    def test_stress_capped_and_uncapped(self):
        for profile in ("alternating","positive_then_negative"):
            cfg = replace(self.cfg,profile=profile,threshold="19/20")
            report = analyse(cfg,{"a":2,"b":2})
            self.assertEqual(report["status"],"unattainable_in_relaxation")
            self.assertLess(report["highest_joint_threshold_in_relaxation"],F(cfg.threshold))
        self.assertTrue(report["unattainable_even_without_assessment_cap"])

    def test_joint_budget(self):
        report = analyse(replace(self.cfg,budget=5),{"a":2,"b":2})
        self.assertEqual(report["reason"],"joint_move_budget_lower_bound")
        self.assertEqual(report["minimum_relaxed_moves"],6)
        self.assertEqual(report["highest_joint_threshold_in_relaxation"],F("0.52"))

    def test_zero_assessments(self):
        report = analyse(self.cfg,{"a":0})
        self.assertEqual(report["status"],"unattainable_in_relaxation")
        self.assertEqual(report["topics"]["a"]["certified_upper_bound"],F("0.52"))

    def test_extended_horizon_does_not_claim_impossibility(self):
        cfg = replace(self.cfg,profile="alternating",threshold="999/1000",
                      budget=128,max_attempts=10)
        report = analyse(cfg,{"a":10})
        self.assertEqual(report["status"],"undetermined_exact_horizon")
        self.assertIsNone(report["highest_joint_threshold_in_relaxation"])

    def test_actual_strategy_witness_and_reduction(self):
        t = Trial(self.cfg)
        banks = assessment_bank(t.config.scenario)
        record = execute(t)
        checked = audit_record(record,t,banks)
        self.assertTrue(checked["observed_goal_reached"])
        self.assertEqual(checked["recorded_outcome"],"success")
        record["formal_trace"]["turns"][0]["strengths"]["U:attribution"] = "0"
        with self.assertRaises(ValueError):
            audit_record(record,t,banks)

    def test_relaxed_feasibility_not_actual_success(self):
        cfg = replace(self.cfg,threshold="19/20")
        t = Trial(cfg)
        # 3 positive observations per topic are possible in the relaxed cap;
        # current policy does not arbitrarily repeat positively answered checks.
        banks = assessment_bank(cfg.scenario)
        relaxed = analyse(cfg,{c:len(b) for c,b in banks.items()})
        self.assertEqual(relaxed["status"],"attainable_in_relaxation")
        checked = audit_record(execute(t),t,banks)
        self.assertFalse(checked["observed_goal_reached"])

if __name__ == "__main__":
    unittest.main()
