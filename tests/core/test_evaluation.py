import unittest
from collections import Counter
from experiments.common.evaluation import *
class EvaluationTests(unittest.TestCase):
    def test_metrics_and_abstention(self):
        a=('request','c',1); b=('positive','c',3); c=('negative','c',3)
        report=observation_report([{'gold':[a,b],'predicted':[a,c],'abstained':False},{'gold':[b],'predicted':[],'abstained':True}])
        self.assertEqual((report['tp'],report['fp'],report['fn']),(1,1,2));self.assertEqual(report['f1'],.4);self.assertEqual(report['abstentions'],1)
        self.assertIsNone(set_metrics([])['f1'])
    def test_reproducible_block_assignment(self):
        ids=[f'p{i}' for i in range(20)]
        a=blocked_assignment(ids,42);self.assertEqual(a,blocked_assignment(ids,42));self.assertEqual(set(Counter(a.values()).values()),{5})
