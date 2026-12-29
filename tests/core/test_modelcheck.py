import unittest
from adaptive_explanations.core.modelcheck import bounded_check

class ModelCheckTests(unittest.TestCase):
    def test_bounded_exploration(self):
        r=bounded_check(6)
        self.assertEqual(r['violations'],0)
        self.assertEqual(r['observation_model'],'pen_nep')
        self.assertGreater(r['prefixes'],10)
        self.assertEqual(r['max_depth'],6)
        self.assertGreater(r['terminal_branches']['budget_exhausted'],0)
        self.assertGreater(r['terminal_branches']['success'],0)
