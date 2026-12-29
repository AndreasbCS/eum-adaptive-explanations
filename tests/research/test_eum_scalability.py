import json
from fractions import Fraction
import unittest
from unittest.mock import patch
from experiments.diagnostics.eum_scalability import (DEFAULT_PLAN, normalize_plan, prefix_history, run, summarize, exact_digest)


def tiny():
    return dict(json.loads(DEFAULT_PLAN.read_text(encoding="utf-8")),topic_max=3,horizon_max=6,
                fixed_horizon=4,activation_steps=6,repetitions=2)


class EUMScalabilityTests(unittest.TestCase):
    def test_dense_design_and_all_repetitions(self):
        rows,points,times=run(tiny())
        # 3 topic sizes, 3 horizons, 7 prefixes x two streams; two profiles.
        self.assertEqual(len(points),(3+3+7*2)*2)
        self.assertEqual(len(rows),len(points)*2)
        self.assertTrue(all(r["n"]==2 and r["min_ms"]<=r["median_ms"]<=r["max_ms"] for r in times))
        final=next(r for r in points if r["family"]=="prefix" and r["series"]=="negative_then_positive" and r["profile"]=="pen_nep" and r["x"]==6)
        self.assertEqual(final["temporal_edges"],9)
        self.assertEqual(final["active_arguments"],9)
        self.assertEqual(final["active_edges"],17)

    def test_initial_and_warm_update_timing_distinct(self):
        rows,_,_=run(tiny())
        for r in rows:
            if r["family"]!="prefix":continue
            self.assertEqual(r["construct_ms"] is not None,r["x"]==0)
            self.assertEqual(r["initial_ms"] is not None,r["x"]==0)
            self.assertEqual(r["apply_ms"] is not None,r["x"]>0)

    def test_block_stream_length_and_order(self):
        seq=prefix_history(120,"negative_then_positive")
        self.assertEqual(len(seq),120)
        self.assertEqual([o.kind.value for o in seq],["negative"]*60+["positive"]*60)
        self.assertEqual([o.time for o in seq],list(range(1,121)))

    def test_exact_hash_deterministic_for_large_rationals(self):
        a={"b":Fraction(1,2**20000),"a":Fraction(4,5)}
        b={"a":Fraction(4,5),"b":Fraction(1,2**20000)}
        self.assertEqual(exact_digest(a),exact_digest(b))
        b["b"]*=2
        self.assertNotEqual(exact_digest(a),exact_digest(b))

    def test_summary_rejects_bad_repetitions_or_strengths(self):
        rows,_,_=run(tiny())
        with self.assertRaises(ValueError):summarize(rows[:-1],2)
        rows[-1]["strength_sha256"]="tampered"
        with self.assertRaises(ValueError):summarize(rows,2)

    def test_invalid_plan_and_no_external_fallback(self):
        for p in (dict(tiny(),activation_steps=241),dict(tiny(),repetitions=1),dict(tiny(),horizon_max=3),dict(tiny(),topic_max=201)):
            with self.assertRaises(ValueError):normalize_plan(p)
        with patch("experiments.diagnostics.eum_scalability.importlib.util.find_spec",return_value=None):
            with self.assertRaisesRegex(ValueError,"unavailable"):run(tiny(),external=True)
