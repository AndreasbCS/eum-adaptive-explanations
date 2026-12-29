"""Independent checks of the generated-EUM study (no modification to core)."""
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.diagnostics.eum_structure import (DEFAULT_PLAN, Case, active_counts, count_edges, design,
    evaluate, history, independent_strengths, normalize_plan, run, main, verify)
from adaptive_explanations.core.eum import Observation, ObservationType, full_minimal_eum


def plan():
    p=json.loads(DEFAULT_PLAN.read_text(encoding="utf-8"))
    return p


def tiny():
    return dict(plan(),topic_counts=[1,2],horizons=[1,4],fixed_horizon=4,
                distribution_topics=2,distribution_horizon=4,distribution_events=4,weight_levels=["0","1"])


class EUMStructureTests(unittest.TestCase):
    def test_exact_global_counts(self):
        for profile in ("minimal","pen","nep","pen_nep"):
            d=count_edges(3,5,profile)
            self.assertEqual(d["KU"],3)
            self.assertEqual(sum(d[x] for x in ("RN","PU","NU","DK")),60)
            self.assertEqual(d["PEN"],30 if profile in ("pen","pen_nep") else 0)
            self.assertEqual(d["NEP"],30 if profile in ("nep","pen_nep") else 0)
            G=full_minimal_eum(["a","b","c"],range(1,6),observation_model=profile)
            self.assertEqual(len(G.q.arguments),69)
            self.assertEqual(sum(d.values()),len(G.q.attacks)+len(G.q.supports))

    def test_independent_hand_calculated_np_and_pn(self):
        p=normalize_plan(plan()); names=("c001",)
        def u(seq,profile):
            return independent_strengths(names,history(seq),p["priors"],p["weights"],profile)["U:c001"]
        self.assertEqual(u("", "pen_nep"),Fraction("0.52"))
        self.assertEqual(u("P", "pen_nep"),Fraction("0.808"))
        self.assertEqual(u("N", "pen_nep"),Fraction("0.16"))
        self.assertEqual(u("NP", "minimal"),Fraction("0.328"))
        self.assertEqual(u("NP", "pen_nep"),Fraction("0.616"))
        self.assertEqual(u("PN", "minimal"),Fraction("0.328"))
        self.assertEqual(u("PN", "pen_nep"),Fraction("0.1888"))
        self.assertEqual(u("NPD", "pen_nep"),Fraction("0.7312"))
        self.assertEqual(u("NPDP", "pen_nep"),Fraction("0.89248"))

    def test_earlier_observation_strength_revised_not_removed(self):
        case=next(c for c in design(tiny()) if c.family=="history" and c.label=="negative_positive" and c.profile=="pen_nep")
        _,rows,_,events,_=evaluate(case)
        earlier=[r for r in events if r["observation_time"]==1]
        self.assertEqual([Fraction(r["strength"]) for r in earlier[:2]],[Fraction("0.6"),Fraction("0.24")])
        self.assertEqual(rows[1]["active_arguments"]+1,rows[2]["active_arguments"])
        self.assertEqual(rows[2]["PEN"],1)

    def test_distributed_dependencies_are_topic_local(self):
        events=history("NPNP",2,True)
        self.assertEqual(active_counts(2,events,"pen_nep")["PEN"],0)
        self.assertEqual(active_counts(2,events,"pen_nep")["NEP"],0)
        events=history("NPNP")
        self.assertEqual(active_counts(1,events,"pen_nep")["PEN"],3)
        self.assertEqual(active_counts(1,events,"pen_nep")["NEP"],1)

    def test_default_distribution_balanced_and_matched(self):
        cases=design(plan())
        local=next(c for c in cases if c.family=="distribution" and c.profile=="pen_nep" and c.label=="local")
        distributed=next(c for c in cases if c.family=="distribution" and c.profile=="pen_nep" and c.label=="distributed")
        self.assertEqual([o.kind for o in local.history],[o.kind for o in distributed.history])
        for c in {o.topic for o in distributed.history}:
            self.assertEqual({o.kind for o in distributed.history if o.topic==c},set(ObservationType))

    def test_vacuous_normative_membership(self):
        case=next(c for c in design(tiny()) if c.family=="horizon" and c.horizon==1 and c.profile=="minimal")
        meta,rows,*_=evaluate(case)
        self.assertTrue(meta["global_normative_eum"])
        self.assertTrue(all(r["normative_eum"] for r in rows))
        meta,rows,*_=evaluate(replace(case,horizon=4,history=history("NP")))
        self.assertFalse(meta["global_normative_eum"])
        self.assertFalse(rows[-1]["normative_eum"])

    def test_resource_guard_and_invalid_plan(self):
        for bad in (dict(tiny(),topic_counts=[100000]),dict(tiny(),horizons=[0]),
                    dict(tiny(),weight_levels=["0","2"]),dict(tiny(),profiles=["unknown"]),
                    dict(tiny(),distribution_events=22),dict(tiny(),priors={"K":"1"})):
            with self.assertRaises(ValueError): normalize_plan(bad)

    def test_invalid_activation_history(self):
        c=design(tiny())[0]
        with self.assertRaises(ValueError): evaluate(replace(c,history=(c.history[0],c.history[0])))
        with self.assertRaises(ValueError): evaluate(replace(c,history=history("PNPNPNPNPNPNP"),horizon=20))

    def test_matched_invariance_and_deterministic_records(self):
        a,_,s=run(tiny()); b,_,_=run(tiny())
        self.assertEqual(a,b)
        self.assertGreater(s["matched_size_comparisons"],0)
        self.assertGreater(s["unrelated_topic_comparisons"],0)
        self.assertEqual(s["prefixes_checked"],s["independent_oracle_passes"])

    def test_no_external_backend_fallback(self):
        with patch("experiments.diagnostics.eum_structure.importlib.util.find_spec",return_value=None):
            with self.assertRaisesRegex(ValueError,"explicitly requested"):
                run(tiny(),external=True)

    def test_replay_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=root/"plan.json"; p.write_text(json.dumps(tiny()),encoding="utf-8")
            main(["--plan",str(p),"--output",str(root/"runs"),"--no-plots"])
            folder=next((root/"runs").iterdir()); self.assertTrue(verify(folder))
            (folder/"prefixes.csv").write_text("altered",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"checksum mismatch"): verify(folder)

    def test_default_design_unique(self):
        cases=design(plan())
        self.assertEqual(len(cases),392)
        self.assertEqual(len({c.id for c in cases}),len(cases))
        self.assertTrue(any(c.topics==100 for c in cases))
        self.assertTrue(any(c.horizon==100 for c in cases))
