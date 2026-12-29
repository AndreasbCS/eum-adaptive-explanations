"""Tests for the additive factorial/temporal analysis layer."""
import copy
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.common.ablation_analysis import (
    BINARY, COMPONENTS, DEPENDENCIES, PREFERENCES, TRIAL_METRICS,
    factorial_blocks, factorial_contrasts, component_pair, temporal_opportunities, analyze,
)
from experiments.common.experiment_design import TrialConfig, Trial, digest, expand_plan
from experiments.common.experiment_runner import execute, run_plan
from experiments.common.experiment_analysis import collapse_records

ROOT=Path(__file__).resolve().parents[2]


def fixture():
    """Known polynomial: moves=10+2PEN+3NEP+5PEN*NEP+7need*quality."""
    cells=[]
    for p,n,e,q in BINARY:
        dep=next(k for k,v in DEPENDENCIES.items() if v==(p,n))
        pref=next(k for k,v in PREFERENCES.items() if v==(e,q))
        cfg=TrialConfig(observation_model=dep, condition=pref).as_dict()
        m={k:0 for k in TRIAL_METRICS}
        m.update(moves=10+2*p+3*n+5*p*n+7*e*q,success=bool(p),topics=[])
        record={"metrics":m}
        cells.append({"cell_id":digest(cfg),"config":cfg,"representative":record})
    return cells


class FactorialMathTests(unittest.TestCase):
    def test_registered_plans_are_complete_and_distinct(self):
        for name,n,threshold in (("factorial_ablation",64,"4/5"),("temporal_stress_ablation",64,"19/20")):
            plan=json.loads((ROOT/"configs/experiments"/(name+".json")).read_text())
            trials=expand_plan(plan)
            self.assertEqual(len(trials),n)
            cells=[{"cell_id":t.id,"config":t.config.as_dict()} for t in trials]
            self.assertEqual(len(list(factorial_blocks(cells))),n//16)
            self.assertEqual({t.config.threshold for t in trials},{threshold})

    def test_incomplete_or_duplicate_block_rejected(self):
        cells=fixture()
        for bad in (cells[:-1],cells+[cells[0]]):
            with self.assertRaises(ValueError):
                list(factorial_blocks(bad))
        changed=copy.deepcopy(cells)
        changed[0]["config"]["threshold"]="9/10"
        with self.assertRaises(ValueError):
            list(factorial_blocks(changed))

    def test_exact_main_and_interaction_contrasts(self):
        block=next(factorial_blocks(fixture()))
        conditional,effects=factorial_contrasts(block)
        moves={r["effect"]:r for r in effects if r["metric"]=="moves"}
        for k,v in (("PEN","9/2"),("NEP","11/2"),("PEN:NEP","5"),
                    ("need_preference:quality_preference","7"),("PEN:NEP:need_preference","0"),
                    (":".join(COMPONENTS),"0")):
            self.assertEqual(moves[k]["mean_contrast_exact"],v)
        self.assertEqual(moves["PEN"]["expected_backgrounds"],8)
        self.assertEqual(moves["PEN:NEP"]["expected_backgrounds"],4)
        self.assertEqual(len(moves),15)
        self.assertEqual(len([r for r in conditional if r["metric"]=="moves"]),65)

    def test_missing_success_conditioned_effort_not_imputed(self):
        block=next(factorial_blocks(fixture()))
        _,effects=factorial_contrasts(block)
        vals={r["effect"]:r for r in effects if r["metric"]=="moves_successful"}
        self.assertIsNone(vals["PEN"]["mean_contrast_exact"])
        self.assertEqual(vals["PEN"]["defined_backgrounds"],0)
        self.assertIsNone(vals["NEP"]["mean_contrast_exact"])
        self.assertEqual(vals["NEP"]["defined_backgrounds"],4)

    def test_missing_recovery_remains_missing(self):
        cells=fixture()
        for cell in cells:
            p=DEPENDENCIES[cell["config"]["observation_model"]][0]
            cell["representative"]["metrics"]["topics"]=[{
                "topic":"x","final_understanding":"4/5","final_threshold_reached":True,
                "first_threshold_time":4,"negative_observed":bool(p),
                "same_check_positive_after_negative":True if p else None,
                "first_recovery_crossing_time":4 if p else None}]
        _,effects=factorial_contrasts(next(factorial_blocks(cells)))
        target=next(r for r in effects if r["metric"]=="recovery_crossing" and r["effect"]=="PEN")
        self.assertIsNone(target["mean_contrast"])
        self.assertEqual(target["defined_backgrounds"],0)


class MechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pen=collapse_records([execute(Trial(TrialConfig(observation_model=p,
                        profile="negative_then_positive",budget=12))) for p in ("minimal","pen")])
        cls.nep=collapse_records([execute(Trial(TrialConfig(observation_model=p,
                        profile="positive_then_negative",threshold="19/20",budget=12))) for p in ("minimal","nep")])

    def test_counterfactual_opportunity_counts_even_when_disabled(self):
        for cells,component in ((self.pen,"PEN"),(self.nep,"NEP")):
            for c in cells:
                r=temporal_opportunities(c)
                k=component.lower()
                self.assertGreater(r[k+"_opportunities"],0)
                self.assertEqual(r["active_"+k+"_attacks"],r[k+"_opportunities"]
                                 if c["config"]["observation_model"]!="minimal" else 0)

    def test_missing_enabled_attack_rejected(self):
        c=copy.deepcopy(next(c for c in self.pen if c["config"]["observation_model"]=="pen"))
        c["representative"]["metrics"]["active_pen_attacks"]=0
        with self.assertRaises(ValueError):
            temporal_opportunities(c)

    def test_matched_prefix_mechanism_and_no_post_divergence_events(self):
        for records,component in ((self.pen,"PEN"),(self.nep,"NEP")):
            off=next(c for c in records if c["config"]["observation_model"]=="minimal")
            on=next(c for c in records if c["config"]["observation_model"]==component.lower())
            block={"block_id":"fixture","context":{k:v for k,v in off["config"].items()
                     if k not in ("observation_model","condition")}}
            background={c:(1 if c in ("need_preference","quality_preference") else 0)
                        for c in COMPONENTS if c!=component}
            row,events=component_pair(block,component,off,on,background)
            self.assertGreater(row["matched_temporal_events"],0)
            first=min(events,key=lambda e:e["t"])
            self.assertTrue(first["equal_pre_event_understanding"])
            delta=Fraction(first["after_difference_exact"])
            self.assertTrue(delta>0 if component=="PEN" else delta<0)
            self.assertTrue(all(e["t"]<=row["common_prefix_moves"] for e in events))
            # Deliberately change a fixture move, so the first opposite
            # observation is no longer on a common formal prefix.
            changed=copy.deepcopy(on)
            changed["representative"]["formal_trace"]["turns"][first["t"]-1]["move"]["utterance"]="different"
            row,events=component_pair(block,component,off,changed,background)
            self.assertEqual(row["first_different_or_missing_move"],first["t"])
            self.assertFalse(events)



class VerifiedArchiveTests(unittest.TestCase):
    def test_verified_factorial_export_and_tamper_no_overwrite(self):
        plan={"schema_version":1,"defaults":{"budget":1},
              "factors":{"condition":list(PREFERENCES),"observation_model":list(DEPENDENCIES)},
              "repetitions":1}
        with TemporaryDirectory() as tmp:
            raw=Path(tmp)/"raw";out=Path(tmp)/"analysis"
            run_plan(plan,raw)
            r=analyze(raw,out)
            self.assertEqual(r["unique_configurations"],16)
            self.assertEqual(r["complete_blocks"],1)
            self.assertEqual(r["one_bit_pairs"],32)
            self.assertEqual(r["matched_temporal_events"],{})
            manifest=json.loads((out/"ablation_manifest.json").read_text())
            from hashlib import sha256
            for name,d in manifest["files_sha256"].items():
                self.assertEqual(sha256((out/name).read_bytes()).hexdigest(),d)
            with self.assertRaises(ValueError):
                analyze(raw,out)
            p=raw/"trials.csv"
            p.write_text(p.read_text().replace("budget_exhausted","success",1))
            bad=Path(tmp)/"bad"
            with self.assertRaises(ValueError):
                analyze(raw,bad)
            self.assertFalse(bad.exists())


if __name__=="__main__":
    unittest.main()
