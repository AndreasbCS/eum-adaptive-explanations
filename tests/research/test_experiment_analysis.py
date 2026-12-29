"""Regression tests for the separate descriptive experiment analysis layer."""
import copy
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.common.experiment_design import TrialConfig, Trial, digest
from experiments.common.experiment_runner import execute, run_plan
from experiments.common.experiment_analysis import (
    analyze, cell_rows, collapse_records, matched_pairs, metric_difference,
    pair_rows, trajectory_rows, sensitivity_groups, sensitivity_rows, latex_escape,
)


def cell(**kwargs):
    config=TrialConfig(**kwargs).as_dict()
    return {"cell_id":digest(config),"config":config}


def plan(**factors):
    return {"schema_version":1,"defaults":{"budget":4},"factors":factors,"repetitions":1}


class MatchingTests(unittest.TestCase):
    def test_exact_matching_with_other_varied_factors(self):
        cells=[cell(scenario=s,profile=p,threshold=t,observation_model=o)
               for s in ("synthetic_machine@1","iris_classification@2")
               for p in ("positive","negative_then_positive")
               for t in ("4/5","9/10")
               for o in ("minimal","pen_nep")]
        pairs=list(matched_pairs(cells,("observation_model","threshold")))
        self.assertEqual(len(pairs),16)
        for pair in pairs:
            a,b=(pair[k]["config"] for k in ("a","b"))
            self.assertEqual([k for k in a if a[k]!=b[k]],[pair["factor"]])
            self.assertIn("scenario",pair["context"])
            self.assertIn("profile",pair["context"])
        # A scenario or script alone is context, not a paired treatment.
        self.assertEqual(list(matched_pairs([cell(),cell(profile="persistent_negative")])),[])

    def test_numeric_order_is_rational(self):
        cells=[cell(threshold=v) for v in ("9/10","4/5","1/2")]
        pairs=list(matched_pairs(cells,("threshold",)))
        self.assertEqual([(p["a"]["config"]["threshold"],p["b"]["config"]["threshold"]) for p in pairs],
                         [("1/2","4/5"),("1/2","9/10"),("4/5","9/10")])

    def test_delta_preserves_exact_and_missing(self):
        self.assertEqual(metric_difference("1/3","2/3")["difference_exact"],"1/3")
        self.assertIsNone(metric_difference(None,4)["difference"])
        self.assertFalse(metric_difference(None,4)["both_defined"])
        self.assertIsNone(metric_difference(None,None)["value_a"])
        self.assertEqual(metric_difference(False,True)["difference"],1)

    def test_latex_escapes_special_characters(self):
        escaped=latex_escape("U_a & #1% {x}")
        for part in (r"\_",r"\&",r"\#",r"\%",r"\{",r"\}"):
            self.assertIn(part,escaped)


@unittest.skipUnless(importlib.util.find_spec("sklearn"),"scikit-learn not installed")
class AnalysisIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records=[execute(Trial(TrialConfig(observation_model=p,profile="negative_then_positive")))
                     for p in ("minimal","pen_nep")]
        cls.cells=collapse_records(cls.records)
        cls.pairs=list(matched_pairs(cls.cells,("observation_model",)))

    def test_recovery_and_efficiency_distinguish_aborted(self):
        overview,trial_rows,topics=pair_rows(self.pairs)
        a=overview[0]
        self.assertEqual((a["status_a"],a["status_b"]),("aborted","success"))
        self.assertEqual(a["success_difference"],1)
        self.assertEqual((a["moves_a"],a["moves_b"],a["moves_difference"]),(22,23,1))
        self.assertIsNone(a["moves_difference_both_success"])
        terminal=next(r for r in trial_rows if r["metric"]=="terminal_goal")
        self.assertIsNone(terminal["difference"])
        self.assertEqual(terminal["value_b"],1)
        rec={r["topic"]:r for r in topics if r["metric"]=="recovery_crossing"}
        self.assertEqual(rec["attribution"]["difference"],1)
        # The revised protocol makes the new topic receive its own response.
        self.assertEqual(rec["counterfactual"]["value_a"],0)
        self.assertEqual(rec["counterfactual"]["difference"],1)

    def test_trajectories_end_without_padding(self):
        for c in self.cells:
            rows=list(trajectory_rows(c))
            m=c["representative"]["metrics"]
            self.assertEqual(len(rows),(m["moves"]+1)*6)
            self.assertEqual(min(r["t"] for r in rows),0)
            self.assertEqual(max(r["t"] for r in rows),m["moves"])
            self.assertEqual({r["role"] for r in rows},{"knowledge","understanding","need"})
            self.assertTrue(all(0<=r["strength"]<=1 for r in rows))

    def test_technical_reruns_collapse_and_divergence_rejected(self):
        r=execute(Trial(TrialConfig(budget=2)))
        q=execute(Trial(TrialConfig(budget=2),2))
        cells=collapse_records([r,q])
        self.assertEqual(len(cells),1)
        self.assertEqual(cell_rows(cells)[0]["technical_repetitions"],2)
        tampered=copy.deepcopy(q);tampered["metrics"]["moves"]+=1
        with self.assertRaises(ValueError):collapse_records([r,tampered])
        with self.assertRaises(ValueError):collapse_records([r,r])

    def test_parameter_sensitivity_uses_fixed_context(self):
        configs=[TrialConfig(threshold=v,budget=2) for v in ("1/2","4/5","9/10")]
        cells=collapse_records([execute(Trial(c)) for c in configs])
        groups=list(sensitivity_groups(cells))
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0]["factor"],"threshold")
        rows=sensitivity_rows(groups)
        self.assertEqual(len(rows),6)
        self.assertEqual(sorted({r["numeric_level"] for r in rows}),[.5,.8,.9])

    def test_verified_analysis_writes_separate_hash_checked_outputs(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/"raw";out=root/"analysis"
            run_plan(plan(observation_model=["minimal","pen_nep"]),raw)
            before={p.relative_to(raw):sha256(p.read_bytes()).hexdigest() for p in raw.rglob("*") if p.is_file()}
            summary=analyze(raw,out,plots=False)
            self.assertTrue(summary["source_replay_verified"])
            self.assertEqual(summary["matched_pairs"],1)
            self.assertEqual(summary["figures"],0)
            manifest=json.loads((out/"analysis_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"],"complete")
            for path,h in manifest["files_sha256"].items():
                self.assertEqual(sha256((out/path).read_bytes()).hexdigest(),h)
            after={p.relative_to(raw):sha256(p.read_bytes()).hexdigest() for p in raw.rglob("*") if p.is_file()}
            self.assertEqual(before,after)
            with self.assertRaises(FileExistsError):analyze(raw,out,plots=False)
            with self.assertRaises(ValueError):analyze(raw,raw/"analysis",plots=False)
            # A tampered derived table must not be used, even if raw JSON is intact.
            path=raw/"trials.csv"
            path.write_text(path.read_text(encoding="utf-8").replace("budget_exhausted","success",1),encoding="utf-8")
            with self.assertRaises(ValueError):analyze(raw,root/"bad",plots=False)
            self.assertFalse((root/"bad").exists())

    def test_no_varying_treatment_generates_header_only_tables(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/"raw";out=root/"analysis"
            run_plan(plan(),raw)
            self.assertEqual(analyze(raw,out,plots=False)["matched_pairs"],0)
            with (out/"matched_pairs.csv").open(newline="",encoding="utf-8") as f:
                self.assertEqual(list(csv.DictReader(f)),[])

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"),"matplotlib not installed")
    def test_bounded_vector_figures_without_changing_backend(self):
        import matplotlib
        backend=matplotlib.get_backend()
        from experiments.common.experiment_plots import render_plots
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            figures=render_plots(out,self.pairs,[],1)
            self.assertEqual(len(figures),1)
            for name in figures[0]["files"]:
                self.assertGreater((out/name).stat().st_size,500)
            self.assertEqual(matplotlib.get_backend(),backend)


if __name__=="__main__":
    unittest.main()
