"""Offline-only checks of the isolated explanation-quality study."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import gzip,json
import unittest
import numpy as np
from experiments.explanation_quality import runner,design
from experiments.explanation_quality.analysis import analyze,curve_block
from experiments.explanation_quality.execution import execute,ExternalObserver,WITHHELD_TEXT
from experiments.iris_llm.api import PILOT_MODEL
from experiments.iris_llm.runner import make_case
from experiments.iris.iris_benchmark_cases import folds,fit_fold
from experiments.iris.iris_benchmark_engine import CaseEngineFactory

class MockSelector:
    """Strict structured-output mock; no network, no evaluation task access."""
    def __init__(self):self.responses=self;self.calls=0
    def parse(self,**kw):
        assert kw["store"] is False
        d=json.loads(kw["input"][1]["content"]);schema=kw["text_format"]
        assert set(d)=={"transcript","options","remaining_formal_moves"}
        assert all(set(o)<={"option_id","speaker","act","topic","text"} for o in d["options"])
        self.calls+=1
        checked={m.get("topic") for m in d["transcript"] if m["act"]=="check"}
        chosen=next((o for o in d["options"] if o["act"]=="check" and o["topic"] not in checked),None)
        chosen=chosen or next(o for o in d["options"] if o["act"]=="close")
        u=dict(input_tokens=100,output_tokens=20,input_tokens_details={"cached_tokens":0})
        return SimpleNamespace(status="completed",output_parsed=schema.model_validate({"option_id":chosen["option_id"]}),
                               model=PILOT_MODEL,id=f"mock-{self.calls}",usage=SimpleNamespace(model_dump=lambda:u))

class ExplanationQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=design.make_plan("smoke",profiles=4,budget=24,include_llm=False)
        item=cls.plan["cases"][0];f=folds(1,5,1729)[item["fold"]]
        cls.spec,cls.tasks,_=make_case(fit_fold(f),item["case_index"],"exact")
        cls.profiles=list(design.profiles_for(cls.spec,item,cls.plan))
    def test_design_balanced_and_reproducible(self):
        plan=design.make_plan("overnight",include_llm=True)
        self.assertEqual(len(plan["cases"]),150)
        self.assertEqual(len({c["case_index"] for c in plan["cases"]}),150)
        self.assertEqual(plan["planned_trials"],7200)
        self.assertEqual(plan["policies"],list(design.POLICIES))
        self.assertEqual(len({(c["fold"],c["actual_class"]) for c in plan["cases"][:15]}),15)
        self.assertEqual(self.profiles,list(design.profiles_for(self.spec,self.plan["cases"][0],self.plan)))
        for p in self.profiles:
            self.assertTrue(set(p.requested).isdisjoint(p.omitted))
            self.assertEqual(set(p.requested)|set(p.omitted),set(self.spec.topic_ids))
            self.assertEqual(set(p.weights),set(p.requested))
    def test_paired_initial_state_and_feedback_mask(self):
        factory=CaseEngineFactory(self.spec)
        p=self.profiles[1]
        a=execute(factory,self.spec,self.tasks,p,"adaptive","informative",24,audit=True)
        b=execute(factory,self.spec,self.tasks,p,"adaptive","withheld",24)
        self.assertEqual(a["snapshots"][0],b["snapshots"][0])
        self.assertEqual(a["prior_facts"],b["prior_facts"])
        self.assertEqual(a["snapshots"][-1]["t"],a["moves"])
        self.assertTrue(all(not s["feedback_positive"] and not s["feedback_negative"] for s in b["snapshots"]))
        self.assertTrue(all(x["delivered"]==WITHHELD_TEXT for x in b["feedback"]))
        self.assertEqual(a["formal_success"] is None,False)
        self.assertTrue(a["verified_prefix"] and b["verified_prefix"])
    def test_static_feedback_invariance_and_budget_hold(self):
        factory=CaseEngineFactory(self.spec);p=self.profiles[-1]
        a=execute(factory,self.spec,self.tasks,p,"static","informative",24)
        b=execute(factory,self.spec,self.tasks,p,"static","withheld",24)
        self.assertEqual(a["snapshots"],b["snapshots"])
        self.assertEqual(a["trace"],b["trace"])
        self.assertIsNone(a["formal_success"])
        curve=curve_block(a["snapshots"],24)
        np.testing.assert_equal(curve[-1],curve[a["moves"]])
        self.assertEqual(a["snapshots"][-1]["topic_coverage"],1.)
        self.assertEqual(a["snapshots"][-1]["request_fulfilment"],1.)
    def test_mock_api_interrupt_resume_and_tamper(self):
        plan=design.make_plan("smoke",profiles=1,budget=24,include_llm=True)
        with TemporaryDirectory() as td:
            out=Path(td)/"results";mock=MockSelector()
            runner.run(out,plan,max_calls=1,client=mock,max_new_cases=1)
            p=runner.read(out/"progress.json")
            self.assertEqual(p["complete_cases"],0)
            self.assertGreater(p["partial_case_trials"],0)
            first_case=out/"cases"/plan["cases"][0]["id"]
            self.assertFalse((first_case/"complete.json").exists())
            z=analyze(out);self.assertEqual(runner.read(z/"summary.json")["matched_cases"],0)
            runner.run(out,plan,max_calls=100,client=mock,max_new_cases=1)
            self.assertEqual(runner.read(out/"progress.json")["complete_cases"],1)
            self.assertTrue(runner.validate_case_marker(first_case,plan["cases"][0],plan))
            # Resume the same committed data, and stop before the next case.
            before={p.name:p.read_bytes() for p in first_case.glob("*.json")}
            z=analyze(out);summary=runner.read(z/"summary.json")
            self.assertEqual(summary["matched_trials"],12)
            self.assertTrue((z/"explanation_quality_results.zip").exists())
            self.assertEqual(before,{p.name:p.read_bytes() for p in first_case.glob("*.json")})
            trial=first_case/"p000"/"adaptive__informative.json.gz"
            trial.write_bytes(trial.read_bytes()+b"X")
            with self.assertRaisesRegex(ValueError,"Case file changed"):runner.validate_case_marker(first_case,plan["cases"][0],plan)
if __name__=="__main__":unittest.main()
