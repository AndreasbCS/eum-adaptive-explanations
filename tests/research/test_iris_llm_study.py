"""Offline-only checks for the matched study, including cap, resume and analysis."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import pandas as pd

from experiments.iris_llm.api import Ledger,TrialAPI,BudgetReached,ReplayMissing,PILOT_MODEL,PILOT_RATES
from experiments.iris_llm.runner import make_plan,run,TREATMENTS,validate_trial
from experiments.iris_llm.analysis import analyze,paired_stats,holm


class MockClient:
    def __init__(self,model=PILOT_MODEL,yes=True):
        self.responses=self;self.model=model;self.yes=yes;self.calls=0
    def parse(self,**kw):
        self.calls+=1
        self.assert_no_leakage(kw)
        data=json.loads(kw["input"][1]["content"]);schema=kw["text_format"]
        if "tasks" in data:v={q["answer_key"]:None for q in data["tasks"]}
        else:v={"response":"yes" if self.yes else "no"}
        u=dict(input_tokens=100,cached_input_tokens=0,output_tokens=20,input_tokens_details={"cached_tokens":0})
        return SimpleNamespace(status="completed",output_parsed=schema.model_validate(v),model=self.model,
                 id=f"mock-{self.calls}",usage=SimpleNamespace(model_dump=lambda:u))
    def assert_no_leakage(self,kw):
        assert kw["store"] is False
        d=json.loads(kw["input"][1]["content"])
        assert set(d) in ({"transcript"},{"transcript","tasks"})
        for m in d["transcript"]:assert set(m)<={"speaker","act","text","topic"}
        for q in d.get("tasks",[]):assert set(q)=={"id","answer_key","question","format"}


class LLMStudyTests(unittest.TestCase):
    def test_exact_150_design(self):
        plan=make_plan()
        self.assertEqual(len(plan["cases"]),150)
        self.assertEqual(plan["expected_trials"],600)
        self.assertEqual({c["case_index"] for c in plan["cases"]},set(range(150)))
        for c in plan["cases"]:
            self.assertIn(c["case_index"],c["test"])
            self.assertNotIn(c["case_index"],c["train"])
        small=make_plan(cases_per_fold_class=1)
        self.assertEqual(len(small["cases"]),15)
        self.assertEqual(len({(c["fold"],c["actual_class"]) for c in plan["cases"][:15]}),15)
        self.assertEqual(small["expected_trials"],60)

    def test_api_isolation_cap_replay_and_snapshot(self):
        from experiments.iris.iris_task_llm import schemas
        C,_,_=schemas()
        with TemporaryDirectory() as d:
            p=Path(d);ledger=Ledger(p/"ledger.jsonl",2,PILOT_RATES);mock=MockClient()
            for tid in ("a","b"):
                a=TrialAPI(PILOT_MODEL,p/tid,tid,ledger,mock)
                self.assertEqual(a.request("confirmation","prompt",{"transcript":[]},C).response,"yes")
                self.assertEqual(a.request("confirmation","prompt",{"transcript":[]},C).response,"yes")
            self.assertEqual(mock.calls,2);self.assertEqual(ledger.count,2)
            self.assertAlmostEqual(ledger.summary()["known_token_cost_usd"],2*(100*.4+20*1.6)/1e6)
            a=TrialAPI(PILOT_MODEL,p/"a","a",ledger,replay=True)
            a.request("confirmation","prompt",{"transcript":[]},C)
            with self.assertRaises(ReplayMissing):a.request("confirmation","other",{"transcript":[]},C)
            with self.assertRaises(BudgetReached):
                TrialAPI(PILOT_MODEL,p/"c","c",ledger,mock).request("confirmation","prompt",{"transcript":[]},C)
            led2=Ledger(p/"ledger.jsonl",4,PILOT_RATES)
            a=TrialAPI(PILOT_MODEL,p/"c","c",led2,MockClient(model="wrong"))
            with self.assertRaisesRegex(ValueError,"snapshot mismatch"):
                a.request("confirmation","prompt",{"transcript":[]},C)
            self.assertEqual(led2.count,3)
            self.assertEqual(len(list((p/"c").glob("*.json"))),0)

    def test_interruption_resume_and_partial_analysis(self):
        plan=make_plan(cases_per_fold_class=1);mock=MockClient()
        with TemporaryDirectory() as d:
            out=Path(d)
            run(out,plan,2,client=mock,rates=PILOT_RATES)
            self.assertEqual(mock.calls,2)
            progress=json.loads((out/"progress.json").read_text())
            self.assertEqual(progress["completed_trials"],0)
            report=analyze(out);self.assertEqual(report["matched_cases"],0)
            run(out,plan,200,client=mock,max_new_trials=4,rates=PILOT_RATES)
            report=analyze(out)
            self.assertEqual(report["completed_trials"],4)
            self.assertEqual(report["matched_cases"],1)
            self.assertFalse(report["primary_p_values_enabled"])
            self.assertTrue((out/"analysis/llm_prefix_accuracy.pdf").exists())
            self.assertTrue((out/"iris_llm_study_results.zip").exists())
            c=out/"cases"/plan["cases"][0]["id"]
            ledger=Ledger(out/"api_attempts.jsonl",200,PILOT_RATES)
            receipts=[]
            for t in TREATMENTS:
                r=validate_trial(c/t/"complete.json",json.loads((c/"case.json").read_text()),t,PILOT_MODEL,ledger)
                self.assertTrue(r["replay_verified"]);receipts.append(set(r["receipts"]))
            self.assertEqual(sum(map(len,receipts)),len(set.union(*receipts)))
            self.assertEqual(mock.calls,ledger.count)
            self.assertEqual(pd.read_csv(out/"analysis/paired_contrasts.csv").p_holm.notna().sum(),0)
            self.assertEqual(mock.calls,report["usage"]["attempts"])
            # Resume must reject altered cache, rather than silently regenerate.
            p=next((c/"full"/"api_cache").glob("*.json"));r=json.loads(p.read_text());r["body"]["response_id"]="tampered"
            p.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"Receipt linkage"):analyze(out)

    def test_paired_statistics_not_pseudoreplication(self):
        from experiments.iris_llm.analysis import METRICS
        rows=[]
        for i in range(10):
            for j,t in enumerate(TREATMENTS):
                r={m:float(i)/20 for m in METRICS};r.update(case_index=i,treatment=t)
                r["accuracy"]=.5+.01*i+(0 if j==0 else -.03*j+.001*i)
                if t!="full":r["eum_goal_success"]=None
                if t=="static":r["mae"]=None
                rows.append(r)
        _,partial,_=paired_stats(pd.DataFrame(rows),False,reps=100)
        self.assertTrue(partial.p_holm.isna().all())
        _,full,_=paired_stats(pd.DataFrame(rows),True,reps=100)
        self.assertEqual(full[full.metric=="accuracy"].p_holm.notna().sum(),3)
        self.assertEqual(set(full.cases),{10})
        self.assertEqual(holm([.01,.04,.03]),[.03,.06,.06])


if __name__=="__main__":unittest.main()
