"""Offline-only checks for the additive LLM policy comparison."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import pandas as pd
from pydantic import ValidationError

from experiments.iris_llm.api import PILOT_MODEL,PILOT_RATES
from experiments.iris_llm import runner as original
from experiments.iris_llm_policy import runner
from experiments.iris_llm_policy.analysis import analyze
from experiments.iris_llm_policy.policy import selection_schema,PolicyFactory,KIND
from adaptive_explanations.core.dialogue import Agent,Kind,Move
from adaptive_explanations.core.engine import State
from experiments.iris.iris_benchmark import jobs
from experiments.iris.iris_benchmark_cases import fit_fold


class PolicyMock:
    def __init__(self):
        self.responses=self;self.calls=0;self.selectors=0;self.option_lengths=[]
    def parse(self,**kw):
        self.calls+=1
        assert kw["store"] is False
        d=json.loads(kw["input"][1]["content"]);schema=kw["text_format"]
        assert all(set(m)<={"speaker","act","topic","text"} for m in d["transcript"])
        if "options" in d:
            self.selectors+=1;self.option_lengths.append(len(kw["input"][1]["content"]))
            assert set(d)=={"transcript","options","remaining_formal_moves"}
            assert all(set(o)<={"option_id","speaker","act","topic","text"} for o in d["options"])
            assert len({o["option_id"] for o in d["options"]})==len(d["options"])
            checked={m.get("topic") for m in d["transcript"] if m["act"]=="check"}
            chosen=next((o for o in d["options"] if o["act"]=="check" and o["topic"] not in checked),None)
            chosen=chosen or next(o for o in d["options"] if o["act"]=="close")
            v={"option_id":chosen["option_id"]}
        elif "tasks" in d:
            assert set(d)=={"transcript","tasks"}
            v={q["answer_key"]:None for q in d["tasks"]}
        else:
            assert set(d)=={"transcript"};v={"response":"yes"}
        u=dict(input_tokens=100,cached_input_tokens=0,output_tokens=20,input_tokens_details={"cached_tokens":0})
        return SimpleNamespace(status="completed",output_parsed=schema.model_validate(v),model=PILOT_MODEL,
            id=f"policy-mock-{self.calls}",usage=SimpleNamespace(model_dump=lambda:u))


class PolicyComparisonTests(unittest.TestCase):
    def test_strict_ids(self):
        s=selection_schema(("option_001","option_002"))
        self.assertEqual(s.model_validate({"option_id":"option_002"}).option_id,"option_002")
        with self.assertRaises(ValidationError):s.model_validate({"option_id":"invented"})
        with self.assertRaises(ValidationError):s.model_validate({"option_id":"option_001","reason":"extra"})

    def test_candidates_independent_of_shadow_model(self):
        p=original.make_plan(cases_per_fold_class=1)
        f,ids=next(iter(jobs(p["design"])))
        spec,tasks,_=original.make_case(fit_fold(f),ids[0],"exact")
        factory=PolicyFactory(spec,tasks,None)
        engine,_=factory.create("llm_policy")
        c=spec.topic_ids[0];engine.advance_user(Move(Agent.UA,Kind.OPEN,c))
        while engine.protocol.pending_request(engine.state.D) is not None:
            engine.advance_explainer()
        s=engine.state;options=factory.policy.choices(s)
        self.assertTrue(options)
        self.assertEqual(options,factory.policy.choices(State(s.D,object(),s.K)))
        self.assertTrue(all(m.topic==c for m in options))
        self.assertTrue(any(m.kind==Kind.CHECK for m in options))

    def test_reference_unchanged_cap_resume_pair_and_replay(self):
        with TemporaryDirectory() as d:
            ref=Path(d)/"reference";out=Path(d)/"policy";mock=PolicyMock()
            original.run(ref,original.make_plan(cases_per_fold_class=1),1000,client=mock,max_new_trials=1,rates=PILOT_RATES)
            before={p.relative_to(ref):p.read_bytes() for p in ref.rglob("*") if p.is_file()}
            plan=runner.make_plan(ref)
            self.assertEqual(plan["expected_new_trials"],15)
            run_mock=PolicyMock()
            runner.run(ref,out,plan,2,client=run_mock)
            self.assertEqual(run_mock.calls,2)
            self.assertEqual(analyze(ref,out)["matched_pairs"],0)
            runner.run(ref,out,plan,1000,client=run_mock,max_new_trials=1)
            r=analyze(ref,out)
            self.assertEqual(r["matched_pairs"],1)
            self.assertFalse(r["primary_p_values_enabled"])
            self.assertEqual(r["new_usage"]["attempts"],run_mock.calls)
            self.assertGreater(run_mock.selectors,0)
            f=out/"analysis"
            self.assertTrue(pd.read_csv(f/"paired_contrasts.csv").p_paired_t.isna().all())
            self.assertTrue((f/"eum_llm_policy_tasks_cost.pdf").exists())
            self.assertTrue((out/"iris_llm_policy_comparison_results.zip").exists())
            complete=out/"cases"/plan["cases"][0]["id"]/"llm_policy"/"complete.json"
            b=runner.read(complete)["body"];self.assertTrue(b["replay_verified"])
            self.assertEqual(b["selector_calls"],run_mock.selectors)
            self.assertIsNone(b["result"]["eum_goal_success"])
            self.assertEqual(before,{p.relative_to(ref):p.read_bytes() for p in ref.rglob("*") if p.is_file()})
            # A corrupted trial fails closed during analysis.
            data=runner.read(complete);data["body"]["selector_calls"]+=1
            complete.write_text(json.dumps(data),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Corrupt policy trial"):analyze(ref,out)

if __name__=="__main__":unittest.main()
